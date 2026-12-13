"""Train, eval and improve: one round trains a model and measures it on the held-out pairs."""

import hashlib
import json
import shutil
from pathlib import Path

from . import panel, prompts, runner, runpod, train, tv
from .check import check
from .entities import locate
from .filters import allowed_paths, extract_json, make_filter, output_problem
from .generate import generate
from .llm import Meter, teacher
from .prepare import prepare
from .project import Project, append_jsonl, best_run, latest_run, read_jsonl, runs, write_json

CAVEAT = (
    "surface checks overstate quality about twofold: read a sample of the misses and "
    "outputs by hand before you trust these numbers"
)


def on_modal():
    try:
        from . import modal_gpu
    except ImportError as error:
        raise SystemExit("Modal is not installed: run `uv sync --extra modal`") from error
    return modal_gpu.train_on_modal


def train_stage(
    project: Project,
    meter: Meter,
    steps: int = 0,
    init: Path | None = None,
    gpu: str = "local",
    max_min: float = 0,
) -> Path:
    """Trains a new run, unless a finished run has the same data, settings and start weights."""
    data = project.path("data", "train.json")
    if not data.exists():
        raise SystemExit(f"{data} is missing: run `uv run corrigan38 prepare {project.dir}` first")
    plan = json.loads(data.read_text())["plan"]
    steps = steps or plan["steps"]
    args = ["--steps", str(steps), "--batch", str(plan["batch"]), "--lr", str(plan["lr"])]
    settings = json.dumps([args, init.parent.name if init else ""]).encode()
    key = hashlib.sha256(data.read_bytes() + settings).hexdigest()[:16]
    for run in runs(project):
        result = run / "result.json"
        if result.exists() and json.loads(result.read_text()).get("key") == key:
            print(f"run {run.name} is already trained on this data")
            return run
    folders = [int(p.name) for p in project.path("runs").glob("*") if p.name.isdigit()]
    run = project.path("runs", str(max(folders, default=0) + 1))
    panel.note(steps=steps, step=0, best=None)
    if gpu == "local":
        local = ["--data", str(data), "--out", str(run), "--max-min", str(max_min)]
        train.main([*local, *args, *(["--init", str(init)] if init else [])])
    elif gpu in ("runpod", "modal"):
        budget = meter.max_cost - meter.cost
        remote = runpod.train_on_pod if gpu == "runpod" else on_modal()
        meter.charge(remote(run, data, args, init, max_min or 60, budget))
    else:
        raise SystemExit(f"gpu must be local, runpod or modal, not {gpu!r}")
    shutil.copy(project.path("data", "tokenizer.json"), run / "tokenizer.json")
    result = json.loads((run / "result.json").read_text())
    write_json(run / "result.json", {**result, "key": key})
    return run


def same_output(got: str, expected: str) -> bool:
    try:
        return json.loads(got) == json.loads(expected)
    except json.JSONDecodeError:
        return got.strip() == expected.strip()


def score(model: runner.Runner, pair: dict, spec: dict) -> tuple[list[dict], bool]:
    """The misses for one held-out pair, and whether the output passed the surface checks."""
    if model.task["kind"] == "decide":
        decided = runner.decide_all(model, pair["input"])
        got = {qid: runner.top(probs) for qid, probs in decided.items()}
        wrong = [qid for qid in got if got[qid] != pair["output"][qid]]
        misses = [
            {
                "input": pair["input"],
                "question": qid,
                "expected": pair["output"][qid],
                "got": got[qid],
            }
            for qid in wrong
        ]
        return misses, True
    got = runner.generate_text(model, pair["input"])
    clean = output_problem(got, model.task, [], allowed_paths(spec.get("outputs", []))) is None
    if same_output(got, pair["output"]):
        return [], clean
    return [{"input": pair["input"], "expected": pair["output"], "got": got}], clean


def entity_counts(model: runner.Runner, pair: dict) -> tuple[int, int, int]:
    """Right, found and expected entity spans for one held-out pair."""
    if not model.tag:
        return 0, 0, 0
    expected = set(locate(pair["input"], pair.get("entities") or [], model.entities) or [])
    found = set(runner.find_entities(model, pair["input"]))
    return len(found & expected), len(found), len(expected)


def eval_sets(project: Project, limit: int) -> dict[str, list[dict]]:
    """The held-out pairs, the area probes and the answered fail cases: none is trained on."""
    fails = read_jsonl(project.path("data", "fails.jsonl"))
    return {
        "held_out": read_jsonl(project.path("data", "heldout.jsonl"))[:limit],
        "probes": read_jsonl(project.path("data", "probes.jsonl")),
        "fails": [case for case in fails if "output" in case],
    }


def measure(project: Project, run: Path, sets: dict[str, list[dict]]) -> dict:
    model = runner.load(project, run)
    spec = project.spec()
    per_pair = len(project.task["questions"]) if project.task["kind"] == "decide" else 1
    scored = {name: [score(model, pair, spec) for pair in pairs] for name, pairs in sets.items()}
    wrong = {name: [len(m) for m, _ in results] for name, results in scored.items()}
    areas: dict[str, list[int]] = {}
    for probe, count in zip(sets["probes"], wrong["probes"], strict=True):
        areas.setdefault(probe["area"], []).append(count)
    right, found, expected = map(
        sum, zip(*(entity_counts(model, p) for p in sets["held_out"]), strict=True)
    )
    every = [count for counts in wrong.values() for count in counts]
    return {
        "run": run.name,
        "held_out": len(sets["held_out"]),
        "accuracy": 1 - sum(wrong["held_out"]) / (len(sets["held_out"]) * per_pair),
        "score": 1 - sum(every) / (len(every) * per_pair),
        "clean": sum(clean for _, clean in scored["held_out"]) / len(sets["held_out"]),
        "entities": {"precision": right / max(found, 1), "recall": right / max(expected, 1)}
        if model.tag
        else None,
        "areas": {name: 1 - sum(c) / (len(c) * per_pair) for name, c in areas.items()},
        "fails": {"right": wrong["fails"].count(0), "total": len(sets["fails"])},
        "misses": [miss for misses, _ in scored["held_out"] for miss in misses],
        "probe_misses": [
            {**m, "area": probe["area"]}
            for probe, (misses, _) in zip(sets["probes"], scored["probes"], strict=True)
            for m in misses
        ],
    }


def evaluate(project: Project, run: Path | None = None, limit: int = 500) -> dict:
    """Measures a run (the latest by default) once per version of the evaluation sets, and
    prints the result."""
    run = run or latest_run(project)
    path = run / "eval.json"
    sets = eval_sets(project, limit)
    version = b"tv-4" + tv.standalone(project.task).encode() if tv.enabled(project.task) else b""
    digest = hashlib.sha256(version + json.dumps(sets).encode()).hexdigest()[:16]
    if not path.exists() or json.loads(path.read_text()).get("sets") != digest:
        write_json(path, {**measure(project, run, sets), "sets": digest})
    report = json.loads(path.read_text())
    held_out = f"{report['accuracy']:.1%} right on {report['held_out']} held-out inputs"
    print(f"run {run.name}: {held_out}")
    if project.task["kind"] == "generate":
        print(f"clean: {report['clean']:.1%} ({CAVEAT})")
    if report["entities"]:
        found = report["entities"]
        print(f"entities: precision {found['precision']:.1%}, recall {found['recall']:.1%}")
    for name, accuracy in sorted(report["areas"].items(), key=lambda area: area[1]):
        print(f"  {accuracy:6.1%}  {name}")
    if report["fails"]["total"]:
        print(f"fail cases: {report['fails']['right']} of {report['fails']['total']} right")
    for miss in report["misses"][:10]:
        print(f"  {miss['input']!r}\n    got      {miss['got']}\n    expected {miss['expected']}")
    return report


def weakest(report: dict, count: int = 3) -> list[str]:
    ranked = sorted(report["areas"].items(), key=lambda area: area[1])
    return [name for name, accuracy in ranked[:count] if accuracy < 1]


def diagnose(project: Project, meter: Meter, report: dict, note: str) -> dict:
    """The teacher's diagnosis of a round, asked once and kept in the round's folder."""
    path = project.path("runs", report["run"], "fix.json")
    if path.exists():
        return json.loads(path.read_text())
    areas = project.path("data", "areas.json")
    listed = json.loads(areas.read_text()) if areas.exists() else []
    described = {area["name"]: area["description"] for area in listed}
    weak = [f"{name}: {described.get(name, '')}" for name in weakest(report)]
    if weak:
        note = f"{note}\nThe weakest test areas are:\n" + "\n".join(weak)
    misses = report["misses"] + report["probe_misses"]
    reply = teacher(project, meter, planner=True).chat(
        *prompts.fix(project.task, project.spec(), misses, note)
    )
    try:
        fix = extract_json(reply)
        fix = {**fix, "focus": f"{fix['focus']}\n" + "\n".join(weak)}
    except (ValueError, KeyError, TypeError) as error:
        message = f"could not read the teacher's diagnosis ({error}); run improve again"
        raise SystemExit(message) from error
    pairs = read_jsonl(project.path("data", "pairs.jsonl"))
    gate = make_filter(project.task, project.spec(), pairs)
    written = [p for p in fix.get("examples") or [] if isinstance(p, dict)]
    examples = [{**p, "tag": f"improve-{report['run']}"} for p in written]
    examples = [p for p in examples if isinstance(p.get("input"), str) and not gate.admit(p)]
    append_jsonl(project.path("data", "pairs.jsonl"), examples)
    write_json(path, fix)
    return fix


def improve(
    project: Project,
    n: int,
    workers: int,
    meter: Meter,
    note: str,
    steps: int,
    gpu: str,
    max_min: float,
) -> None:
    """One round aimed at the misses and the weakest test areas. Run again, it continues."""
    before = evaluate(project)
    if not before["misses"] and not before["probe_misses"]:
        print("no misses to learn from")
        return
    fix = diagnose(project, meter, before, note)
    print(f"diagnosis: {fix['diagnosis']}")
    tag = f"improve-{before['run']}"
    pairs = read_jsonl(project.path("data", "pairs.jsonl"))
    target = sum(pair.get("tag") != tag for pair in pairs) + n
    generate(project, target, workers, meter, fix["focus"], tag)
    retrain(project, meter, workers, steps, gpu, max_min)


def retrain(
    project: Project, meter: Meter, workers: int, steps: int, gpu: str, max_min: float
) -> None:
    """Checks the new pairs, trains on from the best weights and keeps the best round."""
    check(project, workers, meter)
    prepare(project, keep=True)
    train_stage(project, meter, steps, best_run(project) / "ckpt.pt", gpu, max_min)
    evaluate(project)
    print(f"the best round is run {best_run(project).name}; export and run use it")
