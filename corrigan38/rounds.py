"""Train, eval and improve: one round trains a model and measures it on the held-out pairs."""

import hashlib
import json
from pathlib import Path

from . import prompts, runner, runpod, train
from .check import check
from .entities import locate
from .filters import allowed_paths, extract_json, make_filter, output_problem
from .generate import generate
from .llm import Meter, teacher
from .prepare import prepare
from .project import Project, append_jsonl, best_run, latest_run, read_jsonl, runs

CAVEAT = (
    "surface checks overstate quality about twofold: read a sample of the misses and "
    "outputs by hand before you trust these numbers"
)


def train_stage(
    project: Project,
    steps: int = 0,
    init: Path | None = None,
    pod: bool = False,
    max_min: float = 0,
    max_cost: float = 1.0,
) -> Path:
    data = project.path("data", "train.json")
    if not data.exists():
        raise SystemExit(f"{data} is missing: run `corrigan38 prepare {project.dir}` first")
    digest = hashlib.sha256(data.read_bytes()).hexdigest()[:16]
    trained = runs(project)
    last_result = trained[-1] / "result.json" if trained else None
    if not init and last_result and last_result.exists():
        if json.loads(last_result.read_text()).get("data") == digest:
            print(f"{trained[-1]} is already trained on this data")
            return trained[-1]
    folders = [int(p.name) for p in project.path("runs").glob("*") if p.name.isdigit()]
    run = project.path("runs", str(max(folders, default=0) + 1))
    plan = json.loads(data.read_text())["plan"]
    args = [
        "--steps",
        str(steps or plan["steps"]),
        "--batch",
        str(plan["batch"]),
        "--lr",
        str(plan["lr"]),
    ]
    if pod:
        runpod.train_on_pod(run, data, args, init, max_min or 60, max_cost)
    else:
        local = ["--data", str(data), "--out", str(run), "--max-min", str(max_min)]
        train.main([*local, *args, *(["--init", str(init)] if init else [])])
    result = json.loads((run / "result.json").read_text())
    (run / "result.json").write_text(json.dumps({**result, "data": digest}))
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


def measure(project: Project, run: Path, limit: int) -> dict:
    model = runner.load(project, run)
    spec = project.spec()
    heldout = read_jsonl(project.path("data", "heldout.jsonl"))[:limit]
    scored = [score(model, pair, spec) for pair in heldout]
    misses = [miss for pair_misses, _ in scored for miss in pair_misses]
    per_pair = len(project.task["questions"]) if project.task["kind"] == "decide" else 1
    right, found, expected = map(
        sum, zip(*(entity_counts(model, p) for p in heldout), strict=True)
    )
    entities = {"precision": right / max(found, 1), "recall": right / max(expected, 1)}
    return {
        "run": run.name,
        "held_out": len(heldout),
        "accuracy": 1 - len(misses) / (len(heldout) * per_pair),
        "clean": sum(clean for _, clean in scored) / len(heldout),
        "entities": entities if model.tag else None,
        "misses": misses,
    }


def evaluate(project: Project, limit: int = 500) -> dict:
    run = latest_run(project)
    path = run / "eval.json"
    if not path.exists():
        path.write_text(json.dumps(measure(project, run, limit), indent=1, ensure_ascii=False))
    report = json.loads(path.read_text())
    print(
        f"run {run.name}: {report['accuracy']:.1%} right on {report['held_out']} held-out inputs"
    )
    if project.task["kind"] == "generate":
        print(f"clean: {report['clean']:.1%} ({CAVEAT})")
    if report["entities"]:
        found = report["entities"]
        print(f"entities: precision {found['precision']:.1%}, recall {found['recall']:.1%}")
    for miss in report["misses"][:10]:
        print(f"  {miss['input']!r}\n    got      {miss['got']}\n    expected {miss['expected']}")
    return report


def improve(
    project: Project,
    n: int,
    workers: int,
    meter: Meter,
    note: str,
    steps: int,
    pod: bool,
    max_min: float,
) -> None:
    before = evaluate(project)
    if not before["misses"]:
        print("no misses to learn from")
        return
    spec = project.spec()
    reply = teacher(project, meter).chat(*prompts.fix(project.task, spec, before["misses"], note))
    try:
        fix = extract_json(reply)
        print(f"diagnosis: {fix['diagnosis']}")
    except (ValueError, KeyError, TypeError) as error:
        message = f"could not read the teacher's diagnosis ({error}); run improve again"
        raise SystemExit(message) from error
    tag = f"improve-{before['run']}"
    pairs = read_jsonl(project.path("data", "pairs.jsonl"))
    gate = make_filter(project.task, spec, pairs)
    written = [p for p in fix.get("examples") or [] if isinstance(p, dict)]
    examples = [{**p, "tag": tag} for p in written if isinstance(p.get("input"), str)]
    examples = [pair for pair in examples if not gate.admit(pair)]
    append_jsonl(project.path("data", "pairs.jsonl"), examples)
    generate(project, len(pairs) + len(examples) + n, workers, meter, fix.get("focus", ""), tag)
    check(project, workers, meter)
    prepare(project, keep=True)
    previous = best_run(project)
    train_stage(project, steps, previous / "ckpt.pt", pod, max_min, meter.max_cost - meter.cost)
    evaluate(project)
    print(f"the best round is run {best_run(project).name}; export and run use it")
