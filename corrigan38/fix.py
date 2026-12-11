"""`corrigan38 fix`: try the model, mark wrong answers, then learn from them. Fail cases stay a
regression set in eval and are never trained on; the teacher's rephrasings of them are."""

import json
from collections import Counter

from . import panel, prompts, rounds, runner
from .check import check
from .filters import extract_json, make_filter, normalise
from .llm import Meter, parallel, teacher
from .prepare import prepare
from .project import Project, append_jsonl, best_run, read_jsonl, write_jsonl
from .wizard import ask

PER_CASE = 10
STAGES = ["fail cases", "check", "prepare", "train", "eval"]


def valid(project: Project, text: str, output) -> object | None:
    """The output in canonical form if it is a valid answer to the input, else None."""
    pair = {"input": text, "output": output, "entities": []}
    return None if make_filter(project.task, project.spec(), []).admit(pair) else pair["output"]


def typed_answers(said: str) -> dict:
    try:
        given = json.loads(said)
    except json.JSONDecodeError:
        given = dict(part.split(":", 1) for part in said.split(",") if ":" in part)
    if not isinstance(given, dict):
        return {}
    return {str(key).strip(): str(value).strip() for key, value in given.items()}


def correct(project: Project, text: str, got) -> object | None:
    """The right answer the user types, or None when they would rather describe the problem."""
    decide = project.task["kind"] == "decide"
    example = "only the wrong ones, like `urgent: yes`" if decide else "the exact output"
    while said := ask(f"The right answer, {example} (or press enter to describe the problem): "):
        output = valid(project, text, {**got, **typed_answers(said)} if decide else said)
        if output is not None:
            return output
        print("that is not a valid answer for this task")
    return None


def session(project: Project) -> None:
    model = runner.load(project, best_run(project))
    path = project.path("data", "fails.jsonl")
    print("Type an input to see the model's answer (an empty line ends).")
    while text := ask("> "):
        print(f"  {runner.answer(model, text)}")
        if ask("Right? [Y/n]: ").lower() not in ("n", "no"):
            continue
        if model.task["kind"] == "decide":
            got = {qid: runner.top(probs) for qid, probs in runner.decide_all(model, text).items()}
        else:
            got = runner.generate_text(model, text)
        case = {"input": text, "got": got}
        output = correct(project, text, got)
        if output is None:
            case["problem"] = ask("What is wrong? ") or "the answer is wrong"
        else:
            case["output"] = output
        append_jsonl(path, [case])


def written(item: dict, key: str) -> list[dict]:
    pairs = item.get(key) or []
    return [p for p in pairs if isinstance(p, dict) and isinstance(p.get("input"), str)]


def items_of(reply: str, group: list[dict]) -> list[tuple[dict, dict]]:
    """(case, item) for each item of the teacher's reply that names a case of the group."""
    try:
        items = extract_json(reply)
    except ValueError:
        return []
    found = []
    for item in items if isinstance(items, list) else []:
        number = item.get("i") if isinstance(item, dict) else None
        if isinstance(number, int) and 1 <= number <= len(group):
            found.append((group[number - 1], item))
    return found


def answered(project: Project, case: dict, item: dict) -> bool:
    """Whether the case has a right answer, taking the teacher's when the user gave none."""
    if "output" not in case:
        output = valid(project, case["input"], item.get("output"))
        if output is None:
            return False
        case["output"] = output
    case["learned"] = True
    return True


def rephrase(project: Project, meter: Meter, workers: int) -> None:
    """The teacher answers the cases that have only a problem, rephrases each case and writes
    pairs like it. Rephrasings carry the case's answer, so they skip the teacher's check."""
    path = project.path("data", "fails.jsonl")
    cases = read_jsonl(path)
    todo = [case for case in cases if not case.get("learned")]
    spec = project.spec()
    known = read_jsonl(project.path("data", "pairs.jsonl"))
    known += read_jsonl(project.path("data", "probes.jsonl"))
    gate = make_filter(project.task, spec, known)
    gate.inputs |= {normalise(case["input"]) for case in cases}
    chat = teacher(project, meter).chat
    rejected: Counter = Counter()
    same: list[dict] = []
    other: list[dict] = []

    def work(group: list[dict]) -> str:
        return chat(*prompts.fails(project.task, spec, group, PER_CASE), 0.9, 8000)

    def keep(pairs: list[dict], into: list[dict]) -> None:
        for pair in pairs:
            why = gate.admit(pair)
            rejected.update([why] if why else [])
            into.extend([] if why else [{**pair, "tag": "fix"}])

    def handle(group: list[dict], reply: str) -> None:
        for case, item in items_of(reply, group):
            if answered(project, case, item):
                keep([{**p, "output": case["output"]} for p in written(item, "rephrasings")], same)
                keep(written(item, "pairs"), other)
        panel.note(pairs=len(same) + len(other), target=len(todo) * PER_CASE * 3 // 2)

    groups = [todo[i : i + 5] for i in range(0, len(todo), 5)]
    parallel(iter(groups), work, workers, meter, handle)
    append_jsonl(project.path("data", "pairs.jsonl"), same + other)
    append_jsonl(project.path("data", "checked.jsonl"), [{**p, "ok": True} for p in same])
    write_jsonl(path, cases)
    written_pairs = f"{len(same) + len(other)} pairs from {len(todo)} fail cases"
    print(f"{written_pairs}; rejected: {dict(rejected)}")


def learn(project: Project, changes: dict) -> None:
    meter = Meter("fix", changes.get("limit", 1.0))
    steps, pod, max_min = (changes.get(key, 0) for key in ("steps", "pod", "max_min"))
    workers = changes.get("workers", 16)
    rounds.evaluate(project, best_run(project))
    panel.start(panel.Panel(project.task["name"], STAGES, meter.max_cost))
    try:
        panel.begin(1, meter)
        rephrase(project, meter, workers)
        panel.begin(2, meter)
        check(project, workers, meter)
        panel.begin(3, meter)
        prepare(project, keep=True)
        panel.begin(4, meter)
        rounds.train_stage(project, meter, steps, best_run(project) / "ckpt.pt", pod, max_min)
        panel.begin(5, meter)
        panel.note(areas=rounds.evaluate(project)["areas"])
    finally:
        panel.finish()
    report = json.loads((best_run(project) / "eval.json").read_text())
    fails = report["fails"]
    print(f"\nThe best round is run {report['run']}: {report['score']:.1%} right on everything")
    print(f"tested, {fails['right']} of {fails['total']} fail cases right. Export and run use it.")


def fix(project: Project, changes: dict) -> None:
    session(project)
    cases = read_jsonl(project.path("data", "fails.jsonl"))
    todo = [case for case in cases if not case.get("learned")]
    if not todo:
        print("no new fail cases")
        return
    if ask(f"Improve the model with {len(todo)} new fail cases now? [Y/n]: ") in ("n", "N", "no"):
        print("they are kept in data/fails.jsonl; run `corrigan38 fix` again to improve later")
        return
    learn(project, changes)
