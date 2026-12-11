"""`corrigan38 fix`: try the model, mark wrong answers, then learn from them. Fail cases stay a
regression set in eval and are never trained on; the teacher's rephrasings of them are, and the
training pairs most like them are re-checked against their answers."""

import json
from collections import Counter
from functools import partial

from . import panel, prompts, rounds, runner
from .check import BATCH, check, review_rows
from .filters import extract_json, make_filter, normalise
from .llm import Meter, parallel, teacher
from .prepare import prepare
from .project import Project, append_jsonl, best_run, read_jsonl, write_jsonl
from .wizard import ask

PER_CASE = 10
SIMILAR = 100
STAGES = ["similar pairs", "fail cases", "check", "prepare", "train", "eval"]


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


def typed(project: Project, text: str, got, said: str) -> object | None:
    """The answer, if the user typed one rather than saying what is wrong."""
    if project.task["kind"] == "decide":
        answers = typed_answers(said)
        return valid(project, text, {**got, **answers}) if answers else None
    try:
        json.loads(said)
    except json.JSONDecodeError:
        return None
    return valid(project, text, said)


def proposed(project: Project, chat, text: str, got, said: str) -> object | None:
    """The teacher's right answer from what the user said, if it is a valid one."""
    reply = chat(*prompts.correction(project.task, project.spec(), text, got, said), 0.2)
    try:
        answer = extract_json(reply)
    except ValueError:
        return None
    return valid(project, text, answer.get("output")) if isinstance(answer, dict) else None


def correct(project: Project, chat, text: str, got) -> object | None:
    """The right answer, typed by the user or worked out by the teacher from what they say."""
    said = ask("What should it say? Type the answer, or say what is wrong: ")
    while said:
        output = typed(project, text, got, said)
        if output is not None:
            return output
        output = proposed(project, chat, text, got, said)
        if output is None:
            print("  the teacher could not work out a valid answer from that")
        else:
            print(f"  so it should say: {output}")
            if ask("Right? [Y/n]: ").lower() not in ("n", "no"):
                return output
        more = ask("Say more, or press enter to skip this input: ")
        said = f"{said}. {more}" if more else ""
    return None


def session(project: Project, meter: Meter) -> None:
    model = runner.load(project, best_run(project))
    chat = teacher(project, meter).chat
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
        output = correct(project, chat, text, got)
        if output is not None:
            append_jsonl(path, [{"input": text, "got": got, "output": output}])


def words(text: str) -> set[str]:
    return set(normalise(text).split())


def overlap(mine: set[str], pair: dict) -> float:
    theirs = words(pair["input"])
    return len(mine & theirs) / len(mine | theirs)


def similar(cases: list[dict], pairs: list[dict], count: int = SIMILAR) -> list[dict]:
    """The `count` pairs whose inputs share the most words with each case."""
    chosen = {}
    for case in cases:
        ranked = sorted(pairs, key=partial(overlap, words(case["input"])), reverse=True)
        for pair in ranked[:count]:
            chosen[normalise(pair["input"])] = pair
    return list(chosen.values())


def recheck(project: Project, cases: list[dict], meter: Meter, workers: int) -> None:
    """Re-checks the training pairs most like the fail cases against their confirmed answers,
    so prepare drops the labels that taught the mistakes."""
    path = project.path("data", "checked.jsonl")
    before = {normalise(row["input"]): row for row in read_jsonl(path)}
    pairs = [p for p in read_jsonl(project.path("data", "pairs.jsonl")) if p.get("tag") != "fix"]
    todo = similar(cases, pairs)
    spec = project.spec()
    chat = teacher(project, meter).chat
    verdicts: Counter = Counter()

    def work(chunk: list[dict]) -> str:
        return chat(*prompts.review(project.task, spec, chunk, cases), temperature=0.2)

    def handle(chunk: list[dict], reply: str) -> None:
        rows = review_rows(chunk, reply)
        append_jsonl(path, [{**before.get(normalise(r["input"]), {}), **r} for r in rows])
        verdicts.update("kept" if row["ok"] else "dropped" for row in rows)
        panel.note(pairs=verdicts["kept"], target=len(todo), rejected=verdicts["dropped"])

    batches = (todo[i : i + BATCH] for i in range(0, len(todo), BATCH))
    parallel(batches, work, workers, meter, handle)
    print(f"re-checked {verdicts.total()} similar pairs: {verdicts['dropped']} dropped")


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


def rephrase(project: Project, meter: Meter, workers: int) -> None:
    """The teacher rephrases each case and writes pairs like it. Rephrasings carry the case's
    answer, so they skip the teacher's check."""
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
            case["learned"] = True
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


def learn(project: Project, changes: dict, meter: Meter, cases: list[dict]) -> None:
    steps, pod, max_min = (changes.get(key, 0) for key in ("steps", "pod", "max_min"))
    workers = changes.get("workers", 16)
    rounds.evaluate(project, best_run(project))
    panel.start(panel.Panel(project.task["name"], STAGES, meter.max_cost))
    try:
        panel.begin(1, meter)
        recheck(project, cases, meter, workers)
        panel.begin(2, meter)
        rephrase(project, meter, workers)
        panel.begin(3, meter)
        check(project, workers, meter)
        panel.begin(4, meter)
        prepare(project, keep=True)
        panel.begin(5, meter)
        rounds.train_stage(project, meter, steps, best_run(project) / "ckpt.pt", pod, max_min)
        panel.begin(6, meter)
        panel.note(areas=rounds.evaluate(project)["areas"])
    finally:
        panel.finish()
    report = json.loads((best_run(project) / "eval.json").read_text())
    fails = report["fails"]
    print(f"\nThe best round is run {report['run']}: {report['score']:.1%} right on everything")
    print(f"tested, {fails['right']} of {fails['total']} fail cases right. Export and run use it.")


def fix(project: Project, changes: dict) -> None:
    meter = Meter("fix", changes.get("limit", 1.0))
    session(project, meter)
    cases = read_jsonl(project.path("data", "fails.jsonl"))
    todo = [case for case in cases if not case.get("learned")]
    if not todo:
        print("no new fail cases")
        return
    if ask(f"Improve the model with {len(todo)} new fail cases now? [Y/n]: ") in ("n", "N", "no"):
        print("they are kept in data/fails.jsonl; run `corrigan38 fix` again to improve later")
        return
    learn(project, changes, meter, todo)
