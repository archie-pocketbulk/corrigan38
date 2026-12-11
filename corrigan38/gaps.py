"""Learning from fail cases: re-check the training pairs most like them, find the gaps in the
data they show, and write pairs for each gap and rephrasings of each case."""

import json
from collections import Counter
from functools import partial

from . import panel, prompts
from .areas import areas, clean_areas
from .check import BATCH, review_rows
from .filters import extract_json, make_filter, normalise
from .generate import generate
from .llm import Meter, parallel, teacher
from .project import Project, append_jsonl, read_jsonl, write_json, write_jsonl

PER_CASE = 10
PER_GAP = 300
SIMILAR = 100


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
    """The teacher rephrases each case. Rephrasings carry the case's answer, so they skip the
    teacher's check."""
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

    def work(group: list[dict]) -> str:
        return chat(*prompts.fails(project.task, spec, group, PER_CASE), 0.9, 8000)

    def handle(group: list[dict], reply: str) -> None:
        for case, item in items_of(reply, group):
            case["learned"] = True
            for pair in written(item, "rephrasings"):
                pair = {**pair, "output": case["output"], "tag": "fix"}
                why = gate.admit(pair)
                rejected.update([why] if why else [])
                same.extend([] if why else [pair])
        panel.note(pairs=len(same), target=len(todo) * PER_CASE)

    groups = [todo[i : i + 5] for i in range(0, len(todo), 5)]
    parallel(iter(groups), work, workers, meter, handle)
    append_jsonl(project.path("data", "pairs.jsonl"), same)
    append_jsonl(project.path("data", "checked.jsonl"), [{**p, "ok": True} for p in same])
    write_jsonl(path, cases)
    print(f"{len(same)} rephrasings of {len(todo)} fail cases; rejected: {dict(rejected)}")


def find_gaps(project: Project, cases: list[dict], meter: Meter, workers: int) -> list[dict]:
    """The planner names what the data lacks; each gap becomes a test area with its probes."""
    path = project.path("data", "areas.json")
    known = json.loads(path.read_text()) if path.exists() else []
    chat = teacher(project, meter, planner=True).chat
    try:
        reply = extract_json(chat(*prompts.gaps(project.task, project.spec(), cases, known)))
    except ValueError:
        reply = {}
    found = clean_areas(reply.get("gaps") if isinstance(reply, dict) else None, known)
    write_json(path, known + found)
    print("gaps: " + ("; ".join(gap["name"] for gap in found) or "none new"))
    areas(project, meter, workers)
    return found


def fill_gaps(project: Project, found: list[dict], meter: Meter, workers: int) -> None:
    for gap in found:
        total = len(read_jsonl(project.path("data", "pairs.jsonl"))) + PER_GAP
        generate(project, total, workers, meter, f"{gap['name']}: {gap['description']}", "fix")
