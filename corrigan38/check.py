"""Check stage: the teacher re-checks every label in batches and prepare drops what it rejects.
For decide tasks it labels each input `votes` times, and the vote shares become soft labels."""

from collections import Counter

from . import panel, prompts
from .filters import canonical_answers, extract_json, normalise
from .llm import Meter, parallel, teacher
from .project import Project, append_jsonl, read_jsonl

BATCH = 20


def by_item(reply: str) -> dict[int, dict]:
    """The reply's objects by their 1-based "i"; an unreadable reply gives none, so its pairs
    stay unchecked and the next run asks again."""
    try:
        items = extract_json(reply)
    except ValueError:
        return {}
    if not isinstance(items, list):
        return {}
    return {item["i"]: item for item in items if isinstance(item, dict) and "i" in item}


def review_rows(chunk: list[dict], reply: str) -> list[dict]:
    verdicts = by_item(reply)
    rows = []
    for index, pair in enumerate(chunk, 1):
        ok = verdicts.get(index, {}).get("ok")
        if isinstance(ok, bool):
            rows.append({"input": pair["input"], "ok": ok})
    return rows


def vote_rows(chunk: list[dict], replies: list[str], questions: list[dict]) -> list[dict]:
    votes = [by_item(reply) for reply in replies]
    rows = []
    for index, pair in enumerate(chunk, 1):
        ballots = [canonical_answers(vote.get(index), questions) for vote in votes]
        ballots = [ballot for ballot in ballots if ballot]
        if not ballots:
            continue
        shares, ok = {}, True
        for question in questions:
            counts = Counter(ballot[question["id"]] for ballot in ballots)
            shares[question["id"]] = {option: n / len(ballots) for option, n in counts.items()}
            ok = ok and counts[pair["output"][question["id"]]] == max(counts.values())
        rows.append({"input": pair["input"], "ok": ok, "shares": shares})
    return rows


def check(project: Project, workers: int, meter: Meter, votes: int = 1) -> None:
    task = project.task
    if not task["check"]:
        print("check is off in task.yaml")
        return
    path = project.path("data", "checked.jsonl")
    done = {normalise(row["input"]) for row in read_jsonl(path)}
    pairs = read_jsonl(project.path("data", "pairs.jsonl"))
    todo = [pair for pair in pairs if normalise(pair["input"]) not in done]
    spec = project.spec()
    chat = teacher(project, meter).chat
    verdicts: Counter = Counter()

    def work(chunk: list[dict]):
        if task["kind"] == "generate":
            return chat(*prompts.review(task, spec, chunk), temperature=0.2)
        inputs = [pair["input"] for pair in chunk]
        return [chat(*prompts.label(task, spec, inputs), temperature=0.7) for _ in range(votes)]

    def handle(chunk: list[dict], reply) -> None:
        if task["kind"] == "generate":
            rows = review_rows(chunk, reply)
        else:
            rows = vote_rows(chunk, reply, task["questions"])
        append_jsonl(path, rows)
        verdicts.update("kept" if row["ok"] else "rejected" for row in rows)
        panel.note(pairs=verdicts["kept"], target=len(todo), rejected=verdicts["rejected"])
        print(f"checked {verdicts.total()}/{len(todo)}, ${meter.cost:.3f}", flush=True)

    batches = (todo[i : i + BATCH] for i in range(0, len(todo), BATCH))
    try:
        parallel(batches, work, workers, meter, handle)
    finally:
        print(f"{dict(verdicts)}; {len(todo) - verdicts.total()} left unchecked")
