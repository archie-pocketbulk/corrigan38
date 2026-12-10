"""Generate stage: the teacher writes pairs in parallel batches; every pair is filtered and
appended to data/pairs.jsonl as it arrives."""

import random
from collections import Counter

from . import prompts
from .filters import make_filter, parse_pairs
from .llm import Meter, parallel, teacher
from .project import Project, append_jsonl, read_jsonl

BATCH = 12
RARE_SHARE = 0.03
EDGE_SHARE = 0.06
SITUATIONS = {
    "question": "a question about the current state or about what is possible, not a request",
    "negation": "a negation or a cancel: do not, never mind, stop",
    "correction": "a message whose writer changes their mind halfway",
    "missing": "a message that leaves out a part the task needs",
    "unsupported": "a request for something the task does not cover",
    "off topic": "unrelated to the task, or meaningless",
    "typos": "full of typos or speech-recognition errors",
    "short": "only one or two words",
}
NAMES = (
    "Ava Ben Chloe Dan Ella Finn Grace Hugo Isla Jack Kai Leah Mia Noah Omar Priya Quinn "
    "Rosa Sam Tara Uma Victor Wen Yusuf Zoe"
).split()


def situation(rng: random.Random, spec: dict) -> str:
    roll = rng.random()
    for text in SITUATIONS.values():
        if roll < RARE_SHARE:
            return f"Every input in this batch is {text}."
        roll -= RARE_SHARE
    if roll < EDGE_SHARE and spec["edge_cases"]:
        cases = rng.sample(spec["edge_cases"], min(2, len(spec["edge_cases"])))
        return "Every input in this batch is one of these tricky cases: " + "; ".join(cases)
    return "Every input in this batch is an ordinary, typical input for this task."


def concrete_values(rng: random.Random, spec: dict) -> list[str]:
    minute = rng.choice(["00", "15", "30", "45"])
    values = [str(rng.randint(1, 100)), str(rng.randint(1, 100)), rng.choice(NAMES)]
    values.append(f"{rng.randint(1, 12)}:{minute}{rng.choice(['am', 'pm'])}")
    for slot in spec.get("slots", []):
        if slot["kind"] == "list":
            chosen = rng.sample(slot["values"], min(2, len(slot["values"])))
            values += [value["canonical"] for value in chosen]
    return values


def pick(rng: random.Random, items: list[dict]) -> dict:
    return rng.choices(items, weights=[item["weight"] for item in items])[0]


def batch_plan(rng: random.Random, spec: dict, seen: list[dict], focus: str) -> dict:
    category = pick(rng, spec["categories"])
    shots = rng.sample(seen, min(3, len(seen)))
    return {
        "n": BATCH,
        "writer": pick(rng, spec["writers"])["brief"],
        "category": f"{category['name']}: {category['description']}",
        "styles": rng.sample(spec["styles"], min(3, len(spec["styles"]))),
        "situation": situation(rng, spec),
        "values": concrete_values(rng, spec),
        "focus": focus,
        "avoid": [pair["input"] for pair in rng.sample(seen, min(10, len(seen)))],
        "shots": [{"input": pair["input"], "output": pair["output"]} for pair in shots],
    }


def generate(
    project: Project, total: int, workers: int, meter: Meter, focus: str = "", tag: str = "data"
) -> int:
    path = project.path("data", "pairs.jsonl")
    pairs = read_jsonl(path)
    if len(pairs) >= total:
        print(f"{path} already has {len(pairs)} pairs")
        return 0
    spec = project.spec()
    gate = make_filter(project.task, spec, pairs)
    chat = teacher(project, meter).chat
    rng = random.Random()
    rejected: Counter = Counter()
    added = []

    def jobs():
        while len(pairs) < total:
            yield prompts.batch(project.task, spec, batch_plan(rng, spec, pairs, focus))

    def handle(_, reply: str) -> None:
        try:
            candidates = parse_pairs(reply)
        except ValueError:
            rejected["unreadable reply"] += 1
            return
        reasons = [gate.admit(pair) for pair in candidates]
        rejected.update(why for why in reasons if why)
        kept = [
            {**pair, "tag": tag} for pair, why in zip(candidates, reasons, strict=True) if not why
        ]
        append_jsonl(path, kept)
        pairs.extend(kept)
        added.extend(kept)
        print(f"{len(pairs)}/{total} pairs, ${meter.cost:.3f}", flush=True)

    try:
        parallel(
            jobs(),
            lambda prompt: chat(*prompt, max_tokens=800 + 200 * BATCH),
            workers,
            meter,
            handle,
        )
    finally:
        print(f"added {len(added)} pairs; rejected: {dict(rejected.most_common())}")
    return len(added)
