"""Generate stage: the teacher writes pairs in parallel batches; every pair is filtered and
appended to data/pairs.jsonl as it arrives."""

import json
import random
from collections import Counter

from . import panel, prompts
from .filters import Filter, make_filter, parse_pairs
from .llm import Meter, parallel, teacher
from .project import Project, append_jsonl, read_jsonl

BATCH = 12
SHOWN = ("input", "output", "entities")
RARE_SHARE = 0.03
EDGE_SHARE = 0.06
UNAIMED_SHARE = 0.25
ORDINARY = "Every input in this batch is an ordinary, typical input for this task."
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
    return ORDINARY


def concrete_values(rng: random.Random) -> list[str]:
    minute = rng.choice(["00", "15", "30", "45"])
    values = [str(rng.randint(1, 100)), str(rng.randint(1, 100)), rng.choice(NAMES)]
    values.append(f"{rng.randint(1, 12)}:{minute}{rng.choice(['am', 'pm'])}")
    return values


def pick(rng: random.Random, items: list[dict]) -> dict:
    return rng.choices(items, weights=[item["weight"] for item in items])[0]


def aim(rng: random.Random, task: dict) -> str:
    """One allowed output value, as it appears in compact JSON, or "" for an unaimed batch."""
    values = task.get("values") or {}
    if not values or rng.random() < UNAIMED_SHARE:
        return ""
    key = rng.choice(list(values))
    return json.dumps({key: rng.choice(values[key])}, ensure_ascii=False, separators=(",", ":"))[
        1:-1
    ]


def batch_plan(rng: random.Random, task: dict, spec: dict, seen: list[dict], focus: str) -> dict:
    """A batch aimed at one allowed value is shown inputs that already have it, so each value
    gets inputs worded unlike the ones it has."""
    said = situation(rng, spec)
    target = "" if focus or said != ORDINARY else aim(rng, task)
    category = pick(rng, spec["categories"])
    topic = f"{category['name']}: {category['description']}"
    alike = seen
    if target:
        topic = f"inputs whose right output has {target}"
        alike = [pair for pair in seen if target in str(pair["output"])] or seen
    shots = rng.sample(alike, min(3, len(alike)))
    return {
        "n": BATCH,
        "writer": pick(rng, spec["writers"])["brief"],
        "category": topic,
        "styles": rng.sample(spec["styles"], min(3, len(spec["styles"]))),
        "situation": said,
        "values": concrete_values(rng),
        "focus": focus,
        "avoid": [pair["input"] for pair in rng.sample(alike, min(20, len(alike)))],
        "shots": [{key: pair[key] for key in SHOWN if key in pair} for pair in shots],
    }


def admitted(reply: str, gate: Filter, rejected: Counter, tag: str) -> list[dict]:
    """The pairs of one reply that pass the filter; rejected counts why the others failed."""
    try:
        candidates = parse_pairs(reply)
    except ValueError:
        rejected["unreadable reply"] += 1
        return []
    kept = []
    for pair in candidates:
        why = gate.admit(pair)
        if why:
            rejected[why] += 1
        else:
            kept.append({**pair, "tag": tag})
    return kept


def generate(
    project: Project, total: int, workers: int, meter: Meter, focus: str = "", tag: str = "data"
) -> int:
    path = project.path("data", "pairs.jsonl")
    pairs = read_jsonl(path)
    if len(pairs) >= total:
        print(f"{path} already has {len(pairs)} pairs")
        return 0
    spec = project.spec()
    probes = read_jsonl(project.path("data", "probes.jsonl"))
    gate = make_filter(project.task, spec, pairs + probes)
    chat = teacher(project, meter).chat
    rng = random.Random()
    rejected: Counter = Counter()
    added = []

    def jobs():
        while len(pairs) < total:
            yield prompts.batch(
                project.task, spec, batch_plan(rng, project.task, spec, pairs, focus)
            )

    def work(prompt: tuple[str, str]) -> str:
        return chat(*prompt, max_tokens=800 + 200 * BATCH)

    def handle(_, reply: str) -> None:
        kept = admitted(reply, gate, rejected, tag)
        append_jsonl(path, kept)
        pairs.extend(kept)
        added.extend(kept)
        panel.note(pairs=len(pairs), target=total, rejected=rejected.total())
        print(f"{len(pairs)}/{total} pairs, ${meter.cost:.3f}", flush=True)

    try:
        parallel(jobs(), work, workers, meter, handle)
    finally:
        print(f"added {len(added)} pairs; rejected: {dict(rejected.most_common())}")
    return len(added)
