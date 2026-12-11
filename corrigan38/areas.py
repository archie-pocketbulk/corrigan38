"""Gap analysis before training: the teacher lists test areas and writes probe pairs for each.
The probes are never trained on; eval reports accuracy per area and improve aims at the weakest."""

import json
import random
from collections import Counter

from . import panel, prompts
from .filters import extract_json, make_filter
from .generate import admitted, concrete_values
from .llm import Meter, parallel, teacher
from .project import Project, append_jsonl, read_jsonl, write_json

COUNT = 18
MOST = 20
PER_AREA = 10


def clean_areas(items, known: list[dict]) -> list[dict]:
    """The named, described areas of a teacher's reply whose names are new."""
    areas, seen = [], {area["name"].lower() for area in known}
    for area in items if isinstance(items, list) else []:
        if not isinstance(area, dict) or not area.get("name") or not area.get("description"):
            continue
        name = str(area["name"])[:40]
        if name.lower() not in seen:
            seen.add(name.lower())
            areas.append({"name": name, "description": str(area["description"])})
    return areas


def plan_areas(project: Project, meter: Meter) -> list[dict]:
    path = project.path("data", "areas.json")
    if path.exists():
        return json.loads(path.read_text())
    chat = teacher(project, meter, planner=True).chat
    reply = chat(*prompts.areas(project.task, project.spec(), COUNT))
    areas = clean_areas(extract_json(reply).get("areas"), [])
    if not areas:
        raise SystemExit("the teacher listed no test areas; run again")
    write_json(path, areas[:MOST])
    print(f"{len(areas[:MOST])} test areas: " + ", ".join(area["name"] for area in areas[:MOST]))
    return areas[:MOST]


def area_plan(rng: random.Random, spec: dict, area: dict, seen: list[dict]) -> dict:
    return {
        "n": PER_AREA + 2,
        "writer": f"{area['name']}: {area['description']}",
        "category": area["name"],
        "styles": rng.sample(spec["styles"], min(3, len(spec["styles"]))),
        "situation": "Every input in this batch belongs to the test area in the brief.",
        "values": concrete_values(rng),
        "avoid": [pair["input"] for pair in rng.sample(seen, min(10, len(seen)))],
        "shots": [],
    }


def areas(project: Project, meter: Meter, workers: int) -> None:
    """Writes data/areas.json and about PER_AREA probes per area to data/probes.jsonl."""
    listed = plan_areas(project, meter)
    path = project.path("data", "probes.jsonl")
    probes = read_jsonl(path)
    spec = project.spec()
    pairs = read_jsonl(project.path("data", "pairs.jsonl"))
    gate = make_filter(project.task, spec, pairs + probes)
    chat = teacher(project, meter).chat
    rng = random.Random()
    rejected: Counter = Counter()
    target = len(listed) * PER_AREA

    def missing(area: dict) -> int:
        return PER_AREA - sum(probe["area"] == area["name"] for probe in probes)

    def work(area: dict) -> str:
        prompt = prompts.batch(project.task, spec, area_plan(rng, spec, area, probes))
        return chat(*prompt, max_tokens=1000 + 200 * PER_AREA)

    def handle(area: dict, reply: str) -> None:
        kept = admitted(reply, gate, rejected, "probe")[: max(missing(area), 0)]
        kept = [{**pair, "area": area["name"]} for pair in kept]
        append_jsonl(path, kept)
        probes.extend(kept)
        panel.note(pairs=len(probes), target=target, rejected=rejected.total())

    for _ in range(2):
        parallel(iter([a for a in listed if missing(a) > 0]), work, workers, meter, handle)
    print(f"{len(probes)} probes in {len(listed)} areas; rejected: {dict(rejected)}")
