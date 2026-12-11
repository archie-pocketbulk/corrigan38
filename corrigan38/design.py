"""Design stage: the teacher turns task.yaml into spec.json, which the user may edit."""

import json
import re

from . import prompts
from .entities import MAX_TYPES
from .filters import extract_json
from .llm import Meter, teacher
from .project import Project


def strings(value) -> list[str]:
    return [str(item).strip() for item in value or [] if str(item).strip()]


def weighted(items, text_key: str) -> list[dict]:
    out = []
    for item in items or []:
        if isinstance(item, dict) and item.get("name") and len(str(item.get(text_key, ""))) > 20:
            weight = min(5, max(1, int(item.get("weight") or 2)))
            out.append(
                {"name": str(item["name"]), text_key: str(item[text_key]), "weight": weight}
            )
    return out


def clean_entities(items) -> list[dict]:
    types: list[dict] = []
    for item in items if isinstance(items, list) else []:
        name = re.sub(r"[^A-Z0-9]", "", str(item.get("name", "")).upper())
        if re.fullmatch(r"[A-Z][A-Z0-9]*", name) and name not in (t["name"] for t in types):
            types.append({"name": name, "description": str(item.get("description", ""))})
    return types[:MAX_TYPES]


def matches_any(pattern: str, outputs: list[str]) -> bool:
    try:
        return any(re.search(pattern, output, re.I) for output in outputs)
    except re.error:
        return True


def clean_spec(raw: dict, task: dict) -> dict:
    generate = task["kind"] == "generate"
    outputs = [o if isinstance(o, str) else json.dumps(o) for o in raw.get("outputs") or []]
    spec = {
        "summary": str(raw.get("summary", "")),
        "outputs": outputs if generate else [],
        "writers": weighted(raw.get("writers"), "brief"),
        "categories": weighted(raw.get("categories"), "description"),
        "styles": strings(raw.get("styles")) or ["plain"],
        "edge_cases": strings(raw.get("edge_cases")),
        "rules": strings(raw.get("rules")),
        # a pattern that matches the design's own valid outputs would reject the asked-for format
        "banned": [p for p in strings(raw.get("banned")) if not matches_any(p, outputs)],
        "entities": clean_entities(raw.get("entities")) if generate else [],
    }
    if not spec["writers"] or not spec["categories"]:
        raise ValueError("the design has no usable writers or categories")
    return spec


def design(project: Project, meter: Meter) -> None:
    path = project.path("spec.json")
    if path.exists():
        print(f"{path} exists; delete it to design again")
        return
    system, user = prompts.design(project.task)
    chat = teacher(project, meter, planner=True).chat
    problem = None
    for attempt in range(3):
        note = "\n\nAnswer with the JSON object only." if attempt else ""
        try:
            spec = clean_spec(extract_json(chat(system, user + note, 0.7, 8000)), project.task)
        except (ValueError, TypeError, AttributeError) as error:
            problem = error
            continue
        path.write_text(json.dumps(spec, indent=1, ensure_ascii=False))
        print(f"wrote {path}: {len(spec['writers'])} writers, entities {spec['entities']}")
        return
    raise SystemExit(f"the teacher's design could not be read after 3 tries: {problem}")
