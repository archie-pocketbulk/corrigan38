"""Reading the teacher's JSON and the fixed checks every generated pair must pass."""

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from .entities import entity_types, locate

CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
WORD = re.compile(r"[a-z0-9]+")


def closing_index(text: str, start: int) -> int:
    opener = text[start]
    closer = "]" if opener == "[" else "}"
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if escaped:
            escaped = False
        elif in_string and c == "\\":
            escaped = True
        elif c == '"':
            in_string = not in_string
        elif not in_string and c in (opener, closer):
            depth += 1 if c == opener else -1
            if depth == 0:
                return i
    return -1


def extract_json(text: str) -> dict | list:
    """The first JSON value in a reply, past code fences and trailing commas. An array that was
    cut off keeps its complete objects."""
    text = text.replace("```json", "").replace("```", "")
    starts = [i for i in (text.find("["), text.find("{")) if i >= 0]
    if not starts:
        raise ValueError("no JSON in the reply")
    start = min(starts)
    end = closing_index(text, start)
    body = text[start : end + 1]
    if end < 0 and text[start] == "[":
        body = text[start : text.rfind("}") + 1] + "]"
    elif end < 0:
        raise ValueError("the reply was cut off")
    return json.loads(re.sub(r",\s*([\]}])", r"\1", body))


def parse_pairs(text: str) -> list[dict]:
    value = extract_json(text)
    if isinstance(value, dict):
        value = value.get("pairs") or value.get("examples") or []
    return [p for p in value if isinstance(p, dict) and isinstance(p.get("input"), str)]


def normalise(text: str) -> str:
    return " ".join(text.lower().split())


def json_paths(value, prefix: str = "$") -> set[str]:
    paths = set()
    if isinstance(value, list):
        paths.add(prefix + "[]")
        for item in value:
            paths |= json_paths(item, prefix + "[]")
    elif isinstance(value, dict):
        for key, item in value.items():
            paths.add(f"{prefix}.{key}")
            paths |= json_paths(item, f"{prefix}.{key}")
    return paths


def allowed_paths(outputs: list[str]) -> set[str] | None:
    """The JSON key paths of the valid outputs, or None when they are not mostly JSON."""
    parsed = []
    for output in outputs:
        try:
            parsed.append(json.loads(output))
        except json.JSONDecodeError:
            continue
    if not parsed or len(parsed) * 2 < len(outputs):
        return None
    return set().union(*(json_paths(value) for value in parsed))


def shape_of(text: str, output) -> str:
    """The input with numbers and output values blanked: the same sentence with a value swapped
    has the same shape."""
    values = set(WORD.findall(json.dumps(output).lower()))
    words = WORD.findall(text.lower())
    return " ".join("#" if re.search(r"\d", w) else "<v>" if w in values else w for w in words)


def shape_cap(shape: str) -> int:
    words = len(shape.split())
    return 3 * (8 if words <= 3 else 2 if words <= 6 else 1)


def canonical_answers(output, questions: list[dict]) -> dict | None:
    if not isinstance(output, dict):
        return None
    answers = {}
    for question in questions:
        given = str(output.get(question["id"], "")).strip().lower()
        matches = [option for option in question["options"] if option.lower() == given]
        if not matches:
            return None
        answers[question["id"]] = matches[0]
    return answers


def output_problem(output, task: dict, banned: list, allowed: set | None) -> str | None:
    if not isinstance(output, str) or not output.strip():
        return "empty output"
    if len(output) > task["output_max"]:
        return "output too long"
    if CONTROL.search(output):
        return "control characters"
    if any(pattern.search(output) for pattern in banned):
        return "banned pattern"
    if allowed is None and not task.get("values"):
        return None
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return "invalid JSON"
    if allowed is not None and json_paths(parsed) - allowed:
        return "unknown JSON key"
    return "value not allowed" if off_list(parsed, task.get("values") or {}) else None


def off_list(value, values: dict[str, list[str]]) -> dict[str, set[str]]:
    """The values of keys listed in task.yaml `values` that are not among their allowed ones."""
    if isinstance(value, list):
        value = dict(enumerate(value))
    if not isinstance(value, dict):
        return {}
    found: dict[str, set[str]] = {}
    for key, item in value.items():
        if isinstance(item, dict | list):
            for name, extra in off_list(item, values).items():
                found.setdefault(name, set()).update(extra)
        elif key in values:
            text = item if isinstance(item, str) else json.dumps(item)
            if text not in values[key]:
                found.setdefault(key, set()).add(text)
    return found


def entity_problem(pair: dict, names: list[str]) -> str | None:
    entities = pair.get("entities")
    if not isinstance(entities, list) or not all(
        isinstance(e, dict) and isinstance(e.get("text"), str) for e in entities
    ):
        return "entities missing"
    pair["entities"] = [{"text": e["text"].strip(), "type": e.get("type")} for e in entities]
    found = locate(pair["input"], pair["entities"], names)
    return "entity not in the input" if found is None else None


@dataclass
class Filter:
    task: dict
    names: list[str] = field(default_factory=list)
    banned: list = field(default_factory=list)
    allowed: set | None = None
    inputs: set = field(default_factory=set)
    shapes: Counter = field(default_factory=Counter)

    def problem(self, pair: dict) -> str | None:
        text = pair["input"].strip()
        if not text:
            return "empty input"
        if len(text) > self.task["input_max"]:
            return "input too long"
        if CONTROL.search(text):
            return "control characters"
        why = entity_problem(pair, self.names) if self.names else None
        if why:
            return why
        if self.task["kind"] == "decide":
            answers = canonical_answers(pair.get("output"), self.task["questions"])
            return None if answers else "answer missing or not an option"
        return output_problem(pair.get("output"), self.task, self.banned, self.allowed)

    def admit(self, pair: dict) -> str | None:
        """Why the pair is rejected, or None. An admitted pair is tidied and remembered."""
        if self.task["kind"] == "generate" and isinstance(pair.get("output"), dict | list):
            pair["output"] = json.dumps(pair["output"], ensure_ascii=False)
        why = self.problem(pair)
        if why:
            return why
        pair["input"] = pair["input"].strip()
        if self.task["kind"] == "decide":
            pair["output"] = canonical_answers(pair["output"], self.task["questions"])
        elif self.allowed is not None:
            compact = json.loads(pair["output"])
            pair["output"] = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        shape = shape_of(pair["input"], pair["output"])
        if normalise(pair["input"]) in self.inputs:
            return "duplicate input"
        if self.shapes[shape] >= shape_cap(shape):
            return "near duplicate"
        self.inputs.add(normalise(pair["input"]))
        self.shapes[shape] += 1
        return None


def make_filter(task: dict, spec: dict, existing: list[dict]) -> Filter:
    outputs = spec.get("outputs", [])
    banned = [re.compile(pattern, re.I) for pattern in spec.get("banned", [])]
    names = [t["name"] for t in entity_types(task, spec)]
    allowed = allowed_paths(outputs) if task["kind"] == "generate" else None
    gate = Filter(task, names, banned, allowed)
    for pair in existing:
        gate.inputs.add(normalise(pair["input"]))
        gate.shapes[shape_of(pair["input"], pair["output"])] += 1
    return gate
