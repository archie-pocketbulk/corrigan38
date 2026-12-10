"""Placeholders: values that vary become <NAME_k> before the model and go back in after it."""

import re
import string
from dataclasses import dataclass

MARKER = re.compile(r"<[A-Z][A-Z0-9]*_[0-9]+>")
MAX_PER_TYPE = 3
TO_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)


@dataclass
class Slots:
    names: list[str]
    numeric: list[bool]
    forms: list[tuple[str, int, str]]


def load(specs: list[dict]) -> Slots:
    forms = []
    for kind, spec in enumerate(specs):
        for value in spec.get("values", []):
            canonical = value["canonical"].strip()
            for form in dict.fromkeys([canonical, *value.get("forms", [])]):
                if form.strip():
                    forms.append((form.strip().translate(TO_LOWER), kind, canonical))
    forms.sort(key=lambda form: -len(form[0]))
    numeric = [spec["kind"] == "number" for spec in specs]
    return Slots([spec["name"] for spec in specs], numeric, forms)


def is_digit(c: str) -> bool:
    return "0" <= c <= "9"


def is_word(c: str) -> bool:
    return c == "_" or not c.isascii() or c.isalnum()


def digits_end(text: str, i: int) -> int:
    while i < len(text) and is_digit(text[i]):
        i += 1
    return i


def match_value(slots: Slots, text: str, lower: str, i: int) -> tuple[int, int, str] | None:
    for form, kind, canonical in slots.forms:
        end = i + len(form)
        if lower.startswith(form, i) and (end >= len(text) or not is_word(text[end])):
            return end, kind, canonical
    if True not in slots.numeric or not is_digit(text[i]):
        return None
    end = digits_end(text, i)
    if end + 1 < len(text) and text[end] == "." and is_digit(text[end + 1]):
        end = digits_end(text, end + 1)
    if end < len(text) and is_word(text[end]):
        return None
    return end, slots.numeric.index(True), text[i:end]


def scan(slots: Slots, text: str, table: dict[int, list[str]], allow_new: bool) -> str:
    out, i, lower = [], 0, text.translate(TO_LOWER)
    while i < len(text):
        marker = MARKER.match(text, i)
        if marker:
            out.append(marker.group())
            i = marker.end()
            continue
        hit = None if i and is_word(text[i - 1]) else match_value(slots, text, lower, i)
        if hit:
            end, kind, value = hit
            column = table.setdefault(kind, [])
            if value not in column and allow_new and len(column) < MAX_PER_TYPE:
                column.append(value)
            if value in column:
                out.append(f"<{slots.names[kind]}_{column.index(value) + 1}>")
                i = end
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def values_of(slots: Slots, table: dict[int, list[str]]) -> dict[str, str]:
    return {
        f"<{slots.names[kind]}_{k + 1}>": value
        for kind, column in table.items()
        for k, value in enumerate(column)
    }


def extract(slots: Slots, text: str) -> tuple[str, dict[str, str]]:
    table: dict[int, list[str]] = {}
    slotted = scan(slots, text, table, allow_new=True)
    return slotted, values_of(slots, table)


def slot_pair(slots: Slots, input: str, output: str) -> tuple[str, str]:
    table: dict[int, list[str]] = {}
    slotted = scan(slots, input, table, allow_new=True)
    return slotted, scan(slots, output, table, allow_new=False)


def fill(text: str, values: dict[str, str]) -> str:
    return MARKER.sub(lambda marker: values.get(marker.group(), marker.group()), text)


def placeholders(slots: Slots) -> list[str]:
    markers = [f"<{name}_{k}>" for name in slots.names for k in range(1, MAX_PER_TYPE + 1)]
    return markers + [" " + marker for marker in markers]
