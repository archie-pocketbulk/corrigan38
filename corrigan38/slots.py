"""Placeholders: entity values become <NAME_k> before the model and go back in after it."""

import re

MARKER = re.compile(r"<[A-Z][A-Z0-9]*_[0-9]+>")
MAX_PER_TYPE = 3


def mark(text: str, spans: list[tuple[int, int, int]], names: list[str]) -> tuple[str, dict]:
    """Replaces each span with <NAME_k>: the same value keeps its number, and a type's fourth
    different value stays literal. Returns the text and {marker: value}."""
    data = text.encode()
    pieces, values, columns, i = [], {}, {}, 0
    for kind, start, end in spans:
        value = data[start:end]
        column = columns.setdefault(kind, [])
        if value not in column and len(column) < MAX_PER_TYPE:
            column.append(value)
        if value not in column:
            continue
        marker = f"<{names[kind]}_{column.index(value) + 1}>"
        pieces += [data[i:start], marker.encode()]
        values[marker] = value.decode(errors="replace")
        i = end
    pieces.append(data[i:])
    return b"".join(pieces).decode(errors="replace"), values


def mark_output(output: str, values: dict[str, str]) -> str:
    """The output with each value of the input replaced by its marker; other values stay."""
    if not values:
        return output
    markers = {value.lower(): marker for marker, value in values.items()}
    choices = "|".join(map(re.escape, sorted(markers, key=len, reverse=True)))
    pattern = re.compile(rf"(?<![A-Za-z0-9])(?:{choices})(?![A-Za-z0-9])", re.I)
    return pattern.sub(lambda found: markers[found.group().lower()], output)


def fill(text: str, values: dict[str, str]) -> str:
    return MARKER.sub(lambda marker: values.get(marker.group(), marker.group()), text)


def placeholders(names: list[str]) -> list[str]:
    markers = [f"<{name}_{k}>" for name in names for k in range(1, MAX_PER_TYPE + 1)]
    return markers + [" " + marker for marker in markers]
