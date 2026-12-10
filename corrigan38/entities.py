"""The learned entity layer: the model tags each token of a doubled input with a BIO tag, and the
tags merge into byte spans of the input (docs/MODEL.md)."""

from .tokenizer import BOS, EOS, SEP, Tokenizer

MAX_TYPES = 5
Span = tuple[int, int, int]
Range = tuple[int, int, str]


def entity_types(task: dict, spec: dict) -> list[dict]:
    question = task.get("entity_question")
    if question:
        description = question["instructions"]
        return [{"name": name, "description": description} for name in question["types"]]
    return spec.get("entities", []) if task["kind"] == "generate" else []


def tag_pieces(names: list[str]) -> list[str]:
    return ["<O>"] + [f"<{bio}:{name}>" for name in names for bio in "BI"]


def is_word(data: bytes, i: int) -> bool:
    return 0 <= i < len(data) and (data[i] >= 0x80 or data[i : i + 1].isalnum())


def occurrences(data: bytes, value: bytes) -> list[int]:
    starts = []
    i = data.find(value)
    while i >= 0:
        if not is_word(data, i - 1) and not is_word(data, i + len(value)):
            starts.append(i)
        i = data.find(value, i + len(value))
    return starts


def locate(text: str, entities: list[dict], names: list[str]) -> list[Span] | None:
    """Byte spans (type, start, end) of every whole-word occurrence of each entity, ignoring
    ASCII case, or None when an entity is not in the text."""
    data = text.encode().lower()
    spans: list[Span] = []
    for entity in sorted(entities, key=lambda entity: -len(entity["text"].encode())):
        value = entity["text"].encode().lower()
        starts = occurrences(data, value) if value else []
        if entity["type"] not in names or not starts:
            return None
        kind = names.index(entity["type"])
        for start in starts:
            if not any(s < start + len(value) and start < e for _, s, e in spans):
                spans.append((kind, start, start + len(value)))
    return sorted(spans, key=lambda span: span[1])


def token_ranges(tok: Tokenizer, text: str) -> tuple[list[int], list[Range]]:
    """The ids of " " + text, and each token's bytes in text without a word's leading space,
    with its kind: "space", "tail" (the rest of a UTF-8 character) or "word"."""
    data = (" " + text).encode()
    ids, starts = tok.encode_offsets(" " + text)
    ranges = []
    for start, end in zip(starts, [*starts[1:], len(data)], strict=True):
        skip = data[start] == 32 and end - start > 1 and not data[start + 1 : start + 2].isspace()
        first = data[start + skip : start + skip + 1]
        kind = "space" if first.isspace() else "tail" if first[0] & 0xC0 == 0x80 else "word"
        ranges.append((start + skip - 1, end - 1, kind))
    return ids, ranges


def bio(ranges: list[Range], spans: list[Span]) -> list[int] | None:
    """Tag numbers per token (0 O, 2t+1 B, 2t+2 I), or None when a span cuts through a token or
    holds white space that is a token of its own."""
    tags = []
    for start, end, token in ranges:
        inside = [(kind, s) for kind, s, e in spans if s <= start and end <= e]
        if inside and token != "space":
            kind, first = inside[0]
            tags.append(2 * kind + (1 if start == first else 2))
        elif any(s < end and start < e for _, s, e in spans):
            return None
        else:
            tags.append(0)
    return tags


def spans_of(tags: list[int], ranges: list[Range]) -> list[Span]:
    """Merges B and I runs into spans. White space tokens are always O, and the tail of a UTF-8
    character goes with its first byte."""
    spans: list[Span] = []
    previous = 0
    for tag, (start, end, token) in zip(tags, ranges, strict=False):
        if token == "space" or token == "tail" and not previous:
            tag = 0
        elif token == "tail":
            tag = 2 * spans[-1][0] + 2
        kind = (tag - 1) // 2
        if tag and tag % 2 == 0 and previous and spans[-1][0] == kind:
            spans[-1] = (kind, spans[-1][1], end)
        elif tag:
            spans.append((kind, start, end))
        previous = tag
    return spans


def tag_prompt(ids: list[int], tag_token: int) -> list[int]:
    return [BOS, tag_token, SEP, *ids, SEP, *ids]


def tag_row(
    tok: Tokenizer, text: str, spans: list[Span], tag_token: int, tag_ids: list[int]
) -> dict | None:
    ids, ranges = token_ranges(tok, text)
    tags = bio(ranges, spans)
    if tags is None:
        return None
    first = len(ids) + 4
    return {
        "ids": tag_prompt(ids, tag_token) + [EOS],
        "at": list(range(first, first + len(ids))),
        "options": tag_ids,
        "tags": tags,
    }
