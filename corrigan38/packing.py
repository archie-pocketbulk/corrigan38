"""Build flash tables for c38_lexicon.h. The browser continues to use lexicon.json."""

import json
import struct
from pathlib import Path

from . import lexicon, reference, sizing, speech


def halfwords(values) -> bytes:
    data = list(values)
    if any(not 0 <= v <= 65535 for v in data):
        raise ValueError("lexicon.bin exceeds a 16-bit index or offset")
    return struct.pack(f"<{len(data)}H", *data)


def trie(search: lexicon.Lexicon) -> bytes:
    # Breadth first numbering makes the children of each node a contiguous range.
    nodes, ends = [0], []
    children, terminals = [1], [0]
    for node in nodes:
        nodes.extend(search.children[node].values())
        ends.extend(search.ends[node])
        children.append(len(nodes))
        terminals.append(len(ends))
    labels = bytes(search.labels[node] for node in nodes)
    return labels + halfwords(children) + halfwords(terminals) + halfwords(ends)


def varint(n: int) -> bytes:
    if not 0 <= n <= 0xFFFFFFFF:
        raise ValueError("lexicon.bin needs unsigned 32-bit counts")
    out = bytearray()
    while n >= 128:
        out.append(128 | (n & 127))
        n >>= 7
    out.append(n)
    return bytes(out)


def language(saved: dict) -> tuple[int, bytes]:
    size = len(saved["words"]) + 2
    seen, rows = [0] * size, [[] for _ in range(size)]
    for a, b, count in sorted(saved["bigrams"]):
        if not (0 <= a < size and 0 <= b < size and count > 0):
            raise ValueError("invalid lexicon bigram")
        seen[b] += count
        rows[a].append((b, count))
    index, pairs = bytearray(), bytearray()
    for word, row in enumerate(rows):
        total = sum(n for _, n in row)
        index.extend(struct.pack("<IHII", len(pairs), len(row), total, seen[word]))
        previous = -1
        for follower, count in row:
            pairs.extend(varint(follower - previous - 1))
            pairs.extend(varint(count))
            previous = follower
    return sum(seen), bytes(index + pairs)


def pack(saved: dict) -> bytes:
    search = lexicon.build(saved)
    if len(search.classes) > 256 or len(search.words) > 65533:
        raise ValueError("lexicon.bin needs at most 256 classes and 65533 words")
    offsets, strings = [0], bytearray()
    for word in search.words:
        if not word or "\0" in word:
            raise ValueError("lexicon.bin needs nonempty words without NUL")
        strings.extend(word.encode() + b"\0")
        offsets.append(len(strings))
    total, lm = language(saved)
    body = trie(search) + halfwords(offsets) + strings + lm
    counts = len(search.words), len(search.labels), sum(map(len, search.ends)), len(search.classes)
    return struct.pack("<4s4HII", b"C3L1", *counts, total, 20 + len(body)) + body


def board_files(folder: Path, out: Path, text: dict, pieces: list[str], table_bytes: int) -> str:
    blob = (folder / "model.bin").read_bytes()
    config = reference.load(blob).config
    saved = json.loads((folder / "lexicon.json").read_text())
    expected = sizing.file_bytes(config) + 4 + config["d"] * speech.STACK * speech.MELS // 4
    if len(blob) != expected or len(saved["classes"]) != config["V"]:
        raise ValueError("speech model size or class count does not match its lexicon")
    packed = pack(saved)
    vocab = sum(len(piece.encode()) + 4 for piece in pieces) + 3
    flash = sizing.file_bytes(text) + vocab + len(blob) + len(packed) + table_bytes
    workspace = max(sizing.workspace_bytes(config), sizing.workspace_bytes(text))
    frames = config["T"] * speech.STACK - speech.TAIL
    features = frames * speech.MELS * 2
    remaining = sizing.ESP32_S3["ram"] - workspace - features
    spare = sizing.ESP32_S3["flash"] - flash
    status = "OVER BUDGET" if min(remaining, spare) < 0 else "Partial estimate"
    (out / "lexicon.bin").write_bytes(packed)
    (out / "speech.bin").write_bytes(blob)
    return f"""
## Speech assets for an ESP32-S3

| Item | Bytes |
|---|---:|
| speech.bin | {len(blob):,} |
| lexicon.bin (JSON source {(folder / "lexicon.json").stat().st_size:,}) | {len(packed):,} |
| Text vocabulary strings, offsets and sort order | {vocab:,} |
| TV routing word tables | {table_bytes:,} |
| Total model and table flash | {flash:,} |
| Remaining from project flash budget before code | {spare:,} |
| Larger of the two workspaces, if shared | {workspace:,} |
| Proposed 16-bit mel buffer for {frames} frames | {features:,} |
| Remaining from project RAM budget before other buffers | {remaining:,} |

**{status}** assuming sequential inference and a shared workspace. `corrigan38/speech.h`
holds both assets for `c38_hear.h`, whose front end and search take about 46 KB more RAM.
Budget for DMA, task stacks, code and drivers before flashing. See docs/MODEL.md for the C
interface and limits.
"""
