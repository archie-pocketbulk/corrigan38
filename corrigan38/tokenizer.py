"""The wb1 tokenizer: whole-word pieces with a byte fallback (docs/MODEL.md)."""

import re
from collections import Counter
from dataclasses import dataclass, field

PAD, BOS, EOS, SEP, BODY, BYTE0, PIECE0 = 0, 1, 2, 3, 4, 5, 261
PIECE = re.compile(
    r" ?<[A-Z][A-Z0-9]*_[0-9]+>| ?[A-Za-z]+(?:'[A-Za-z]+)?| ?[0-9]+| ?[^\sA-Za-z0-9]|\s+", re.ASCII
)


def split(text: str) -> list[str]:
    return PIECE.findall(text)


@dataclass
class Tokenizer:
    pieces: list[str]
    index: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.index = {piece: PIECE0 + i for i, piece in enumerate(self.pieces)}

    @property
    def V(self) -> int:
        return PIECE0 + len(self.pieces)

    def encode_offsets(self, text: str) -> tuple[list[int], list[int]]:
        """The ids, and the byte offset in text where each one starts."""
        ids, starts, offset = [], [], 0
        for piece in split(text):
            data = piece.encode()
            if piece in self.index:
                ids.append(self.index[piece])
                starts.append(offset)
            else:
                ids.extend(BYTE0 + byte for byte in data)
                starts.extend(range(offset, offset + len(data)))
            offset += len(data)
        return ids, starts

    def encode(self, text: str) -> list[int]:
        return self.encode_offsets(text)[0]

    def decode(self, ids: list[int]) -> str:
        data = bytearray()
        for id in ids:
            if PIECE0 <= id < self.V:
                data += self.pieces[id - PIECE0].encode()
            elif BYTE0 <= id < PIECE0:
                data.append(id - BYTE0)
        return data.decode(errors="replace")

    def decode_field(self, ids: list[int]) -> str:
        text = self.decode(ids)
        return text[1:] if text.startswith(" ") else text

    def prompt(self, text: str, question: int | None = None, limit: int = 10**9) -> list[int]:
        head = [BOS, SEP] if question is None else [BOS, SEP, question]
        return head + self.encode(" " + text)[: limit - len(head) - 1] + [BODY]

    def example(self, text: str, output: str) -> tuple[list[int], int]:
        prompt = self.prompt(text)
        return prompt + self.encode(" " + output) + [EOS], len(prompt) - 1


def build(texts: list[str], forced: list[str], max_pieces: int = 2000) -> Tokenizer:
    counts = Counter(piece for text in texts for piece in split(" " + text))
    forced = list(dict.fromkeys(forced))
    for piece in forced:
        counts.pop(piece, None)
    common = sorted((p for p, n in counts.items() if n >= 2), key=lambda p: (-counts[p], p))
    return Tokenizer(forced + common[: max(0, max_pieces - len(forced))])
