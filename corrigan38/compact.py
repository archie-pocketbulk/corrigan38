"""Prepare a smaller vocabulary and a matching warm start for an untagged generator."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from . import sizing
from .tokenizer import BYTE0, PIECE0, Tokenizer


def select(tok: Tokenizer, rows: list[dict], count: int) -> list[int]:
    """Keep every output piece, then prioritize the input bytes saved on training rows."""
    if not 0 < count < len(tok.pieces):
        raise ValueError("choose a positive piece count below the original size")
    if not rows or any(set(row) != {"ids", "b"} for row in rows):
        raise ValueError("expected untagged generation rows")
    uses = Counter(i for row in rows for i in row["ids"] if i >= PIECE0)
    answers = {i for row in rows for i in row["ids"][row["b"] + 1 :] if i >= PIECE0}
    if len(answers) > count:
        raise ValueError(f"need at least {len(answers)} pieces to preserve training answers")

    def benefit(i):
        saved = len(tok.pieces[i - PIECE0].encode()) - 1
        return i in answers, uses[i] * saved, uses[i]

    ranked = sorted(range(PIECE0, tok.V), key=benefit, reverse=True)
    return [*range(PIECE0), *sorted(ranked[:count])]


def convert(rows: list[dict], table: dict[int, list[int]], limit: int) -> list[dict]:
    result = []
    for row in rows:
        if set(row) != {"ids", "b"}:
            raise ValueError("only untagged generation is supported")
        ids, body = row["ids"], row["b"]
        prefix = [v for i in ids[:body] for v in table[i]]
        rest = [v for i in ids[body:] for v in table[i]]
        if len(prefix) + len(rest) <= limit:
            result.append({"ids": prefix + rest, "b": len(prefix)})
    return result


def prepare(data: Path, source: Path, out: Path, count: int) -> dict:
    saved = json.loads((source / "tokenizer.json").read_text())
    if saved.get("tag") or saved != json.loads((data / "tokenizer.json").read_text()):
        raise ValueError("expected an untagged checkpoint with the same tokenizer as the data")
    tok = Tokenizer(saved["pieces"])
    raw = json.loads((data / "train.json").read_text())
    state = torch.load(source / "ckpt.pt", weights_only=True, map_location="cpu")
    if state["config"] != raw["config"] or tok.V != raw["config"]["V"]:
        raise ValueError("checkpoint, training data and vocabulary must have the same shape")
    kept = select(tok, raw["train"], count)
    table = {old: [new] for new, old in enumerate(kept)}
    for i, word in enumerate(tok.pieces, PIECE0):
        if i not in table:
            table[i] = [BYTE0 + byte for byte in word.encode()]
    config = {**raw["config"], "V": len(kept)}
    reduced = {"config": config}
    stats = {"before_bytes": sizing.file_bytes(raw["config"]), "bytes": sizing.file_bytes(config)}
    for split in ("train", "val"):
        rows = convert(raw[split], table, config["T"] + 1)
        if raw[split] and not rows:
            raise ValueError(f"no {split} rows fit the context after reducing the vocabulary")
        reduced[split] = rows
        stats[split + "_over_context"] = len(raw[split]) - len(rows)
    weights = state["weights"]
    weights["emb"] = weights["emb"][kept]
    saved["pieces"] = [tok.pieces[i - PIECE0] for i in kept[PIECE0:]]
    out.mkdir(parents=True, exist_ok=False)
    (out / "tokenizer.json").write_text(json.dumps(saved))
    (out / "train.json").write_text(json.dumps(reduced))
    torch.save({"config": config, "weights": weights}, out / "init.pt")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--run", type=int, required=True)
    parser.add_argument("--pieces", type=int, required=True)
    parser.add_argument("--out", required=True, type=Path, help="new candidate directory")
    args = parser.parse_args()
    source = args.project / "runs" / str(args.run)
    print(json.dumps(prepare(args.project / "data", source, args.out, args.pieces)))


if __name__ == "__main__":
    main()
