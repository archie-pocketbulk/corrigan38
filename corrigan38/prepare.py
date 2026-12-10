"""Prepare stage: placeholders, noise, tokenizer, split and model size -> data/train.json."""

import hashlib
import json
import random
import re
import statistics

from . import sizing, slots
from .filters import allowed_paths, normalise
from .project import Project, read_jsonl, write_jsonl
from .tokenizer import EOS, Tokenizer, build

FILLER_BEFORE = ["hey, ", "please ", "could you ", "um ", "ok so ", "hi "]
FILLER_AFTER = [" please", " thanks", " now", " if you can", " thx"]


def question_piece(question_id: str) -> str:
    return f"[{question_id}]"


def option_piece(option: str) -> str:
    return " " + option


def typo(text: str, rng: random.Random) -> str:
    words = list(re.finditer(r"[a-z]{4,}", text))
    if not words:
        return text
    word = rng.choice(words)
    i = rng.randrange(word.start() + 1, word.end() - 1)
    operation = rng.choice(("swap", "drop", "double"))
    if operation == "swap":
        return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    if operation == "drop":
        return text[:i] + text[i + 1 :]
    return text[:i] + text[i] + text[i:]


def add_noise(text: str, rng: random.Random) -> str:
    """A typo, capitals, filler or punctuation. Markers are upper case, so they stay intact."""
    kind = rng.choice(("typo", "typo", "case", "filler", "punctuation"))
    if kind == "case":
        return text.upper()
    if kind == "filler" and rng.random() < 0.6:
        return rng.choice(FILLER_BEFORE) + text
    if kind == "filler":
        return text + rng.choice(FILLER_AFTER)
    if kind == "punctuation":
        stripped = re.sub(r"[.,!?;:]", "", text)
        return stripped if stripped != text else text + rng.choice(["!!", "?", "..."])
    return typo(text, rng)


def usable_pairs(project: Project) -> list[dict]:
    checked = {normalise(r["input"]): r for r in read_jsonl(project.path("data", "checked.jsonl"))}
    usable, rejected = [], 0
    for pair in read_jsonl(project.path("data", "pairs.jsonl")):
        verdict = checked.get(normalise(pair["input"]), {})
        if verdict.get("ok", True):
            usable.append({**pair, "shares": verdict.get("shares")})
        else:
            rejected += 1
    print(f"{len(usable)} pairs, {rejected} dropped by the check")
    if len(usable) < 20:
        raise SystemExit("fewer than 20 usable pairs: run generate first")
    return usable


def held_out(pair: dict) -> bool:
    return hashlib.sha1(normalise(pair["input"]).encode()).digest()[0] < 26


def with_slots(pairs: list[dict], table: slots.Slots) -> list[dict]:
    out = []
    for pair in pairs:
        text, output = slots.slot_pair(table, pair["input"], pair["output"])
        out.append({**pair, "input": text, "output": output})
    return out


def texts_of(pairs: list[dict]) -> list[str]:
    outputs = [pair["output"] for pair in pairs if isinstance(pair["output"], str)]
    return [pair["input"] for pair in pairs] + outputs


def choose_tokenizer(task: dict, train: list[dict], table) -> tuple[Tokenizer, bool]:
    forced = []
    if task["kind"] == "decide":
        for question in task["questions"]:
            forced.append(question_piece(question["id"]))
            forced += [option_piece(option) for option in question["options"]]
    if table is None:
        return build(texts_of(train), forced), False
    plain = build(texts_of(train), [], max_pieces=10**6)
    slotted = build(texts_of(with_slots(train, table)), [], max_pieces=10**6)
    if len(slotted.pieces) >= len(plain.pieces):
        print("placeholders do not shrink the vocabulary, so they are not used")
        return build(texts_of(train), forced), False
    return build(texts_of(with_slots(train, table)), forced + slots.placeholders(table)), True


def decide_rows(tok: Tokenizer, task: dict, pair: dict) -> list[dict]:
    rows = []
    for question in task["questions"]:
        prompt = tok.prompt(pair["input"], tok.index[question_piece(question["id"])])
        answer = pair["output"][question["id"]]
        shares = (pair.get("shares") or {}).get(question["id"]) or {answer: 1.0}
        options = question["options"]
        rows.append(
            {
                "ids": prompt + [tok.index[option_piece(answer)], EOS],
                "b": len(prompt) - 1,
                "options": [tok.index[option_piece(option)] for option in options],
                "soft": [shares.get(option, 0.0) for option in options],
            }
        )
    return rows


def rows_of(tok: Tokenizer, task: dict, pairs: list[dict]) -> list[dict]:
    if task["kind"] == "decide":
        return [row for pair in pairs for row in decide_rows(tok, task, pair)]
    rows = []
    for pair in pairs:
        ids, body = tok.example(pair["input"], pair["output"])
        rows.append({"ids": ids, "b": body})
    return rows


def model_plan(project: Project, tok: Tokenizer, train_rows: list[dict], keep: bool) -> dict:
    if keep:
        return json.loads(project.path("data", "train.json").read_text())["plan"]
    lengths = [len(row["ids"]) for row in train_rows]
    json_output = allowed_paths(project.spec().get("outputs", [])) is not None
    average = statistics.mean(lengths)
    return sizing.plan(len(train_rows), average, json_output, tok.V, sizing.context(lengths))


def prepare(project: Project, keep: bool = False) -> dict:
    """keep=True reuses the tokenizer and model shape, so training can go on from old weights."""
    pairs = usable_pairs(project)
    spec = project.spec()
    table = slots.load(spec["slots"]) if spec.get("slots") else None
    train = [pair for pair in pairs if not held_out(pair)]
    val = [pair for pair in pairs if held_out(pair)] or train[-len(train) // 10 :]
    heldout = [{"input": pair["input"], "output": pair["output"]} for pair in val]
    write_jsonl(project.path("data", "heldout.jsonl"), heldout)
    tokenizer_path = project.path("data", "tokenizer.json")
    if keep:
        saved = json.loads(tokenizer_path.read_text())
        tok, use_slots = Tokenizer(saved["pieces"]), saved["slots"]
    else:
        tok, use_slots = choose_tokenizer(project.task, train, table)
    if use_slots:
        train, val = with_slots(train, table), with_slots(val, table)
    rng = random.Random(0)
    noisy = [{**pair, "input": add_noise(pair["input"], rng)} for pair in train]
    train_rows = rows_of(tok, project.task, train + noisy)
    plan = model_plan(project, tok, train_rows, keep)
    limit = plan["config"]["T"] + 1
    data = {
        "plan": plan,
        "config": plan["config"],
        "train": [row for row in train_rows if len(row["ids"]) <= limit],
        "val": [row for row in rows_of(tok, project.task, val) if len(row["ids"]) <= limit],
    }
    project.path("data", "train.json").write_text(json.dumps(data))
    tokenizer_path.write_text(
        json.dumps({"spec": "wb1", "pieces": tok.pieces, "slots": use_slots})
    )
    print_summary(data, len(train_rows), use_slots)
    return data


def print_summary(data: dict, rows: int, use_slots: bool) -> None:
    config = data["config"]
    print(
        f"{len(data['train'])} training rows ({rows - len(data['train'])} too long), "
        f"{len(data['val'])} held out; placeholders {'on' if use_slots else 'off'}"
    )
    print(
        f"model: V {config['V']}, d {config['d']}, L {config['L']}, H {config['H']}, "
        f"KV {config['KV']}, ffn {config['ffn']}, T {config['T']}: "
        f"{sizing.parameters(config) / 1000:.0f}k parameters, "
        f"{sizing.file_bytes(config) / 1024:.0f} KB flash, "
        f"{sizing.workspace_bytes(config) / 1024:.0f} KB RAM, {data['plan']['steps']} steps"
    )
