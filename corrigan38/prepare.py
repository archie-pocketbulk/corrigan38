"""Prepare stage: entity tags and markers, noise, tokenizer, split and model size, written to
data/train.json, data/tokenizer.json and data/heldout.jsonl."""

import hashlib
import json
import random
import re
import statistics

from . import sizing, slots, speech
from .entities import entity_types, locate, tag_pieces, tag_row
from .filters import allowed_paths, normalise
from .project import Project, read_jsonl, write_jsonl
from .tokenizer import EOS, Tokenizer, build

FILLER_BEFORE = ["hey, ", "please ", "could you ", "um ", "ok so ", "hi "]
FILLER_AFTER = [" please", " thanks", " now", " if you can", " thx"]
TAG_PIECE = "<tag>"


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
    kind = rng.choice(("typo", "typo", "case", "filler", "punctuation", "spoken"))
    if kind == "spoken":
        return speech.as_transcript(text)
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
    tests = read_jsonl(project.path("data", "probes.jsonl"))
    tests += read_jsonl(project.path("data", "fails.jsonl"))
    never = {normalise(pair["input"]) for pair in tests}
    usable, rejected = [], 0
    for pair in read_jsonl(project.path("data", "pairs.jsonl")):
        verdict = checked.get(normalise(pair["input"]), {})
        if normalise(pair["input"]) in never:
            rejected += 1
        elif verdict.get("ok", True):
            usable.append({**pair, "shares": verdict.get("shares")})
        else:
            rejected += 1
    print(f"{len(usable)} pairs, {rejected} dropped by the check or kept for testing")
    if len(usable) < 20:
        raise SystemExit("fewer than 20 usable pairs: run generate first")
    return usable


def held_out(pair: dict) -> bool:
    return hashlib.sha1(normalise(pair["input"]).encode()).digest()[0] < 26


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
                "at": [len(prompt) - 1],
                "options": [tok.index[option_piece(option)] for option in options],
                "soft": [[shares.get(option, 0.0) for option in options]],
            }
        )
    return rows


def tagging_of(task: dict, spec: dict) -> dict:
    """The entity type names and the piece that starts a tag row: the entities question, or
    <tag> for a generate task. Generate tasks swap entity values for markers."""
    names = [entity["name"] for entity in entity_types(task, spec)]
    question = task.get("entity_question")
    piece = question_piece(question["id"]) if question else TAG_PIECE if names else None
    return {"entities": names, "tag": piece}


def forced_pieces(task: dict, tagging: dict) -> list[str]:
    forced = []
    for question in task.get("questions") or []:
        forced.append(question_piece(question["id"]))
        forced += [option_piece(option) for option in question["options"]]
    if tagging["tag"]:
        forced += [tagging["tag"], *tag_pieces(tagging["entities"])]
    if task["kind"] == "generate":
        forced += slots.placeholders(tagging["entities"])
    return forced


def pair_rows(tok: Tokenizer, task: dict, tagging: dict, pair: dict) -> list[dict] | None:
    """The tag row and the answer rows of one pair, or None when its entities are not in the
    input or do not line up with tokens."""
    names = tagging["entities"]
    spans = locate(pair["input"], pair.get("entities") or [], names) if names else []
    if spans is None:
        return None
    rows = []
    if names:
        tag_ids = [tok.index[piece] for piece in tag_pieces(names)]
        row = tag_row(tok, pair["input"], spans, tok.index[tagging["tag"]], tag_ids)
        if row is None:
            return None
        rows.append(row)
    if task["kind"] == "decide":
        return rows + decide_rows(tok, task, pair)
    text, values = slots.mark(pair["input"], spans, names)
    ids, body = tok.example(text, slots.mark_output(pair["output"], values))
    return rows + [{"ids": ids, "b": body}]


def rows_of(tok: Tokenizer, task: dict, tagging: dict, pairs: list[dict]) -> tuple[list, int]:
    rows, dropped = [], 0
    for pair in pairs:
        made = pair_rows(tok, task, tagging, pair)
        rows += made or []
        dropped += made is None
    return rows, dropped


def tokenizer_texts(task: dict, tagging: dict, pairs: list[dict]) -> list[str]:
    texts = [pair["input"] for pair in pairs]
    for pair in pairs if task["kind"] == "generate" else []:
        spans = locate(pair["input"], pair.get("entities") or [], tagging["entities"]) or []
        text, values = slots.mark(pair["input"], spans, tagging["entities"])
        texts += [text, slots.mark_output(pair["output"], values)]
    return texts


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
    train = [pair for pair in pairs if not held_out(pair)]
    val = [pair for pair in pairs if held_out(pair)] or train[-len(train) // 10 :]
    write_jsonl(project.path("data", "heldout.jsonl"), val)
    tokenizer_path = project.path("data", "tokenizer.json")
    if keep:
        saved = json.loads(tokenizer_path.read_text())
        tok, tagging = Tokenizer(saved["pieces"]), saved
    else:
        tagging = tagging_of(project.task, project.spec())
        texts = tokenizer_texts(project.task, tagging, train)
        tok = build(texts, forced_pieces(project.task, tagging))
    rng = random.Random(0)
    noisy = [{**pair, "input": add_noise(pair["input"], rng)} for pair in train]
    train_rows, dropped = rows_of(tok, project.task, tagging, train)
    train_rows += rows_of(tok, project.task, tagging, noisy)[0]
    plan = model_plan(project, tok, train_rows, keep)
    limit = plan["config"]["T"] + 1
    data = {
        "plan": plan,
        "config": plan["config"],
        "train": [row for row in train_rows if len(row["ids"]) <= limit],
        "val": [
            row for row in rows_of(tok, project.task, tagging, val)[0] if len(row["ids"]) <= limit
        ],
    }
    project.path("data", "train.json").write_text(json.dumps(data))
    tokenizer_path.write_text(json.dumps({"spec": "wb1", "pieces": tok.pieces, **tagging}))
    if dropped:
        print(f"{dropped} pairs dropped: their entities do not line up with whole tokens")
    print_summary(data, len(train_rows), tagging["entities"])
    return data


def print_summary(data: dict, rows: int, entities: list[str]) -> None:
    config = data["config"]
    print(
        f"{len(data['train'])} training rows ({rows - len(data['train'])} too long), "
        f"{len(data['val'])} held out; entities: {', '.join(entities) or 'none'}"
    )
    print(
        f"model: V {config['V']}, d {config['d']}, L {config['L']}, H {config['H']}, "
        f"KV {config['KV']}, ffn {config['ffn']}, T {config['T']}: "
        f"{sizing.parameters(config) / 1000:.0f}k parameters, "
        f"{sizing.file_bytes(config) / 1024:.0f} KB flash, "
        f"{sizing.workspace_bytes(config) / 1024:.0f} KB RAM, {data['plan']['steps']} steps"
    )
