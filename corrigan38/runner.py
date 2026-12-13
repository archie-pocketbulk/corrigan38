"""From an input to the model's answer, exactly as the board does it (see c38_answer.h)."""

import json
from dataclasses import dataclass
from pathlib import Path

from . import reference, slots, tv
from .entities import Span, spans_of, tag_pieces, tag_prompt, token_ranges
from .prepare import option_piece, question_piece
from .project import Project
from .tokenizer import Tokenizer


@dataclass
class Runner:
    task: dict
    model: reference.Model
    tok: Tokenizer
    entities: list[str]
    tag: str | None


def load(project: Project, run: Path) -> Runner:
    saved = json.loads((run / "tokenizer.json").read_text())
    model = reference.load((run / "model.bin").read_bytes())
    tok = Tokenizer(saved["pieces"])
    return Runner(project.task, model, tok, saved["entities"], saved["tag"])


def find_entities(runner: Runner, text: str) -> list[Span]:
    ids, ranges = token_ranges(runner.tok, text)
    n = min(len(ids), (runner.model.config["T"] - 3) // 2)
    prompt = tag_prompt(ids[:n], runner.tok.index[runner.tag])
    tag_ids = [runner.tok.index[piece] for piece in tag_pieces(runner.entities)]
    return spans_of(reference.tags(runner.model, prompt, n + 4, tag_ids), ranges[:n])


def generate_text(runner: Runner, text: str) -> str:
    remote = tv.enabled(runner.task)
    if remote:
        answer = tv.route(text, runner.task)
        if answer is not None:
            return answer
    spans = find_entities(runner, text) if runner.tag else []
    slotted, values = slots.mark(text, spans, runner.entities)
    prompt = runner.tok.prompt(slotted, limit=runner.model.config["T"] - 1)
    reply = runner.tok.decode_field(reference.generate(runner.model, prompt))
    answer = slots.fill(reply, values)
    return "[]" if remote and not tv.supported(text, answer) else answer


def decide_all(runner: Runner, text: str) -> dict[str, dict[str, float]]:
    answers = {}
    for question in runner.task["questions"]:
        token = runner.tok.index[question_piece(question["id"])]
        prompt = runner.tok.prompt(text, token, limit=runner.model.config["T"] - 1)
        options = [runner.tok.index[option_piece(option)] for option in question["options"]]
        probs = reference.decide(runner.model, prompt, options)
        answers[question["id"]] = dict(zip(question["options"], map(float, probs), strict=True))
    return answers


def top(probs: dict[str, float]) -> str:
    return max(probs, key=probs.__getitem__)


def entity_text(runner: Runner, text: str, spans: list[Span]) -> str:
    data = text.encode()
    found = [
        f'{runner.entities[kind]} "{data[s:e].decode(errors="replace")}"' for kind, s, e in spans
    ]
    return "; ".join(found) or "none"


def answer(runner: Runner, text: str) -> str:
    """The same text c38_answer writes on the board."""
    if runner.task["kind"] == "generate":
        return generate_text(runner, text)
    decided = decide_all(runner, text).items()
    parts = [f"{qid}: {top(probs)} {probs[top(probs)]:.2f}" for qid, probs in decided]
    if runner.tag:
        spans = find_entities(runner, text)
        parts.append(f"{runner.task['entity_question']['id']}: {entity_text(runner, text, spans)}")
    return ", ".join(parts)
