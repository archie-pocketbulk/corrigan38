"""From an input to the model's answer, exactly as the board does it (see c38_answer.h)."""

import json
from dataclasses import dataclass
from pathlib import Path

from . import reference, slots
from .prepare import option_piece, question_piece
from .project import Project
from .tokenizer import Tokenizer


@dataclass
class Runner:
    task: dict
    model: reference.Model
    tok: Tokenizer
    table: slots.Slots | None


def load(project: Project, run: Path) -> Runner:
    saved = json.loads(project.path("data", "tokenizer.json").read_text())
    table = slots.load(project.spec()["slots"]) if saved["slots"] else None
    model = reference.load((run / "model.bin").read_bytes())
    return Runner(project.task, model, Tokenizer(saved["pieces"]), table)


def generate_text(runner: Runner, text: str) -> str:
    slotted, values = slots.extract(runner.table, text) if runner.table else (text, {})
    prompt = runner.tok.prompt(slotted, limit=runner.model.config["T"] - 1)
    reply = runner.tok.decode_field(reference.generate(runner.model, prompt))
    return slots.fill(reply, values)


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


def answer(runner: Runner, text: str) -> str:
    """The same text c38_answer writes on the board."""
    if runner.task["kind"] == "generate":
        return generate_text(runner, text)
    decided = decide_all(runner, text).items()
    return ", ".join(f"{qid}: {top(probs)} {probs[top(probs)]:.2f}" for qid, probs in decided)
