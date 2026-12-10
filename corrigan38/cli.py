"""corrigan38: distil a large open model into a tiny ternary transformer for an ESP32."""

import argparse
from pathlib import Path

from . import project, rounds, runner
from .check import check
from .design import design
from .export import export
from .generate import generate
from .llm import Meter
from .prepare import prepare

FLAGS = {
    "--kind": {"choices": ["generate", "decide"], "default": "generate"},
    "--n": {
        "type": int,
        "help": "pairs in total (generate, default 5000) or to add (improve, 500)",
    },
    "--workers": {"type": int, "default": 16, "help": "teacher requests at once"},
    "--max-cost": {"type": float, "default": 1.0, "help": "stop after this many dollars"},
    "--votes": {"type": int, "default": 1, "help": "decide: label each input this many times"},
    "--runpod": {"action": "store_true", "help": "train on a RunPod GPU (needs RUNPOD_API_KEY)"},
    "--steps": {"type": int, "default": 0, "help": "training steps (default: from prepare)"},
    "--max-min": {"type": float, "default": 0, "help": "training time cap in minutes"},
    "--note": {"default": "", "help": "what you saw the model get wrong"},
    "text": {"help": "the input to answer"},
}
COMMANDS = {
    "new": ("create a project folder with task.yaml", ["--kind"]),
    "design": ("the teacher writes spec.json", ["--max-cost"]),
    "generate": ("the teacher writes data/pairs.jsonl", ["--n", "--workers", "--max-cost"]),
    "check": ("the teacher re-checks every label", ["--workers", "--max-cost", "--votes"]),
    "prepare": ("placeholders, tokenizer, split and model size", []),
    "train": ("train a model into runs/<n>/", ["--runpod", "--steps", "--max-min", "--max-cost"]),
    "eval": ("accuracy on the held-out pairs, and the misses", []),
    "improve": (
        "learn from the misses and train again",
        ["--n", "--note", "--workers", "--max-cost", "--steps", "--runpod", "--max-min"],
    ),
    "export": ("C headers, Arduino sketch and PC program in export/", []),
    "run": ("try the model on this computer", ["text"]),
}
PAID = ("design", "generate", "check", "improve")


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(prog="corrigan38", description=__doc__)
    commands = main.add_subparsers(dest="command", required=True)
    for name, (help, flags) in COMMANDS.items():
        command = commands.add_parser(name, help=help, description=help)
        command.add_argument("project", help="the project folder")
        for flag in flags:
            command.add_argument(flag, **FLAGS[flag])
    return main


def paid(task: project.Project, args: argparse.Namespace, meter: Meter) -> None:
    if args.command == "design":
        design(task, meter)
    elif args.command == "generate":
        generate(task, args.n or 5000, args.workers, meter)
    elif args.command == "check":
        check(task, args.workers, meter, args.votes)
    else:
        rounds.improve(
            task,
            args.n or 500,
            args.workers,
            meter,
            args.note,
            args.steps,
            args.runpod,
            args.max_min,
        )


def answer(task: project.Project, text: str) -> None:
    model = runner.load(task, project.best_run(task))
    if task.task["kind"] == "generate":
        print(runner.generate_text(model, text))
        return
    for question, probs in runner.decide_all(model, text).items():
        ranked = sorted(probs.items(), key=lambda item: -item[1])
        print(f"{question}: " + ", ".join(f"{option} {p:.2f}" for option, p in ranked))
    if model.tag:
        spans = runner.find_entities(model, text)
        print(f"{task.task['entity_question']['id']}: {runner.entity_text(model, text, spans)}")


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "new":
        path = project.create(Path(args.project), args.kind)
        print(f"wrote {path}: describe the task, then run `corrigan38 design {args.project}`")
        return
    task = project.load(args.project)
    if args.command in PAID:
        meter = Meter(args.command, args.max_cost)
        try:
            paid(task, args, meter)
        finally:
            print(meter.report())
    elif args.command == "prepare":
        prepare(task)
    elif args.command == "train":
        rounds.train_stage(task, args.steps, None, args.runpod, args.max_min, args.max_cost)
    elif args.command == "eval":
        rounds.evaluate(task)
    elif args.command == "export":
        export(task)
    else:
        answer(task, args.text)
