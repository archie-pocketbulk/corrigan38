"""corrigan38: distil a large open model into a tiny ternary transformer for an ESP32."""

import argparse
from pathlib import Path

from . import pipeline, project, rounds, runner, wizard
from .areas import areas
from .check import check
from .design import design
from .export import export
from .fix import fix
from .generate import generate
from .listen import hear, listen
from .llm import Meter
from .prepare import prepare

FLAGS = {
    "--kind": {"choices": ["generate", "decide"], "default": "generate"},
    "--n": {
        "type": int,
        "help": "pairs in total (generate and train, default 20000) or to add (improve, 500)",
    },
    "--workers": {"type": int, "default": 16, "help": "teacher requests at once"},
    "--max-cost": {"type": float, "default": 1.0, "help": "stop after this many dollars"},
    "--votes": {"type": int, "default": 1, "help": "decide: label each input this many times"},
    "--local": {"action": "store_const", "const": "local", "dest": "gpu", "help": "train here"},
    "--runpod": {
        "action": "store_const",
        "const": "runpod",
        "dest": "gpu",
        "help": "train on a RunPod GPU (needs RUNPOD_API_KEY)",
    },
    "--modal": {
        "action": "store_const",
        "const": "modal",
        "dest": "gpu",
        "help": "train on a Modal GPU (needs MODAL_TOKEN_ID and MODAL_TOKEN_SECRET)",
    },
    "--steps": {"type": int, "default": 0, "help": "training steps (default: from prepare)"},
    "--max-min": {"type": float, "default": 0, "help": "training time cap in minutes"},
    "--note": {"default": "", "help": "what you saw the model get wrong"},
    "--wav": {"help": "a 16-bit WAV file to hear and answer, instead of text"},
    "text": {"nargs": "?", "help": "the input to answer"},
}
GPUS = ["--local", "--runpod", "--modal"]
COMMANDS = {
    "train": (
        "build a model: asks what to build, or continues the project you name",
        ["--max-cost", *GPUS, "--n", "--steps", "--max-min", "--workers"],
    ),
    "fix": (
        "try the model, mark wrong answers, then improve it",
        ["--max-cost", *GPUS, "--steps", "--max-min", "--workers"],
    ),
    "run": ("try the model on this computer", ["text", "--wav"]),
    "export": ("C headers, Arduino sketch and PC program in export/", []),
    "new": ("step by step: create a project folder with task.yaml", ["--kind"]),
    "design": ("step by step: the teacher writes spec.json", ["--max-cost"]),
    "areas": (
        "step by step: the teacher writes test areas and pairs",
        ["--workers", "--max-cost"],
    ),
    "generate": ("step by step: the teacher writes pairs", ["--n", "--workers", "--max-cost"]),
    "check": (
        "step by step: the teacher re-checks every label",
        ["--workers", "--max-cost", "--votes"],
    ),
    "prepare": ("step by step: placeholders, tokenizer, split and model size", []),
    "eval": ("accuracy on the held-out pairs, the test areas and the fail cases", []),
    "improve": (
        "learn from the misses and the weakest test areas, and train again",
        ["--n", "--note", "--workers", "--max-cost", "--steps", *GPUS, "--max-min"],
    ),
    "listen": (
        "speech to text: Modal voices read the inputs, then a tiny model learns to hear them",
        ["--max-cost", "--steps", "--max-min"],
    ),
}
PAID = ("design", "areas", "generate", "check", "improve", "listen")
GUIDED = ("train", "fix")
SETTINGS = {
    "max_cost": "limit",
    "gpu": "gpu",
    "n": "pairs",
    "steps": "steps",
    "max_min": "max_min",
    "workers": "workers",
}


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(prog="corrigan38", description=__doc__)
    commands = main.add_subparsers(dest="command", required=True)
    for name, (help, flags) in COMMANDS.items():
        command = commands.add_parser(name, help=help, description=help)
        optional = {"nargs": "?"} if name == "train" else {}
        command.add_argument("project", help="the project folder", **optional)
        unset = {"default": None} if name in GUIDED else {}
        for flag in flags:
            command.add_argument(flag, **{**FLAGS[flag], **unset})
    return main


def paid(task: project.Project, args: argparse.Namespace, meter: Meter) -> None:
    if args.command == "design":
        design(task, meter)
    elif args.command == "areas":
        areas(task, meter, args.workers)
    elif args.command == "generate":
        generate(task, args.n or 20000, args.workers, meter)
    elif args.command == "check":
        check(task, args.workers, meter, args.votes)
    elif args.command == "listen":
        listen(task, meter, args.steps, args.max_min)
    else:
        rounds.improve(
            task,
            args.n or 500,
            args.workers,
            meter,
            args.note,
            args.steps,
            args.gpu or "local",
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
        print(f"wrote {path}: describe the task, then `uv run corrigan38 train {args.project}`")
        return
    if args.command in GUIDED:
        given = {key: getattr(args, flag, None) for flag, key in SETTINGS.items()}
        changes = {key: value for key, value in given.items() if value is not None}
        if not args.project:
            wizard.start(changes)
        elif args.command == "train":
            pipeline.build(project.load(args.project), changes)
        else:
            fix(project.load(args.project), changes)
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
    elif args.command == "eval":
        rounds.evaluate(task)
    elif args.command == "export":
        export(task)
    elif args.wav:
        heard = hear(task, Path(args.wav))
        print(f"heard: {heard}")
        answer(task, heard)
    elif args.text:
        answer(task, args.text)
    else:
        raise SystemExit("give the input to answer, or --wav clip.wav")
