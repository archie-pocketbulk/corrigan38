"""A project is a folder: task.yaml, spec.json, data/, runs/ and export/."""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

TEMPLATE = """\
name: {name}
kind: {kind}
description: |
  Say in plain words what the model must do with each input.
{questions}input_max: 160            # characters
output_max: 200           # generate only
teacher:
  base_url: https://openrouter.ai/api/v1      # or http://localhost:8000/v1 (vLLM, Ollama, ...)
  model: qwen/qwen4-35b-a3b                   # self-hosted: Qwen/Qwen4-35B-A3B
  api_key_env: OPENROUTER_API_KEY
  price: [0.024, 0.144]     # $ per million input and output tokens, if the server reports no cost
  # planner: session        # the few planning calls: an OpenRouter id, or session for your agent
check: true               # the teacher re-checks every label
"""
QUESTIONS = """\
questions:
  - id: urgent
    type: yes_no
    instructions: Does this need attention today?
  # - id: product         # optional: the model also finds these values in the text
  #   type: entities
  #   instructions: Every product the message names.
  #   types: [PRODUCT]
"""


DEFAULT_TEACHER = {
    "base_url": "https://openrouter.ai/api/v1",
    "model": "qwen/qwen4-35b-a3b",
    "api_key_env": "OPENROUTER_API_KEY",
    "price": [0.024, 0.144],
    "planner": "google/gemini-4-neon",
    "planner_price": [3.0, 15.0],
}


@dataclass
class Project:
    dir: Path
    task: dict

    def path(self, *parts: str) -> Path:
        return self.dir.joinpath(*parts)

    def spec(self) -> dict:
        path = self.path("spec.json")
        if not path.exists():
            raise SystemExit(f"{path} is missing: run `uv run corrigan38 design {self.dir}` first")
        return json.loads(path.read_text())


def create(directory: Path, kind: str) -> Path:
    path = directory / "task.yaml"
    if path.exists():
        raise SystemExit(f"{path} already exists")
    directory.mkdir(parents=True, exist_ok=True)
    questions = QUESTIONS if kind == "decide" else ""
    path.write_text(TEMPLATE.format(name=directory.name, kind=kind, questions=questions))
    return path


def check_entity_question(question: dict) -> dict:
    types = [str(name) for name in question.get("types") or []]
    if not types or len(types) > 5 or len(set(types)) < len(types):
        raise SystemExit(f"question {question['id']}: list one to five different types")
    for name in types:
        if not re.fullmatch(r"[A-Z][A-Z0-9]*", name):
            raise SystemExit(f"entity type {name!r} must be upper-case letters and digits")
    return {**question, "types": types, "instructions": str(question.get("instructions", ""))}


def check_questions(task: dict) -> None:
    """Splits the questions into task["questions"] (yes_no and choice) and the optional
    task["entity_question"]."""
    questions = task.get("questions") or []
    for question in questions:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", str(question.get("id", ""))):
            raise SystemExit(
                f"question id {question.get('id')!r} must be lower-case letters, digits and _"
            )
        if question.get("type") == "yes_no":
            question["options"] = ["yes", "no"]
        elif question.get("type") == "entities":
            continue
        elif question.get("type") != "choice" or len(set(question.get("options") or [])) < 2:
            raise SystemExit(
                f"question {question['id']}: type must be yes_no, entities, or "
                "choice with two or more different options"
            )
        question["options"] = [str(option) for option in question["options"]]
    if len({q["id"] for q in questions}) < len(questions):
        raise SystemExit("question ids must be different")
    tagging = [check_entity_question(q) for q in questions if q["type"] == "entities"]
    task["questions"] = [q for q in questions if q["type"] != "entities"]
    if len(tagging) > 1 or not task["questions"]:
        raise SystemExit(
            "a decide task needs a yes_no or choice question, and at most one entities question"
        )
    task["entity_question"] = tagging[0] if tagging else None


def check_task(task, where: str) -> dict:
    """The task with its defaults filled in; SystemExit says what is wrong."""
    if not isinstance(task, dict) or task.get("kind") not in ("generate", "decide"):
        raise SystemExit(f"{where}: kind must be generate or decide")
    if not str(task.get("description", "")).strip():
        raise SystemExit(f"{where}: description is empty")
    task.setdefault("input_max", 160)
    task.setdefault("output_max", 200)
    task.setdefault("check", True)
    task.setdefault("teacher", dict(DEFAULT_TEACHER))
    task["examples"] = [str(text) for text in task.get("examples") or []]
    values = task.get("values") or {}
    if not isinstance(values, dict) or not all(isinstance(v, list) and v for v in values.values()):
        raise SystemExit(f"{where}: values must map each JSON key to a list of allowed values")
    task["values"] = {str(key): [str(v) for v in allowed] for key, allowed in values.items()}
    if task["kind"] == "decide":
        check_questions(task)
    return task


def load(directory: str | Path) -> Project:
    directory = Path(directory)
    path = directory / "task.yaml"
    if not path.exists():
        raise SystemExit(f"{path} not found: start with `uv run corrigan38 train`")
    task = check_task(yaml.safe_load(path.read_text()), str(path))
    task.setdefault("name", directory.name)
    load_env(directory)
    return Project(directory, task)


def load_env(directory: Path) -> None:
    for path in (Path(".env"), directory / ".env"):
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            name, equals, value = line.partition("=")
            if equals and not line.lstrip().startswith("#"):
                os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, ensure_ascii=False))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def runs(project: Project) -> list[Path]:
    folders = project.path("runs").glob("*/model.bin")
    return sorted((path.parent for path in folders), key=lambda path: int(path.name))


def latest_run(project: Project) -> Path:
    trained = runs(project)
    if not trained:
        raise SystemExit(f"no trained model in {project.path('runs')}: run train first")
    return trained[-1]


def best_run(project: Project) -> Path:
    scored = [run for run in runs(project) if (run / "eval.json").exists()]
    if not scored:
        return latest_run(project)
    return max(scored, key=lambda run: json.loads((run / "eval.json").read_text())["score"])
