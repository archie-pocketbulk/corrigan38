"""`corrigan38 train` without a project: an interview, a task.yaml the teacher drafts from it,
then the whole build."""

import copy
import os
import re
import readline
from pathlib import Path

import yaml

from . import pipeline, prompts
from .filters import extract_json
from .llm import Meter, teacher
from .project import DEFAULT_TEACHER, Project, check_task, load, load_env

KEYS = [
    "name",
    "kind",
    "description",
    "questions",
    "values",
    "input_max",
    "output_max",
    "examples",
]


class Dumper(yaml.SafeDumper):
    """Writes text of several lines as a YAML block, the way a person would."""


Dumper.add_representer(
    str,
    lambda dumper, text: dumper.represent_scalar(
        "tag:yaml.org,2002:str", text, style="|" if "\n" in text else None
    ),
)


def dump(task: dict) -> str:
    return yaml.dump(task, Dumper=Dumper, sort_keys=False, allow_unicode=True, width=90)


def ask(prompt: str, default: str = "") -> str:
    """One line from the user; the end of input counts as pressing enter."""
    try:
        return input(prompt).strip() or default
    except EOFError:
        return default


def ask_lines(question: str) -> list[str]:
    print(question)
    lines = []
    while line := ask("" if lines else "> "):
        lines.append(line)
    return lines


def edit(prompt: str, text: str) -> str:
    readline.set_startup_hook(lambda: readline.insert_text(text.replace("\n", " ")))
    try:
        return ask(prompt, text)
    finally:
        readline.set_startup_hook()


def review(answers: dict) -> None:
    while True:
        keys = list(answers)
        print("Your answers:")
        for number, key in enumerate(keys, 1):
            print(f"  {number}. {key}: {answers[key] or '(the teacher decides)'}")
        choice = ask("Press enter to go on, or type a number to change that answer:\n> ")
        if not choice:
            return
        if not choice.isdigit() or not 1 <= int(choice) <= len(keys):
            print(f"type a number from 1 to {len(keys)}, or press enter")
            continue
        key = keys[int(choice) - 1]
        answers[key] = edit(f"{key}:\n> ", answers[key])


def follow_ups(chat, answers: dict) -> None:
    print("(the planner is thinking of questions, up to a minute)")
    try:
        questions = extract_json(chat(*prompts.follow_ups(answers), 0.5))["questions"]
    except (ValueError, KeyError, TypeError):
        print("(the teacher wrote no follow-up questions)")
        return
    questions = [str(question) for question in questions if question][:4]
    if questions:
        print("A few questions so the data is right (press enter to let the teacher decide):")
    for number, question in enumerate(questions, 1):
        answers[question] = ask(f"  {number}. {question}\n> ")


def interview(chat) -> tuple[dict, list[str]]:
    answers = {"What to build": ask("What would you like to build?\n> ")}
    if not answers["What to build"]:
        raise SystemExit("say what the model should do, then run `uv run corrigan38 train` again")
    form = ask(
        "Should it answer with JSON, plain text, or a decision "
        "(yes/no or one of a few labels)?\n> "
    )
    answers["Answer format"] = form
    if form.lower().startswith("j"):
        answers["Example of the JSON output"] = "\n".join(
            ask_lines(
                "Paste an example of the JSON you want (empty line to finish), "
                "or press enter and the teacher will propose one:"
            )
        )
    elif form.lower().startswith("d"):
        answers["Decisions and their labels"] = "; ".join(
            ask_lines(
                "What should it decide? One question per line with its labels, for example "
                "`urgent: yes/no` (press enter to let the teacher decide):"
            )
        )
    follow_ups(chat, answers)
    examples = ask_lines("Any example inputs you care about? (empty line to finish)")
    answers["Example inputs"] = "; ".join(examples)
    review(answers)
    examples = [text.strip() for text in answers["Example inputs"].split(";") if text.strip()]
    return answers, examples


def tidy(raw: dict, examples: list[str]) -> dict:
    task = {key: raw[key] for key in KEYS if raw.get(key) not in (None, "", [], {})}
    task["description"] = str(task.get("description", "")).strip()
    task["name"] = re.sub(r"[^a-z0-9]+", "-", str(task.get("name", "model")).lower()).strip("-")
    task["input_max"] = min(int(task.get("input_max", 160)), 300)
    if task.get("kind") == "generate":
        task["output_max"] = min(int(task.get("output_max", 200)), 1000)
        task.pop("questions", None)
    if examples:
        task["examples"] = examples
    return task


def draft(chat, answers: dict, examples: list[str]) -> dict:
    """The teacher's task, after the user has accepted it or changed it in words."""
    shown, change, problems = "", "", 0
    while True:
        print("(the planner is drafting the task, up to a minute)")
        reply = chat(*prompts.draft_task(answers, shown, change), 0.3)
        try:
            task = tidy(extract_json(reply), examples)
            check_task(copy.deepcopy(task), "the draft")
        except (ValueError, TypeError, AttributeError, SystemExit) as error:
            problems += 1
            if problems == 3:
                raise SystemExit(f"the teacher's draft is still not usable: {error}") from error
            change = f"fix this problem with the draft: {error}"
            continue
        shown = dump(task)
        print("Here is the task:\n\n" + re.sub(r"(?m)^", "  ", shown))
        reply = ask("Press enter to use it, describe a change in words, or type q to quit:\n> ")
        if reply.lower() in ("q", "quit"):
            raise SystemExit("nothing was saved")
        if not reply:
            return task
        change = reply


def save(task: dict) -> Path:
    directory, number = Path("models", task["name"]), 2
    while directory.exists():
        directory, number = Path("models", f"{task['name']}-{number}"), number + 1
    directory.mkdir(parents=True)
    saved = {**task, "check": True, "teacher": DEFAULT_TEACHER}
    (directory / "task.yaml").write_text(dump(saved))
    print(f"saved {directory / 'task.yaml'}")
    return directory


def limit_and_place() -> dict:
    while True:
        text = ask("Spend limit in dollars [2]: ", "2").lstrip("$")
        if re.fullmatch(r"\d+(\.\d*)?|\.\d+", text) and float(text) > 0:
            break
        print("type an amount in dollars, for example 2 or 0.5")
    while True:
        place = ask("Train on this computer, Modal or RunPod? [local]: ", "local").lower()
        if place.startswith("r") and not os.environ.get("RUNPOD_API_KEY"):
            print("RUNPOD_API_KEY is not set: fill the line RUNPOD_API_KEY= in .env, or say local")
        elif place.startswith("m") and not os.environ.get("MODAL_TOKEN_ID"):
            print("MODAL_TOKEN_ID is not set: fill it and MODAL_TOKEN_SECRET in .env or say local")
        elif place.startswith(("r", "m", "l", "t")):
            gpu = {"r": "runpod", "m": "modal"}.get(place[0], "local")
            return {"limit": float(text), "gpu": gpu}


def start(changes: dict) -> None:
    load_env(Path("models"))
    meter = Meter("interview", 0.5)
    chat = teacher(Project(Path("models"), {"teacher": DEFAULT_TEACHER}), meter, True).chat
    answers, examples = interview(chat)
    directory = save(draft(chat, answers, examples))
    chosen = limit_and_place()
    print("OK, let's get going. This could take a moment.")
    spent = {"spent": meter.cost, "calls": meter.calls}
    pipeline.build(load(directory), {**changes, **chosen, **spent})
