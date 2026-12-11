import json
import shutil
import subprocess
from pathlib import Path

import pytest
from conftest import compile_c

from corrigan38 import cli, project, rounds, runner

EXAMPLES = Path(__file__).parents[1] / "examples"
INPUTS = [
    "turn on the kitchen light",
    "hey set the office fan to 12 please",
    "my invoice looks wrong and we lost money",
    "how do i delete my profile",
]


def make_project(tmp_path: Path, example: str) -> project.Project:
    shutil.copy(EXAMPLES / example / "task.yaml", tmp_path / "task.yaml")
    return project.load(tmp_path)


def run_pipeline(directory: Path, steps: int = 200) -> None:
    """The stage commands one by one, then `train`, which runs the stages that are left."""
    for command in (
        ["design"],
        ["areas", "--workers", "1"],
        ["generate", "--n", "150", "--workers", "1"],
        ["check", "--workers", "1"],
        ["prepare"],
        ["train", "--n", "150", "--steps", str(steps), "--workers", "1"],
        ["eval"],
        ["export"],
    ):
        cli.main([command[0], str(directory), *command[1:]])


@pytest.mark.parametrize("example", ["smart-home", "ticket-triage"])
def test_pipeline_with_fake_teacher(tmp_path, fake_teacher, example):
    task = make_project(tmp_path, example)
    run_pipeline(tmp_path)
    pairs = project.read_jsonl(task.path("data", "pairs.jsonl"))
    checked = project.read_jsonl(task.path("data", "checked.jsonl"))
    assert len(pairs) >= 150
    assert len(checked) == len(pairs)
    assert json.loads(task.path("runs", "1", "eval.json").read_text())["held_out"] > 0
    pc = compile_c(task.path("export", "pc.c"), tmp_path / "pc")
    as_cpp = ["c++", "-x", "c++", "-std=gnu++17", "-fsyntax-only", "-Wall", "-Wextra", "-Werror"]
    cpp = subprocess.run([*as_cpp, task.path("export", "pc.c")], capture_output=True, text=True)
    assert cpp.returncode == 0, cpp.stderr
    model = runner.load(task, project.best_run(task))
    expected = [runner.answer(model, text) for text in INPUTS]
    lines = "\n".join(INPUTS) + "\n"
    result = subprocess.run([pc], input=lines, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == expected
    calls = len(fake_teacher)
    run_pipeline(tmp_path)
    assert len(fake_teacher) == calls


def test_improve_adds_data_and_trains_from_the_last_round(tmp_path, fake_teacher):
    task = make_project(tmp_path, "ticket-triage")
    run_pipeline(tmp_path, steps=5)
    before = len(project.read_jsonl(task.path("data", "pairs.jsonl")))
    last = project.latest_run(task)
    rounds.improve(task, 24, 1, cli.Meter("improve", 1), "", 10, "local", 0)
    assert len(project.read_jsonl(task.path("data", "pairs.jsonl"))) >= before + 24
    run = project.latest_run(task)
    assert (run / "eval.json").exists()
    assert json.loads((run / "result.json").read_text())["key"]
    assert run != last
    assert any("got these held-out inputs wrong" in prompt for prompt in fake_teacher)
