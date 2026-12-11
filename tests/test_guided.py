import io
import json

import pytest
from test_pipeline import make_project

from corrigan38 import cli, gaps, panel, pipeline, prepare, project, train

INTERVIEW = [
    "a smart home model: turn devices on and off in rooms",
    "json",
    '{"actions":[{"target":"light","room":"kitchen","action":"on"}]}',
    "",
    "kitchen, hall, garage and the rest",
    "",
    "turn on the kitchen light",
    "",
    "",
    "inputs up to 100 characters",
    "",
    "",
    "",
]
SMALL = ["--n", "150", "--steps", "200", "--workers", "1"]


def type_in(monkeypatch, lines: list[str]) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("\n".join(lines) + "\n"))


def test_the_interview_builds_a_model_and_train_again_does_nothing(
    tmp_path, fake_teacher, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    type_in(monkeypatch, INTERVIEW)
    cli.main(["train", *SMALL])
    shown = capsys.readouterr().out
    task = project.load(tmp_path / "models" / "smart-home")
    state = json.loads(task.path("build.json").read_text())
    report = json.loads((project.best_run(task) / "eval.json").read_text())
    assert task.task["input_max"] == 100
    assert task.task["examples"] == ["turn on the kitchen light"]
    assert state["done"] == pipeline.STAGES
    assert 0 < state["spent"] <= state["limit"] == 2
    assert "OK, let's get going. This could take a moment." in shown
    assert "corrigan38 fix models/smart-home" in shown
    assert "garage devices" in report["areas"]
    assert len(project.read_jsonl(task.path("data", "probes.jsonl"))) >= 100
    calls, trained = len(fake_teacher), project.runs(task)
    cli.main(["train", str(task.dir)])
    assert "nothing has changed" in capsys.readouterr().out
    assert len(fake_teacher) == calls
    assert project.runs(task) == trained


def test_train_continues_an_interrupted_build(tmp_path, fake_teacher, monkeypatch):
    task = make_project(tmp_path, "ticket-triage")
    real = train.main

    def interrupted(argv):
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "main", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["train", str(tmp_path), *SMALL])
    state = json.loads(task.path("build.json").read_text())
    assert state["done"] == pipeline.STAGES[:5]
    monkeypatch.setattr(train, "main", real)
    before = len(fake_teacher)
    cli.main(["train", str(tmp_path)])
    later = fake_teacher[before:]
    assert not any("Design the generator" in p or "TEST AREAS" in p for p in later)
    state = json.loads(task.path("build.json").read_text())
    assert state["done"] == pipeline.STAGES
    assert project.runs(task)


def test_fix_collects_fail_cases_and_learns_from_them(tmp_path, fake_teacher, monkeypatch):
    task = make_project(tmp_path, "smart-home")
    cli.main(["train", str(tmp_path), *SMALL])
    before = project.best_run(task)
    type_in(
        monkeypatch,
        [
            "turn on the garage fan",
            "switch off the garage light",
            "",
            "2",
            "it should switch off the garage light",
            "",
            "",
            "",
        ],
    )
    cli.main(["fix", str(tmp_path), "--steps", "200", "--workers", "1"])
    cases = project.read_jsonl(task.path("data", "fails.jsonl"))
    assert [case["learned"] for case in cases] == [True, True]
    assert json.loads(cases[1]["output"])["actions"][0]["action"] == "off"
    pairs = project.read_jsonl(task.path("data", "pairs.jsonl"))
    assert sum(pair["tag"] == "fix" for pair in pairs) >= 10
    assert any("The user confirmed these answers" in prompt for prompt in fake_teacher)
    areas = json.loads(task.path("data", "areas.json").read_text())
    assert "garage switching" in [area["name"] for area in areas]
    probes = project.read_jsonl(task.path("data", "probes.jsonl"))
    assert any(probe["area"] == "garage switching" for probe in probes)
    after = json.loads((project.best_run(task) / "eval.json").read_text())
    old = json.loads((before / "eval.json").read_text())
    assert after["run"] != old["run"]
    assert after["fails"]["total"] == 2
    assert after["fails"]["right"] > old["fails"]["right"]
    assert after["areas"]["garage devices"] > old["areas"]["garage devices"]
    project.append_jsonl(task.path("data", "pairs.jsonl"), [{**cases[0], "tag": "data"}])
    assert cases[0]["input"] not in {pair["input"] for pair in prepare.usable_pairs(task)}


def test_similar_pairs_share_the_most_words():
    pairs = [{"input": "change channel to 5"}, {"input": "open netflix"}, {"input": "channel 7"}]
    found = gaps.similar([{"input": "change the channel to 102"}], pairs, 2)
    assert found == [pairs[0], pairs[2]]


def test_train_checks_the_key_before_asking_anything(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("C38_TEACHER_BASE_URL", raising=False)
    type_in(monkeypatch, ["a model"])
    with pytest.raises(SystemExit, match="fill the line OPENROUTER_API_KEY= in .env"):
        cli.main(["train"])
    assert input() == "a model"


def test_the_panel_redraws_in_place_in_a_terminal(monkeypatch):
    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    screen = Terminal()
    monkeypatch.setattr("sys.stdout", screen)
    panel.start(panel.Panel("demo", ["design", "train"], 2.0, steps=300))
    panel.begin(2, None)
    print('{"step": 100, "loss": 1.5, "val": 0.5, "t": 1.0, "best": true}')
    print("almost there")
    panel.finish()
    frames = screen.getvalue().split("\x1b[J")
    assert frames[0].endswith("\x1b[4F")
    assert "stage 2/2 train" in frames[-1]
    assert "training  step 100 of 300, loss 1.500, best val loss 0.500" in frames[-1]
    assert frames[-1].rstrip().endswith("almost there")
    assert '{"step"' not in screen.getvalue()
