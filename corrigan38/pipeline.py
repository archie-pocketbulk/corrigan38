"""The guided build: every stage in order on one panel, within one spend limit. It keeps its
state in build.json, so `corrigan38 train <project>` continues where it stopped."""

import json

from . import panel, rounds
from .areas import areas
from .check import check
from .design import design
from .generate import generate
from .llm import Meter
from .prepare import prepare
from .project import Project, best_run, latest_run, write_json

STAGES = ["design", "areas", "generate", "check", "prepare", "train", "eval", "improve"]
SHARES = {"design": 0.08, "areas": 0.1, "generate": 0.45, "check": 0.2, "improve": 0.17}
POD_SHARES = {**SHARES, "generate": 0.35, "check": 0.15, "train": 0.15}
RESERVE = 0.02
GOOD_ENOUGH = 0.95
DEFAULTS = {
    "limit": 2.0,
    "gpu": "local",
    "pairs": 20000,
    "steps": 0,
    "max_min": 0,
    "workers": 16,
    "spent": 0.0,
    "calls": 0,
}


def load_state(project: Project, changes: dict) -> dict:
    path = project.path("build.json")
    saved = json.loads(path.read_text()) if path.exists() else {}
    if "pod" in saved:
        saved["gpu"] = "runpod" if saved.pop("pod") else "local"
    return {**DEFAULTS, "done": [], **saved, **changes}


def budget(state: dict, stage: str) -> float:
    """A stage's share of what is left, so money one stage saves goes to the later ones. A small
    reserve covers the last call of a stage costing more than the average."""
    shares = SHARES if state["gpu"] == "local" else POD_SHARES
    later = sum(shares.get(name, 0) for name in STAGES[STAGES.index(stage) :])
    left = state["limit"] * (1 - RESERVE) - state["spent"]
    return max(left * shares.get(stage, 0) / later, 0) if later else 0


def improve_once(project: Project, meter: Meter, state: dict) -> None:
    report = json.loads((latest_run(project) / "eval.json").read_text())
    if report["score"] >= GOOD_ENOUGH:
        print(f"{report['score']:.1%} right on everything tested: no improve round needed")
        return
    pairs = max(state["pairs"] // 5, 50)
    rounds.improve(project, pairs, state["workers"], meter, "", *settings(state))
    panel.note(areas=json.loads((best_run(project) / "eval.json").read_text())["areas"])


def settings(state: dict) -> tuple[int, str, float]:
    return state["steps"], state["gpu"], state["max_min"]


def run_stage(project: Project, stage: str, meter: Meter, state: dict) -> None:
    workers = state["workers"]
    if stage == "design":
        design(project, meter)
    elif stage == "areas":
        areas(project, meter, workers)
    elif stage == "generate":
        generate(project, state["pairs"], workers, meter)
    elif stage == "check":
        check(project, workers, meter)
    elif stage == "prepare":
        prepare(project)
    elif stage == "train":
        steps, gpu, max_min = settings(state)
        rounds.train_stage(project, meter, steps, None, gpu, max_min)
    elif stage == "eval":
        panel.note(areas=rounds.evaluate(project)["areas"])
    else:
        improve_once(project, meter, state)


def build(project: Project, changes: dict) -> None:
    state = load_state(project, changes)
    write_json(project.path("build.json"), state)
    if all(stage in state["done"] for stage in STAGES):
        print(f"{project.dir} is already built and nothing has changed")
        summary(project, state)
        return
    board = panel.Panel(project.task["name"], STAGES, state["limit"])
    board.spent, board.calls = state["spent"], state["calls"]
    panel.start(board)
    try:
        for index, stage in enumerate(STAGES, 1):
            if stage in state["done"]:
                continue
            meter = Meter(stage, budget(state, stage))
            panel.begin(index, meter)
            try:
                run_stage(project, stage, meter, state)
                state["done"].append(stage)
            finally:
                state["spent"] += meter.cost
                state["calls"] += meter.calls
                panel.end_stage()
                write_json(project.path("build.json"), state)
    finally:
        panel.finish()
    summary(project, state)


def summary(project: Project, state: dict) -> None:
    run = best_run(project)
    report = json.loads((run / "eval.json").read_text())
    where = project.dir
    print(f"\nDone. The best model is run {run.name} in {where}.")
    print(f"  {report['accuracy']:.1%} right on {report['held_out']} held-out inputs")
    print(f"  {report['score']:.1%} right on everything tested, test areas included")
    if report["fails"]["total"]:
        print(f"  {report['fails']['right']} of {report['fails']['total']} fail cases right")
    print(f"  ${state['spent']:.2f} of ${state['limit']:.2f} spent in {state['calls']} calls")
    print("Next:")
    print(f'  uv run corrigan38 run {where} "an input"   try it on this computer')
    print(f"  uv run corrigan38 fix {where}              mark wrong answers, then improve")
    print(f"  uv run corrigan38 export {where}           C headers and an Arduino sketch")
