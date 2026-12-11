"""`corrigan38 fix`: paste inputs the model gets wrong; the planner answers them and you check the
answers. Then it learns: the training pairs most like them are re-checked, the gaps they show
become test areas with new pairs, and the model trains on. Fail cases stay a regression set in
eval and are never trained on."""

import json

import yaml

from . import gaps, panel, pipeline, prompts, rounds, runner
from .check import check
from .filters import extract_json, make_filter, off_list
from .llm import Meter, parallel, teacher
from .prepare import prepare
from .project import Project, append_jsonl, best_run, read_jsonl
from .wizard import ask, ask_lines, dump

STAGES = ["similar pairs", "gaps", "new pairs", "check", "prepare", "train", "eval"]


def valid(project: Project, text: str, output) -> object | None:
    """The output in canonical form if it is a valid answer to the input, else None."""
    pair = {"input": text, "output": output, "entities": []}
    return None if make_filter(project.task, project.spec(), []).admit(pair) else pair["output"]


def allow(project: Project, extra: dict[str, set[str]]) -> None:
    """Adds the values to the task's allowed values, in task.yaml too, if the user agrees."""
    listed = "; ".join(f"{key}: {', '.join(sorted(more))}" for key, more in extra.items())
    print(f"  this answer needs values the task does not allow yet: {listed}")
    if ask("  Add them to the task? [Y/n]: ").lower() in ("n", "no"):
        return
    for key, more in extra.items():
        project.task["values"][key] += sorted(more)
    path = project.path("task.yaml")
    path.write_text(dump({**yaml.safe_load(path.read_text()), "values": project.task["values"]}))


def accepted(project: Project, text: str, output) -> object | None:
    """The output in canonical form if it is valid, once the user has ruled on new values."""
    try:
        parsed = json.loads(output) if isinstance(output, str) else output
    except json.JSONDecodeError:
        parsed = None
    extra = off_list(parsed, project.task["values"]) if project.task["kind"] == "generate" else {}
    if extra:
        allow(project, extra)
    return valid(project, text, output) if output is not None else None


def typed_answers(said: str) -> dict:
    try:
        given = json.loads(said)
    except json.JSONDecodeError:
        given = dict(part.split(":", 1) for part in said.split(",") if ":" in part)
    if not isinstance(given, dict):
        return {}
    return {str(key).strip(): str(value).strip() for key, value in given.items()}


def typed(project: Project, text: str, got, said: str) -> object | None:
    """The answer, if the user typed one rather than saying what is wrong."""
    if project.task["kind"] == "decide":
        answers = typed_answers(said)
        return valid(project, text, {**got, **answers}) if answers else None
    try:
        json.loads(said)
    except json.JSONDecodeError:
        return None
    return accepted(project, text, said)


def proposed(project: Project, chat, text: str, got, said: str = "") -> object | None:
    """The teacher's answer, or None when its reply has none."""
    reply = chat(*prompts.correction(project.task, project.spec(), text, got, said), 0.2)
    try:
        answer = extract_json(reply)
    except ValueError:
        return None
    return answer.get("output") if isinstance(answer, dict) else None


def correct(project: Project, chat, text: str, got) -> object | None:
    """The right answer, typed by the user or worked out by the teacher from what they say."""
    said = ask("  What should it say? Type it, or say what is wrong (enter drops this input): ")
    while said:
        output = typed(project, text, got, said)
        if output is not None:
            return output
        output = accepted(project, text, proposed(project, chat, text, got, said))
        if output is None:
            print("  the teacher could not work out a valid answer from that")
        else:
            print(f"  so it should say: {output}")
            if ask("  Right? [Y/n]: ").lower() not in ("n", "no"):
                return output
        more = ask("  Say more, or press enter to drop this input: ")
        said = f"{said}. {more}" if more else ""
    return None


def show(cases: list[dict]) -> None:
    for number, case in enumerate(cases, 1):
        right = case["output"] if case["output"] is not None else "(no valid answer yet)"
        print(f"  {number}. {case['input']}\n     model: {case['got']}\n     right: {right}")


def review(project: Project, chat, cases: list[dict]) -> list[dict]:
    """The cases once the user accepts their answers; a case they drop is left out."""
    while cases:
        show(cases)
        choice = ask("Press enter to accept these, or type a number to change that answer:\n> ")
        if not choice:
            break
        if not choice.isdigit() or not 1 <= int(choice) <= len(cases):
            print(f"type a number from 1 to {len(cases)}, or press enter")
            continue
        case = cases[int(choice) - 1]
        case["output"] = correct(project, chat, case["input"], case["got"])
        cases = [other for other in cases if other is not case or case["output"] is not None]
    return [case for case in cases if case["output"] is not None]


def answer_of(model: runner.Runner, text: str):
    if model.task["kind"] == "decide":
        return {qid: runner.top(probs) for qid, probs in runner.decide_all(model, text).items()}
    return runner.generate_text(model, text)


def agrees(got, right) -> bool:
    return got == right if isinstance(right, dict) else rounds.same_output(got, right)


def session(project: Project, meter: Meter, workers: int) -> None:
    """Fail cases from the inputs the user pastes, saved once they accept the answers."""
    texts = ask_lines("Paste or type inputs it gets wrong, one per line (an empty line ends):")
    texts = list(dict.fromkeys(texts))
    if not texts:
        return
    model = runner.load(project, best_run(project))
    chat = teacher(project, meter, planner=True).chat
    got = {text: answer_of(model, text) for text in texts}
    answers: dict = {}
    print(f"the teacher is answering {len(texts)} inputs")

    def work(text: str) -> object | None:
        return proposed(project, chat, text, got[text])

    parallel(iter(texts), work, workers, meter, answers.__setitem__)
    cases = []
    for text in texts:
        right = accepted(project, text, answers.get(text))
        if right is None or not agrees(got[text], right):
            cases.append({"input": text, "got": got[text], "output": right})
    if len(cases) < len(texts):
        print(f"the model already gets {len(texts) - len(cases)} of them right")
    append_jsonl(project.path("data", "fails.jsonl"), review(project, chat, cases))


def learn(project: Project, changes: dict, meter: Meter, cases: list[dict]) -> None:
    steps, max_min = changes.get("steps", 0), changes.get("max_min", 0)
    gpu = changes.get("gpu") or pipeline.load_state(project, {})["gpu"]
    workers = changes.get("workers", 16)
    rounds.evaluate(project, best_run(project))
    panel.start(panel.Panel(project.task["name"], STAGES, meter.max_cost))
    try:
        panel.begin(1, meter)
        gaps.recheck(project, cases, meter, workers)
        panel.begin(2, meter)
        found = gaps.find_gaps(project, cases, meter, workers)
        panel.begin(3, meter)
        gaps.rephrase(project, meter, workers)
        gaps.fill_gaps(project, found, meter, workers)
        panel.begin(4, meter)
        check(project, workers, meter)
        panel.begin(5, meter)
        prepare(project, keep=True)
        panel.begin(6, meter)
        rounds.train_stage(project, meter, steps, best_run(project) / "ckpt.pt", gpu, max_min)
        panel.begin(7, meter)
        panel.note(areas=rounds.evaluate(project)["areas"])
    finally:
        panel.finish()
    report = json.loads((best_run(project) / "eval.json").read_text())
    fails = report["fails"]
    print(f"\nThe best round is run {report['run']}: {report['score']:.1%} right on everything")
    print(f"tested, {fails['right']} of {fails['total']} fail cases right. Export and run use it.")


def fix(project: Project, changes: dict) -> None:
    meter = Meter("fix", changes.get("limit", 1.0))
    session(project, meter, changes.get("workers", 16))
    cases = read_jsonl(project.path("data", "fails.jsonl"))
    todo = [case for case in cases if not case.get("learned")]
    if not todo:
        print("no new fail cases")
        return
    if ask(f"Improve the model with {len(todo)} new fail cases now? [Y/n]: ") in ("n", "N", "no"):
        print("they are kept in data/fails.jsonl; run `corrigan38 fix` again to improve later")
        return
    learn(project, changes, meter, todo)
