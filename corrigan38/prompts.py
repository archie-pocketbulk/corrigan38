"""Every prompt the teacher sees."""

import json

from .entities import entity_types

JSON_OBJECT = "You answer with one JSON object and nothing else."
JSON_ARRAY = "You answer with a JSON array and nothing else: no commentary, no code fences."


def output_format(task: dict) -> str:
    if task["kind"] == "generate":
        return f"OUTPUT: a string of at most {task['output_max']} characters."
    lines = ["OUTPUT: a JSON object that answers every question, using only its options:"]
    for q in task["questions"]:
        lines.append(f'- "{q["id"]}" ({" | ".join(q["options"])}): {q["instructions"]}')
    return "\n".join(lines)


def task_block(task: dict, spec: dict | None = None) -> str:
    text = f"TASK: {task['name']}\n{task['description'].strip()}\n"
    text += f"INPUT: at most {task['input_max']} characters.\n{output_format(task)}\n"
    if spec and spec.get("outputs"):
        text += "Valid outputs (use exactly this structure and these keys):\n"
        text += "".join(f"- {output}\n" for output in spec["outputs"])
    if spec and spec.get("rules"):
        text += "Rules every output must obey:\n" + "".join(f"- {r}\n" for r in spec["rules"])
    types = entity_types(task, spec or {})
    if types:
        text += "ENTITIES: list every value of these types that the input contains:\n"
        text += "".join(f"- {t['name']}: {t['description']}\n" for t in types)
    return text


def pair_format(task: dict, spec: dict) -> str:
    output = "a string" if task["kind"] == "generate" else "an object with one answer per question"
    if not entity_types(task, spec):
        return f'Each pair is {{"input": "...", "output": ...}} where the output is {output}.'
    return (
        f'Each pair is {{"input": "...", "output": ..., "entities": [{{"text": "...", "type": '
        f'"..."}}]}} where the output is {output} and each entity text is copied exactly from '
        "the input."
    )


def design(task: dict) -> tuple[str, str]:
    generate = task["kind"] == "generate"
    keys = [
        '"summary": one sentence on what good data for this task looks like',
        '"writers": 8 to 14 writer briefs, each {"name", "brief", "weight" 1-5}',
        '"categories": 6 to 12 kinds of input real users send, each {"name", "description", '
        '"weight" 1-5}, rare but important ones included',
        '"styles": 6 to 10 ways an input can be phrased (terse, polite, rambling, slang, ...)',
        '"edge_cases": 10 to 18 tricky inputs and what the output must do about them',
        '"rules": hard rules every output must obey (exact format, length, never ...)',
        '"banned": Python regular expressions that must never match an output, such as '
        '"^\\\\s*(Sure|Certainly)"',
    ]
    if generate:
        keys.insert(
            1,
            '"outputs": 8 to 14 valid outputs as strings, one per kind of case, in '
            "the exact final format; when the output is JSON, every key that may ever "
            "appear must appear in at least one of them",
        )
        keys.append(
            '"slots": placeholders for words that vary between examples and are copied '
            'into the output: {"name": "ROOM", "kind": "list", "values": [{"canonical": '
            '"kitchen", "forms": ["kitchen", "kitchens"]}]} with 20 or more values, or '
            '{"name": "NUMBER", "kind": "number"}; at most 5, or [] when none fit'
        )
    user = f"""A tiny model (about 200 thousand parameters, on a microcontroller) will learn this \
task from thousands of example pairs that another LLM writes.

{task_block(task)}
Design the generator. Return one JSON object with these keys:
{chr(10).join("- " + key for key in keys)}

Each writer brief is a complete instruction of 4 to 8 sentences, sent on its own to an LLM that \
writes example pairs. Make the briefs differ strongly: who is writing, in what situation, how \
long and how careful the input is, and how hard the case is. Name no concrete numbers, times or \
people in the briefs: each batch gets its own values. Keep outputs short and regular, because a \
tiny model learns consistent patterns far better than creative ones."""
    return f"You design training-data generators for tiny language models. {JSON_OBJECT}", user


def batch(task: dict, spec: dict, plan: dict) -> tuple[str, str]:
    lines = [
        task_block(task, spec),
        pair_format(task, spec),
        f"Keep inputs under {int(task['input_max'] * 0.8)} characters; longer ones are dropped.",
        "Every input must differ from the others in wording and content: vary the verb, the word "
        "order, the opening, the length and the tone. Never just swap a value.",
        "The output must be exactly right for its input; check each one before moving on.",
        "",
        f"=== This batch ===\nWrite {plan['n']} DIFFERENT example pairs.",
        f"Brief: {plan['writer']}",
        f"Topic: {plan['category']}",
        f"Phrase the inputs in a mix of these styles: {'; '.join(plan['styles'])}.",
        plan["situation"],
        f"Use these concrete values where they fit, and invent no others like them: "
        f"{', '.join(plan['values'])}.",
    ]
    if plan.get("focus"):
        lines.append(f"Special attention: {plan['focus']}")
    if plan["avoid"]:
        lines.append("Inputs we already have (write NEW ones, clearly different):")
        lines += [f"- {text}" for text in plan["avoid"]]
    if plan["shots"]:
        lines.append("Examples of the exact format (do not copy them):")
        lines += [json.dumps(pair, ensure_ascii=False) for pair in plan["shots"]]
    lines.append(f"Return only the JSON array of {plan['n']} objects.")
    return f"You write training data for a tiny language model. {JSON_ARRAY}", "\n".join(lines)


def review(task: dict, spec: dict, pairs: list[dict]) -> tuple[str, str]:
    items = "\n".join(
        f"{i}. input: {json.dumps(p['input'], ensure_ascii=False)}\n"
        f"   output: {json.dumps(p['output'], ensure_ascii=False)}"
        for i, p in enumerate(pairs, 1)
    )
    user = f"""{task_block(task, spec)}
For each numbered pair, decide whether the output is exactly right for its input under the task \
and the rules: every part handled, nothing invented, the exact format.

{items}

Return [{{"i": 1, "ok": true}}, ...] with one object per pair."""
    return f"You check training data for a tiny language model. {JSON_ARRAY}", user


def label(task: dict, spec: dict, inputs: list[str]) -> tuple[str, str]:
    items = "\n".join(
        f"{i}. {json.dumps(text, ensure_ascii=False)}" for i, text in enumerate(inputs, 1)
    )
    answer = ", ".join(f'"{q["id"]}": "..."' for q in task["questions"])
    user = f"""{task_block(task, spec)}
Answer every question for each numbered input.

{items}

Return [{{"i": 1, {answer}}}, ...] with one object per input."""
    return f"You label data for a decision model. {JSON_ARRAY}", user


def fix(task: dict, spec: dict, misses: list[dict], note: str) -> tuple[str, str]:
    listed = "\n".join(
        f"{i}. input: {json.dumps(m['input'], ensure_ascii=False)}\n"
        f"   model said: {json.dumps(m['got'], ensure_ascii=False)}\n"
        f"   should be: {json.dumps(m['expected'], ensure_ascii=False)}"
        for i, m in enumerate(misses[:24], 1)
    )
    author = f"The author says about the trained model: {json.dumps(note)}\n\n" if note else ""
    user = f"""{task_block(task, spec)}
{author}The trained tiny model got these held-out inputs wrong:
{listed}

Work out why a tiny model failed (missing coverage, inconsistent outputs, a confusing rule) and \
return JSON with these keys:
- "diagnosis": 2 to 4 sentences
- "focus": one paragraph of instructions for the data writers, aimed at these failures
- "examples": up to 12 correct pairs that cover the failures. {pair_format(task, spec)}"""
    return f"You improve training data for tiny language models. {JSON_OBJECT}", user
