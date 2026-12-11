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
    if task.get("values"):
        text += "Allowed values (use no others):\n"
        text += "".join(f"- {key}: {' | '.join(v)}\n" for key, v in task["values"].items())
    if spec and spec.get("outputs"):
        text += "Valid outputs (use exactly this structure and these keys):\n"
        text += "".join(f"- {output}\n" for output in spec["outputs"])
    if spec and spec.get("rules"):
        text += "Rules every output must obey:\n" + "".join(f"- {r}\n" for r in spec["rules"])
    types = entity_types(task, spec or {})
    if types:
        text += "ENTITIES: list every value of these types that the input contains:\n"
        text += "".join(f"- {t['name']}: {t['description']}\n" for t in types)
    if task.get("examples"):
        text += "Inputs the user cares about:\n" + "".join(f"- {e}\n" for e in task["examples"])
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


def review(
    task: dict, spec: dict, pairs: list[dict], confirmed: list[dict] = ()
) -> tuple[str, str]:
    items = "\n".join(
        f"{i}. input: {json.dumps(p['input'], ensure_ascii=False)}\n"
        f"   output: {json.dumps(p['output'], ensure_ascii=False)}"
        for i, p in enumerate(pairs, 1)
    )
    known = "".join(
        f"- input: {json.dumps(c['input'], ensure_ascii=False)}\n"
        f"  output: {json.dumps(c['output'], ensure_ascii=False)}\n"
        for c in confirmed
    )
    if known:
        known = f"The user confirmed these answers; judge pairs like them the same way:\n{known}"
    user = f"""{task_block(task, spec)}{known}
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


def areas(task: dict, spec: dict, count: int) -> tuple[str, str]:
    edge_cases = "; ".join(spec.get("edge_cases", [])) or "(none listed)"
    user = f"""TEST AREAS. A tiny model will be trained for this task.

{task_block(task, spec)}
Edge cases: {edge_cases}

You are its QA engineer. List {count} test areas: kinds of input that real users send and that \
the model must get exactly right. Cover every single thing the task asks for, one area each \
(every kind of action, value and option, several requests in one input, errors and unsupported \
requests, ambiguity), then the edge cases, one or two areas each, and areas that combine \
several, because those are where small models break.

Return {{"areas": [{{"name": "at most 4 words", "description": "2 or 3 sentences: what inputs \
to write, what makes them tricky, what the output must look like, and two sample inputs"}}]}}"""
    return f"You are a meticulous QA engineer for tiny language models. {JSON_OBJECT}", user


def fails(task: dict, spec: dict, cases: list[dict], per: int) -> tuple[str, str]:
    listed = "\n".join(
        f"{i}. input: {json.dumps(case['input'], ensure_ascii=False)}\n"
        f"   model said: {json.dumps(case['got'], ensure_ascii=False)}\n"
        f"   right output: {json.dumps(case['output'], ensure_ascii=False)}"
        for i, case in enumerate(cases, 1)
    )
    user = f"""{task_block(task, spec)}
FAIL CASES. The trained model got these inputs wrong; the user confirmed each right output:
{listed}

For each numbered case return "rephrasings": {per} NEW pairs whose inputs mean exactly the \
same as the case, so the same output is right; vary the wording, word order, length and tone, \
and add the odd typo.
{pair_format(task, spec)}
Return [{{"i": 1, "rephrasings": [...]}}, ...], one per case."""
    return f"You write training data for a tiny language model. {JSON_ARRAY}", user


def gaps(task: dict, spec: dict, cases: list[dict], known: list[dict]) -> tuple[str, str]:
    listed = "\n".join(
        f"{i}. input: {json.dumps(case['input'], ensure_ascii=False)}\n"
        f"   model said: {json.dumps(case['got'], ensure_ascii=False)}\n"
        f"   right output: {json.dumps(case['output'], ensure_ascii=False)}"
        for i, case in enumerate(cases, 1)
    )
    areas = "; ".join(area["name"] for area in known) or "none yet"
    user = f"""{task_block(task, spec)}
GAPS. A tiny model trained on generated data got these inputs wrong:
{listed}

Its test areas so far: {areas}.
Find the gaps in its training data that explain these failures: kinds of input it has seen too \
rarely, worded too narrowly, or labelled inconsistently. Name each gap by the kind of input, not \
by one case, so that hundreds of varied new inputs fit it. One gap per cause, 1 to 6 gaps.

Return {{"gaps": [{{"name": "at most 4 words", "description": "2 or 3 sentences: what inputs \
to write, how widely their wording must vary, what the output must look like, and two sample \
inputs"}}]}}"""
    return f"You find what training data a tiny language model lacks. {JSON_OBJECT}", user


def correction(task: dict, spec: dict, text: str, got, said: str) -> tuple[str, str]:
    note = f"the user says: {said}\n" if said else ""
    user = f"""{task_block(task, spec)}
CORRECTION. A tiny model gave this output for this input; it may be wrong.
input: {json.dumps(text, ensure_ascii=False)}
model said: {json.dumps(got, ensure_ascii=False)}
{note}
Return {{"output": ...}} with the exactly right output for the input, following the user and \
the task."""
    return f"You write training data for a tiny language model. {JSON_OBJECT}", user


def interview_text(answers: dict) -> str:
    return "\n".join(f"{question}: {answer}" for question, answer in answers.items() if answer)


def follow_ups(answers: dict) -> tuple[str, str]:
    user = f"""FOLLOW-UP QUESTIONS. Someone wants a tiny on-device model. What they said so far:
{interview_text(answers)}

Write up to 4 short questions whose answers would most change the training data: allowed \
values, defaults, what an unsupported or unclear input should return. Ask nothing that is \
settled above. Return {{"questions": ["...", ...]}}"""
    return f"You help people specify tiny language models. {JSON_OBJECT}", user


def draft_task(answers: dict, previous: str = "", change: str = "") -> tuple[str, str]:
    revise = f"\nThe current draft:\n{previous}\nThe user asks for this change: {change}\n"
    user = f"""DRAFT TASK. Write the task for a tiny on-device model from this interview:
{interview_text(answers)}
{revise if change else ""}
Return one JSON object with these keys:
- "name": a short lower-case name with hyphens
- "kind": "generate" for JSON or text output, "decide" for a decision
- "description": 4 to 10 sentences a data writer can follow: the exact output format with every \
key and allowed value, the defaults, and what unsupported or unclear input returns
- "questions": decide only: [{{"id": "snake_case", "type": "yes_no" or "choice", \
"instructions": "...", "options": [...] for choice}}]
- "input_max": the longest input in characters, at most 300
- "output_max": generate only, the longest output in characters
- "values": JSON output only: for each key whose value comes from a fixed set, the COMPLETE \
list of allowed values. Cover everything real users of this kind of product ask for, not only \
what the interview mentions. Leave out keys with open values such as numbers or names; {{}} for \
plain text or decisions
- "examples": the example inputs from the interview"""
    return f"You help people specify tiny language models. {JSON_OBJECT}", user
