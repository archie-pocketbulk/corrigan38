"""An offline stand-in for the teacher: answers each kind of prompt from a tiny grammar."""

import json
import random
import re
from pathlib import Path

import httpx
import yaml

ROOMS = ["kitchen", "bedroom", "hall", "garage", "office", "bathroom"]
DEVICES = ["light", "fan", "heater", "radio", "blinds"]
OPENERS = ["", "hey ", "please ", "could you ", "ok ", "quick one, ", "right, ", "um "]
CLOSERS = ["", " please", " now", " thanks", " for me", " asap", " right away", " ok"]
TEAMS = {
    "billing": [
        "i was charged twice",
        "my invoice looks wrong",
        "please refund my payment",
        "the card payment failed",
    ],
    "technical": [
        "the app crashes on start",
        "sync stopped working",
        "the export button gives an error",
        "pages load very slowly",
    ],
    "account": [
        "i cannot reset my password",
        "please change my email address",
        "how do i delete my profile",
        "my username is wrong",
    ],
    "sales": [
        "do you offer a team plan",
        "can i get a quote for 50 seats",
        "is there a discount for schools",
        "i want to upgrade to pro",
    ],
    "other": [
        "what is your office address",
        "love the product",
        "who founded the company",
        "are you hiring",
    ],
}
PRODUCTS = ["Pro plan", "Sync app", "Desk", "mobile app"]
URGENT = [
    " and we lost money",
    " and the whole site is down",
    " this is a security problem",
    " i am furious",
]
SPEC = {
    "summary": "short, regular data",
    "writers": [
        {"name": f"writer {i}", "brief": "Write short, varied inputs for this task.", "weight": 2}
        for i in range(3)
    ],
    "categories": [{"name": "plain", "description": "ordinary inputs of every kind", "weight": 3}],
    "styles": ["terse", "polite", "sloppy"],
    "edge_cases": ["very short input"],
    "rules": ["answer in the exact format"],
    "banned": ["^Sure", "actions"],
}
SMART_HOME = {
    "outputs": [
        '{"actions":[{"target":"light","room":"kitchen","action":"on"}]}',
        '{"actions":[{"target":"fan","room":"hall","action":"set","value":"3"}]}',
        '{"actions":[],"error":"unsupported"}',
    ],
    "entities": [
        {"name": "DEVICE", "description": "a device in the house"},
        {"name": "ROOM", "description": "a room of the house"},
    ],
}


DRAFT = {
    "name": "Smart Home",
    "kind": "generate",
    "description": yaml.safe_load(
        (Path(__file__).parents[1] / "examples/smart-home/task.yaml").read_text()
    )["description"],
    "input_max": 120,
    "output_max": 200,
    "examples": ["turn on the kitchen light"],
}
AREAS = [{"name": "garage devices", "description": "Commands for devices in the garage."}] + [
    {"name": f"area {i}", "description": "Ordinary commands of one kind."} for i in range(1, 15)
]


def command(rng: random.Random, room: str = "", device: str = "", action: str = "") -> dict:
    room, device = room or rng.choice(ROOMS), device or rng.choice(DEVICES)
    action = action or rng.choice(["on", "off"])
    action_ = {"target": device, "room": room, "action": action}
    text = rng.choice(
        [
            f"turn {action} the {room} {device}",
            f"{room} {device} {action}",
            f"switch {action} the {device} in the {room}",
        ]
    )
    if rng.random() < 0.3:
        value = str(rng.randint(1, 30))
        text = f"set the {room} {device} to {value}"
        action_ = {**action_, "action": "set", "value": value}
    text = rng.choice(OPENERS) + text + rng.choice(CLOSERS)
    found = [{"text": room, "type": "ROOM"}, {"text": device, "type": "DEVICE"}]
    return {"input": text, "output": json.dumps({"actions": [action_]}), "entities": found}


def ticket(rng: random.Random) -> dict:
    team = rng.choice(list(TEAMS))
    urgent = rng.random() < 0.3
    product = rng.choice(PRODUCTS) if rng.random() < 0.5 else ""
    text = (
        rng.choice(OPENERS) + rng.choice(TEAMS[team]) + (f" on the {product}" if product else "")
    )
    text += (rng.choice(URGENT) if urgent else "") + rng.choice(CLOSERS)
    found = [{"text": product, "type": "PRODUCT"}] if product else []
    output = {"team": team, "urgent": "yes" if urgent else "no"}
    return {"input": text, "output": output, "entities": found}


def with_mistake(pair: dict, rng: random.Random) -> dict:
    if rng.random() < 0.05:
        pair["entities"] = [*pair["entities"], {"text": "toaster", "type": "DEVICE"}]
    return pair


def label(text: str) -> dict:
    team = next(t for t, phrases in TEAMS.items() if any(p in text for p in phrases))
    return {"team": team, "urgent": "yes" if any(u in text for u in URGENT) else "no"}


def numbered(prompt: str, prefix: str) -> list[tuple[int, str]]:
    found = re.findall(rf"^(\d+)\. {prefix}(\".*\")$", prompt, re.M)
    return [(int(i), json.loads(text)) for i, text in found]


def right_output(text: str) -> dict:
    room = next(room for room in ROOMS if room in text)
    device = next(device for device in DEVICES if device in text)
    action = "off" if " off" in text else "on"
    return {"actions": [{"target": device, "room": room, "action": action}]}


def fail_case(text: str, rng: random.Random) -> dict:
    """Rephrasings of a smart-home input and pairs like it."""
    action = right_output(text)["actions"][0]
    same = [command(rng, action["room"], action["target"], action["action"]) for _ in range(10)]
    same = [p for p in same if "set the" not in p["input"]]
    return {"rephrasings": same, "pairs": [command(rng, action["room"]) for _ in range(5)]}


def interview(prompt: str) -> str:
    if "FOLLOW-UP QUESTIONS" in prompt:
        questions = ["Which rooms should it know?", "What should it return for chit-chat?"]
        return json.dumps({"questions": questions})
    changed = "The user asks for this change" in prompt
    return json.dumps({**DRAFT, "input_max": 100 if changed else 120})


def reply_to(prompt: str, rng: random.Random) -> str:
    decide = "answers every question" in prompt
    if "FOLLOW-UP QUESTIONS" in prompt or "DRAFT TASK" in prompt:
        return interview(prompt)
    if "TEST AREAS" in prompt:
        return json.dumps({"areas": AREAS})
    if "GAPS." in prompt:
        gap = {
            "name": "garage switching",
            "description": "Garage devices on and off, worded many ways.",
        }
        return json.dumps({"gaps": [gap]})
    if "CORRECTION" in prompt:
        text = json.loads(re.search(r'^input: (".*")$', prompt, re.M).group(1))
        return json.dumps({"output": right_output(text)})
    if "FAIL CASES" in prompt:
        cases = numbered(prompt, "input: ")
        return json.dumps([{"i": i, **fail_case(text, rng)} for i, text in cases])
    if "Design the generator" in prompt:
        return json.dumps(SPEC if decide else {**SPEC, **SMART_HOME})
    if "=== This batch ===" in prompt:
        count = int(re.search(r"Write (\d+) DIFFERENT", prompt).group(1))
        room = "garage" if "Brief: garage devices" in prompt else ""
        write = ticket if decide else lambda rng: command(rng, room)
        return json.dumps([with_mistake(write(rng), rng) for _ in range(count)])
    if "For each numbered pair" in prompt:
        items = numbered(prompt, "input: ")
        return json.dumps([{"i": i, "ok": "garage" not in text} for i, text in items])
    if "Answer every question" in prompt:
        return json.dumps([{"i": i, **label(text)} for i, text in numbered(prompt, "")])
    example = ticket(rng) if decide else command(rng)
    return json.dumps(
        {
            "diagnosis": "The model mixes up similar inputs.",
            "focus": "More variety.",
            "examples": [example],
        }
    )


def handler(calls: list):
    rng = random.Random(0)

    def handle(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["messages"][1]["content"]
        calls.append(prompt)
        usage = {"prompt_tokens": 1000, "completion_tokens": 500, "cost": 0.001}
        body = {"choices": [{"message": {"content": reply_to(prompt, rng)}}], "usage": usage}
        return httpx.Response(200, json=body)

    return handle
