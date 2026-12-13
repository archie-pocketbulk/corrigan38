"""Deterministic short commands for the tv-remote-actions schema, shared with c38_tv.h."""

import re

from .spoken_numbers import number_words

FRAGMENTS = "turn switch it the this that move please uh um is in to too set it's"
PREFIXES = ("volume", "set volume", "set the volume", "turn volume", "turn the volume")
LEVELS = {" ".join(number_words(n)): n for n in range(101)}
ACTIONS = {"volume_set", "volume_up", "volume_down", "search"}
# An isolated name or NATO letter can otherwise trigger a completely unrelated action.
DIRECT = "mute unmute guide info home menu settings search select back exit play pause stop record"
DIRECTIONS = "up down left right"
STANDALONE = (
    "on off louder quieter loud quiet lower raise blaring deafening muffled hush silence shush "
    "shh shhh previous next listings details find input inputs source av usb tv bluetooth "
    "component choose confirm enter ok okay quit close resume unpause rewind forward skip freeze "
    "captions subtitles subs cc language picture amazon netflix youtube prime disney apple "
    "iplayer itvx britbox hulu max paramount peacock discovery espn dazn crunchyroll tubi "
    "pluto freevee rakuten sling spotify plex twitch browser store"
)
PORTS = {"one": 1, "two": 2, "three": 3, "four": 4}
POWER_WORDS = "off shutdown standby sleep kill"
WAKE_WORDS = "on wake boot start power switch morning awake"
COMPLAINT = "it it's its is this that that's way so really too to uh um yo hey er err"
RECORD_WORDS = "record recording recordin tape capture dvr"
INPUT_WORDS = (
    "switch switching source input inputs select change go put get use set connect show "
    "swap turn to hdmi port display"
)
VOLUME_WORDS = (
    "volume sound loud louder loudest noisier quieter quiet quieten soft softer lower raise "
    "turn crank up down reduce increase decrease hear hearing audio mute max min low high boost "
    "blaring deaf deafening noisy noise talking speaking listen muffled shush silence voices "
    "dialogue bass treble level"
)
NUMBER_WORDS = " ".join(sorted(set(" ".join(LEVELS).split()) | {"thousand"}))


def standalone(task: dict | None) -> str:
    if task and task.get("tv_require_context") is True:
        return " ".join(w for w in STANDALONE.split() if w not in ("store", "off"))
    return STANDALONE


def supported(text: str, answer: str) -> bool:
    """Veto truncated output and guesses without a matching cue in the transcript."""
    if not answer.startswith("[") or not answer.endswith("]"):
        return False
    words = {w.lower() for w in re.findall("[A-Za-z0-9]+", text)}
    if '"action":"power_on"' in answer and words.isdisjoint(WAKE_WORDS.split()):
        return False
    if '"action":"channel_set"' in answer and words.isdisjoint(NUMBER_WORDS.split()):
        if not re.search("[0-9]", text):
            return False
    if '"action":"power_off"' in answer and words.isdisjoint(POWER_WORDS.split()):
        if "down" not in words or words.isdisjoint(("power", "shut")):
            return False
    if '"action":"record"' in answer and words.isdisjoint(RECORD_WORDS.split()):
        return False
    if '"input":"component"' in answer and "component" not in words:
        return False
    # A bare source plus on/off can be a power request. Require a source selection cue.
    if '"action":"switch_input"' in answer and answer.count('"action":') == 1:
        if words & {"on", "off"} and words.isdisjoint(INPUT_WORDS.split()):
            return False
    if '"action":"volume_' in answer and words.isdisjoint(VOLUME_WORDS.split()):
        if "set" not in words or '"action":"volume_set"' not in answer:
            return False
    if '"action":"volume_set"' in answer:
        levels = re.findall(r'"level":(0|[1-9][0-9]?|100)\}', answer)
        if len(levels) != answer.count('"action":"volume_set"') or len(levels) != answer.count(
            '"level":'
        ):
            return False
        if words.isdisjoint(NUMBER_WORDS.split()) and not set(levels) <= words:
            return False
    return True


def enabled(task: dict) -> bool:
    return (
        task.get("name") == "tv-remote-actions"
        and task["kind"] == "generate"
        and ACTIONS <= set(task.get("values", {}).get("action", []))
    )


def volume(value: str) -> str | None:
    if value.startswith(("to ", "at ")):
        value = value[3:]
    if value.endswith(" please"):
        value = value[:-7]
    level = LEVELS.get(value)
    if re.fullmatch(r"[0-9]{1,3}", value):
        level = int(value)
    if level is not None and level <= 100:
        return f'[{{"action":"volume_set","level":{level}}}]'
    if value in ("", "to", "at", "then") or re.fullmatch(r"[-+0-9. ]+", value):
        return "[]"
    if all(word in LEVELS or word in ("hundred", "thousand") for word in value.split()):
        return "[]"
    return None


def short(line: str, task: dict | None = None) -> str | None:
    if line in DIRECT.split():
        return f'[{{"action":"{line}"}}]'
    if line in DIRECTIONS.split():
        return f'[{{"action":"nav_{line}","count":1}}]'
    if re.fullmatch("[a-z']+", line) and line not in standalone(task).split():
        return "[]"
    return None


def hdmi(value: str) -> str | None:
    value = value.removesuffix(" please")
    if " " in value:
        return None
    port = int(value) if re.fullmatch("[1-4]", value) else PORTS.get(value)
    if port:
        return f'[{{"action":"switch_input","input":"hdmi{port}"}}]'
    return "[]"


def relative_volume(line: str) -> str | None:
    bare = line.removesuffix(" please")
    step = re.fullmatch(r"(up|down) (?:a |the |to |\1 )?bit", bare)
    if step:
        return f'[{{"action":"volume_{step[1]}","count":1}}]'
    words = bare.split()
    if len(words) >= 2 and words[-1] == "loud" and words[-2] in ("to", "too"):
        if all(word in COMPLAINT.split() for word in words[:-1]):
            if words[-2] == "too" or "it" in words or "it's" in words:
                return '[{"action":"volume_down","count":1}]'
    return None


def route(text: str, task: dict | None = None) -> str | None:
    """Return None for the model to handle, [] to abstain."""
    if len(text.encode()) >= 128 or not text.isascii():
        return None
    line = " ".join(re.split(r"[ \t\r\n\v\f]+", text.strip(" \t\r\n\v\f"))).lower()
    line = line.rstrip(" !?.,")
    # A decoder may split an impossible port into two otherwise valid numbers.
    if re.search(r"(?:^| )(?:hdmi|h d m i) (?:[05-9]|[1-4] ?[0-9])", line):
        return "[]"
    match = re.fullmatch(r"(?:switch to )?(?:hdmi|h d m i)(?: (.*))?", line)
    if match:
        return hdmi(match[1] or "")
    if line and " " not in line:
        return short(line, task)
    if line in ("open the", "turn it a", "turn the bit", "turn it out", "can you turn it out"):
        return "[]"
    if answer := relative_volume(line):
        return answer
    if re.fullmatch("search [a-z]{2,32}", line):
        query = line[7:]
        if query not in ("for", "please", "now"):
            return f'[{{"action":"search","query":"{query}"}}]'
    for prefix in PREFIXES:
        if line == prefix or line.startswith(prefix + " "):
            return volume(line[len(prefix) + 1 :])
    words = line.split(" ")
    if line != "tv" and all(w in (*FRAGMENTS.split(), "tv", "") for w in words):
        return "[]"
    return None
