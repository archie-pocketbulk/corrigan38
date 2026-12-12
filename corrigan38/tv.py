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
    if value in ("", "to", "at") or re.fullmatch(r"[-+0-9. ]+", value):
        return "[]"
    if all(word in LEVELS or word in ("hundred", "thousand") for word in value.split()):
        return "[]"
    return None


def short(line: str) -> str | None:
    if line in DIRECT.split():
        return f'[{{"action":"{line}"}}]'
    if line in DIRECTIONS.split():
        return f'[{{"action":"nav_{line}","count":1}}]'
    if re.fullmatch("[a-z']+", line) and line not in STANDALONE.split():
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


def route(text: str) -> str | None:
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
        return short(line)
    if line in ("up a bit", "down a bit"):
        return f'[{{"action":"volume_{line.split()[0]}","count":1}}]'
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
