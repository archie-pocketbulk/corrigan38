"""Scores and tables for corrigan38.bench: it reads the lines the board and bench.c print and
writes <target>.json, .csv and .md, then summary.md for every target measured so far."""

import csv
import json
import statistics
from pathlib import Path

from . import speech_report

BENCH = ["name", "audio_us", "front_us", "hear_us", "text_us", "tokens", "status"]
BENCH += ["heap_free", "heap_min", "heap_largest", "heard", "answer"]
INFO = ["workspace", "text_workspace", "speech_workspace", "steps", "longest_samples"]
INFO += ["hearing_bytes"]
TARGETS = {"python": "Python, Mac", "mac-c": "C, Mac", "esp32": "C, ESP32"}
LABELS = {
    "clips": "Clips",
    "audio_s": "Audio (s)",
    "too_long": "Too long for the workspace",
    "transcript_match": "Transcript same as Python",
    "action_match": "Action same as Python",
    "front_ms": "Front end, one pass (ms per clip)",
    "speech_beam_ms": "Speech model and search (ms per clip)",
    "text_ms": "Text routing (ms per clip)",
    "end_to_end_ms": "End to end (ms per clip)",
    "real_time_factor": "Real-time factor (time / audio)",
    "typed_ms": "Typed sample (ms)",
    "tokens_per_s": "Text model tokens/s",
    "wer": "Word error rate",
    "same_as_typed": "Action same as typed words",
    "right_action": "Right action, not []",
    "safe_no_action": "No action where one was wanted",
    "wrong_action": "Wrong action, not []",
    "false_triggers": "Of those, no action was wanted",
    "flash": "Flash used (bytes)",
    "flash_max": "Flash for the app (bytes)",
    "static_ram": "Static RAM (bytes)",
    "static_ram_max": "Static RAM limit reported (bytes)",
    "workspace": "Shared workspace (bytes)",
    "text_workspace": "Text model needs (bytes)",
    "speech_workspace": "Whole speech model needs (bytes)",
    "steps": "Speech steps in the workspace",
    "full_steps": "Speech steps of the whole model",
    "longest_s": "Longest clip it hears (s)",
    "full_longest_s": "Longest clip, whole workspace (s)",
    "hearing_bytes": "Search and front end, heap (bytes)",
    "heap_free_before": "Heap free before (bytes)",
    "heap_free_after": "Heap free after (bytes)",
    "heap_min": "Lowest heap free (bytes)",
    "heap_largest": "Largest free block after (bytes)",
}


def parse(lines: list[str]) -> dict:
    """The INFO, HEAP and BENCH lines of a run; anything else is the board's own messages."""
    out: dict = {"info": {}, "heap": {}, "rows": []}
    for line in lines:
        fields = line.rstrip("\r\n").split("\t")
        if fields[0] == "INFO" and len(fields) == len(INFO) + 1:
            out["info"] = dict(zip(INFO, map(int, fields[1:]), strict=True))
        elif fields[0] == "HEAP" and len(fields) == 5:
            out["heap"][fields[1]] = [int(value) for value in fields[2:]]
        elif fields[0] == "BENCH" and len(fields) == len(BENCH) + 1:
            row = dict(zip(BENCH, fields[1:], strict=True))
            texts = ("name", "heard", "answer")
            out["rows"].append({k: v if k in texts else int(v) for k, v in row.items()})
    return out


def timed(raw: dict) -> dict:
    """A C row in milliseconds. c38_hear runs the front end twice, so the speech model and the
    search take the rest of its time."""
    hear, front, text = raw["hear_us"] / 1000, raw["front_us"] / 1000, raw["text_us"] / 1000
    return {
        "heard": raw["heard"],
        "answer": raw["answer"],
        "status": raw["status"],
        "front_ms": round(front, 2),
        "speech_beam_ms": round(max(0.0, hear - 2 * front), 2),
        "text_ms": round(text, 2),
        "tokens": raw["tokens"],
        "end_to_end_ms": round(hear + text, 2),
        "heap_free": raw["heap_free"],
        "heap_min": raw["heap_min"],
        "heap_largest": raw["heap_largest"],
    }


def mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 1) if values else None


def score(rows: list[dict], parity: bool) -> dict:
    clips = [row for row in rows if row["kind"] == "clip"]
    heard = [row for row in clips if row["status"] == 0]
    actions = speech_report.summary(
        [{**row, "answer": row["answer"] or "[]", "ms": row["end_to_end_ms"]} for row in clips]
    )
    audio = sum(row["seconds"] for row in heard)
    return {
        "clips": len(clips),
        "audio_s": round(sum(row["seconds"] for row in clips), 1),
        "too_long": sum(row["status"] == -1 for row in clips),
        "transcript_match": matched(heard, "heard", "python_heard") if parity else None,
        "action_match": matched(heard, "answer", "python_answer") if parity else None,
        "front_ms": mean([row["front_ms"] for row in heard]),
        "speech_beam_ms": mean([row["speech_beam_ms"] for row in heard]),
        "text_ms": mean([row["text_ms"] for row in heard]),
        "end_to_end_ms": mean([row["end_to_end_ms"] for row in heard]),
        "real_time_factor": round(sum(row["end_to_end_ms"] for row in heard) / 1000 / audio, 2),
        "typed_ms": mean([row["text_ms"] for row in rows if row["kind"] == "typed"]),
        "tokens_per_s": speed(rows),
        "wer": actions["wer"],
        "same_as_typed": f"{actions['same']}/{len(clips)}",
        "right_action": actions["same_nonempty"],
        "safe_no_action": actions["missed"],
        "wrong_action": actions["wrong_nonempty"],
        "false_triggers": sum(row["typed"] == "[]" != (row["answer"] or "[]") for row in clips),
    }


def speed(rows: list[dict]) -> float | None:
    """Tokens per second over the answers the text model wrote, not those routed by rule."""
    model = [row for row in rows if row["tokens"]]
    if not model:
        return None
    return round(sum(row["tokens"] for row in model) * 1000 / sum(r["text_ms"] for r in model), 1)


def matched(rows: list[dict], key: str, reference: str) -> str:
    return f"{sum(row[key] == row[reference] for row in rows)}/{len(rows)}"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    shown = [
        ["—" if cell is None else str(cell).replace("|", "/") for cell in row] for row in rows
    ]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in shown])


def markdown(result: dict) -> str:
    meta, target = result["meta"], result["meta"]["target"]
    facts = {**result["summary"], **result["memory"]}
    columns = ["Clip", "s", "Heard", "Python heard", "Action", "Typed action", "Front"]
    columns += ["Speech+search", "Text", "End to end", "Status"]
    clips = [
        [r["name"], r["seconds"], r["heard"], r["python_heard"], r["answer"], r["typed"]]
        + [r["front_ms"], r["speech_beam_ms"], r["text_ms"], r["end_to_end_ms"], r["status"]]
        for r in result["rows"]
    ]
    changes = " with changes" if meta["dirty"] else ""
    return (
        f"# {TARGETS[target]}\n\nCommit {meta['commit']}{changes},"
        f" {meta['date']}, project {meta['project']} run {meta['run']}.\n\n"
        + table(["Measure", "Value"], [[LABELS[k], v] for k, v in facts.items()])
        + "\n\nTimes in ms.\n\n"
        + table(columns, clips)
        + "\n"
    )


def overview(out: Path) -> str:
    results = [
        json.loads(path.read_text()) for t in TARGETS if (path := out / f"{t}.json").exists()
    ]
    keys = [k for k in LABELS if any(k in {**r["summary"], **r["memory"]} for r in results)]
    header = ["Measure", *(TARGETS[r["meta"]["target"]] for r in results)]
    rows = [[LABELS[k], *({**r["summary"], **r["memory"]}.get(k) for r in results)] for k in keys]
    commits = ", ".join(f"{TARGETS[r['meta']['target']]} {r['meta']['commit']}" for r in results)
    return f"Measured at {commits}.\n\n{table(header, rows)}\n"


def write(out: Path, result: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    target = result["meta"]["target"]
    (out / f"{target}.json").write_text(json.dumps(result, indent=1) + "\n")
    with (out / f"{target}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result["rows"][0]))
        writer.writeheader()
        writer.writerows(result["rows"])
    (out / f"{target}.md").write_text(markdown(result))
    (out / "summary.md").write_text(overview(out))
    print(f"wrote {out / target}.json, .csv and .md, and {out / 'summary.md'}")
