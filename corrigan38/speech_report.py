"""Compare speech snapshots on labelled local WAVs without training or contacting Modal."""

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np

from . import lexicon, project, runner, speech, speech_metrics


def full_scale(wav: Path) -> int:
    with wave.open(str(wav)) as source:
        raw = np.frombuffer(source.readframes(source.getnframes()), "<i2")
    return int(np.count_nonzero((raw == -32768) | (raw == 32767)))


def clips(task: project.Project, listener: speech.Listener, model=None) -> list[dict]:
    results = []
    for wav in sorted(task.path("recordings").glob("*.wav")):
        said = wav.with_suffix(".txt")
        if not said.exists():
            raise SystemExit(f"{said} is missing: write down the words {wav.name} says")
        label = speech.as_transcript(said.read_text())
        start = time.perf_counter()
        heard = speech.hear(listener, speech.read_wav(wav), speech.RATE)
        elapsed = time.perf_counter() - start
        expected = speech.spoken_words(label)
        row = {
            "clip": wav.stem,
            "reference": label,
            "heard": heard,
            "errors": lexicon.edits(expected, speech.spoken_words(heard)),
            "words": len(expected),
            "rail_samples": full_scale(wav),
            "ms": round(1000 * elapsed, 2),
        }
        if model:
            row["typed"] = runner.answer(model, label)
            row["answer"] = runner.answer(model, heard)
        results.append(row)
    return results


def summary(rows: list[dict]) -> dict:
    errors = sum(row["errors"] for row in rows)
    words = sum(row["words"] for row in rows)
    out = {
        "clips": len(rows),
        "speech_ms": round(sum(row["ms"] for row in rows), 2),
        "errors": errors,
        "words": words,
        "wer": round(errors / max(1, words), 4),
    }
    if rows and "typed" in rows[0]:
        out["same"] = sum(row["typed"] == row["answer"] for row in rows)
        out["same_nonempty"] = sum(row["typed"] == row["answer"] != "[]" for row in rows)
        out["missed"] = sum(row["typed"] != "[]" and row["answer"] == "[]" for row in rows)
        out["wrong_nonempty"] = sum(
            row["typed"] != row["answer"] and row["answer"] != "[]" for row in rows
        )
    return out


def compare(task: project.Project, folders: list[Path], run: Path | None) -> None:
    model = runner.load(task, run) if run else None
    if run:
        print(f"Text run {run.name}. Agreement with typed answers is a proxy for intent.")
    sets = []
    for folder in folders:
        listener = speech.load(folder / "model.bin", folder / "lexicon.json")
        rows = clips(task, listener, model)
        if not rows:
            raise SystemExit("no WAV files in recordings/")
        sets.append(rows)
        print(folder.name, json.dumps(summary(rows)))
    for versions in zip(*sets, strict=True):
        row = versions[-1]
        print(f"{row['clip']} ({row['rail_samples']} rail samples)  {row['reference']!r}")
        for folder, item in zip(folders, versions, strict=True):
            answer = item.get("answer", "")
            match = "same" if "typed" in item and answer == item["typed"] else ""
            print(f"  {folder.name}  {item['heard']!r}  {item['errors']} edits  {answer} {match}")
        if model and row["typed"] != row["answer"]:
            print(f"  typed  {row['typed']}")


def action_scores(rows: list[dict], labels: list[str], heard: list[str], model) -> dict:
    """Match synthetic utterances to the original action labels, including negative examples."""
    expected = {}
    for row in rows:
        key = speech.as_transcript(row["input"])
        actions = json.loads(row["output"])
        if key in expected and expected[key] != actions:
            raise ValueError(f"conflicting action labels for {key!r}")
        expected[key] = actions
    right = missed = wrong = false_triggers = invalid = 0
    started = time.perf_counter()
    for label, raw in zip(labels, heard, strict=True):
        key = speech.as_transcript(label)
        if key not in expected:
            raise ValueError(f"no held-out action label for {key!r}")
        wanted = expected[key]
        answer = runner.answer(model, speech.words_to_digits(speech.spelled(raw)))
        try:
            got = json.loads(answer)
        except json.JSONDecodeError:
            invalid += 1
            got = None
        right += got == wanted and got != []
        missed += got == [] and wanted != []
        wrong += got != wanted and got != []
        false_triggers += got != [] and wanted == []
    return {
        "exact": len(labels) - missed - wrong,
        "correct_nonempty": right,
        "missed": missed,
        "wrong_nonempty": wrong,
        "false_triggers": false_triggers,
        "invalid_json": invalid,
        "seconds": round(time.perf_counter() - started, 3),
    }


def replay(folder: Path, cache: Path, split: str, data: Path, model=None) -> None:
    """Read the log probabilities and aligned texts produced by the original sweep tool."""
    saved = json.loads((folder / "lexicon.json").read_text())
    search = lexicon.build(saved)
    labels = json.loads(cache.with_suffix(".json").read_text())[split]
    if not labels or labels != json.loads(data.read_text())[split]["texts"]:
        raise ValueError(f"cache labels do not match {split} in {data}")
    started = time.perf_counter()
    heard = []
    with np.load(cache) as arrays:
        for i in range(len(labels)):
            probs = arrays[f"{split}/{i}"]
            if probs.ndim != 2 or probs.shape[1] != len(search.classes):
                raise ValueError(f"wrong phoneme count for {split}/{i}")
            heard.append(" ".join(lexicon.decode(search, probs)))
    metrics = {"clips": len(labels), "seconds": round(time.perf_counter() - started, 3)}
    if split == "val":
        expected = [speech.spoken_words(t) for t in labels]
        errors = [lexicon.edits(t, h.split()) for t, h in zip(expected, heard, strict=True)]
        metrics.update(wer=sum(errors) / sum(map(len, expected)), exact=errors.count(0))
        if model:
            rows = project.read_jsonl(data.parent.parent / "data" / "heldout.jsonl")
            metrics["actions"] = action_scores(rows, labels, heard, model)
    else:
        rows = {"keep": list(range(len(labels))), "heard": heard}
        metrics.update(speech_metrics.real_scores(dict(enumerate(labels)), rows))
    print(f"{cache.name} {split} cached logits (model identity unverified)")
    print(json.dumps(metrics))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("--baseline", type=Path, help="speech folder to compare against")
    parser.add_argument("--candidate", type=Path, help="defaults to the project's speech folder")
    parser.add_argument("--text-run", type=int)
    parser.add_argument("--gate", type=int, nargs=3, metavar=("ACTIVE", "CANDIDATE", "TOTAL"))
    parser.add_argument("--cache", type=Path, help="sweep .npz and sibling .json labels")
    parser.add_argument("--split", choices=["real_val", "real_test", "val"], default="real_val")
    args = parser.parse_args(argv)
    task = project.load(args.project)
    if args.cache:
        if args.baseline or args.gate:
            parser.error("--cache replays one decoder without a release gate")
        if args.text_run and (args.split != "val" or task.task["kind"] != "generate"):
            parser.error("--cache --text-run needs --split val and a generation task")
        model = runner.load(task, task.path("runs", str(args.text_run))) if args.text_run else None
        replay(
            args.candidate or task.path("speech"),
            args.cache,
            args.split,
            task.path("speech", "data.json"),
            model,
        )
        return
    run = project.best_run(task) if project.runs(task) else None
    if args.text_run:
        run = task.path("runs", str(args.text_run))
    folders = [args.baseline] if args.baseline else []
    compare(task, [*folders, args.candidate or task.path("speech")], run)
    if args.gate:
        print(speech_metrics.gate(*args.gate))
    else:
        print("No gate decision. Supply matched real_test counts with --gate.")


if __name__ == "__main__":
    main()
