"""Read the TV recorder's session ZIP locally. Audio and predictions never leave this process."""

import argparse
import io
import json
import re
import wave
import zipfile
from pathlib import Path

import numpy as np

from . import lexicon, speech


def read_take(bundle: zipfile.ZipFile, take: dict) -> np.ndarray:
    name = take["id"]
    if not re.fullmatch(r"take-[0-9]{2}", name):
        raise ValueError("unexpected recording name")
    if bundle.read(name + ".txt").decode().strip() != take["text"] or not take["text"].strip():
        raise ValueError(f"{name} needs a matching transcript")
    with wave.open(io.BytesIO(bundle.read(name + ".wav"))) as wav:
        if (wav.getsampwidth(), wav.getnchannels(), wav.getframerate()) != (2, 1, speech.RATE):
            raise ValueError(f"{name} must be mono 16-bit PCM at 16 kHz")
        count = wav.getnframes()
        if not speech.RATE // 5 <= count <= 5.4 * speech.RATE:
            raise ValueError(f"{name} must be between 0.2 and 5.4 seconds")
        raw = wav.readframes(count)
    if len(raw) != count * 2:
        raise ValueError(f"{name} is truncated")
    return np.frombuffer(raw, "<i2").astype(np.float32) / 32768


def read(path: Path, split: str) -> list[dict]:
    with zipfile.ZipFile(path) as bundle:
        if sum(f.file_size for f in bundle.infolist()) > 5_000_000:
            raise ValueError("expected a single short recording session")
        manifest = json.loads(bundle.read("session.json"))
        if manifest["split"] != split:
            raise ValueError(f"{path.name} is marked {manifest['split']}, expected {split}")
        number = manifest.get("round", 0)
        if number and (not 1 <= number <= 30 or (number % 5 == 0) != (split == "test")):
            raise ValueError(f"{path.name} has the wrong split for its study round")
        rows = manifest["clips"]
        if not 1 <= len(rows) <= 15 or len({r["id"] for r in rows}) != len(rows):
            raise ValueError("expected 1–15 unique takes")
        return [{**row, "round": number, "audio": read_take(bundle, row)} for row in rows]


def read_many(paths: list[Path], split: str) -> list[dict]:
    seen, rows = set(), []
    for path in paths:
        group = read(path, split)
        key = group[0]["round"] or path.resolve()
        if key in seen:
            raise ValueError(f"duplicate recording session or round at {path.name}")
        seen.add(key)
        rows.extend(group)
    return rows


def supplement(data: dict, path: Path | list[Path], saved: dict, config: dict) -> int:
    import torch

    if len(saved["classes"]) != config["V"]:
        raise ValueError("speech model and session lexicon need the same classes")
    index = {phone: i for i, phone in enumerate(saved["classes"])}
    additions = []
    for row in read_many(path if isinstance(path, list) else [path], "train"):
        words = speech.spoken_words(row["text"])
        unknown = set(words) - saved["pronunciations"].keys()
        if not words or unknown:
            raise ValueError(f"check the words in {row['id']} against the lexicon: {unknown}")
        phones = [index[p] for w in words for p in saved["pronunciations"][w][0]]
        frames = speech.log_mel(row["audio"])
        available = min(config["T"] * speech.STACK, len(frames) + speech.TAIL)
        needed = len(phones) + sum(x == y for x, y in zip(phones, phones[1:], strict=False))
        if len(frames) > config["T"] * speech.STACK or needed > available // speech.STACK:
            raise ValueError(f"record {row['id']} again to fit the model's time window")
        additions.append((torch.from_numpy(frames), phones))
    # Give rare personal examples a little weight without dominating small training sets.
    copies = max(1, min(16, len(data["clips"]) // (100 * len(additions))))
    for frames, phones in additions * copies:
        data["clips"].append(frames)
        data["targets"].append(phones)
    return len(additions) * copies


def main() -> None:
    from . import project, runner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="project with speech/ and runs/")
    parser.add_argument("session", type=Path, nargs="+", help="test-only session ZIPs")
    args = parser.parse_args()
    rows = read_many(args.session, "test")
    task = project.load(args.model)
    router = runner.load(task, project.best_run(task))
    listener = speech.load(task.path("speech", "model.bin"), task.path("speech", "lexicon.json"))
    summary = {}
    for row in rows:
        heard = speech.hear(listener, row["audio"], speech.RATE)
        reply = runner.answer(router, heard)
        try:
            result = json.loads(reply)
        except ValueError:
            result = None
        status = "right" if result == row["expected"] else "miss" if result == [] else "wrong"
        words = speech.spoken_words(row["text"])
        errors = lexicon.edits(words, speech.spoken_words(heard))
        for key in ("overall", row["condition"]):
            counts = summary.setdefault(key, dict(right=0, miss=0, wrong=0, errors=0, words=0))
            counts[status] += 1
            counts["words"] += len(words)
            counts["errors"] += errors
        print(row["round"], row["id"], row["condition"], status, repr(row["text"]), heard, reply)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
