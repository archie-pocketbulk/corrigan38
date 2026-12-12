"""Real speech for speech to text, made into log-mel parts on Modal beside the Piper audio in the
Volume: MSWC (the Multilingual Spoken Words Corpus, CC BY 4.0), single words cut from Common
Voice volunteers' recordings on their own microphones, and LibriTTS (CC BY 4.0), read sentences.
Only phonemes reach the model, so any real English teaches it how people sound."""

import csv
import hashlib
import io
import json
import random
import tarfile
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import modal
import numpy as np

from . import speech
from .modal_gpu import AUDIO, audio, has_token
from .voices import load_voice, modal_errors, phonemes_of, save_part

if TYPE_CHECKING:
    # the container has no httpx, which llm imports
    from .llm import Meter

MSWC = "https://huggingface.co/datasets/MLCommons/ml_spoken_words/resolve/main/data"
MSWC_SHARDS = 88
MSWC_TEST_SHARDS = 12
PER_WORD = 100
# held-out clips of each word chosen from MSWC test, of which those by speakers never in MSWC
# train are kept; their speakers are split into VAL_CLIPS for picking the model, the rest to test
HELD_OUT_PER_WORD = 20
VAL_CLIPS = 500
LIBRITTS = "https://openslr.elda.org/resources/60/train-clean-100.tar.gz"
LONGEST = 5.0
PART = 2048
CPUS = 2
# Modal's list prices for the cores and 8 GB
PER_SECOND = CPUS * 0.0000131 + 8 * 0.00000222
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("piper-tts==1.8.0", "numpy", "soundfile==0.13.1")
    .run_commands(f"python -m piper.download_voices {speech.AMERICAN} --data-dir /voices")
    .add_local_python_source("corrigan38")
)
app = modal.App("corrigan38-corpora", image=image)
remote = app.function(cpu=CPUS, memory=8192, timeout=3600, retries=2, volumes={AUDIO: audio})


def heard(blob: bytes) -> np.ndarray:
    import soundfile

    samples, rate = soundfile.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    return speech.log_mel(speech.resample(samples.mean(1), rate))


def members(url: str):
    """(file name, open file) of each file in a .tar.gz on the web, read as it streams."""
    with urllib.request.urlopen(url, timeout=600) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                if member.isfile():
                    yield Path(member.name).name, archive.extractfile(member)


def round_robin(said: list[tuple[str, str]], count: int) -> list[tuple[str, str]]:
    """Up to count (speaker, link)s, one from each speaker before any speaker's second."""
    turns: Counter = Counter()
    ranked = []
    for speaker, link in said:
        ranked.append((turns[speaker], link, speaker))
        turns[speaker] += 1
    return [(speaker, link) for _, link, speaker in sorted(ranked)[:count]]


@remote
def mswc_choose(tag: str, wanted: list[str]) -> tuple[dict, float]:
    """The checked clips of each wanted word: up to PER_WORD from MSWC train, as
    AUDIO/mswc-<tag>.json, and the held-out ones from MSWC test, as AUDIO/mswc-test-<tag>.json;
    each maps a clip's file name in the shards to its word. Returns each held-out clip's
    speaker."""
    started, trained = time.time(), set()
    clips = {split: {word: [] for word in wanted} for split in ("train", "test")}
    for name, file in members(f"{MSWC}/splits/en/splits.tar.gz"):
        split = name.removesuffix(".csv")
        for row in csv.DictReader(line.decode() for line in file) if split in clips else []:
            trained |= {row["SPEAKER"]} if split == "train" else set()
            if row["WORD"] in clips[split] and row["VALID"] == "True":
                clips[split][row["WORD"]].append((row["SPEAKER"], row["LINK"]))
    chosen, speakers = {"train": {}, "test": {}}, {}
    for split, count in (("train", PER_WORD), ("test", HELD_OUT_PER_WORD)):
        for word, said in clips[split].items():
            for speaker, link in round_robin(said, count):
                if split == "train" or speaker not in trained:
                    chosen[split][link.replace("/", "_")] = word
                    speakers |= {link.replace("/", "_"): speaker} if split == "test" else {}
    for split, stem in (("train", f"mswc-{tag}"), ("test", f"mswc-test-{tag}")):
        Path(f"{AUDIO}/{stem}.json").write_text(json.dumps(chosen[split]))
    audio.commit()
    return speakers, time.time() - started


@remote
def mswc_part(name: str, shard: int, chosen_in: str, split: str) -> tuple[dict, float]:
    """The clips AUDIO/<chosen_in>.json chose in one shard of an MSWC split, as AUDIO/name.npz."""
    started = time.time()
    audio.reload()
    chosen = json.loads(Path(f"{AUDIO}/{chosen_in}.json").read_text())
    clips, words, names = [], [], []
    for file_name, file in members(f"{MSWC}/opus/en/{split}/audio/{shard}.tar.gz"):
        if file_name in chosen:
            clips.append(heard(file.read()))
            words.append(chosen[file_name])
            names.append(file_name)
    lengths = save_part(name, clips) if clips else []
    return {"texts": words, "names": names, "lengths": lengths}, time.time() - started


@remote
def libritts_parts() -> tuple[dict, float]:
    """LibriTTS clean sentences of up to LONGEST seconds with the phonemes espeak gives their
    text, as AUDIO/libritts-<n>.npz parts of PART."""
    started, voice = time.time(), load_voice(speech.AMERICAN)
    waiting: dict[str, dict] = {}
    found = []
    for name, file in members(LIBRITTS):
        key, kind = name.split(".")[0], name.split(".", 1)[1]
        if kind == "wav":
            mels = heard(file.read())
            fits = len(mels) * speech.HOP / speech.RATE <= LONGEST
            waiting.setdefault(key, {})["mels"] = mels.astype(np.float16) if fits else None
        elif kind == "normalized.txt":
            waiting.setdefault(key, {})["text"] = file.read().decode().strip()
        said = waiting.get(key, {})
        if len(said) == 2 and waiting.pop(key)["mels"] is not None:
            found.append((said["text"], phonemes_of(voice, said["text"]), said["mels"]))
    parts = {}
    for start in range(0, len(found), PART):
        chunk, name = found[start : start + PART], f"libritts-{start // PART}"
        lengths = save_part(name, [mels for _, _, mels in chunk])
        texts, phonemes = [text for text, _, _ in chunk], [p for _, p, _ in chunk]
        parts[name] = {"texts": texts, "phonemes": phonemes, "lengths": lengths}
    return parts, time.time() - started


def fetch(folder: Path, said: dict[str, str], meter: "Meter") -> dict[str, list]:
    """Real speech parts by set, each (name, [(text, phonemes, frames)]): "train" has MSWC clips
    of each word in `said` (a word and its phonemes) and LibriTTS sentences; "real_val" and
    "real_test" share MSWC's held-out speakers. A clip outside a set has no phonemes, so
    write_data leaves it out. speech/parts/<name>.json keeps what each part holds, so each part
    is fetched once."""
    tag = hashlib.sha256(json.dumps(sorted(said)).encode()).hexdigest()[:8]
    parts = folder / "parts"
    shards = {parts / f"mswc-{tag}-{n}.json": ("train", n) for n in range(MSWC_SHARDS)}
    shards |= {parts / f"mswc-test-{tag}-{n}.json": ("test", n) for n in range(MSWC_TEST_SHARDS)}
    books, speakers = parts / "libritts.json", parts / f"mswc-test-{tag}.json"
    missing = {path: job for path, job in shards.items() if not path.exists()}
    if missing or not books.exists() or not speakers.exists():
        fetch_missing(missing, tag, sorted(said), books, speakers, meter)
    held = split_speakers(json.loads(speakers.read_text()))
    sets: dict[str, list] = {"train": [], "real_val": [], "real_test": []}
    for path, (split, _) in shards.items():
        meta = json.loads(path.read_text())
        if split == "train":
            rows = [(w, said[w], n) for w, n in zip(meta["texts"], meta["lengths"], strict=True)]
            sets["train"] += [(path.stem, rows)] if rows else []
            continue
        for kind in ("real_val", "real_test"):
            clips = zip(meta["texts"], meta["names"], meta["lengths"], strict=True)
            rows = [(w, said[w] if held[name] == kind else "", n) for w, name, n in clips]
            sets[kind] += [(path.stem, rows)] if rows else []
    if not sets["train"] or not sets["real_test"]:
        raise SystemExit("no MSWC clip matched a chosen one: check the shards' file names")
    for name, meta in json.loads(books.read_text()).items():
        rows = zip(meta["texts"], meta["phonemes"], meta["lengths"], strict=True)
        sets["train"].append((name, list(rows)))
    return sets


def split_speakers(speakers: dict[str, str]) -> dict[str, str]:
    """Each held-out clip's set: whole speakers, in a fixed shuffled order, go to real_val until
    it has VAL_CLIPS clips, and the rest to real_test, so no voice is in both."""
    order = sorted(set(speakers.values()))
    random.Random(38).shuffle(order)
    clips = Counter(speakers.values())
    val: set = set()
    for speaker in order:
        if sum(clips[s] for s in val) >= VAL_CLIPS:
            break
        val.add(speaker)
    return {name: "real_val" if who in val else "real_test" for name, who in speakers.items()}


def fetch_missing(
    shards: dict[Path, tuple],
    tag: str,
    words: list[str],
    books: Path,
    speakers: Path,
    meter: "Meter",
) -> None:
    if not has_token():
        raise SystemExit("no Modal token: fill MODAL_TOKEN_ID= and MODAL_TOKEN_SECRET= in .env")
    if meter.spent():
        raise SystemExit(f"--max-cost ${meter.max_cost:.2f} is spent: raise it to fetch speech")
    print(f"real speech on Modal: {len(shards)} MSWC shards, LibriTTS", flush=True)
    books.parent.mkdir(parents=True, exist_ok=True)
    chosen_in = {"train": f"mswc-{tag}", "test": f"mswc-test-{tag}"}
    try:
        with app.run():
            sentences = None if books.exists() else libritts_parts.spawn()
            if shards or not speakers.exists():
                held, seconds = mswc_choose.remote(tag, words)
                speakers.write_text(json.dumps(held))
                meter.add(0, 0, seconds * PER_SECOND)
            jobs = [(path.stem, n, chosen_in[split], split) for path, (split, n) in shards.items()]
            for path, (meta, seconds) in zip(shards, mswc_part.starmap(jobs), strict=True):
                path.write_text(json.dumps(meta))
                meter.add(0, 0, seconds * PER_SECOND)
            print(f"MSWC done, about ${meter.cost:.3f} so far", flush=True)
            if sentences:
                parts, seconds = sentences.get()
                books.write_text(json.dumps(parts, ensure_ascii=False))
                meter.add(0, 0, seconds * PER_SECOND)
    except (modal.exception.AuthError, modal.exception.InvalidError) as error:
        raise modal_errors(error) from error
    print(f"real speech cost about ${meter.cost:.3f}")
