"""The listen stage, all heavy work on Modal: Piper voices read the task's inputs, a tiny ternary
model learns their phonemes, and a beam search over the text model's words turns phonemes into the
transcript the text model reads. Eval counts the words it gets wrong."""

import hashlib
import json
import math
import random
from pathlib import Path

from . import lexicon, packing, runner, sizing, speech, speech_metrics, speech_report
from .llm import Meter
from .prepare import held_out, usable_pairs
from .project import Project, best_run, runs, write_json
from .spoken_numbers import WORDS, digits_to_words, words_to_digits

SHAPE = {"d": 128, "L": 6, "H": 4, "KV": 2, "ffn": 384, "bos": 0, "eos": 0, "sep": 0, "body": 0}
# how often each voice reads, in parts of 13; an eighth of each voice's speakers (at least one)
# is kept for the held-out inputs, so eval hears new speakers
SHARE = {
    "en_US-libritts_r-medium": 4,
    "en_GB-vctk-medium": 4,
    "en_US-l2arctic-medium": 2,
    "en_US-arctic-medium": 1,
    "en_GB-aru-medium": 1,
    "en_GB-semaine-medium": 1,
}
PART = 256
# training lines to speak: a small project reads each input up to 13 times, a large one twice
LINES = 60_000
HELD_OUT = 400


def modal_steps() -> dict:
    """The voices, pronunciations, real speech, training and hearing, each on Modal."""
    try:
        from . import corpora, modal_gpu, voices
    except ImportError as error:
        raise SystemExit("Modal is not installed: run `uv sync --extra modal`") from error
    return {
        "speak": voices.speak,
        "pronounce": voices.pronounce,
        "fetch": corpora.fetch,
        "train": modal_gpu.listen_on_modal,
        "hear": modal_gpu.hear_on_modal,
    }


def known_words(project: Project) -> list[str]:
    """The best text model's word pieces in lower case without punctuation, the number words and
    the NATO alphabet; before any training, the pieces prepare chose."""
    run = best_run(project) if runs(project) else None
    path = run / "tokenizer.json" if run else project.path("data", "tokenizer.json")
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `uv run corrigan38 prepare {project.dir}` first")
    pieces = {piece.strip().lower() for piece in json.loads(path.read_text())["pieces"]}
    words = {piece for piece in pieces if speech.WORD.fullmatch(piece)}
    return sorted(words | set(WORDS) | set(speech.NATO))


def spoken_inputs(project: Project, known: list[str]) -> dict[str, list[str]]:
    """The training and held-out inputs whose every word the model knows."""
    texts, dropped, allowed = {"train": [], "val": []}, 0, set(known)
    for pair in usable_pairs(project):
        heard = speech.spoken_words(pair["input"])
        if heard and set(heard) <= allowed:
            texts["val" if held_out(pair) else "train"].append(pair["input"])
        else:
            dropped += 1
    print(f"{dropped} inputs left out of speech: they have words the text model does not know")
    texts = {name: list(dict.fromkeys(chosen)) for name, chosen in texts.items()}
    if len(texts["train"]) < 20:
        raise SystemExit("fewer than 20 inputs to speak: generate more pairs first")
    return {"train": texts["train"], "val": texts["val"] or texts["train"][-10:]}


def voice_line(text: str, voice: str, speakers: range, rng: random.Random) -> dict:
    """The text read by a random speaker of a voice, at a random speed and expression; `input`
    is the text as typed, for eval."""
    return {
        "input": text,
        "text": digits_to_words(text),
        "voice": voice,
        "speaker": rng.choice(speakers),
        "length": round(rng.uniform(0.85, 1.2), 3),
        "noise": round(rng.uniform(0.3, 0.8), 3),
        "noise_w": round(rng.uniform(0.3, 0.9), 3),
    }


def all_lines(texts: dict[str, list[str]]) -> dict[str, list[dict]]:
    """Each training input read a few times in voices drawn by SHARE, and each of the first
    HELD_OUT held-out inputs once in every voice, by its held-out speakers."""
    rng = random.Random(38)
    split = {voice: count - max(1, count // 8) for voice, count in speech.VOICES.items()}
    readings = max(2, min(sum(SHARE.values()), LINES // len(texts["train"])))
    voices = [rng.choices(list(SHARE), list(SHARE.values()), k=readings) for _ in texts["train"]]
    train = [
        voice_line(text, voice, range(split[voice]), rng)
        for text, chosen in zip(texts["train"], voices, strict=True)
        for voice in chosen
    ]
    val = [
        voice_line(text, voice, range(split[voice], count), rng)
        for voice, count in speech.VOICES.items()
        for text in texts["val"][:HELD_OUT]
    ]
    return {"train": train, "val": val}


def parts_of(folder: Path, lines: list[dict]) -> dict[Path, list[dict]]:
    """Lines in parts of PART, named by their content, so changed data respeaks only its parts.
    The audio of a part is in the Modal Volume; speech/parts/<name>.json has what Piper said."""
    parts = {}
    for start in range(0, len(lines), PART):
        chunk = lines[start : start + PART]
        name = hashlib.sha256(json.dumps(chunk).encode()).hexdigest()[:16]
        parts[folder / "parts" / f"{name}.json"] = chunk
    return parts


def spoken(parts: dict[Path, list[dict]]) -> list[tuple[str, list]]:
    """Each part's name and the (text, phonemes, frames) of its lines."""
    out = []
    for path, chunk in parts.items():
        heard = json.loads(path.read_text())
        rows = zip(chunk, heard["phonemes"], heard["lengths"], strict=True)
        out.append(
            (path.stem, [(line["text"], phonemes, frames) for line, phonemes, frames in rows])
        )
    return out


def pronounced(folder: Path, known: list[str], pronounce) -> dict:
    """Each voice's pronunciation of each word alone, kept in speech/alone.json."""
    path = folder / "alone.json"
    alone = json.loads(path.read_text()) if path.exists() else {}
    missing = {
        voice: [w for w in known if w not in alone.get(voice, {})] for voice in speech.VOICES
    }
    missing = {voice: words for voice, words in missing.items() if words}
    if missing:
        for voice, said in pronounce(missing).items():
            alone.setdefault(voice, {}).update(zip(missing[voice], said, strict=True))
        write_json(path, alone)
    return alone


def write_lexicon(folder: Path, known: list[str], alone: dict, lines: list, texts: list) -> None:
    """speech/lexicon.json, with a bigram over the training inputs and NATO letter pairs."""
    pairs = [(speech.spoken_words(text), phonemes) for text, phonemes, _ in lines]
    sentences = [speech.spoken_words(text) for text in texts]
    sentences += [[a, b] for a in speech.NATO for b in speech.NATO]
    chosen = {word: [alone[voice][word] for voice in speech.VOICES] for word in known}
    write_json(folder / "lexicon.json", lexicon.make(chosen, pairs, sentences))


def write_data(folder: Path, sets: dict[str, list], T: int, steps: int) -> None:
    """speech/data.json: the model shape, the plan, and each set's parts, clips and targets;
    `sets` has each set's parts as (name, rows)."""
    classes = json.loads((folder / "lexicon.json").read_text())["classes"]
    data = {"config": {"V": len(classes), **SHAPE, "T": T}}
    for name, parts in sets.items():
        rows = [row for _, part in parts for row in part]
        found = [lexicon.targets(phonemes, classes) for _, phonemes, _ in rows]
        fits = [0 < frames <= T * speech.STACK for _, _, frames in rows]
        keep = [n for n, target in enumerate(found) if target and fits[n]]
        names = [part_name for part_name, _ in parts]
        data[name] = {"parts": names, "keep": keep, "targets": [found[n] for n in keep]}
        data[name]["texts"] = [rows[n][0] for n in keep]
    count = len(data["train"]["keep"])
    data["plan"] = {"steps": steps or max(3000, min(150_000, count * 40 // 32)), "lr": 0.002}
    write_json(folder / "data.json", data)


def train_once(folder: Path, train, meter: Meter, max_min: float = 180) -> None:
    blobs = b"".join((folder / name).read_bytes() for name in ("data.json", "lexicon.json"))
    key = hashlib.sha256(blobs).hexdigest()[:16]
    result = folder / "result.json"
    prior = json.loads(result.read_text()) if result.exists() else {}
    if prior.get("done") and prior.get("key") == key and (folder / "model.bin").exists():
        print("the speech model is already trained on this audio")
        return
    plan = json.loads((folder / "data.json").read_text())["plan"]
    args = ["--steps", str(plan["steps"]), "--lr", str(plan["lr"])]
    meter.charge(train(folder, args, max_min, meter.max_cost - meter.cost))
    write_json(result, {**json.loads(result.read_text()), "key": key})
    if not speech_metrics.current(folder):
        raise SystemExit("training saved without scores. Run listen again to finish scoring")


def word_error_rate(heard: list[str], texts: list[str]) -> float:
    expected = [speech.spoken_words(text) for text in texts]
    errors = sum(lexicon.edits(e, h.split()) for e, h in zip(expected, heard, strict=True))
    return round(errors / max(1, sum(map(len, expected))), 4)


def evaluate(project: Project, folder: Path, lines: list[dict]) -> dict:
    """Words wrong on the held-out clips Modal heard, in all and in each voice, and on
    recordings; with a text model, how often its answer to the transcript is its answer to the
    typed input."""
    found = json.loads((folder / "heard.json").read_text())
    heard, said = found["heard"], [lines[n] for n in found["keep"]]
    texts = [line["input"] for line in said]
    report = {"wer": word_error_rate(heard, texts), "clips": len(heard), "voices": {}}
    for voice in speech.VOICES:
        mine = [n for n, line in enumerate(said) if line["voice"] == voice]
        report["voices"][voice] = word_error_rate(
            [heard[n] for n in mine], [texts[n] for n in mine]
        )
    model = None
    if runs(project):
        model = runner.load(project, best_run(project))
        typed = {text: runner.answer(model, text) for text in set(texts)}
        pairs = zip(heard, texts, strict=True)
        same = sum(
            runner.answer(model, words_to_digits(speech.spelled(got))) == typed[text]
            for got, text in pairs
        )
        report["same_answer"] = round(same / len(heard), 4)
    report["real"] = {k: v for k, v in found["real"].items() if k not in ("keep", "heard")}
    report["fingerprint"] = found["fingerprint"]
    rows = speech_report.clips(project, load(folder), model)
    report["recordings"] = speech_report.summary(rows) if rows else None
    write_json(folder / "eval.json", report)
    return report


def print_report(report: dict, folder: Path, config: dict) -> None:
    print(f"{report['wer']:.1%} of words wrong on {report['clips']} held-out clips (new speakers)")
    for voice, wer in report["voices"].items():
        print(f"  {wer:.1%} with {voice}")
    if "same_answer" in report:
        print(f"  {report['same_answer']:.1%} of them get the same answer as the typed input")
    real = report["real"]
    print(
        f"{real['right']:.1%} of {real['clips']} real words right, said by people never trained on"
    )
    print(
        f"  real_test {real['correct']}/{real['clips']}, empty {real['empty']}, "
        f"split {real['split']}, NATO {real['nato_correct']}/{real['nato_clips']}"
    )
    mine = report["recordings"]
    if mine:
        print(f"  {mine['wer']:.1%} of words wrong on your {mine['clips']} recordings")
        if "same" in mine:
            print(f"  same typed answer {mine['same']}/{mine['clips']}")
    else:
        print("  for the number that matters, record yourself into recordings/ (see README)")
    flash, ram = (folder / "model.bin").stat().st_size, sizing.workspace_bytes(config)
    path = folder / "lexicon.json"
    packed = len(packing.pack(json.loads(path.read_text())))
    print(f"  speech model {flash:,} B, lexicon {path.stat().st_size:,} B -> {packed:,} B")
    print(f"  workspace {ram:,} B before features, beam, audio and application buffers")


def listen(project: Project, meter: Meter, steps: int = 0, max_min: float = 0) -> dict:
    if not math.isfinite(max_min) or not math.isfinite(meter.max_cost):
        raise SystemExit("listen needs finite time and cost caps")
    if meter.spent() or max_min < 0 or steps < 0:
        raise SystemExit("listen needs a positive budget and nonnegative steps and minutes")
    folder = project.path("speech")
    on_modal = modal_steps()
    known = known_words(project)
    texts = spoken_inputs(project, known)
    lines = all_lines(texts)
    parts = {name: parts_of(folder, chosen) for name, chosen in lines.items()}
    missing = {path: chunk for chosen in parts.values() for path, chunk in chosen.items()}
    missing = {path: chunk for path, chunk in missing.items() if not path.exists()}
    if missing:
        on_modal["speak"](missing, meter)
    if any(not path.exists() for path in missing):
        raise SystemExit("the voices stopped at --max-cost: run listen again to finish")
    alone = pronounced(folder, known, on_modal["pronounce"])
    piper = {name: spoken(chosen) for name, chosen in parts.items()}
    rows = [row for _, part in piper["train"] for row in part]
    write_lexicon(folder, known, alone, rows, texts["train"])
    real = on_modal["fetch"](folder, {word: alone[speech.AMERICAN][word] for word in known}, meter)
    T = sizing.context([-(-frames // speech.STACK) for _, _, frames in rows])
    write_data(
        folder, {**real, "train": piper["train"] + real["train"], "val": piper["val"]}, T, steps
    )
    train_once(folder, on_modal["train"], meter, max_min or 180)
    if not speech_metrics.current(folder):
        print("No matching held-out scores for this model, data and decoder. Re-scoring.")
        meter.charge(on_modal["hear"](folder, min(max_min or 30, 30), meter.max_cost - meter.cost))
    report = evaluate(project, folder, lines["val"])
    print_report(report, folder, json.loads((folder / "data.json").read_text())["config"])
    return report


def load(folder: Path) -> speech.Listener:
    return speech.load(folder / "model.bin", folder / "lexicon.json")


def hear(project: Project, wav: Path) -> str:
    folder = project.path("speech")
    if not (folder / "model.bin").exists():
        raise SystemExit(f"no speech model: run `uv run corrigan38 listen {project.dir}` first")
    return speech.hear(load(folder), speech.read_wav(wav), speech.RATE)
