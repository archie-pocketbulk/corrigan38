"""Scoring shared by the numpy reference and the trainer container."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from . import lexicon, speech


def fingerprint(model: Path, lex: Path, data: Path) -> dict:
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    return {
        "model": digest(model),
        "lexicon": digest(lex),
        "data": digest(data),
        "beam": lexicon.BEAM,
        "weight": lexicon.LM_WEIGHT,
        "single_weight": lexicon.SINGLE_WEIGHT,
        "single_margin": lexicon.SINGLE_MARGIN,
        "blank_penalty": lexicon.BLANK_PENALTY,
        "phone_window": lexicon.PHONE_WINDOW,
        "min_peak": lexicon.MIN_PEAK,
        "bonus": lexicon.WORD_BONUS,
        "level": speech.LEVEL,
        "min_peak_range": speech.MIN_PEAK_RANGE,
        "tail": speech.TAIL,
        "loudest": speech.LOUDEST,
    }


def current(folder: Path) -> bool:
    path = folder / "heard.json"
    if not path.exists():
        return False
    key = fingerprint(folder / "model.bin", folder / "lexicon.json", folder / "data.json")
    return json.loads(path.read_text()).get("fingerprint") == key


def real_scores(texts: dict[int, str], real: dict) -> dict:
    rows = list(zip(real["keep"], real["heard"], strict=True))
    if not rows or len(rows) != len(texts) or set(real["keep"]) != texts.keys():
        raise ValueError("real_test is empty or incomplete, cannot score the release")
    pairs = [(speech.spoken_words(texts[n]), h.split()) for n, h in rows]
    right = sum(a == b for a, b in pairs)
    nato = [a == b for a, b in pairs if len(a) == 1 and a[0] in speech.NATO]
    return {
        "clips": len(rows),
        "correct": right,
        "right": round(right / len(rows), 4),
        "empty": sum(not b for _, b in pairs),
        "split": sum(len(b) > 1 for _, b in pairs),
        "nato_correct": sum(nato),
        "nato_clips": len(nato),
    }


def gate(active: int, candidate: int, total: int) -> str:
    if total <= 0 or min(active, candidate) < 0 or max(active, candidate) > total:
        raise ValueError("expected two real_test counts between 0 and the same positive total")
    needed = active + (2 * total + 99) // 100
    status = "PASS" if candidate >= needed else "HOLD"
    change = 100 * (candidate - active) / total
    return (
        f"{status} on supplied real_test counts {active}/{total} -> {candidate}/{total} "
        f"({change:+.2f} pp). Need {needed}/{total} for +2 pp."
    )


def hear_held_out(args: argparse.Namespace, sets: dict) -> None:
    """heard.json: the transcript of every held-out Piper clip short enough to hear with its tail,
    and of every real test clip, with the share of real test words heard right."""
    listener = speech.load(Path(args.out, "model.bin"), Path(args.lexicon))
    seconds = speech.longest(listener)
    found = {}
    started = time.perf_counter()
    for name in ("val", "real_test"):
        pairs = zip(sets[name]["keep"], sets[name]["clips"], strict=True)
        chosen = [(n, c) for n, c in pairs if len(c) * speech.HOP / speech.RATE <= seconds]
        heard = [speech.transcribe(listener, clip.float().numpy()) for _, clip in chosen]
        found[name] = {"keep": [n for n, _ in chosen], "heard": heard}
    texts = dict(zip(sets["real_test"]["keep"], sets["real_test"]["texts"], strict=True))
    real = found["real_test"]
    real.update(real_scores(texts, real))
    key = fingerprint(Path(args.out, "model.bin"), Path(args.lexicon), Path(args.data))
    result = {**found["val"], "real": real, "fingerprint": key}
    Path(args.out, "heard.json").write_text(json.dumps(result))
    stats = {"info": "heard", "seconds": round(time.perf_counter() - started, 3)}
    stats.update({k: len(v["heard"]) for k, v in found.items()})
    print(json.dumps(stats), flush=True)
