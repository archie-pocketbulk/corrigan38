import json
import shutil
import subprocess
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from corrigan38 import cli, export, lexicon, listen, listen_train, project, speech
from corrigan38.spoken_numbers import digits_to_words, number_words, words_to_digits
from corrigan38.tokenizer import build

EXAMPLES = Path(__file__).parents[1] / "examples"
DEVICES = ["light", "fan", "heater", "lamp", "tv"]
ROOMS = ["kitchen", "office", "garage", "bedroom"]


def tone_words(text: str) -> np.ndarray:
    """A fake voice: a short tone per letter, a pitch per letter, and a gap after each word."""
    t = np.arange(int(0.05 * speech.RATE)) / speech.RATE
    parts = []
    for word in speech.spoken_words(text):
        parts += [0.5 * np.sin(2 * np.pi * (300 + 100 * (ord(c) - 97)) * t) for c in word]
        parts.append(np.zeros(int(0.08 * speech.RATE)))
    return np.concatenate(parts).astype(np.float32)


def fake_modal(volume: Path, calls: list) -> dict:
    """The Modal steps of listen, done here: letters are phonemes, and the real speech is a
    part of tone words."""

    def speak(parts: dict, meter) -> None:
        calls.append(len(parts))
        for path, lines in parts.items():
            texts = [line["text"] for line in lines]
            write_part(volume, path, texts, [" ".join(speech.spoken_words(t)) for t in texts])

    def fetch(folder: Path, said: dict, meter) -> dict:
        texts = ["turn on the light", "office fan"]
        path = folder / "parts" / "real.json"
        write_part(volume, path, texts, [" ".join(speech.spoken_words(t)) for t in texts])
        lengths = json.loads(path.read_text())["lengths"]
        words = ["light", "kitchen", "on", "light"]
        write_part(volume, folder / "parts" / "held.json", words, words)
        sizes = json.loads((folder / "parts" / "held.json").read_text())["lengths"]
        rows = [
            (word, word, n, i % 2) for i, (word, n) in enumerate(zip(words, sizes, strict=True))
        ]
        return {
            "train": [("real", [(t, t, n) for t, n in zip(texts, lengths, strict=True)])],
            "real_val": [("held", [(w, p if odd else "", n) for w, p, n, odd in rows])],
            "real_test": [("held", [(w, "" if odd else p, n) for w, p, n, odd in rows])],
        }

    def train(folder: Path, args: list, max_min: float, max_cost: float) -> float:
        return run_trainer(volume, folder, *args)

    def hear(folder: Path, max_min: float, max_cost: float) -> float:
        return run_trainer(volume, folder, "--hear")

    def pronounce(missing: dict) -> dict:
        return {voice: list(words) for voice, words in missing.items()}

    return {"speak": speak, "pronounce": pronounce, "fetch": fetch, "train": train, "hear": hear}


def run_trainer(volume: Path, folder: Path, *extra: str) -> float:
    files = ["--data", str(folder / "data.json"), "--lexicon", str(folder / "lexicon.json")]
    listen_train.main([*files, "--parts", str(volume), "--out", str(folder), *extra])
    return 0.0


def write_part(volume: Path, path: Path, texts: list[str], phonemes: list[str]) -> None:
    clips = [speech.log_mel(tone_words(text)) for text in texts]
    volume.mkdir(exist_ok=True)
    mels = np.concatenate(clips).astype(np.float16)
    np.savez(volume / f"{path.stem}.npz", mels=mels, lengths=[len(c) for c in clips])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"lengths": [len(c) for c in clips], "phonemes": phonemes}))


def speech_project(tmp_path: Path) -> project.Project:
    shutil.copy(EXAMPLES / "smart-home" / "task.yaml", tmp_path / "task.yaml")
    texts = [f"turn {s} the {r} {d}" for s in ("on", "off") for r in ROOMS for d in DEVICES]
    texts += [f"set the {r} {d} to {n}" for r in ROOMS[:2] for d in DEVICES[:2] for n in (12, 48)]
    texts += ["turn on the kitchen lihgt"]
    pairs = [{"input": text, "output": "{}", "tag": "data"} for text in texts]
    project.write_jsonl(tmp_path / "data" / "pairs.jsonl", pairs)
    pieces = build(texts, []).pieces
    (tmp_path / "data" / "tokenizer.json").write_text(json.dumps({"pieces": pieces}))
    return project.load(tmp_path)


def test_a_tone_lands_in_its_mel_band_after_resampling():
    t = np.arange(22050) / 22050
    audio = speech.resample(np.sin(2 * np.pi * 1000 * t).astype(np.float32), 22050)
    assert len(audio) == speech.RATE
    bins = np.arange(speech.FFT // 2 + 1) * speech.RATE / speech.FFT
    filters = speech.mel_filters()
    centre = filters[speech.log_mel(audio).mean(0).argmax()]
    assert abs(bins[centre.argmax()] - 1000) < 100


def test_numbers_round_trip_through_words():
    for n in [*range(2000), 10_000, 20_020, 99_999, 100_000, 123_456, 999_999]:
        assert words_to_digits(" ".join(number_words(n))) == str(n)
    assert words_to_digits("channel one hundred and forty three") == "channel 143"
    assert words_to_digits("press five six then zero") == "press 5 6 then 0"
    assert words_to_digits("a hundred and ten") == "a hundred and 10"
    expected = "Volume forty eight , channel zero zero seven !"
    assert digits_to_words("Volume 48, channel 007!") == expected
    assert speech.spoken_words("Volume 48!") == ["volume", "forty", "eight"]
    assert speech.spelled("search bravo alpha tango please") == "search bat please"
    assert speech.spelled("put the golf on") == "put the golf on"


def test_edits_count_words_wrong():
    assert lexicon.edits("turn on the light".split(), "turn the lights".split()) == 2
    assert lexicon.edits([], ["noise"]) == 1


def test_torch_matches_numpy_reference(tmp_path):
    config = {"V": 12, "d": 32, "L": 2, "H": 2, "KV": 1, "ffn": 64, "T": 16}
    config.update({"bos": 0, "eos": 0, "sep": 0, "body": 0})
    torch.manual_seed(0)
    weights = listen_train.init_weights(config, "cpu")
    with torch.no_grad():
        for w in weights.values():
            w.add_(torch.randn_like(w) * 0.05)
    listen_train.export(weights, config, str(tmp_path))
    classes = ["", *"abcdefghijk"]
    saved = {"classes": classes, "words": ["a"], "pronunciations": {"a": [["a"]]}, "bigrams": []}
    (tmp_path / "lexicon.json").write_text(json.dumps(saved))
    noise = np.random.default_rng(1).standard_normal(4000).astype(np.float32) * 0.1
    mels = speech.log_mel(noise)[:20]
    whole = torch.tensor([[0, len(mels)]])
    with torch.no_grad():
        expected = listen_train.forward(weights, config, torch.from_numpy(mels[None]), whole)
    expected = expected[0].numpy()
    padded = torch.full((1, 60, speech.MELS), 5.0)
    padded[0, 10:30] = torch.from_numpy(mels)
    trained = listen_train.levelled(padded, torch.tensor([[10, 30]]))[0, 10:30].numpy()
    assert np.abs(trained - speech.levelled(mels)).max() < 1e-5
    listener = speech.load(tmp_path / "model.bin", tmp_path / "lexicon.json")
    assert np.abs(expected - speech.step_logits(listener, mels, kv8=False)).max() < 1e-3
    int8_cache = speech.step_logits(listener, mels)
    assert np.abs(expected - int8_cache).max() < 0.05 * np.abs(expected).max()


def test_the_lexicon_search_finds_run_together_words_and_homophones():
    words = ["turn", "on", "off", "the", "light", "to", "two"]
    pronunciations = {word: [list(word)] for word in words}
    pronunciations.update({"to": [list("tu"), list("tə")], "two": [list("tu")]})
    sentences = [
        ["turn", "on", "the", "light"],
        ["turn", "off", "the", "light"],
        ["turn", "to", "two"],
    ]
    classes = ["", *sorted({c for found in pronunciations.values() for p in found for c in p})]
    saved = {"classes": classes, "words": words, "pronunciations": pronunciations}
    search = lexicon.build({**saved, **lexicon.counts(sentences, words)})

    def heard(names: list[str]) -> list[str]:
        frames = np.full((len(names), len(classes)), -8.0)
        frames[np.arange(len(names)), [classes.index(name) for name in names]] = -0.05
        return lexicon.decode(search, frames)

    assert heard([*"turn", "", *"onthelight"]) == ["turn", "on", "the", "light"]
    assert heard([*"turnof", "", *"fthelight"]) == ["turn", "off", "the", "light"]
    assert heard([*"turntə", "", *"tu"]) == ["turn", "to", "two"]
    assert lexicon.phoneme_words("tˈɜːn ɔnðə θˈɜːɾiʲ, ðˈɛn") == [
        list("tɜn"),
        list("ɔnðə"),
        list("θɜɾi"),
        list("ðɛn"),
    ]


def test_listen_trains_evaluates_and_resumes(tmp_path, monkeypatch, capsys):
    task = speech_project(tmp_path)
    calls: list = []
    monkeypatch.setattr(listen, "modal_steps", lambda: fake_modal(tmp_path / "volume", calls))
    cli.main(["listen", str(tmp_path), "--steps", "20"])
    assert "1 inputs left out of speech" in capsys.readouterr().out
    report = json.loads(task.path("speech", "eval.json").read_text())
    assert 0 <= report["wer"] and report["clips"] > 0 and report["recordings"] is None
    assert set(report["voices"]) == set(speech.VOICES)
    assert report["real"]["clips"] == 2 and 0 <= report["real"]["right"] <= 1
    words = json.loads(task.path("speech", "lexicon.json").read_text())["words"]
    assert "lihgt" not in words and "kitchen" in words and "forty" in words
    assert not any(word.isdigit() for word in words)
    trained = task.path("speech", "model.bin").stat().st_mtime_ns
    with wave.open(str(task.path("clip.wav")), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(speech.RATE)
        wav.writeframes((tone_words("turn on the office fan") * 32767).astype("<i2").tobytes())
    heard = listen.hear(task, task.path("clip.wav"))
    assert heard == speech_zip_hears(task, tmp_path, task.path("clip.wav"))
    listener = listen.load(task.path("speech"))
    with pytest.raises(SystemExit, match="hears at most"):
        speech.transcribe(
            listener, np.zeros((listener.model.config["T"] * speech.STACK, speech.MELS))
        )
    task.path("speech", "heard.json").unlink()
    cli.main(["listen", str(tmp_path), "--steps", "20"])
    assert task.path("speech", "heard.json").exists()
    assert calls == [calls[0]]
    assert task.path("speech", "model.bin").stat().st_mtime_ns == trained


def speech_zip_hears(task: project.Project, tmp_path: Path, wav: Path) -> str:
    """What the web page's speech.zip hears in a Python that has only numpy and the zip."""
    export.write_speech_zip(task.path("speech"), tmp_path / "speech.zip")
    bundle = tmp_path / "bundle"
    zipfile.ZipFile(tmp_path / "speech.zip").extractall(bundle)
    script = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from corrigan38 import speech
assert speech.__file__.startswith(sys.argv[1])
listener = speech.load(Path(sys.argv[1], "model.bin"), Path(sys.argv[1], "lexicon.json"))
print(speech.hear(listener, speech.read_wav(Path(sys.argv[2])), speech.RATE))
"""
    command = [sys.executable, "-I", "-c", script, str(bundle), str(wav)]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()
