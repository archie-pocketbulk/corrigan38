import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import RUNTIME, compile_c

from corrigan38 import export, lexicon, listen_train, packing, sizing, speech
from corrigan38.spoken_numbers import number_words, words_to_digits

DRIVER = Path(__file__).parent / "c" / "hear_main.c"
SAVED = {
    "classes": ["", "a", "b", "c", "d"],
    "words": ["ab", "abc", "ba", "bad", "cab", "d", "dab", "dabb"],
    "pronunciations": {
        "ab": [["a", "b"]],
        "abc": [["a", "b", "c"]],
        "ba": [["b", "a"]],
        "bad": [["b", "a", "d"]],
        "cab": [["c", "a", "b"], ["c", "a"]],
        "d": [["d"]],
        "dab": [["d", "a", "b"]],
        "dabb": [["d", "a", "b"]],
    },
    "bigrams": [[8, 0, 30], [0, 6, 20], [6, 4, 5], [4, 9, 9], [8, 5, 3], [5, 9, 4], [1, 9, 2]],
}


@pytest.fixture(scope="module")
def hear_c(tmp_path_factory) -> Path:
    return compile_c(DRIVER, tmp_path_factory.mktemp("hear") / "hear_main", RUNTIME)


def run(binary: Path, *args, data: bytes) -> subprocess.CompletedProcess:
    return subprocess.run([binary, *map(str, args)], input=data, capture_output=True)


def test_c_log_mel_matches_numpy(hear_c):
    rng = np.random.default_rng(0)
    tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
    samples = np.round((tone + 0.05 * rng.standard_normal(16000)) * 32767).astype("<i2")
    expected = speech.log_mel(samples.astype(np.float32) / 32768)
    heard = np.frombuffer(run(hear_c, "mel", data=samples.tobytes()).stdout, np.float32)
    np.testing.assert_allclose(heard.reshape(expected.shape), expected, atol=1e-3)


def test_c_beam_search_matches_python(tmp_path, hear_c):
    (tmp_path / "lexicon.bin").write_bytes(packing.pack(SAVED))
    search = lexicon.build(SAVED)
    rng = np.random.default_rng(1)
    found = []
    for _ in range(40):
        steps = int(rng.integers(4, 30))
        logits = rng.normal(0, 2, (steps, 5))
        logits[np.arange(steps), rng.integers(0, 5, steps)] += 6
        lp = (logits - np.log(np.exp(logits).sum(1, keepdims=True))).astype(np.float32)
        result = run(hear_c, "decode", tmp_path / "lexicon.bin", data=lp.tobytes())
        assert result.returncode == 0
        heard = [SAVED["words"][int(word)] for word in result.stdout.split()]
        assert heard == lexicon.decode(search, lp)
        found.append(heard)
    assert any(found) and not all(found)


def test_c_spells_and_writes_digits_like_python(tmp_path, hear_c):
    lines = ["volume fifty six", "channel one hundred and five", "two thousand and twelve"]
    lines += ["twenty one hundred", "five six", "zero seven", "and", "hundred", "one and two"]
    lines += ["search bravo alpha tango", "golf", "search alpha volume bravo charlie"]
    lines += ["nineteen thousand three hundred forty", "one hundred and and nine", ""]
    lines += [" ".join(number_words(n)) for n in range(0, 999999, 4999)]
    words = {word for line in lines for word in line.split()}
    saved = {
        "classes": ["", "a"],
        "words": sorted(words),
        "pronunciations": {word: [["a"]] for word in words},
        "bigrams": [],
    }
    (tmp_path / "lexicon.bin").write_bytes(packing.pack(saved))
    result = run(hear_c, "spoken", tmp_path / "lexicon.bin", data="\n".join(lines).encode())
    assert result.returncode == 0
    expected = [words_to_digits(speech.spelled(line)) for line in lines]
    assert result.stdout.decode().splitlines() == expected


EXPORTED_C = r"""
#include "speech.h"
static uint8_t workspace[C38_SPEECH_WS_BYTES - CUT];
static c38_hearing hearing;
static int16_t samples[32000];
int main(void)
{
    char text[256];
    const int count = (int)fread(samples, sizeof samples[0], 32000, stdin);
    if (c38_hear_init(&hearing, c38_speech_data, sizeof c38_speech_data, c38_lexicon_data,
                      sizeof c38_lexicon_data, workspace, sizeof workspace))
        return 2;
    const int status = c38_hear(&hearing, samples, count, text, sizeof text);
    puts(text);
    return status ? 3 : 0;
}
"""


def speech_model(folder: Path) -> tuple[speech.Listener, dict]:
    """A random speech model whose loud head hears words from noise."""
    cfg = {"V": 5, "d": 32, "L": 2, "ffn": 160, "H": 2, "KV": 1, "T": 40}
    cfg |= {"bos": 0, "eos": 0, "body": 0, "sep": 0}
    torch.manual_seed(5)
    weights = listen_train.init_weights(cfg, "cpu")
    with torch.no_grad():
        weights["emb"].mul_(300)
    listen_train.export(weights, cfg, str(folder))
    (folder / "lexicon.json").write_text(json.dumps(SAVED))
    (folder / "lexicon.bin").write_bytes(packing.pack(SAVED))
    return speech.load(folder / "model.bin", folder / "lexicon.json"), cfg


def noise_clips() -> list[np.ndarray]:
    rng = np.random.default_rng(5)
    lengths = (0.02, 0.1, 0.3, 0.6, 0.9, 1.2)
    return [(rng.standard_normal(int(16000 * s)) * 3000).astype("<i2") for s in lengths]


def test_exported_speech_header_hears_like_python_in_a_smaller_workspace(tmp_path):
    listener, cfg = speech_model(tmp_path)
    blob = (tmp_path / "model.bin").read_bytes()
    packed = (tmp_path / "lexicon.bin").read_bytes()
    (tmp_path / "speech.h").write_text(export.speech_h(blob, packed, cfg))
    step = sizing.workspace_bytes(cfg) - sizing.workspace_bytes({**cfg, "T": cfg["T"] - 1})
    for steps in (cfg["T"], 20):
        (tmp_path / "main.c").write_text(EXPORTED_C.replace("CUT", str((cfg["T"] - steps) * step)))
        binary = compile_c(tmp_path / "main.c", tmp_path / "main", RUNTIME, tmp_path)
        for samples in noise_clips():
            expected = speech.hear(listener, samples.astype(np.float32) / 32768, speech.RATE)
            frames = 1 + (len(samples) - speech.WINDOW) // speech.HOP
            fits = frames <= steps * speech.STACK - speech.TAIL
            result = run(binary, data=samples.tobytes())
            assert (result.returncode, result.stdout.decode().strip()) == (
                (0, expected) if fits else (3, "")
            )
    # Arduino builds the sketch as C++
    as_cpp = ["c++", "-x", "c++", "-std=gnu++20", "-fsyntax-only", "-Wall", "-Wextra", "-Werror"]
    command = [*as_cpp, f"-I{RUNTIME}", f"-I{tmp_path}", tmp_path / "main.c"]
    cpp = subprocess.run(command, capture_output=True, text=True)
    assert cpp.returncode == 0, cpp.stderr


def test_c_hears_what_python_hears(tmp_path, hear_c):
    listener, cfg = speech_model(tmp_path)
    files = (tmp_path / "model.bin", tmp_path / "lexicon.bin")
    heard = []
    for samples in noise_clips():
        expected = speech.hear(listener, samples.astype(np.float32) / 32768, speech.RATE)
        result = run(hear_c, "hear", *files, data=samples.tobytes())
        assert (result.returncode, result.stdout.decode().strip()) == (0, expected)
        heard.append(expected)
    assert any(heard)
    # The silent tail sets the longest clip, so these two lengths pin it.
    longest = np.zeros(speech.WINDOW + speech.HOP * (cfg["T"] * 4 - speech.TAIL - 1), "<i2")
    assert run(hear_c, "hear", *files, data=longest.tobytes()).returncode == 0
    too_long = np.zeros(len(longest) + speech.HOP, "<i2")
    assert run(hear_c, "hear", *files, data=too_long.tobytes()).returncode == 11
    with pytest.raises(SystemExit, match="shorter clip"):
        speech.hear(listener, too_long.astype(np.float32), speech.RATE)
