import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import RUNTIME, compile_c

from corrigan38 import export, lexicon, listen_train, packing, speech, speech_metrics, tv
from corrigan38.spoken_numbers import number_words

DRIVER = Path(__file__).parent / "c" / "speech_main.c"


def test_only_the_matching_project_uses_short_commands():
    task = {
        "kind": "generate",
        "name": "tv-remote-actions",
        "values": {"action": list(tv.ACTIONS)},
    }
    assert tv.enabled(task)
    assert not tv.enabled({**task, "name": "other"})
    assert not tv.enabled({**task, "values": {}})
    assert not tv.enabled({**task, "kind": "decide"})


ROUTE_C = r"""
#include "c38_tv.h"
int main(void)
{
    char line[512], answer[100];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\n")] = 0;
        puts(c38__tv_route(line, answer, sizeof answer) ? answer : "model");
    }
    return 0;
}
"""


def expected_routes() -> dict[str, str]:
    """Each command and its routed answer, or "model" where the text model must answer."""
    commands = ["", "turn it", "turn it it", "uh turn it it!", "move", "switch it", "this"]
    commands += ["volume -5", "set volume 101", "volume 1 0", "volume 10.5", "volume"]
    commands += [*speech.NATO, "stuck", "barely", "power", "step", "switch to h d m i say"]
    commands += ["hdmi", "hdmi 5", "hdmi 1 7", "please switch to hdmi 17 now", "h d m i 0"]
    expected = {line: "[]" for line in commands}
    for n in range(101):
        for value in (str(n), " ".join(number_words(n))):
            for prefix in tv.PREFIXES:
                expected[f"{prefix} {value}"] = f'[{{"action":"volume_set","level":{n}}}]'
    expected["  SET\tVolume TO 10 please!"] = expected["volume 10"]
    expected["up a bit"] = '[{"action":"volume_up","count":1}]'
    expected["down a bit"] = '[{"action":"volume_down","count":1}]'
    expected[speech.spelled("search bravo alpha tango")] = '[{"action":"search","query":"bat"}]'
    for word in tv.DIRECT.split():
        expected[word] = f'[{{"action":"{word}"}}]'
    for word in tv.DIRECTIONS.split():
        expected[word] = f'[{{"action":"nav_{word}","count":1}}]'
    for n in range(1, 5):
        for prefix in ("hdmi", "switch to H D M I"):
            for value in (str(n), *number_words(n)):
                line = f"{prefix} {value} please"
                expected[line] = f'[{{"action":"switch_input","input":"hdmi{n}"}}]'
    model = ["netflix", "louder", "switch to hdmi 2 and mute", "turn it off", "volume up 10"]
    model += ["volume 1 and mute", "search for", "é", "a" * 128]
    return expected | {line: "model" for line in model}


def test_c_tv_routes_match_python(tmp_path, run_c):
    path = tmp_path / "route.c"
    path.write_text(export.tv_header() + ROUTE_C)
    binary = compile_c(path, tmp_path / "tv", RUNTIME)
    expected = expected_routes()
    assert [tv.route(cmd) or "model" for cmd in expected] == list(expected.values())
    assert run_c(binary, stdin="\n".join(expected) + "\n").splitlines() == list(expected.values())


def test_c_flash_lexicon_matches_trie_and_backoff(tmp_path, run_c):
    words = ["to", "two", "tune"]
    saved = {
        "classes": ["", "t", "u", "n", "ə"],
        "words": words,
        "pronunciations": {
            "to": [["t", "u"], ["t", "ə"]],
            "two": [["t", "u"]],
            "tune": [["t", "u", "n"]],
        },
        "bigrams": [[3, 0, 355], [0, 1, 350], [0, 4, 5], [1, 4, 350]],
    }
    packed = tmp_path / "lexicon.bin"
    packed.write_bytes(packing.pack(saved))
    binary = compile_c(DRIVER, tmp_path / "speech", RUNTIME)
    pairs = [(a, b) for a in range(5) for b in range(5)]
    queries = "-1 2 1 2\n-1 2 1 4\n-1 3 1 2 3\n-1 2 2 1\n"
    queries += "".join(f"{a} {b}\n" for a, b in pairs)
    result = run_c(binary, str(packed), stdin=queries).splitlines()
    assert result[:3] == words
    assert [line.split() for line in result[3:7]] == [["0", "1"], ["0"], ["2"], []]
    search = lexicon.build(saved)
    expected = [lexicon.word_score(search, a, b) for a, b in pairs]
    np.testing.assert_allclose(np.array(result[7:], float), expected, atol=1e-6)


def test_c_speech_logits_with_exact_workspace(tmp_path):
    cfg = {
        "V": 3,
        "d": 32,
        "L": 2,
        "ffn": 160,
        "H": 2,
        "KV": 1,
        "T": 10,
        "bos": 0,
        "eos": 0,
        "body": 0,
        "sep": 0,
    }
    torch.manual_seed(1)
    listen_train.export(listen_train.init_weights(cfg, "cpu"), cfg, str(tmp_path))
    path = tmp_path / "model.bin"
    lex = tmp_path / "lexicon.json"
    lex.write_text(
        json.dumps(
            {
                "classes": ["", "a", "b"],
                "words": ["a"],
                "pronunciations": {"a": [["a"]]},
                "bigrams": [],
            }
        )
    )
    listener = speech.load(path, lex)
    binary = compile_c(DRIVER, tmp_path / "speech", RUNTIME)
    mels = np.random.default_rng(1).standard_normal((40, 40)).astype(np.float32)
    data = speech.stacked(speech.levelled(mels)).tobytes()
    result = subprocess.check_output([binary, path, "forward"], input=data)
    expected = speech.step_logits(listener, mels)
    np.testing.assert_allclose(
        np.frombuffer(result, np.float32).reshape(expected.shape), expected, atol=1e-3
    )


def test_score_gate_and_nato_are_separate():
    scores = speech_metrics.real_scores(
        {1: "golf", 3: "mike", 4: "on"}, {"keep": [4, 1, 3], "heard": ["", "golf", "my key"]}
    )
    assert scores["nato_correct"] == 1 and scores["nato_clips"] == 2
    assert scores["empty"] == scores["split"] == 1
    with pytest.raises(ValueError, match="incomplete"):
        speech_metrics.real_scores({1: "on"}, {"keep": [], "heard": []})
    assert speech_metrics.gate(183, 194, 568).startswith("HOLD")
    assert speech_metrics.gate(183, 195, 568).startswith("PASS")
    with pytest.raises(ValueError):
        speech_metrics.gate(1, 2, 0)


def test_rescoring_preserves_abstentions_and_relaxes_only_single_words():
    saved = {
        "classes": ["", "a"],
        "words": ["a", "b"],
        "pronunciations": {"a": [["a"]], "b": [["a"]]},
        "bigrams": [[2, 1, 100], [1, 3, 100]],
    }
    search = lexicon.build(saved)
    assert lexicon.decode(search, np.array([[0.0, -9.0]])) == []
    assert lexicon.rescore(search, -10.0, (0,))[0] > -10.0
    assert lexicon.rescore(search, -10.0, (0, 1))[0] == -10.0


def test_weak_frames_and_competing_words_abstain_without_mutating_cached_scores():
    saved = {
        "classes": ["", "a", "b"],
        "words": ["first", "second"],
        "pronunciations": {"first": [["a"]], "second": [["b"]]},
        "bigrams": [],
    }
    search = lexicon.build(saved)
    assert lexicon.decode(search, np.empty((0, 3))) == []
    assert lexicon.decode(search, np.array([[-1.0, 0.0, -10.0]])) == []
    scores = np.array([[-6.0, 0.0, -0.05]])
    scores.setflags(write=False)
    assert lexicon.decode(search, scores) == []
    saved["pronunciations"] = {"first": [["a"], ["b"]], "second": [["a", "b"]]}
    assert lexicon.decode(lexicon.build(saved), scores) == ["first"]


def test_steady_tones_and_silence_skip_the_model():
    from types import SimpleNamespace

    listener = SimpleNamespace(model=SimpleNamespace(config={"T": 144}))
    for hz in (0, 60, 120, 440, 1000):
        audio = np.sin(np.arange(16000) * 2 * np.pi * hz / 16000).astype(np.float32) * 0.01
        assert speech.hear(listener, audio, 16000) == ""
    assert speech.hear(listener, np.zeros(0), 44100) == ""
    assert speech.hear(listener, np.zeros(159), 16000) == ""


def test_mixed_short_spans_level_independently():
    batch = np.random.default_rng(42).standard_normal((2, 32, 40)).astype(np.float32)
    spans = torch.tensor([[5, 9], [3, 29]])
    actual = listen_train.levelled(torch.from_numpy(batch), spans).numpy()
    for row, (start, end) in enumerate(spans.tolist()):
        ref = speech.levelled(batch[row, start:end])
        np.testing.assert_allclose(actual[row, start:end], ref, atol=1e-6)


def test_modal_trainer_does_not_accept_partial_results(tmp_path):
    modal = pytest.importorskip("corrigan38.modal_gpu")
    command = [sys.executable, "-c", "import sys; sys.exit(1)"]
    with pytest.raises(RuntimeError, match="exit 1"):
        list(modal.run_trainer(command, tmp_path, {"out/model.bin": b"old"}, []))
    command = [sys.executable, "-c", "import time; time.sleep(5)"]
    with pytest.raises(RuntimeError, match="cap"):
        list(modal.run_trainer(command, tmp_path, {}, [], seconds=0.1))
    with pytest.raises(SystemExit, match="positive"):
        modal.run_remote(None, {}, [], tmp_path, 5, 0)


def test_modal_small_budget_and_result_log(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    modal = pytest.importorskip("corrigan38.modal_gpu")
    monkeypatch.setattr(modal, "has_token", lambda: True)
    monkeypatch.setattr(modal, "app", SimpleNamespace(run=nullcontext))

    def fake_remote(files, args, seconds):
        assert seconds == pytest.approx(10)
        assert float(args[-1]) * 60 == pytest.approx(8)
        yield {"model.bin": b"C381", "result.json": b"{}", "train_log.jsonl": b"{}\n"}

    function = SimpleNamespace(remote_gen=fake_remote)
    modal.run_remote(function, {}, [], tmp_path, 60, 10 * modal.PER_SECOND)
    assert (tmp_path / "train_log.jsonl").read_bytes() == b"{}\n"


def test_changed_decoder_invalidates_heard_cache(tmp_path, monkeypatch):
    files = [tmp_path / n for n in ("model.bin", "lexicon.json", "data.json")]
    for path in files:
        path.write_bytes(b"test")
    key = speech_metrics.fingerprint(*files)
    (tmp_path / "heard.json").write_text(json.dumps({"fingerprint": key}))
    assert speech_metrics.current(tmp_path)
    monkeypatch.setattr(lexicon, "SINGLE_WEIGHT", 0.9)
    assert not speech_metrics.current(tmp_path)


def test_cached_replay_checks_alignment_before_scoring(tmp_path, capsys):
    from corrigan38 import speech_report

    labels = {"real_val": ["golf"]}
    cache = tmp_path / "cache.npz"
    (tmp_path / "cache.json").write_text(json.dumps(labels))
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"real_val": {"texts": ["golf"]}}))
    saved = {
        "classes": ["", "a"],
        "words": ["golf"],
        "pronunciations": {"golf": [["a"]]},
        "bigrams": [[1, 0, 1], [0, 2, 1]],
    }
    (tmp_path / "lexicon.json").write_text(json.dumps(saved))
    np.savez(cache, **{"real_val/0": np.array([[-12.0, 0.0]])})
    speech_report.replay(tmp_path, cache, "real_val", data)
    assert '"nato_correct": 1' in capsys.readouterr().out
    data.write_text(json.dumps({"real_val": {"texts": ["mike"]}}))
    with pytest.raises(ValueError, match="labels"):
        speech_report.replay(tmp_path, cache, "real_val", data)


def test_modal_timeout_after_training_keeps_complete_weights(tmp_path):
    modal = pytest.importorskip("corrigan38.modal_gpu")
    command = [sys.executable, "-c", "import time; time.sleep(5)"]
    files = {"out/model.bin": b"weights", "out/result.json": b"{}", "out/heard.json": b"partial"}
    items = list(modal.run_trainer(command, tmp_path, files, [], seconds=0.15))
    assert items[-1] == {"model.bin": b"weights", "result.json": b"{}"}
