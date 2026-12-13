import json

import numpy as np
import pytest
import torch

from corrigan38 import adapt, listen_train, sizing, speech


def test_grouped_batches_cover_epoch_and_stretch_preserves_labels():
    clips = [torch.zeros(n, speech.MELS) for n in range(20, 61)]
    data = {"clips": clips, "targets": [[1]] * len(clips)}
    rng = np.random.default_rng(38)
    groups = adapt.batches(data, 4, rng)
    for _ in range(2):
        assert sorted(i for _ in range(11) for i in next(groups)) == list(range(41))
    batch = listen_train.batch_of(data, [0, 12], 48, rng, 0)
    frames, targets, lengths, spans = adapt.stretch(batch, 1.125, 48)
    assert frames.shape == (2, 36, speech.MELS)
    assert spans.tolist() == [[0, 22], [0, 36]]
    assert targets is batch[1] and lengths is batch[2]
    assert adapt.stretch(batch, 2, 48)[0].shape[1] == 48


def test_speech_adaptation_counts_clips_and_skips_test_data(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = dict(V=5, d=16, L=1, H=2, KV=1, ffn=32, T=32, **sizing.SPECIALS)
    weights = listen_train.init_weights(config, "cpu")
    listen_train.save_best(weights, config, tmp_path)
    part = {"parts": ["tiny"], "keep": [0, 1], "targets": [[1], [2]]}
    frames = np.random.default_rng(1).normal(size=(85, speech.MELS)).astype(np.float16)
    np.savez(tmp_path / "tiny.npz", mels=frames, lengths=[40, 45])
    data = {"config": config, "train": part, "real_val": part}
    (tmp_path / "data.json").write_text(json.dumps(data))
    out = tmp_path / "new"
    args = [
        "--data",
        str(tmp_path / "data.json"),
        "--init",
        str(tmp_path / "ckpt.pt"),
        "--parts",
        str(tmp_path),
        "--out",
        str(out),
        "--stretch",
    ]
    with pytest.raises(SystemExit):
        adapt.main([*args, "--max-min", "0"])
    adapt.main([*args, "--max-min", "0.000000001"])
    log = [json.loads(row) for row in (out / "train_log.jsonl").read_text().splitlines()]
    assert log[-2]["clips"] == 2 and log[-2]["step"] == 1
    assert log[-2]["clips_s"] > 0 and log[-1]["stop"] == "time"
    assert log[-1]["best_val"] <= log[1]["best_val"]
    assert (out / "model.bin").stat().st_size == (tmp_path / "model.bin").stat().st_size
    with pytest.raises(SystemExit):
        adapt.main([*args, "--max-min", "1"])
