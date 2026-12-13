import numpy as np
import torch

from corrigan38 import intent, listen_train, sizing, speech


def test_masked_intent_ignores_unlabelled_and_padding():
    head = torch.nn.Linear(4, 3)
    frames = torch.randn(2, 32, 4, requires_grad=True)
    bounds = torch.tensor([[12, 32], [0, 60]])
    ignored = torch.tensor([-1, -1])
    assert intent.loss(frames, bounds, ignored, head).item() == 0
    intent.loss(frames, bounds, torch.tensor([1, -1]), head).backward()
    assert not frames.grad[1].any()
    assert not frames.grad[0, : 12 // speech.STACK].any()
    assert not frames.grad[0, (32 + speech.TAIL) // speech.STACK :].any()
    assert frames.grad[0].any()


def test_disabled_head_matches_ctc_and_export_is_unchanged(tmp_path):
    cfg = dict(V=5, d=16, L=1, H=2, KV=1, ffn=32, T=32, **sizing.SPECIALS)
    weights = listen_train.init_weights(cfg, "cpu")
    data = {"clips": [torch.randn(40, speech.MELS)], "targets": [[1]]}
    batch = listen_train.batch_of(data, [0], 80, np.random.default_rng(42), 0)
    original = listen_train.ctc_loss(weights, cfg, batch, "cpu", tail=speech.TAIL)
    labels = torch.tensor([1])
    head = torch.nn.Linear(16, 3)
    torch.testing.assert_close(intent.joint(weights, cfg, batch, labels, head, 0), original)
    listen_train.export(weights, cfg, tmp_path)
    before = (tmp_path / "model.bin").read_bytes()
    intent.joint(weights, cfg, batch, labels, head, 0.1).backward()
    assert head.weight.grad.any()
    listen_train.export(weights, cfg, tmp_path)
    assert (tmp_path / "model.bin").read_bytes() == before
