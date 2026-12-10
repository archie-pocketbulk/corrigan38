from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import RUNTIME, compile_c

from corrigan38 import reference, sizing, train

PROMPT = [1, 3, 17, 42, 99, 4, 120, 7]


def random_model(path: Path, kv: int) -> tuple[dict, dict]:
    config = {"V": 300, "d": 32, "L": 2, "H": 2, "KV": kv, "ffn": 64, "T": 24, **sizing.SPECIALS}
    torch.manual_seed(0)
    weights = train.init_weights(config, "cpu")
    with torch.no_grad():
        for w in weights.values():
            w.add_(torch.randn_like(w) * 0.05)
    train.export_bin(weights, config, str(path))
    return weights, config


@pytest.mark.parametrize("kv", [2, 1])
def test_torch_matches_numpy_reference(tmp_path, kv):
    weights, config = random_model(tmp_path / "model.bin", kv)
    with torch.no_grad():
        expected = train.forward(weights, config, torch.tensor([PROMPT]))[0, -1].numpy()
    model = reference.load((tmp_path / "model.bin").read_bytes())
    float_cache, _ = reference.prompt_logits(model, PROMPT, kv8=False)
    int8_cache, _ = reference.prompt_logits(model, PROMPT)
    assert np.abs(expected - float_cache).max() < 1e-3
    assert np.abs(expected - int8_cache).max() < 0.05 * np.abs(expected).max()


@pytest.mark.parametrize("kv", [2, 1])
def test_c_runtime_matches_numpy_reference(tmp_path, run_c, kv):
    _, config = random_model(tmp_path / "model.bin", kv)
    binary = compile_c(
        Path(__file__).parent / "c" / "model_main.c", tmp_path / "model_main", RUNTIME
    )
    lines = run_c(binary, str(tmp_path / "model.bin"), *map(str, PROMPT)).splitlines()
    model = reference.load((tmp_path / "model.bin").read_bytes())
    logits, _ = reference.prompt_logits(model, PROMPT)
    assert int(lines[0]) == sizing.workspace_bytes(config)
    assert np.abs(np.array(lines[1].split(), float) - logits).max() < 1e-3
    assert [int(t) for t in lines[2].split()] == reference.generate(model, PROMPT)
    expected = reference.decide(model, PROMPT, [5, 6, 7])
    assert np.abs(np.array(lines[3].split(), float) - expected).max() < 1e-4


def test_file_size_formula(tmp_path):
    for kv in (2, 1):
        _, config = random_model(tmp_path / "model.bin", kv)
        assert sizing.file_bytes(config) == (tmp_path / "model.bin").stat().st_size
