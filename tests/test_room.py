import io
import json
import wave
import zipfile

import numpy as np
import pytest
import torch

from corrigan38 import field, room, speech


def test_mix_uses_power_and_muffling_only_reduces_high_bands():
    x = torch.zeros(2, 20, speech.MELS)
    y = torch.ones_like(x)
    mixed = room.mix(x, y, torch.tensor([0.0, 10.0]))
    torch.testing.assert_close(mixed.exp()[:, 0, 0], torch.tensor([2.0, 1.1]))
    low = room.muffle(mixed, torch.tensor([20]), torch.tensor([10]))
    torch.testing.assert_close(low[:, :, :21], mixed[:, :, :21])
    torch.testing.assert_close(low.exp()[:, :, -1], mixed.exp()[:, :, -1] / 10)
    assert torch.isfinite(room.augment(x, y)).all()
    with pytest.raises(ValueError, match="longest"):
        room.augment(x, y[:, :19])


def make_zip(folder, split, text="up"):
    path = folder / (split + ".zip")
    samples = (10000 * np.sin(np.arange(16000) * 0.22)).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(samples.tobytes())
    clip = {"id": "take-01", "text": text, "expected": [], "condition": "room"}
    with zipfile.ZipFile(path, "w") as out:
        out.writestr("session.json", json.dumps(dict(split=split, clips=[clip])))
        out.writestr("take-01.txt", text)
        out.writestr("take-01.wav", buf.getvalue())
    (folder / "background.wav").write_bytes(buf.getvalue())
    return path


def test_test_session_is_never_training_data(tmp_path):
    held = make_zip(tmp_path, "test")
    examples = {"clips": [], "targets": []}
    config = {"V": 3, "T": 144}
    saved = {"classes": ["", "ʌ", "p"], "pronunciations": {"up": [["ʌ", "p"]]}}
    assert len(field.read(held, "test")[0]["audio"]) == 16000
    with pytest.raises(ValueError, match="marked test"):
        field.supplement(examples, held, saved, config)
    with pytest.raises(ValueError, match="lexicon"):
        field.supplement(examples, make_zip(tmp_path, "train", "missing"), saved, config)
    assert not examples["clips"]
    assert field.supplement(examples, make_zip(tmp_path, "train"), saved, config) == 1
    assert examples["targets"] == [[1, 2]]
    tracks = room.load_backgrounds([tmp_path / "background.wav"], 90, "cpu")
    assert tracks.shape == (1, 90, speech.MELS)


def test_session_replay_rejects_duplicate_and_mixed_splits(tmp_path):
    train = make_zip(tmp_path, "train")
    with pytest.raises(ValueError, match="duplicate"):
        field.read_many([train, train], "train")
    with pytest.raises(ValueError, match="marked test"):
        field.read_many([train, make_zip(tmp_path, "test")], "train")
