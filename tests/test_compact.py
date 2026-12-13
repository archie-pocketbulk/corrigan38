import json

import pytest
import torch

from corrigan38 import compact, sizing, train
from corrigan38.tokenizer import PIECE0, Tokenizer


def test_shrink_reuses_correct_embedding_rows_and_retains_training_answers(tmp_path):
    tok = Tokenizer([" café", " switch", " lamp", " answer"])
    config = dict(V=tok.V, d=16, L=1, H=2, KV=1, ffn=32, T=24, **sizing.SPECIALS)
    weights = train.init_weights(config, "cpu")
    torch.save({"config": config, "weights": weights}, tmp_path / "ckpt.pt")
    (tmp_path / "tokenizer.json").write_text(json.dumps({"pieces": tok.pieces}))
    sentence = "café switch switch"
    ids, body = tok.example(sentence, "answer")
    long_ids, long_body = tok.example(" ".join(["café"] * 8), "answer")
    training = [{"ids": ids, "b": body}] * 10 + [{"ids": long_ids, "b": long_body}]
    check, index = tok.example("lamp", "answer")
    held = [{"ids": check, "b": index}] * 20
    data = {"config": config, "train": training, "val": held}
    (tmp_path / "train.json").write_text(json.dumps(data))
    out = tmp_path / "candidate"
    report = compact.prepare(tmp_path, tmp_path, out, 2)
    saved = torch.load(out / "init.pt", weights_only=True)
    small = Tokenizer(json.loads((out / "tokenizer.json").read_text())["pieces"])
    assert small.pieces == [" switch", " answer"]
    assert report["train_over_context"] == 1
    assert report["bytes"] == sizing.file_bytes(saved["config"]) < report["before_bytes"]
    actual = json.loads((out / "train.json").read_text())
    assert actual["val"][0]["ids"] == small.example("lamp", "answer")[0]
    ids, body = small.example(sentence, "answer")
    assert actual["train"] == [{"ids": ids, "b": body}] * 10
    keep = [*range(PIECE0), PIECE0 + 1, PIECE0 + 3]
    torch.testing.assert_close(saved["weights"]["emb"], weights["emb"][keep])
    with pytest.raises(FileExistsError):
        compact.prepare(tmp_path, tmp_path, out, 2)


def test_never_prune_an_answer_piece_or_relabel_tag_rows():
    tok = Tokenizer([" a", " b", " c"])
    ids, body = tok.example("c", "a b")
    with pytest.raises(ValueError, match="at least 2"):
        compact.select(tok, [{"ids": ids, "b": body}], 1)
    with pytest.raises(ValueError, match="untagged"):
        compact.select(tok, [{"ids": ids, "at": [3]}], 2)
