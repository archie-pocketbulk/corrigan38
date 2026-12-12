"""Run model.bin with numpy only. The C runtime is tested against this, and eval and run use it."""

import struct
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

MAGIC = b"C381"
F32 = np.float32


@dataclass
class Model:
    config: dict
    emb: np.ndarray
    emb_scale: np.ndarray
    layers: list[dict]
    final_norm: np.ndarray
    frequencies: np.ndarray


def reader(blob: bytes, offset: int) -> Callable[[type, int], np.ndarray]:
    def take(dtype, count: int) -> np.ndarray:
        nonlocal offset
        array = np.frombuffer(blob, dtype=dtype, count=count, offset=offset)
        offset += (array.nbytes + 3) // 4 * 4
        return array

    return take


def unpack_ternary(packed: np.ndarray, rows: int, cols: int) -> np.ndarray:
    packed = packed.reshape(rows, cols // 4)
    codes = np.stack([(packed >> shift) & 3 for shift in (0, 2, 4, 6)], -1)
    return codes.reshape(rows, cols).astype(F32) - 1


def load(blob: bytes) -> Model:
    if blob[:4] != MAGIC:
        raise ValueError("not a corrigan38 model: the file does not start with C381")
    (version,) = struct.unpack_from("<I", blob, 4)
    names = ("V", "d", "L", "H", "ffn", "T", "bos", "eos", "sep", "body")
    config = dict(zip(names, struct.unpack_from("<10i", blob, 8), strict=True))
    config["KV"] = struct.unpack_from("<i", blob, 48)[0] if version == 2 else config["H"]
    V, d, ffn = config["V"], config["d"], config["ffn"]
    hd = d // config["H"]
    kvd = config["KV"] * hd
    take = reader(blob, 52 if version == 2 else 48)
    emb = take(np.int8, V * d).reshape(V, d).astype(F32)
    emb_scale = take(F32, V)
    shapes = ((d + 2 * kvd, d), (d, d), (2 * ffn, d), (d, ffn))
    layers = []
    for _ in range(config["L"]):
        layer = {"n1": take(F32, d), "n2": take(F32, d), "gamma": take(F32, 4)}
        layer["mats"] = [unpack_ternary(take(np.uint8, o * k // 4), o, k) for o, k in shapes]
        layers.append(layer)
    frequencies = 1.0 / (10000 ** (np.arange(0, hd, 2) / hd))
    return Model(config, emb, emb_scale, layers, take(F32, d), frequencies)


def rms_norm(x: np.ndarray, gain: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).mean() + F32(1e-6)) * gain


def ternary_matvec(matrix: np.ndarray, gamma: F32, h: np.ndarray) -> np.ndarray:
    scale = F32(127) / F32(max(np.abs(h).max(), 1e-5))
    q = np.clip(np.round(h * scale), -128, 127)
    return (matrix @ q) * (gamma / scale)


def int8_round_trip(x: np.ndarray) -> np.ndarray:
    scale = F32(max(np.abs(x).max(), 1e-8)) / F32(127)
    return np.clip(np.round(x / scale), -127, 127) * scale


def rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    a, b = x[:, :half], x[:, half:]
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], -1)


def new_cache(model: Model) -> dict:
    c = model.config
    shape = (c["L"], c["T"], c["KV"], c["d"] // c["H"])
    return {"k": np.zeros(shape, F32), "v": np.zeros(shape, F32)}


def attention(
    model: Model, cache: dict, layer: int, qkv: np.ndarray, pos: int, kv8: bool
) -> np.ndarray:
    c = model.config
    H, KV, d = c["H"], c["KV"], c["d"]
    hd = d // H
    angles = pos * model.frequencies
    cos, sin = np.cos(angles).astype(F32), np.sin(angles).astype(F32)
    q = rope(qkv[:d].reshape(H, hd), cos, sin)
    k = rope(qkv[d : d + KV * hd].reshape(KV, hd), cos, sin)
    v = qkv[d + KV * hd :].reshape(KV, hd)
    for j in range(KV):
        cache["k"][layer, pos, j] = int8_round_trip(k[j]) if kv8 else k[j]
        cache["v"][layer, pos, j] = int8_round_trip(v[j]) if kv8 else v[j]
    keys = np.repeat(cache["k"][layer, : pos + 1], H // KV, axis=1)
    values = np.repeat(cache["v"][layer, : pos + 1], H // KV, axis=1)
    scores = np.einsum("hd,thd->ht", q, keys) / F32(np.sqrt(hd))
    weights = np.exp(scores - scores.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    return np.einsum("ht,thd->hd", weights, values).reshape(d)


def step(model: Model, cache: dict, token: int, pos: int, kv8: bool = True) -> np.ndarray:
    return step_from(model, cache, model.emb[token] * model.emb_scale[token], pos, kv8)


def step_from(model: Model, cache: dict, x: np.ndarray, pos: int, kv8: bool = True) -> np.ndarray:
    """The logits for the input vector x at position pos; speech feeds frames this way."""
    ffn = model.config["ffn"]
    for index, layer in enumerate(model.layers):
        gamma, mats = layer["gamma"], layer["mats"]
        qkv = ternary_matvec(mats[0], gamma[0], rms_norm(x, layer["n1"]))
        x = x + ternary_matvec(mats[1], gamma[1], attention(model, cache, index, qkv, pos, kv8))
        gate_up = ternary_matvec(mats[2], gamma[2], rms_norm(x, layer["n2"]))
        gate, up = gate_up[:ffn], gate_up[ffn:]
        x = x + ternary_matvec(mats[3], gamma[3], gate / (1 + np.exp(-gate)) * up)
    return model.emb_scale * (model.emb @ rms_norm(x, model.final_norm))


def prompt_logits(model: Model, prompt: list[int], kv8: bool = True) -> tuple[np.ndarray, dict]:
    cache = new_cache(model)
    for pos, token in enumerate(prompt):
        logits = step(model, cache, token, pos, kv8)
    return logits, cache


def generate(model: Model, prompt: list[int]) -> list[int]:
    T, eos = model.config["T"], model.config["eos"]
    logits, cache = prompt_logits(model, prompt)
    out: list[int] = []
    while len(prompt) + len(out) < T:
        token = int(np.argmax(logits))
        if token == eos:
            break
        out.append(token)
        if len(prompt) + len(out) >= T:
            break
        logits = step(model, cache, token, len(prompt) + len(out) - 1)
    return out


def decide(model: Model, prompt: list[int], options: list[int]) -> np.ndarray:
    logits, _ = prompt_logits(model, prompt)
    picked = logits[options]
    weights = np.exp(picked - picked.max())
    return weights / weights.sum()


def tags(model: Model, prompt: list[int], first: int, tag_ids: list[int]) -> list[int]:
    """The best tag, as an index into tag_ids, at each position from first on."""
    cache = new_cache(model)
    found = []
    for pos, token in enumerate(prompt):
        logits = step(model, cache, token, pos)
        if pos >= first:
            found.append(int(np.argmax(logits[tag_ids])))
    return found
