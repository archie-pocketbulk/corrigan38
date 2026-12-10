"""Train a tiny ternary transformer and export it as model.bin (see docs/MODEL.md).

Standalone: needs only torch and numpy, so it runs the same on a laptop, a GPU box or a pod.

    python train.py --data train.json --out runs/1 --steps 3000 [--init runs/0/ckpt.pt]
"""

import argparse
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

MAGIC = b"C381"
MATRICES = ("qkv", "wo", "w13", "w2")
SHAPE_KEYS = ("V", "d", "L", "H", "KV", "ffn", "T")


def kv_heads(config: dict) -> int:
    return config.get("KV") or config["H"]


def check_config(config: dict) -> None:
    d, H = config["d"], config["H"]
    if d % H or (d // H) % 2 or d % 4 or config["ffn"] % 4 or H % kv_heads(config):
        raise SystemExit(f"bad model config: {config}")


def init_weights(config: dict, device: str) -> dict[str, torch.Tensor]:
    d, ffn = config["d"], config["ffn"]
    qkv_rows = d + 2 * kv_heads(config) * (d // config["H"])
    shapes = {"qkv": (qkv_rows, d), "wo": (d, d), "w13": (2 * ffn, d), "w2": (d, ffn)}
    weights = {"emb": torch.randn(config["V"], d) * 0.02, "nf": torch.ones(d)}
    for layer in range(config["L"]):
        weights[f"{layer}.n1"] = torch.ones(d)
        weights[f"{layer}.n2"] = torch.ones(d)
        for name, shape in shapes.items():
            weights[f"{layer}.{name}"] = torch.randn(*shape) * 0.02
    return {name: w.to(device).requires_grad_() for name, w in weights.items()}


def ternarise(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    gamma = w.abs().mean().clamp(min=1e-5)
    return (w / gamma).round().clamp(-1, 1), gamma


def int8_rows(e: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = e.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
    return torch.round(e / scale), scale


def straight_through(latent: torch.Tensor, quantised: torch.Tensor) -> torch.Tensor:
    return latent + (quantised - latent).detach()


def bit_linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    signs, gamma = ternarise(w)
    scale = 127.0 / x.abs().amax(-1, keepdim=True).clamp(min=1e-5)
    x8 = (x * scale).round().clamp(-128, 127) / scale
    return F.linear(straight_through(x, x8), straight_through(w, signs * gamma))


def rms_norm(x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * gain


def rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    a, b = x[..., :half], x[..., half:]
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


def heads(x: torch.Tensor, count: int) -> torch.Tensor:
    B, T, width = x.shape
    return x.reshape(B, T, count, width // count).transpose(1, 2)


def block(weights: dict, layer: int, config: dict, x: torch.Tensor) -> torch.Tensor:
    B, T, d = x.shape
    H, KV = config["H"], kv_heads(config)
    hd = d // H
    w = {name: weights[f"{layer}.{name}"] for name in ("n1", "n2", *MATRICES)}
    q, k, v = bit_linear(rms_norm(x, w["n1"]), w["qkv"]).split([d, KV * hd, KV * hd], -1)
    angles = torch.outer(torch.arange(T, device=x.device).float(), rope_frequencies(hd, x.device))
    q = rope(heads(q, H), angles.cos(), angles.sin())
    k = rope(heads(k, KV), angles.cos(), angles.sin()).repeat_interleave(H // KV, dim=1)
    v = heads(v, KV).repeat_interleave(H // KV, dim=1)
    attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    x = x + bit_linear(attended.transpose(1, 2).reshape(B, T, d), w["wo"])
    gate, up = bit_linear(rms_norm(x, w["n2"]), w["w13"]).chunk(2, -1)
    return x + bit_linear(F.silu(gate) * up, w["w2"])


def rope_frequencies(hd: int, device) -> torch.Tensor:
    return 1.0 / (10000 ** (torch.arange(0, hd, 2, device=device).float() / hd))


def forward(weights: dict, config: dict, ids: torch.Tensor) -> torch.Tensor:
    rows, scale = int8_rows(weights["emb"])
    embedding = straight_through(weights["emb"], rows * scale)
    x = F.embedding(ids, embedding)
    for layer in range(config["L"]):
        x = block(weights, layer, config, x)
    return rms_norm(x, weights["nf"]) @ embedding.T


def pack_ternary(signs: np.ndarray) -> np.ndarray:
    codes = (signs + 1).astype(np.uint8)
    codes = codes.reshape(codes.shape[0], -1, 4)
    return codes[..., 0] | codes[..., 1] << 2 | codes[..., 2] << 4 | codes[..., 3] << 6


def export_bin(weights: dict, config: dict, path: str) -> int:
    kv = kv_heads(config)
    version = 1 if kv == config["H"] else 2
    names = ("V", "d", "L", "H", "ffn", "T", "bos", "eos", "sep", "body")
    header = MAGIC + struct.pack("<I10i", version, *(config[n] for n in names))
    if version == 2:
        header += struct.pack("<i", kv)
    w = {name: t.detach().float().cpu() for name, t in weights.items()}
    rows, scale = int8_rows(w["emb"])
    parts = [header, rows.to(torch.int8).numpy(), scale.numpy().ravel()]
    for layer in range(config["L"]):
        mats = [ternarise(w[f"{layer}.{name}"]) for name in MATRICES]
        parts += [w[f"{layer}.n1"].numpy(), w[f"{layer}.n2"].numpy()]
        parts.append(np.array([float(gamma) for _, gamma in mats], np.float32))
        parts += [pack_ternary(signs.to(torch.int8).numpy()) for signs, _ in mats]
    parts.append(w["nf"].numpy())
    with open(path, "wb") as f:
        for part in parts:
            data = part if isinstance(part, bytes) else np.ascontiguousarray(part).tobytes()
            f.write(data + b"\0" * (-len(data) % 4))
    return os.path.getsize(path)


def to_tensors(rows: list[dict], T: int, device: str) -> dict[str, torch.Tensor]:
    length = min(T + 1, max(len(row["ids"]) for row in rows))
    width = max(len(row.get("options", [0])) for row in rows)
    out = {
        "ids": torch.zeros(len(rows), length, dtype=torch.long),
        "mask": torch.zeros(len(rows), length - 1),
        "body": torch.zeros(len(rows), dtype=torch.long),
        "options": torch.zeros(len(rows), width, dtype=torch.long),
        "target": torch.zeros(len(rows), width),
        "valid": torch.zeros(len(rows), width, dtype=torch.bool),
    }
    for n, row in enumerate(rows):
        ids = row["ids"][:length]
        body = min(row["b"], len(ids) - 2)
        out["ids"][n, : len(ids)] = torch.tensor(ids)
        out["mask"][n, body : len(ids) - 1] = 1
        out["body"][n] = body
        options = row.get("options", [])
        out["options"][n, : len(options)] = torch.tensor(options, dtype=torch.long)
        out["target"][n, : len(options)] = torch.tensor(row.get("soft", []))
        out["valid"][n, : len(options)] = True
    return {name: t.to(device) for name, t in out.items()}


def loss_of(weights: dict, config: dict, batch: dict, decide: bool) -> torch.Tensor:
    logits = forward(weights, config, batch["ids"][:, :-1]).float()
    if decide:
        at_body = logits[torch.arange(len(logits)), batch["body"]]
        picked = at_body.gather(1, batch["options"]).masked_fill(~batch["valid"], -1e4)
        return -(batch["target"] * picked.log_softmax(-1)).sum(-1).mean()
    ce = F.cross_entropy(logits.flatten(0, 1), batch["ids"][:, 1:].flatten(), reduction="none")
    mask = batch["mask"].flatten()
    return (ce * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def validation_loss(weights: dict, config: dict, rows: dict, decide: bool) -> float:
    total, count = 0.0, len(rows["ids"])
    for start in range(0, count, 256):
        chunk = {name: t[start : start + 256] for name, t in rows.items()}
        total += float(loss_of(weights, config, chunk, decide)) * len(chunk["ids"])
    return total / count


def make_optimizer(weights: dict, lr: float) -> torch.optim.AdamW:
    decayed = [w for name, w in weights.items() if w.ndim == 2 and name != "emb"]
    plain = [w for name, w in weights.items() if not (w.ndim == 2 and name != "emb")]
    groups = [{"params": decayed, "weight_decay": 0.02}, {"params": plain, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def load_init(weights: dict, config: dict, path: str) -> None:
    checkpoint = torch.load(path, map_location="cpu")
    old = checkpoint["config"]
    if any(old.get(key) != config.get(key) for key in SHAPE_KEYS):
        raise SystemExit(f"--init {path} has a different model shape; train from scratch")
    with torch.no_grad():
        for name, w in weights.items():
            w.copy_(checkpoint["weights"][name])


def emit(row: dict, log) -> None:
    line = json.dumps(row)
    print(line, flush=True)
    log.write(line + "\n")
    log.flush()


def save_best(weights: dict, config: dict, out: str) -> None:
    plain = {name: w.detach().cpu() for name, w in weights.items()}
    torch.save({"config": config, "weights": plain}, os.path.join(out, "ckpt.pt"))
    export_bin(weights, config, os.path.join(out, "model.bin"))


def train(args: argparse.Namespace) -> dict:
    with open(args.data) as f:
        data = json.load(f)
    config = data["config"]
    check_config(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    weights = init_weights(config, device)
    if args.init:
        load_init(weights, config, args.init)
    decide = "options" in data["train"][0]
    rows = to_tensors(data["train"], config["T"], device)
    val = to_tensors(data["val"], config["T"], device) if data["val"] else None
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_log.jsonl"), "w") as log:
        emit({"info": "start", "device": device, "train": len(data["train"])}, log)
        result = run_steps(args, weights, config, rows, val, decide, log)
        result["device"] = device
        emit(result, log)
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(result, f)
    return result


def schedule(args: argparse.Namespace, step: int, started: float) -> tuple[float, float]:
    progress = step / args.steps
    if args.max_min:
        progress = max(progress, (time.time() - started) / (args.max_min * 60))
    cosine = 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return args.lr * min(1.0, step / 100) * cosine, progress


def train_step(weights, config, batch, optimizer, decide) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
        loss = loss_of(weights, config, batch, decide)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(weights.values()), 1.0)
    optimizer.step()
    return loss.detach()


def run_steps(args, weights, config, rows, val, decide, log) -> dict:
    optimizer = make_optimizer(weights, args.lr)
    device = rows["ids"].device
    generator = torch.Generator(device=device).manual_seed(args.seed)
    started, best, best_step, smoothed = time.time(), math.inf, 0, None
    for step in range(1, args.steps + 1):
        lr, progress = schedule(args, step, started)
        for group in optimizer.param_groups:
            group["lr"] = lr
        pick = torch.randint(
            0, len(rows["ids"]), (args.batch,), generator=generator, device=device
        )
        batch = {name: t[pick] for name, t in rows.items()}
        loss = train_step(weights, config, batch, optimizer, decide)
        smoothed = loss if smoothed is None else 0.98 * smoothed + 0.02 * loss
        last = step == args.steps or progress >= 1
        if step % args.eval_every and not last:
            continue
        score = validation_loss(weights, config, val, decide) if val else float(smoothed)
        row = {"step": step, "loss": round(float(smoothed), 4), "val": round(score, 4)}
        row["t"] = round(time.time() - started, 1)
        if score < best:
            best = score
            best_step = step
            row["best"] = True
            save_best(weights, config, args.out)
        emit(row, log)
        if last:
            break
    size = os.path.getsize(os.path.join(args.out, "model.bin"))
    return {
        "done": True,
        "best_val": round(best, 4),
        "best_step": best_step,
        "steps": step,
        "seconds": round(time.time() - started, 1),
        "bytes": size,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Train a corrigan38 model.")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--init", help="ckpt.pt of an earlier run with the same shape")
    parser.add_argument("--max-min", type=float, default=0, help="time cap in minutes")
    return train(parser.parse_args(argv))


if __name__ == "__main__":
    main()
