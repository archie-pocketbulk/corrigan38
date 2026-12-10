"""Pick the model shape from the data, and the flash and RAM it needs (docs/MODEL.md)."""

SPECIALS = {"bos": 1, "eos": 2, "sep": 3, "body": 4}
ESP32_S3 = {"flash": 3_000_000, "ram": 220_000}


def pad4(n: int) -> int:
    return (n + 3) // 4 * 4


def head_size(config: dict) -> int:
    return config["d"] // config["H"]


def parameters(config: dict) -> int:
    d, ffn, L = config["d"], config["ffn"], config["L"]
    kvd = config["KV"] * head_size(config)
    return L * ((2 * d + 2 * kvd) * d + 3 * d * ffn) + config["V"] * d + (2 * L + 1) * d


def file_bytes(config: dict) -> int:
    d, ffn, V = config["d"], config["ffn"], config["V"]
    kvd = config["KV"] * head_size(config)
    shapes = ((d + 2 * kvd, d), (d, d), (2 * ffn, d), (d, ffn))
    layer = 8 * d + 16 + sum(pad4(rows * cols // 4) for rows, cols in shapes)
    header = 48 if config["KV"] == config["H"] else 52
    return header + pad4(V * d) + 4 * V + config["L"] * layer + 4 * d


def workspace_bytes(config: dict) -> int:
    d, ffn, L, T, KV, V = (config[k] for k in ("d", "ffn", "L", "T", "KV", "V"))
    hd = head_size(config)
    floats = 2 * L * T * KV + 5 * d + 2 * KV * hd + 3 * ffn + T + V + hd
    return 4 * floats + max(d, ffn) + 2 * L * T * KV * hd + 4


def fits_s3(config: dict) -> bool:
    return file_bytes(config) <= ESP32_S3["flash"] and workspace_bytes(config) <= ESP32_S3["ram"]


def context(lengths: list[int], cap: int = 256) -> int:
    ordered = sorted(lengths)
    p97 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.97))]
    return max(24, min(cap, -(-(p97 + 2) // 8) * 8))


def candidates(target: int, V: int, T: int, kv_mode: str) -> list[dict]:
    scored = []
    for d in (32, 48, 64, 80, 96, 112, 128, 160, 192, 256):
        H = d // (16 if d <= 96 else 32)
        KV = 1 if kv_mode == "one" else H // 2 if H % 2 == 0 else H
        ffn = 4 * round(d * 8 / 3 / 4)
        for L in range(1, 13):
            config = {"V": V, "d": d, "L": L, "H": H, "KV": KV, "ffn": ffn, "T": T, **SPECIALS}
            total = parameters(config)
            error = abs(total - target) / target
            if error > 0.25:
                continue
            embedding_share = V * d / total
            penalty = max(0.0, embedding_share - 0.45) + (0.08 if L < 2 else 0)
            penalty += 0.04 * max(0, L - 5) + (0.05 if d < 48 else 0)
            scored.append((error + penalty, config))
    return [config for _, config in sorted(scored, key=lambda pair: pair[0])]


def plan(pairs: int, avg_tokens: float, json_output: bool, V: int, T: int) -> dict:
    target = (150_000 + pairs * avg_tokens / 3) * (1.5 if json_output else 1)
    target = max(100_000, min(2_000_000, round(target / 10_000) * 10_000))
    for kv_mode in ("half", "one"):
        fitting = [c for c in candidates(target, V, T, kv_mode) if fits_s3(c)]
        if fitting:
            config = fitting[0]
            break
    else:
        raise SystemExit(
            f"no model of about {target // 1000}k parameters with context {T} fits an ESP32-S3; "
            "lower input_max/output_max in task.yaml"
        )
    epochs = 30 if pairs > 12_000 else 45
    steps = max(3000, min(24_000, round(pairs * 0.95 * epochs / 32)))
    return {
        "config": config,
        "steps": steps,
        "batch": 32,
        "lr": 0.0015 if config["d"] >= 96 else 0.002,
    }
