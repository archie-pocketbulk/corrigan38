"""Bounded speech fine-tuning on cached mel features. No network or automatic promotion."""

import argparse
import json
import math
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import listen_train as stt
from . import room, speech, train


def batches(data: dict, size: int, rng: np.random.Generator) -> Iterator[list[int]]:
    lengths = np.array([len(clip) for clip in data["clips"]])
    if not len(lengths) or size < 1:
        raise ValueError("need training clips and a positive batch size")
    while True:
        order = rng.permutation(len(lengths))
        # Local sorting reduces padding without sorting an entire epoch by duration.
        for start in range(0, len(order), size * 10):
            block = order[start : start + size * 10]
            ranked = block[np.argsort(lengths[block])]
            groups = [ranked[i : i + size] for i in range(0, len(block), size)]
            for index in rng.permutation(len(groups)):
                yield groups[index].tolist()


def stretch(batch: tuple, factor: float, limit: int) -> tuple:
    mels, targets, lengths, spans = batch
    frames = round(mels.shape[1] * factor / speech.STACK) * speech.STACK
    frames = min(limit, max(speech.STACK, frames))
    scaled = spans.double() * frames / mels.shape[1]
    warped = F.interpolate(mels.transpose(1, 2), size=frames, mode="linear", align_corners=False)
    return warped.transpose(1, 2), targets, lengths, scaled.round().long()


def training_batch(data, picks, limit, rng, vary_speed, device, bank, recordings=None) -> tuple:
    batch = stt.batch_of(data, picks, limit, rng, 40)
    if vary_speed and rng.random() < 0.5:
        batch = stretch(batch, rng.uniform(0.87, 1.15), limit)
    frames = batch[0].to(device)
    if recordings is not None and rng.random() < 0.30:
        return room.augment(frames, recordings), *batch[1:]
    with torch.device(device):
        noisy = stt.augment(frames, bank)
        clean_mix = torch.where(torch.rand(len(picks), 1, 1) < 0.5, noisy, frames)
    return clean_mix, *batch[1:]


@torch.no_grad()
def validate(weights: dict, config: dict, data: dict, device: str) -> float:
    limit = config["T"] * speech.STACK
    rng = np.random.default_rng(0)
    count = len(data["clips"])
    if not count:
        raise ValueError("need nonempty real_val for speech adaptation")
    total = 0.0
    for start in range(0, count, 64):
        picks = list(range(start, min(count, start + 64)))
        batch = stt.batch_of(data, picks, limit, rng, 0)
        pad = math.ceil(speech.TAIL / speech.STACK) * speech.STACK
        mels = F.pad(batch[0], (0, 0, 0, pad), value=stt.LOG_SILENCE)
        padded = (mels[:, :limit], *batch[1:])
        loss = stt.ctc_loss(weights, config, padded, device, tail=speech.TAIL)
        total += float(loss) * len(picks)
    return total / count


def evaluate(models, config, val, device, best, step, out) -> dict:
    scores = {}
    for name, weights in models.items():
        value = validate(weights, config, val, device)
        if not math.isfinite(value):
            raise ValueError(f"non-finite {name} validation loss at step {step}")
        scores[name] = round(value, 5)
        if value < best["best_val"]:
            best.update(best_val=value, best_step=step, picked=name)
            stt.save_best(weights, config, out)
    return scores


def update(weights, average, config, batch, optimizer, device) -> torch.Tensor:
    loss = stt.ctc_loss(weights, config, batch, device, tail=speech.TAIL)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(weights.values()), 1.0)
    optimizer.step()
    with torch.no_grad():
        torch._foreach_lerp_(list(average.values()), list(weights.values()), 0.01)
    return loss.detach()


def fit(args, weights, config, training, val, device, log, recordings=None) -> dict:
    optimizer = train.make_optimizer(weights, args.lr)
    rng = np.random.default_rng(args.seed)
    picks = batches(training, 64, rng)
    bank = stt.noise_bank().to(device)
    limit = config["T"] * speech.STACK
    average = {key: value.detach().clone() for key, value in weights.items()}
    best = {"best_val": math.inf}
    evaluate({"initial": weights}, config, val, device, best, 0, args.out)
    train.emit({"info": "initial", **best}, log)
    smoothed, evaluated, count = None, 0.0, 0
    started = time.time()
    for step in range(1, args.steps + 1):
        lr, progress = train.schedule(args, step, started)
        for group in optimizer.param_groups:
            group["lr"] = lr
        batch = training_batch(
            training, next(picks), limit, rng, args.stretch, device, bank, recordings
        )
        count += len(batch[0])
        loss = update(weights, average, config, batch, optimizer, device)
        smoothed = loss if smoothed is None else smoothed.lerp(loss, 0.02)
        if step % 300 and progress < 1:
            continue
        if not math.isfinite(float(smoothed)):
            raise ValueError(f"non-finite training loss at step {step}")
        checking = time.time()
        models = {"raw": weights, "ema": average}
        scores = evaluate(models, config, val, device, best, step, args.out)
        evaluated += time.time() - checking
        seconds = time.time() - started
        elapsed = seconds - evaluated
        row = dict(step=step, loss=round(float(smoothed), 5), t=round(seconds, 3), clips=count)
        row.update(ms_step=round(elapsed * 1000 / step, 3), clips_s=round(count / elapsed, 1))
        train.emit({**row, **scores, **best, "eval_s": round(evaluated, 3)}, log)
        if progress >= 1 or step - best["best_step"] >= args.patience:
            break
    reason = "steps" if step == args.steps else "time" if progress >= 1 else "patience"
    return dict(done=True, steps=step, seconds=round(seconds, 3), stop=reason, **best)


def options(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("data", "parts", "init", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--max-min", type=float, required=True, help="training loop time limit")
    parser.add_argument("--stretch", action="store_true", help="use the second-stage recipe")
    parser.add_argument("--session", type=Path, action="append", help="training ZIP, repeatable")
    parser.add_argument("--background", type=Path, action="append", help="background-only WAV")
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_min) or args.max_min <= 0:
        parser.error("choose a finite positive --max-min")
    if args.stretch:
        args.seed, args.lr, args.steps, args.patience = 72, 0.00009, 8000, 3000
    else:
        args.seed, args.lr, args.steps, args.patience = 38, 0.00015, 6000, 2400
    if args.out.exists():
        parser.error("choose a new output directory to keep the original checkpoint")
    return args


def main(argv: list[str] | None = None) -> None:
    args = options(argv)
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = json.loads(args.data.read_text())
    config = data["config"]
    train.check_config(config)
    weights = stt.init_weights(config, device)
    train.load_init(weights, config, str(args.init))
    training = stt.load_set(args.parts, data["train"])
    val = stt.load_set(args.parts, data["real_val"])
    added, recordings = 0, None
    if args.session:
        from .field import supplement

        lex = json.loads(args.data.with_name("lexicon.json").read_text())
        added = supplement(training, args.session, lex, config)
    if args.background:
        recordings = room.load_backgrounds(args.background, config["T"] * speech.STACK, device)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "train_log.jsonl").open("x") as log:
        row = dict(info="loaded", device=device, load_s=round(time.perf_counter() - started, 3))
        row.update(batch=64, train=len(training["clips"]), validation=len(val["clips"]))
        row.update(stretch=args.stretch, seed=args.seed, lr=args.lr, max_min=args.max_min)
        row.update(session_rows=added, backgrounds=0 if recordings is None else len(recordings))
        train.emit(row, log)
        result = fit(args, weights, config, training, val, device, log, recordings)
        train.emit(result, log)
    (args.out / "result.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
