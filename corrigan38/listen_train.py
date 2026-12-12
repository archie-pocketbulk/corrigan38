"""Train the speech-to-text model (docs/MODEL.md): log-mel frames in, CTC over phonemes out, then
hear the held-out clips through the lexicon. Every batch gets fresh gain, echo, noise and masks,
so clean TTS audio sounds more like a room. python -m corrigan38.listen_train --data data.json
--lexicon lexicon.json --parts <folder of part .npz files> --out speech"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import speech, speech_metrics, train

LOG_SILENCE = math.log(speech.SILENCE)
ECHO_FRAMES = 80
# frames of silence or noise that may come before and after a clip, as around a button press
LEAD = 100
# heard once training ends: Piper's held-out speakers, and real speakers never in MSWC train
HEARD = ("val", "real_test")


def init_weights(config: dict, device: str) -> dict[str, torch.Tensor]:
    """The text model's weights, with "emb" as the CTC head, plus the frame projection."""
    weights = train.init_weights(config, device)
    projection = torch.randn(config["d"], speech.STACK * speech.MELS) * 0.02
    weights["proj"] = projection.to(device).requires_grad_()
    return weights


def levelled(mels: torch.Tensor, spans: torch.Tensor) -> torch.Tensor:
    """speech.levelled for each clip of a batch, from the clip's own frames, spans[row] = (start,
    end): never the silence or noise batch_of puts around it."""
    index = torch.arange(mels.shape[1], device=mels.device)
    outside = (index < spans[:, :1]) | (index >= spans[:, 1:])
    energy = mels.mean(2).masked_fill(outside, -math.inf)
    top = energy.topk(min(speech.LOUDEST, mels.shape[1]), 1).values
    count = (spans[:, 1] - spans[:, 0]).clamp(1, speech.LOUDEST)
    loud = top.masked_fill(top == -math.inf, 0).sum(1) / count
    return mels + (speech.LEVEL - loud).view(-1, 1, 1)


def forward(weights: dict, config: dict, mels: torch.Tensor, spans: torch.Tensor) -> torch.Tensor:
    frames = levelled(mels, spans).reshape(len(mels), -1, speech.STACK * speech.MELS)
    x = train.bit_linear(frames, weights["proj"])
    for layer in range(config["L"]):
        x = train.block(weights, layer, config, x)
    rows, scale = train.int8_rows(weights["emb"])
    head = train.straight_through(weights["emb"], rows * scale)
    return train.rms_norm(x, weights["nf"]) @ head.T


def export(weights: dict, config: dict, out: str) -> None:
    path = os.path.join(out, "model.bin")
    train.export_bin(weights, config, path)
    signs, gamma = train.ternarise(weights["proj"].detach().float().cpu())
    with open(path, "ab") as f:
        f.write(np.float32(gamma).tobytes())
        f.write(train.pack_ternary(signs.to(torch.int8).numpy()).tobytes())


def load_set(folder: Path, chosen: dict) -> dict:
    clips = [
        clip
        for name in chosen["parts"]
        for clip in speech.read_part(folder / f"{name}.npz", compact=True)
    ]
    return {"clips": [torch.from_numpy(clips[n]) for n in chosen["keep"]], **chosen}


def noise_bank() -> torch.Tensor:
    """[3][frames][MELS] mel power of 20 s of white, pink and brown noise."""
    count = speech.RATE * 20
    spectrum = np.fft.rfft(np.random.default_rng(0).standard_normal(count))
    tilt = np.maximum(np.fft.rfftfreq(count), 1e-4)
    colours = [np.fft.irfft(spectrum / tilt**power, count) for power in (0, 0.5, 1)]
    mels = [speech.log_mel(colour / np.abs(colour).max()) for colour in colours]
    return torch.from_numpy(np.stack(mels)).exp()


def batch_of(data: dict, picks: list[int], limit: int, rng, pad: int) -> tuple:
    """Clips at random offsets in silence, padded to one length, a multiple of STACK frames, with
    the targets, their lengths and where each clip is."""
    clips = [data["clips"][n] for n in picks]
    leads = [int(rng.integers(0, max(0, min(pad, limit - len(c))) + 1)) for c in clips]
    longest = max(len(clip) + lead for clip, lead in zip(clips, leads, strict=True)) + pad
    frames = min(limit, -(-longest // speech.STACK) * speech.STACK)
    mels = torch.full((len(clips), frames, speech.MELS), LOG_SILENCE)
    for row, (clip, lead) in enumerate(zip(clips, leads, strict=True)):
        mels[row, lead : lead + len(clip)] = clip
    targets = [data["targets"][n] for n in picks]
    flat = torch.tensor([word for target in targets for word in target], dtype=torch.long)
    spans = [[lead, lead + len(clip)] for clip, lead in zip(clips, leads, strict=True)]
    return mels, flat, torch.tensor([len(target) for target in targets]), torch.tensor(spans)


def add_echo(power: torch.Tensor) -> torch.Tensor:
    """Room echo on half the clips: a tail that falls 60 dB (power x 1e-6) in 0.1 to 0.8 s."""
    B, frames, mels = power.shape
    rt60 = 0.1 + 0.7 * torch.rand(B, 1)
    level = 0.3 * torch.rand(B, 1) * (torch.rand(B, 1) < 0.5)
    seconds = torch.arange(1, ECHO_FRAMES + 1) * speech.HOP / speech.RATE
    kernel = torch.cat([torch.ones(B, 1), level * torch.exp(-13.8 * seconds / rt60)], 1)
    weight = kernel.flip(1).repeat_interleave(mels, 0).unsqueeze(1)
    signal = F.pad(power.transpose(1, 2).reshape(1, B * mels, frames), (ECHO_FRAMES, 0))
    echoed = F.conv1d(signal, weight, groups=B * mels)
    return echoed.reshape(B, mels, frames).transpose(1, 2)


def add_noise(power: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    """Noise on 80% of clips at 0 to 30 dB SNR: white, pink, brown, or two other clips talking."""
    B, frames, _ = power.shape
    kinds = torch.randint(0, 4, (B,))
    starts = torch.randint(0, bank.shape[1] - frames, (B,))
    positions = starts[:, None] + torch.arange(frames)
    noise = bank[kinds[:, None] % 3, positions]
    babble = (kinds == 3).view(B, 1, 1)
    noise = torch.where(babble, power.roll(1, 0) + power.roll(2, 0), noise)
    snr = 10 ** (3 * torch.rand(B, 1, 1))
    scale = power.mean((1, 2), keepdim=True) / noise.mean((1, 2), keepdim=True) / snr
    return power + noise * scale * (torch.rand(B, 1, 1) < 0.8)


def span(index: torch.Tensor, length: int, widest: int, B: int) -> torch.Tensor:
    width = torch.randint(0, widest + 1, (B, 1, 1))
    start = (torch.rand(B, 1, 1) * (length - width + 1)).long()
    return (index >= start) & (index < start + width)


def add_colour(power: torch.Tensor) -> torch.Tensor:
    """A random microphone: a smooth curve of up to +/-6 dB across the mel bands."""
    B, _, bands = power.shape
    terms = torch.cos(torch.arange(1, 4).view(1, 3, 1) * torch.linspace(0, math.pi, bands))
    decibels = ((4 * torch.rand(B, 3, 1) - 2) * terms).sum(1, keepdim=True)
    return power * 10 ** (decibels / 10)


def augment(mels: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    """Gain of +/-15 dB, microphone colour, echo, noise, then SpecAugment: two bands and two
    spans hidden."""
    B, frames, bands = mels.shape
    gain = 10 ** (3 * torch.rand(B, 1, 1) - 1.5)
    coloured = add_colour(mels.exp() * gain)
    noisy = add_noise(add_echo(coloured), bank).clamp(min=speech.SILENCE).log()
    hidden = torch.zeros_like(noisy, dtype=torch.bool)
    for _ in range(2):
        hidden |= span(torch.arange(bands).view(1, 1, -1), bands, 6, B)
        hidden |= span(torch.arange(frames).view(1, -1, 1), frames, 8, B)
    return torch.where(hidden, noisy.mean((1, 2), keepdim=True), noisy)


def ctc_loss(weights: dict, config: dict, batch: tuple, device: str) -> torch.Tensor:
    mels, targets, lengths, spans = batch
    logits = forward(weights, config, mels.to(device), spans.to(device))
    log_probs = logits.float().log_softmax(-1).transpose(0, 1)
    # MPS has no CTC loss; the CPU computes it and the gradient flows back
    log_probs = log_probs.cpu() if device == "mps" else log_probs
    steps = torch.full((len(mels),), len(log_probs), dtype=torch.long)
    on = log_probs.device
    return F.ctc_loss(log_probs, targets.to(on), steps.to(on), lengths.to(on), zero_infinity=True)


@torch.no_grad()
def validation_loss(weights: dict, config: dict, val: dict, device: str) -> float:
    limit, total = config["T"] * speech.STACK, 0.0
    count = len(val["clips"])
    for start in range(0, count, 64):
        picks = list(range(start, min(count, start + 64)))
        batch = batch_of(val, picks, limit, np.random.default_rng(0), LEAD)
        total += float(ctc_loss(weights, config, batch, device)) * len(picks)
    return total / count


def save_best(weights: dict, config: dict, out: str) -> None:
    plain = {name: w.detach().cpu() for name, w in weights.items()}
    torch.save({"config": config, "weights": plain}, os.path.join(out, "ckpt.pt"))
    export(weights, config, out)


def update(data, batch, rng, limit, bank, weights, config, optimizer, device) -> torch.Tensor:
    picks = rng.integers(0, len(data["clips"]), batch).tolist()
    mels, targets, lengths, spans = batch_of(data, picks, limit, rng, LEAD)
    # on the GPU, as on two CPU cores augmenting a batch takes longer than training on it
    with torch.device(device):
        noisy = augment(mels.to(device), bank)
    loss = ctc_loss(weights, config, (noisy, targets, lengths, spans), device)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(list(weights.values()), 1.0)
    optimizer.step()
    return loss.detach()


def run_steps(args, weights: dict, config: dict, sets: dict, device: str, log) -> dict:
    optimizer = train.make_optimizer(weights, args.lr)
    rng = np.random.default_rng(args.seed)
    bank, limit = noise_bank().to(device), config["T"] * speech.STACK
    started, best, best_step, smoothed = time.time(), math.inf, 0, None
    evaluated = 0.0
    for step in range(1, args.steps + 1):
        lr, progress = train.schedule(args, step, started)
        for group in optimizer.param_groups:
            group["lr"] = lr
        value = update(
            sets["train"], args.batch, rng, limit, bank, weights, config, optimizer, device
        )
        smoothed = value if smoothed is None else 0.98 * smoothed + 0.02 * value
        last = step == args.steps or progress >= 1
        if step % args.eval_every and not last:
            continue
        value = float(smoothed)
        checking = time.time()
        score = validation_loss(weights, config, sets["real_val"], device)
        evaluated += time.time() - checking
        if not math.isfinite(score) or not math.isfinite(value):
            raise ValueError(f"non-finite loss at step {step}")
        row = {"step": step, "loss": round(value, 4), "val": round(score, 4)}
        if score < best:
            best, best_step = score, step
            row["best"] = True
            save_best(weights, config, args.out)
        seconds = time.time() - started
        per_step = (seconds - evaluated) / step
        row.update(ms_step=round(per_step * 1000, 2), clips_s=round(args.batch / per_step, 1))
        row.update(eval_s=round(evaluated, 3), best_step=best_step, lr=round(lr, 7))
        left = round(seconds * (1 / min(progress, 1) - 1) / 60)
        train.emit({**row, "t": round(seconds, 1), "min_left": left}, log)
        if last or (args.patience and step - best_step >= args.patience):
            break
    seconds = round(time.time() - started, 1)
    reason = "steps" if step == args.steps else "time" if progress >= 1 else "patience"
    result = {"done": True, "best_val": round(best, 4), "best_step": best_step, "stop": reason}
    return {**result, "steps": step, "seconds": seconds, "eval_s": round(evaluated, 3)}


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Train a corrigan38 speech-to-text model.")
    parser.add_argument("--data", required=True, help="speech/data.json from the listen stage")
    parser.add_argument("--lexicon", required=True, help="speech/lexicon.json")
    parser.add_argument("--parts", required=True, help="the folder of the voices' .npz parts")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval-every", type=int, default=250)
    # real val is a few hundred single words, so its loss is noisy
    parser.add_argument("--patience", type=int, default=20_000, help="steps with no better val")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-min", type=float, default=0, help="time cap in minutes")
    parser.add_argument("--hear", action="store_true", help="only hear, with --out's model.bin")
    args = parser.parse_args(argv)
    if min(args.batch, args.steps, args.eval_every) <= 0:
        parser.error("steps, batch and eval-every must be positive")
    started = time.perf_counter()
    data = json.loads(Path(args.data).read_text())
    config = data["config"]
    train.check_config(config)
    if args.hear:
        speech_metrics.hear_held_out(
            args, {name: load_set(Path(args.parts), data[name]) for name in HEARD}
        )
        return {}
    return train_speech(args, data, config, started)


def train_speech(args, data, config, started) -> dict:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = "cuda" if torch.cuda.is_available() else device
    torch.manual_seed(args.seed)
    weights = init_weights(config, device)
    names = ("train", "real_val", *HEARD)
    sets = {name: load_set(Path(args.parts), data[name]) for name in names}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_log.jsonl"), "w") as log:
        start = {"info": "start", "device": device, "train": len(sets["train"]["clips"])}
        start.update(
            batch=args.batch, steps=args.steps, selection="real_val", max_min=args.max_min
        )
        train.emit({**start, "load_s": round(time.perf_counter() - started, 3)}, log)
        result = {**run_steps(args, weights, config, sets, device, log), "device": device}
        train.emit(result, log)
    Path(args.out, "result.json").write_text(json.dumps(result))
    speech_metrics.hear_held_out(args, sets)
    return result


if __name__ == "__main__":
    main()
