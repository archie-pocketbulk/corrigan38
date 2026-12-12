"""Train on a Modal GPU: the trainer runs in a Modal container, its log comes back line by line
and the results at the end. Speech audio stays in a Modal Volume. Needs `uv sync --extra modal`
and MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in .env (or `modal token new`)."""

import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import modal

GPU = "L4"
CPUS = 2
# Keep the current allocation until peak RSS has been measured with the compact mel cache.
MEMORY_MB = 16384
# Modal's list prices: the L4, plus the cores and memory the container asks for
PER_SECOND = 0.000206 + CPUS * 0.0000131 + MEMORY_MB / 1024 * 0.00000222
RESULTS = ("model.bin", "ckpt.pt", "result.json", "heard.json", "train_log.jsonl")
AUDIO = "/audio"
RELEASE = 600
audio = modal.Volume.from_name("corrigan38-speech", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "numpy")
    .add_local_python_source("corrigan38")
)
app = modal.App("corrigan38", image=image)


def run_trainer(
    command: list[str],
    root: Path,
    files: dict[str, bytes],
    args: list[str],
    seconds: float | None = None,
):
    """Runs the trainer in `root`, yielding its log lines, then its results by file name."""
    root.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(content)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[1])}
    process = subprocess.Popen(
        [*command, *args],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    yield from stream(process, seconds, root, "--hear" in args)
    out = root / "out"
    yield {name: (out / name).read_bytes() for name in RESULTS if (out / name).exists()}


def stream(process, seconds: float | None, root: Path, hearing: bool):
    expired = threading.Event()

    def stop():
        expired.set()
        process.kill()

    timer = threading.Timer(seconds, stop) if seconds is not None else None
    if timer:
        timer.start()
    try:
        for line in process.stdout:
            yield line.rstrip("\n")
        if not process.wait():
            return
        out = root / "out"
        if process.returncode == -9 and expired.is_set() and not hearing:
            if (out / "result.json").is_file() and (out / "model.bin").is_file():
                (out / "heard.json").unlink(missing_ok=True)
                yield "Time cap during scoring. Saving the completed training run."
                return
        raise RuntimeError(f"trainer stopped (exit {process.returncode}, cap {seconds}s)")
    finally:
        if timer:
            timer.cancel()
        if process.poll() is None:
            process.kill()
            process.wait()


@app.function(gpu=GPU, cpu=CPUS, memory=MEMORY_MB, timeout=2 * 3600)
def train_remote(files: dict[str, bytes], args: list[str], seconds: float):
    trainer = [sys.executable, str(Path(__file__).parent / "train.py")]
    with tempfile.TemporaryDirectory() as root:
        yield from run_trainer(trainer, Path(root), files, args, seconds)


@app.function(gpu=GPU, cpu=CPUS, memory=MEMORY_MB, timeout=4 * 3600, volumes={AUDIO: audio})
def listen_remote(files: dict[str, bytes], args: list[str], seconds: float):
    trainer = [sys.executable, "-m", "corrigan38.listen_train"]
    with tempfile.TemporaryDirectory() as directory:
        root, released = Path(directory), time.monotonic()
        for item in run_trainer(trainer, root, files, args, seconds):
            yield item
            better = isinstance(item, str) and '"best": true' in item
            if better and time.monotonic() - released > RELEASE:
                released = time.monotonic()
                yield {"model.bin": (root / "out" / "model.bin").read_bytes()}


def has_token() -> bool:
    return bool(os.environ.get("MODAL_TOKEN_ID")) or (Path.home() / ".modal.toml").exists()


def train_on_modal(
    run: Path, data: Path, args: list[str], init: Path | None, max_min: float, max_cost: float
) -> float:
    """Trains on a Modal GPU within the time and cost caps; returns its approximate cost."""
    files = {"train.json": data.read_bytes()}
    remote = ["--data", "train.json", "--out", "out", *args]
    if init:
        files["init.pt"] = init.read_bytes()
        remote += ["--init", "init.pt"]
    return run_remote(train_remote, files, remote, run, max_min, max_cost)


SPEECH_ARGS = [
    "--data",
    "data.json",
    "--lexicon",
    "lexicon.json",
    "--parts",
    AUDIO,
    "--out",
    "out",
]


def listen_on_modal(folder: Path, args: list[str], max_min: float, max_cost: float) -> float:
    """Trains the speech model on the audio in the Volume and hears the held-out clips."""
    files = {name: (folder / name).read_bytes() for name in ("data.json", "lexicon.json")}
    return run_remote(listen_remote, files, [*SPEECH_ARGS, *args], folder, max_min, max_cost)


def hear_on_modal(folder: Path, max_min: float, max_cost: float) -> float:
    """Hears the held-out clips in the Volume with the trained speech model."""
    names = ("data.json", "lexicon.json", "out/model.bin", "out/result.json")
    # the trained model's files go in out/, so they come back unchanged with heard.json
    files = {name: (folder / Path(name).name).read_bytes() for name in names}
    return run_remote(listen_remote, files, [*SPEECH_ARGS, "--hear"], folder, max_min, max_cost)


def limits(max_min: float, max_cost: float) -> tuple[float, float]:
    if not all(math.isfinite(x) and x > 0 for x in (max_min, max_cost)):
        raise SystemExit("Modal needs positive, finite time and cost remaining")
    if not has_token():
        raise SystemExit("no Modal token: fill MODAL_TOKEN_ID= and MODAL_TOKEN_SECRET= in .env")
    seconds = min(max_min * 60, max_cost / PER_SECOND)
    reserve = min(120, seconds * 0.2)
    print(
        f"Modal {GPU} trainer cap {seconds:.1f}s at ${PER_SECOND:.8f}/s, "
        f"estimated ${seconds * PER_SECOND:.4f} max before startup",
        flush=True,
    )
    return seconds, (seconds - reserve) / 60


def run_remote(
    function, files: dict[str, bytes], args: list[str], run: Path, max_min: float, max_cost: float
) -> float:
    """Runs a trainer function, streams its log, writes its results into run; returns the cost."""
    seconds, train_min = limits(max_min, max_cost)
    args = [*args, "--max-min", str(train_min)]
    started = time.monotonic()
    results: dict = {}
    run.mkdir(parents=True, exist_ok=True)
    try:
        with app.run():
            for item in function.remote_gen(files, args, seconds):
                if isinstance(item, dict):
                    results |= item
                    for name, content in item.items():
                        (run / name).write_bytes(content)
                    print(f"wrote {', '.join(item)} to {run}", flush=True)
                else:
                    print(item, flush=True)
    except modal.exception.AuthError as error:
        raise SystemExit(f"Modal refused the token in .env: {error}") from error
    except modal.exception.InvalidError as error:
        # for example "Please add a payment method to use L4 GPU functions."
        raise SystemExit(f"Modal said: {error}") from error
    finally:
        elapsed = time.monotonic() - started
        cost = elapsed * PER_SECOND
        print(f"Modal wall {elapsed:.2f}s, estimated ${cost:.4f}", flush=True)
    if "model.bin" not in results:
        raise SystemExit("training on Modal produced no model; its log is above")
    if "result.json" not in results:
        (run / "result.json").write_text('{"done": false}')
    return cost
