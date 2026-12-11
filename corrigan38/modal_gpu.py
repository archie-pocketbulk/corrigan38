"""Train on a Modal GPU: the trainer runs in a Modal container, its log comes back line by line
and the results at the end. Needs `uv sync --extra modal` and MODAL_TOKEN_ID and
MODAL_TOKEN_SECRET in .env (or `modal token new`)."""

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

GPU = "L4"
CPUS = 2
MEMORY_MB = 8192
# Modal's list prices: the L4, plus the cores and memory the container asks for
PER_SECOND = 0.000206 + CPUS * 0.0000131 + MEMORY_MB / 1024 * 0.00000222
RESULTS = ("model.bin", "ckpt.pt", "result.json")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "numpy")
    .add_local_python_source("corrigan38")
)
app = modal.App("corrigan38", image=image)


def run_trainer(trainer: Path, root: Path, files: dict[str, bytes], args: list[str]):
    """Runs the trainer in `root`, yielding its log lines, then its results by file name."""
    root.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (root / name).write_bytes(content)
    command = [sys.executable, str(trainer), *args]
    process = subprocess.Popen(
        command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    for line in process.stdout:
        yield line.rstrip("\n")
    process.wait()
    out = root / "out"
    yield {name: (out / name).read_bytes() for name in RESULTS if (out / name).exists()}


@app.function(gpu=GPU, cpu=CPUS, memory=MEMORY_MB, timeout=2 * 3600)
def train_remote(files: dict[str, bytes], args: list[str]):
    yield from run_trainer(Path(__file__).parent / "train.py", Path("/tmp/c38"), files, args)


def has_token() -> bool:
    return bool(os.environ.get("MODAL_TOKEN_ID")) or (Path.home() / ".modal.toml").exists()


def train_on_modal(
    run: Path, data: Path, args: list[str], init: Path | None, max_min: float, max_cost: float
) -> float:
    """Trains on a Modal GPU within the time and cost caps; returns its approximate cost."""
    if not has_token():
        raise SystemExit("no Modal token: fill MODAL_TOKEN_ID= and MODAL_TOKEN_SECRET= in .env")
    minutes = min(max_min, max_cost / PER_SECOND / 60)
    files = {"train.json": data.read_bytes()}
    remote = ["--data", "train.json", "--out", "out", *args, "--max-min", str(max(1, minutes - 2))]
    if init:
        files["init.pt"] = init.read_bytes()
        remote += ["--init", "init.pt"]
    print(f"starting a Modal {GPU} container (the first run also builds its image)", flush=True)
    started = time.time()
    results: dict = {}
    try:
        with app.run():
            for item in train_remote.remote_gen(files, remote):
                if isinstance(item, dict):
                    results = item
                else:
                    print(item, flush=True)
    except modal.exception.AuthError as error:
        raise SystemExit(f"Modal refused the token in .env: {error}") from error
    except modal.exception.InvalidError as error:
        # for example "Please add a payment method to use L4 GPU functions."
        raise SystemExit(f"Modal said: {error}") from error
    cost = (time.time() - started) * PER_SECOND
    print(f"Modal ran for {(time.time() - started) / 60:.0f} min, about ${cost:.3f}")
    if "model.bin" not in results:
        raise SystemExit("training on Modal produced no model; its log is above")
    run.mkdir(parents=True, exist_ok=True)
    for name, content in results.items():
        (run / name).write_bytes(content)
    if "result.json" not in results:
        (run / "result.json").write_text('{"done": false}')
    return cost
