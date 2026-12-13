import subprocess
from pathlib import Path

import fake_teacher as fake_teacher_module
import httpx
import pytest
import torch

from corrigan38 import net, sizing, train

RUNTIME = Path(__file__).parents[1] / "corrigan38" / "runtime"
C_FLAGS = ["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"]
KEYS = ["OPENROUTER_API_KEY", "RUNPOD_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"]


def compile_c(source: Path, binary: Path, *include_dirs: Path) -> Path:
    includes = [f"-I{path}" for path in include_dirs]
    command = ["cc", *C_FLAGS, *includes, str(source), "-o", str(binary), "-lm"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return binary


def random_model(path: Path, kv: int, V: int = 300, T: int = 24) -> tuple[dict, dict]:
    config = {"V": V, "d": 32, "L": 2, "H": 2, "KV": kv, "ffn": 64, "T": T, **sizing.SPECIALS}
    torch.manual_seed(0)
    weights = train.init_weights(config, "cpu")
    with torch.no_grad():
        for w in weights.values():
            w.add_(torch.randn_like(w) * 0.05)
    train.export_bin(weights, config, str(path))
    return weights, config


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch, tmp_path):
    """Tests run away from the repo's .env, so no test can reach a paid service with a real key."""
    monkeypatch.chdir(tmp_path)
    for name in KEYS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def run_c():
    def run(binary: Path, *args: str, stdin: str = "") -> str:
        command = [str(binary), *args]
        result = subprocess.run(command, input=stdin, capture_output=True, errors="replace")
        assert result.returncode == 0, result.stderr
        return result.stdout

    return run


@pytest.fixture
def fake_teacher(monkeypatch):
    calls: list[str] = []
    transport = httpx.MockTransport(fake_teacher_module.handler(calls))
    monkeypatch.setattr(net, "http", httpx.Client(transport=transport))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    return calls


def pytest_addoption(parser):
    help = "benchmark models/tv-remote-actions in C and Python on this computer"
    parser.addoption("--bench", action="store_true", help=help)
