import subprocess
from pathlib import Path

import fake_teacher as fake_teacher_module
import httpx
import pytest

from corrigan38 import net

RUNTIME = Path(__file__).parents[1] / "corrigan38" / "runtime"
C_FLAGS = ["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"]


def compile_c(source: Path, binary: Path, *include_dirs: Path) -> Path:
    includes = [f"-I{path}" for path in include_dirs]
    command = ["cc", *C_FLAGS, *includes, str(source), "-o", str(binary), "-lm"]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return binary


@pytest.fixture
def run_c():
    def run(binary: Path, *args: str, stdin: str = "") -> str:
        result = subprocess.run([str(binary), *args], input=stdin, capture_output=True, text=True)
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
