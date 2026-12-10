import subprocess
from pathlib import Path

import pytest

RUNTIME = Path(__file__).parents[1] / "corrigan38" / "runtime"
C_FLAGS = ["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"]


def compile_c(source: Path, binary: Path, *include_dirs: Path) -> Path:
    includes = [f"-I{path}" for path in (RUNTIME, *include_dirs)]
    command = ["cc", *C_FLAGS, *includes, str(source), "-o", str(binary), "-lm"]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return binary


@pytest.fixture
def run_c():
    def run(binary: Path, *args: str, stdin: str = "") -> str:
        result = subprocess.run([str(binary), *args], input=stdin, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        return result.stdout

    return run
