"""The ESP32 side of corrigan38.bench: arduino-cli builds and flashes the sketch, and the serial
port carries the "bench" command and the lines the board prints."""

import os
import re
import shutil
import subprocess
import termios
import time
from pathlib import Path

from . import export

FQBN = "esp32:esp32:esp32:PartitionScheme=huge_app"
SIZES = {
    "flash": re.compile(r"Sketch uses (\d+) bytes .* Maximum is (\d+) bytes"),
    "static_ram": re.compile(r"Global variables use (\d+) bytes .* Maximum is (\d+) bytes"),
}


def arduino(*args: str) -> str:
    if not shutil.which("arduino-cli"):
        raise SystemExit("arduino-cli is not installed: see Benchmarks in README.md to set it up")
    found = subprocess.run(["arduino-cli", *args], capture_output=True, text=True)
    if found.returncode:
        raise SystemExit(f"arduino-cli {args[0]} failed:\n{found.stdout}{found.stderr}")
    return found.stdout


def upload(sketch: Path, port: str) -> None:
    arduino("upload", "-p", port, "--fqbn", FQBN, str(sketch))


def compile_board(sketch: Path) -> dict:
    """The flash and static RAM the sketch uses, and the most each may use."""
    output = arduino("compile", "--fqbn", FQBN, str(sketch))
    sizes = {}
    for key, pattern in SIZES.items():
        found = pattern.search(output)
        if not found:
            raise SystemExit(f"arduino-cli printed no {key} size:\n{output}")
        sizes[key] = int(found[1])
        sizes[f"{key}_max"] = int(found[2])
    return sizes


def clips_h(clips: list[dict], samples: list[str]) -> str:
    """The clips and the typed samples for board.ino, kept in flash."""
    arrays = [
        f"static const int16_t clip_{n}[{len(c['pcm'])}] = {{\n    {export.c_list(c['pcm'])}\n}};"
        for n, c in enumerate(clips)
    ]
    rows = [
        f"    {{{export.c_string(c['name'])}, clip_{n}, {len(c['pcm'])}}},"
        for n, c in enumerate(clips)
    ]
    typed = ", ".join(map(export.c_string, samples))
    return (
        "/* clips.h: written by corrigan38.bench. 16 kHz 16-bit clips and typed samples. */\n"
        "#include <stdint.h>\n\ntypedef struct {\n    const char *name;\n"
        "    const int16_t *samples;\n    int count;\n} clip;\n\n"
        + "\n".join(arrays)
        + "\nstatic const clip CLIPS[] = {\n"
        + "\n".join(rows)
        + f"\n}};\nstatic const char *const SAMPLES[] = {{{typed}}};\n"
    )


def serial_run(port: str, command: str, end: str, timeout: float) -> list[str]:
    """Wait for "ready" if opening the port resets the board, send command, read up to end."""
    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        attrs = termios.tcgetattr(fd)
        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0
        attrs[4] = termios.B115200
        attrs[5] = termios.B115200
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        lines, pending, sent, started = [], b"", False, time.monotonic()
        while time.monotonic() - started < timeout:
            try:
                pending += os.read(fd, 4096)
            except BlockingIOError:
                time.sleep(0.05)
            *done, pending = pending.split(b"\n")
            lines += [line.decode(errors="replace").strip("\r") for line in done]
            if not sent and ("ready" in lines or time.monotonic() - started > 5):
                os.write(fd, f"{command}\n".encode())
                sent = True
            if end in lines:
                return lines
    finally:
        os.close(fd)
    raise SystemExit(f"no {end!r} from {port} in {timeout:.0f} s: watch the Serial Monitor")
