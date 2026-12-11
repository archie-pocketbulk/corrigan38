"""One progress panel for a whole build. In a terminal it redraws in place and shows the last
printed line; otherwise the printed lines pass through and the panel is printed at the end."""

import json
import shutil
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import TextIO

from .llm import Meter


@dataclass
class Panel:
    name: str
    stages: list[str]
    limit: float
    spent: float = 0.0
    calls: int = 0
    stage: int = 0
    meter: Meter | None = None
    pairs: int = 0
    target: int = 0
    rejected: int = 0
    step: int = 0
    steps: int = 0
    loss: float | None = None
    best: float | None = None
    areas: dict[str, float] = field(default_factory=dict)
    message: str = ""
    started: float = field(default_factory=time.time)
    live: bool = False
    drawn: int = 0
    drawn_at: float = 0.0


@dataclass
class Capture:
    """Stands in for stdout while there is a panel: each printed line updates the panel."""

    out: TextIO
    live: bool
    pending: str = ""

    def write(self, text: str) -> int:
        lines = (self.pending + text).split("\n")
        self.pending = lines.pop()
        for line in lines:
            take(line)
            if not self.live:
                self.out.write(line + "\n")
        return len(text)

    def flush(self) -> None:
        self.out.flush()
        draw()


current: Panel | None = None
screen: Capture | None = None
lock = threading.Lock()


def clock(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m" if hours else f"{minutes}m {seconds:02d}s"


def frame(panel: Panel) -> list[str]:
    meter = panel.meter or Meter("", 0)
    stage = panel.stages[panel.stage - 1] if panel.stage else "starting"
    lines = [
        f"corrigan38 {panel.name}: stage {panel.stage}/{len(panel.stages)} {stage}",
        f"  pairs     {panel.pairs:,} of {panel.target:,} accepted, {panel.rejected:,} rejected",
        f"  teacher   {panel.calls + meter.calls:,} calls, "
        f"${panel.spent + meter.cost:.2f} of ${panel.limit:.2f}",
        f"  time      {clock(time.time() - panel.started)}",
    ]
    if panel.step:
        best = f"{panel.best:.3f}" if panel.best is not None else "-"
        lines.append(
            f"  training  step {panel.step:,} of {panel.steps:,}, "
            f"loss {panel.loss:.3f}, best val loss {best}"
        )
    for k, (name, accuracy) in enumerate(sorted(panel.areas.items(), key=lambda a: a[1])):
        lines.append(f"  {'areas' if k == 0 else '':<9} {accuracy:6.1%}  {name}")
    if panel.message:
        lines.append(f"  {panel.message}")
    return lines


def draw(force: bool = False, fit: bool = True) -> None:
    """Redraws the panel over its last frame; `fit` keeps it within the window, which a cursor
    cannot move above."""
    with lock:
        panel, out = current, screen and screen.out
        if not panel or not panel.live or not force and time.time() - panel.drawn_at < 0.1:
            return
        size = shutil.get_terminal_size()
        lines = [line[: size.columns - 1] for line in frame(panel)]
        if fit and len(lines) >= size.lines:
            lines = [*lines[: size.lines - 3], "  ...", lines[-1]]
        out.write(f"\x1b[{panel.drawn}F\x1b[J" if panel.drawn else "")
        out.write("\n".join(lines) + "\n")
        out.flush()
        panel.drawn, panel.drawn_at = len(lines), time.time()


def tick(panel: Panel) -> None:
    """Redraws once a second, so the clock moves while a stage is quiet."""
    while current is panel:
        time.sleep(1)
        draw()


def note(**fields) -> None:
    if current:
        for name, value in fields.items():
            setattr(current, name, value)
        draw()


def take(line: str) -> None:
    if line.startswith('{"step"'):
        row = json.loads(line)
        best = row["val"] if current.best is None else min(current.best, row["val"])
        note(step=row["step"], loss=row["loss"], best=best)
    elif line.strip() and not line.startswith("{"):
        note(message=line.strip())


def start(panel: Panel) -> None:
    global current, screen
    current = panel
    panel.live = sys.stdout.isatty()
    screen = Capture(sys.stdout, panel.live)
    sys.stdout = screen
    draw(force=True)
    if panel.live:
        threading.Thread(target=tick, args=(panel,), daemon=True).start()


def begin(index: int, meter: Meter | None) -> None:
    note(stage=index, meter=meter, message="")
    if not current.live:
        print(f"[{index}/{len(current.stages)}] {current.stages[index - 1]}")


def end_stage() -> None:
    meter = current.meter
    if meter:
        note(spent=current.spent + meter.cost, calls=current.calls + meter.calls, meter=None)


def finish() -> None:
    global current, screen
    sys.stdout = screen.out
    if current.live:
        draw(force=True, fit=False)
    else:
        print("\n".join(frame(current)))
    with lock:
        current = screen = None
