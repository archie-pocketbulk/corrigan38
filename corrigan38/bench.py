"""Benchmark speech to text and command routing for the TV remote: Python and C on a Mac, and C on
an ESP32 with an OLED (examples/tv-remote/board.ino). It builds in <project>/bench and writes the
results to benchmarks/. It never writes to an Arduino sketchbook.

    uv run python -m corrigan38.bench mac models/tv-remote-actions
    uv run python -m corrigan38.bench esp32 models/tv-remote-actions --port /dev/cu.usbserial-0001
"""

import argparse
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from . import bench_board, bench_report, export, lexicon, listen, project, runner, speech

RUNTIME = Path(__file__).parent / "runtime"
REPO = Path(__file__).parents[1]
BOARD = REPO / "examples" / "tv-remote" / "board.ino"
C_FLAGS = ["-std=c99", "-O2", "-Wall", "-Wextra", "-Werror"]
# what the macOS voice says: the Mac hears all of these, the board the first BOARD_SAID
SAID = [
    "channel one hundred and five",
    "mute the tv",
    "skip forward",
    "switch to hdmi three",
    "volume fifty six",
    "open netflix",
    "turn off the tv",
    "search bravo alpha tango",
    "go to settings",
    "pause",
    "volume twenty",
]
BOARD_SAID = 6
# the owner's recordings that fit in the board's flash beside the models; the Mac hears them all
BOARD_RECORDINGS = ["clip-um-is", "put-netflix-on", "clip-toggle-on-way", "wait-set-to-lol"]
SAMPLES = [
    "volume fifty six",
    "switch to hdmi two",
    "open netflix",
    "mute it and turn off the tv",
    "go back to the home screen",
    "turn on the captions please",
    "put on channel seven",
    "what time is it",
]


def pcm(audio: np.ndarray) -> np.ndarray:
    return np.clip(np.round(audio * 32768), -32768, 32767).astype("<i2")


def said(folder: Path, phrase: str) -> dict:
    """A clip of the macOS voice, made once and kept in folder."""
    wav = folder / "said" / f"{phrase}.wav"
    if not wav.exists():
        if not shutil.which("say"):
            raise SystemExit("the benchmark makes its spoken clips with macOS `say`: use a Mac")
        wav.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["say", "-o", wav, "--data-format=LEI16@16000", phrase], check=True)
    return {"name": phrase, "said": phrase, "pcm": pcm(speech.read_wav(wav))}


def recorded(wav: Path) -> dict:
    words = wav.with_suffix(".txt")
    if not wav.exists() or not words.exists():
        names = ", ".join(BOARD_RECORDINGS)
        raise SystemExit(f"{wav} or its .txt is missing: the board hears the recordings {names}")
    text = words.read_text().strip()
    return {"name": f"recorded: {text}", "said": text, "pcm": pcm(speech.read_wav(wav))}


def clip_set(task: project.Project, folder: Path, board: bool, longest: int) -> list[dict]:
    """The macOS voice, the owner's recordings, then a clip padded with silence to the longest
    the C workspace hears and one a frame longer."""
    clips = [said(folder, phrase) for phrase in SAID[: BOARD_SAID if board else None]]
    found = sorted(wav.stem for wav in task.path("recordings").glob("*.wav"))
    names = BOARD_RECORDINGS if board else found
    clips += [recorded(task.path("recordings", f"{name}.wav")) for name in names]
    base = said(folder, "mute the tv")["pcm"]
    for name, count in (("the limit", longest), ("a frame over", longest + speech.HOP)):
        padded = np.zeros(count, "<i2")
        padded[: len(base)] = base
        clips.append(
            {"name": f"mute the tv, padded to {name}", "said": "mute the tv", "pcm": padded}
        )
    return clips


def build(task: project.Project, folder: Path) -> Path:
    """An export with c38_bench.h, and bench.c compiled against it; returns the sketch folder."""
    if not task.path("speech", "model.bin").exists():
        raise SystemExit(f"no speech model: run `uv run corrigan38 listen {task.dir}` first")
    export.export(task, folder / "export")
    sketch = folder / "export" / "corrigan38"
    shutil.copy(RUNTIME / "c38_bench.h", sketch / "c38_bench.h")
    command = ["cc", *C_FLAGS, f"-I{sketch}", str(RUNTIME / "bench.c")]
    result = subprocess.run(
        [*command, "-o", folder / "bench", "-lm"], capture_output=True, text=True
    )
    if result.returncode:
        raise SystemExit(f"bench.c did not compile:\n{result.stderr}")
    return sketch


def run_c(folder: Path, clips: list[dict]) -> dict:
    """bench.c on every clip, then on the typed samples."""
    paths = []
    for n, clip in enumerate(clips):
        path = folder / "raw" / f"{n:02}.raw"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(clip["pcm"].tobytes())
        paths.append(str(path))
    typed = "".join(f"{text}\n" for text in SAMPLES)
    command = [str(folder / "bench"), *paths]
    result = subprocess.run(command, input=typed, capture_output=True, text=True, check=True)
    return bench_report.parse(result.stdout.splitlines())


def python_row(heard: str, answer: str, status: int, start: float, front: float, middle: float):
    end = time.perf_counter()
    return {
        "heard": heard,
        "answer": answer,
        "status": status,
        "front_ms": round(1000 * (front - start), 2),
        "speech_beam_ms": round(1000 * (middle - front), 2),
        "text_ms": round(1000 * (end - middle), 2),
        "tokens": None,
        "end_to_end_ms": round(1000 * (end - start), 2),
    }


def run_python(listener: speech.Listener, model: runner.Runner, clips: list[dict]) -> list[dict]:
    """The reference: speech.hear's steps, timed one by one, then runner.answer."""
    rows = []
    for clip in clips:
        start = time.perf_counter()
        mels = speech.log_mel(clip["pcm"].astype(np.float32) / 32768)
        front = time.perf_counter()
        try:
            heard = speech.words_to_digits(speech.spelled(speech.transcribe(listener, mels)))
            status = 0
        except SystemExit:
            heard, status = "", -1
        middle = time.perf_counter()
        answer = runner.answer(model, heard) if status == 0 else ""
        rows.append(python_row(heard, answer, status, start, front, middle))
    for text in SAMPLES:
        start = time.perf_counter()
        answer = runner.answer(model, text)
        rows.append(python_row(text, answer, 0, start, start, start))
    return rows


def assemble(clips: list[dict], measured: list[dict], python: list[dict], model) -> list[dict]:
    """Each measured row beside what Python heard and what the typed words would do."""
    items = [(c["name"], "clip", len(c["pcm"]) / speech.RATE, c["said"]) for c in clips]
    items += [(text, "typed", 0.0, text) for text in SAMPLES]
    rows = []
    for (name, kind, seconds, words), got, reference in zip(items, measured, python, strict=True):
        expected = speech.as_transcript(words)
        spoken = speech.spoken_words(expected)
        rows.append(
            {
                "name": name,
                "kind": kind,
                "seconds": round(seconds, 3),
                "reference": expected,
                "typed": runner.answer(model, expected),
                "python_heard": reference["heard"],
                "python_answer": reference["answer"],
                "errors": lexicon.edits(spoken, speech.spoken_words(got["heard"])),
                "words": len(spoken),
                **got,
            }
        )
    return rows


def memory(info: dict, listener: speech.Listener, sizes: dict, heap: dict) -> dict:
    out = dict(sizes)
    out |= {key: info[key] for key in ("workspace", "text_workspace", "speech_workspace", "steps")}
    out["full_steps"] = listener.model.config["T"]
    seconds = (info["steps"] * speech.STACK - speech.TAIL) * speech.HOP / speech.RATE
    out["longest_s"] = round(seconds, 2)
    out["full_longest_s"] = round(speech.longest(listener), 2)
    out["hearing_bytes"] = info["hearing_bytes"]
    if heap:
        out["heap_free_before"] = heap["before"][0]
        out["heap_free_after"] = heap["after"][0]
        out["heap_min"] = heap["after"][1]
        out["heap_largest"] = heap["after"][2]
    return out


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()


def result(task: project.Project, target: str, rows: list[dict], measured_memory: dict) -> dict:
    meta = {
        "target": target,
        "project": task.dir.name,
        "run": project.best_run(task).name,
        "commit": git("rev-parse", "--short", "HEAD") or "unknown",
        "dirty": bool(git("status", "--porcelain")),
        "date": time.strftime("%Y-%m-%d"),
    }
    summary = bench_report.score(rows, parity=target != "python")
    return {"meta": meta, "summary": summary, "memory": measured_memory, "rows": rows}


def prepare(task: project.Project) -> tuple[Path, speech.Listener, runner.Runner]:
    folder = task.path("bench")
    listener = listen.load(task.path("speech"))
    return folder, listener, runner.load(task, project.best_run(task))


def run_mac(task: project.Project, out: Path) -> dict:
    folder, listener, model = prepare(task)
    build(task, folder)
    clips = clip_set(task, folder, False, run_c(folder, [])["info"]["longest_samples"])
    print(f"hearing {len(clips)} clips in Python and in C")
    python = run_python(listener, model, clips)
    found = run_c(folder, clips)
    measured = {"python": python, "mac-c": [bench_report.timed(row) for row in found["rows"]]}
    results = {}
    for target, rows in measured.items():
        sizes = memory(found["info"], listener, {}, {}) if target == "mac-c" else {}
        results[target] = result(task, target, assemble(clips, rows, python, model), sizes)
        bench_report.write(out, results[target])
    return results


def run_esp32(task: project.Project, port: str, out: Path, timeout: float) -> dict:
    folder, listener, model = prepare(task)
    sketch = build(task, folder)
    clips = clip_set(task, folder, True, run_c(folder, [])["info"]["longest_samples"])
    shutil.copy(BOARD, sketch / "corrigan38.ino")
    (sketch / "clips.h").write_text(bench_board.clips_h(clips, SAMPLES))
    print(f"compiling and flashing {sketch} with {len(clips)} clips")
    sizes = bench_board.compile_board(sketch)
    bench_board.upload(sketch, port)
    print("benchmarking on the board, a few minutes")
    board = bench_report.parse(bench_board.serial_run(port, "bench", "BENCH END", timeout))
    python = run_python(listener, model, clips)
    rows = [bench_report.timed(row) for row in board["rows"]]
    found = memory(board["info"], listener, sizes, board["heap"])
    measured = result(task, "esp32", assemble(clips, rows, python, model), found)
    bench_report.write(out, measured)
    return {"esp32": measured}


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["mac", "esp32"])
    parser.add_argument("project")
    parser.add_argument("--port", help="the board's serial port, from `arduino-cli board list`")
    parser.add_argument("--out", type=Path, default=REPO / "benchmarks")
    parser.add_argument("--timeout", type=float, default=900, help="seconds for the board run")
    args = parser.parse_args(argv)
    task = project.load(args.project)
    if args.target == "mac":
        return run_mac(task, args.out)
    if not args.port:
        parser.error("esp32 needs --port, for example /dev/cu.usbserial-0001")
    return run_esp32(task, args.port, args.out, args.timeout)


if __name__ == "__main__":
    main()
