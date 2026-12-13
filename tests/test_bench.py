import json
from pathlib import Path

import pytest

from corrigan38 import bench, bench_report

PROJECT = Path(__file__).parents[1] / "models" / "tv-remote-actions"
MUTE = '[{"action":"mute"}]'
LINES = [
    "ets Jun  8 2016 00:22:57",
    "INFO\t92000\t72348\t133360\t96\t56880\t46288",
    "HEAP\tbefore\t150000\t140000\t110000",
    f"BENCH\tmute the tv\t830000\t300\t5600\t3500\t17\t0\t-1\t-1\t-1\tmute the tv\t{MUTE}",
    "BENCH\tpadded\t3565000\t900\t0\t0\t0\t-1\t-1\t-1\t-1\t\t",
    "BENCH\tvolume up\t0\t0\t0\t40\t0\t0\t-1\t-1\t-1\tvolume up\t[]",
    "HEAP\tafter\t149000\t60000\t100000",
]


def test_board_lines_become_scores_and_tables(tmp_path):
    found = bench_report.parse(LINES)
    assert found["info"]["steps"] == 96
    assert found["heap"]["after"] == [149000, 60000, 100000]
    timed = [bench_report.timed(raw) for raw in found["rows"]]
    assert timed[0]["speech_beam_ms"] == 5.0
    assert timed[0]["end_to_end_ms"] == 9.1
    items = [("mute the tv", "clip", 0.83, MUTE), ("padded", "clip", 3.565, MUTE)]
    items += [("volume up", "typed", 0.0, '[{"action":"volume_up"}]')]
    rows = [
        {
            "name": name,
            "kind": kind,
            "seconds": seconds,
            "reference": "mute the tv",
            "typed": typed,
        }
        | {"python_heard": "mute the tv", "python_answer": MUTE, "errors": 0, "words": 3}
        | measured
        for (name, kind, seconds, typed), measured in zip(items, timed, strict=True)
    ]
    summary = bench_report.score(rows, parity=True)
    assert summary["too_long"] == 1
    assert (summary["transcript_match"], summary["action_match"]) == ("1/1", "1/1")
    assert summary["same_as_typed"] == "1/2"
    assert summary["safe_no_action"] == 1
    assert summary["tokens_per_s"] == round(17 / 3.5 * 1000, 1)
    result = {
        "meta": {"target": "esp32", "project": "p", "run": "4", "commit": "abc"},
        "rows": rows,
    }
    result["meta"] |= {"dirty": False, "date": "2026-12-13"}
    result |= {"summary": summary, "memory": {"heap_min": 60000}}
    bench_report.write(tmp_path, result)
    assert json.loads((tmp_path / "esp32.json").read_text())["summary"]["too_long"] == 1
    assert (tmp_path / "esp32.csv").read_text().startswith("name,kind,seconds")
    assert "| Lowest heap free (bytes) | 60000 |" in (tmp_path / "summary.md").read_text()


def test_c_on_this_computer_hears_and_answers_like_python(request, tmp_path):
    if not request.config.getoption("--bench"):
        pytest.skip("pass --bench to benchmark models/tv-remote-actions")
    found = bench.main(["mac", str(PROJECT), "--out", str(tmp_path)])["mac-c"]
    agreed, heard = found["summary"]["transcript_match"].split("/")
    assert agreed == heard
    assert found["summary"]["action_match"] == f"{heard}/{heard}"
    padded = [row["status"] for row in found["rows"] if row["name"].startswith("mute the tv, pad")]
    assert padded == [0, -1]
