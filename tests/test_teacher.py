import random

import httpx
import pytest

from corrigan38 import generate, llm, net
from corrigan38.filters import extract_json, make_filter, off_list, parse_pairs, shape_of
from corrigan38.project import DEFAULT_TEACHER, Project

TASK = {"kind": "generate", "input_max": 50, "output_max": 40}


def serve(monkeypatch, *responses):
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return responses[min(len(calls), len(responses)) - 1]

    monkeypatch.setattr(net, "http", httpx.Client(transport=httpx.MockTransport(handle)))
    monkeypatch.setattr(net.time, "sleep", lambda seconds: None)
    return calls


def test_retries_rate_limits_and_server_errors(monkeypatch):
    calls = serve(monkeypatch, httpx.Response(429), httpx.Response(503), httpx.Response(200))
    assert net.request("GET", "https://x/y", "k", "test").status_code == 200
    assert len(calls) == 3
    assert calls[0].headers["Authorization"] == "Bearer k"


@pytest.mark.parametrize("status", [401, 402, 403, 400])
def test_refusals_stop_at_once(monkeypatch, status):
    calls = serve(monkeypatch, httpx.Response(status))
    with pytest.raises(SystemExit):
        net.request("GET", "https://x/y", "k", "test")
    assert len(calls) == 1


def test_gives_up_after_the_last_attempt(monkeypatch):
    calls = serve(monkeypatch, httpx.Response(500))
    with pytest.raises(SystemExit, match="kept failing"):
        net.request("GET", "https://x/y", None, "test")
    assert len(calls) == net.ATTEMPTS


def test_teacher_counts_cost_and_strips_thinking(monkeypatch, tmp_path):
    body = {
        "choices": [{"message": {"content": "<think>hmm</think>[1]"}}],
        "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
    }
    serve(monkeypatch, httpx.Response(200, json=body))
    monkeypatch.setenv("C38_TEACHER_BASE_URL", "http://localhost:8000/v1")
    teacher_config = {"base_url": "https://openrouter.ai/api/v1", "model": "m", "price": [1, 2]}
    meter = llm.Meter("test", 10)
    teacher = llm.teacher(Project(tmp_path, {"teacher": teacher_config}), meter)
    assert teacher.url == "http://localhost:8000/v1/chat/completions"
    assert teacher.chat("s", "u") == "[1]"
    assert meter.cost == 3


def test_openrouter_needs_a_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("C38_TEACHER_BASE_URL", raising=False)
    config = {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "m",
        "api_key_env": "OPENROUTER_API_KEY",
    }
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        llm.teacher(Project(tmp_path, {"teacher": config}), llm.Meter("test", 1))


def test_parallel_stops_at_max_cost():
    meter = llm.Meter("test", 0.5)
    handled = []

    def work(job):
        meter.add(1, 1, 0.2)
        return job

    llm.parallel(iter(range(100)), work, 1, meter, lambda job, result: handled.append(result))
    assert handled == [0, 1]
    assert meter.cost <= meter.max_cost


def test_extract_json_survives_fences_commas_and_cut_off_arrays():
    assert extract_json('```json\n{"a": [1, 2,],}\n```') == {"a": [1, 2]}
    assert extract_json('Here: [{"i": 1}, {"i": 2}, {"i": 3, "x": "unfini') == [{"i": 1}, {"i": 2}]
    assert extract_json('[{"s": "a ] } \\" ["}]') == [{"s": 'a ] } " ['}]
    with pytest.raises(ValueError):
        extract_json('{"a": 1')
    assert parse_pairs('{"pairs": [{"input": "x", "output": "y"}, {"output": 1}]}') == [
        {"input": "x", "output": "y"}
    ]


def test_filter_rejects_bad_and_duplicate_pairs():
    spec = {"outputs": ['{"a":1}', '{"a":2,"b":"x"}'], "banned": ["^Sure"]}
    gate = make_filter(TASK, spec, [{"input": "seen it", "output": '{"a":1}'}])
    assert gate.admit({"input": "Seen  IT", "output": '{"a":1}'}) == "duplicate input"
    assert gate.admit({"input": "x" * 51, "output": '{"a":1}'}) == "input too long"
    assert gate.admit({"input": "new", "output": '{"c":1}'}) == "unknown JSON key"
    assert gate.admit({"input": "new", "output": "not json"}) == "invalid JSON"
    pair = {"input": " fresh ", "output": {"a": 2, "b": "x"}}
    assert gate.admit(pair) is None
    assert pair == {"input": "fresh", "output": '{"a":2,"b":"x"}'}


def test_near_duplicates_share_a_shape():
    assert shape_of("set it to 21", '{"v":"kitchen"}') == shape_of("set it to 5", '{"v":"hall"}')
    gate = make_filter(TASK, {"outputs": []}, [])
    texts = [f"please set the long hallway light to level {n} now" for n in range(5)]
    reasons = [gate.admit({"input": text, "output": "ok"}) for text in texts]
    assert reasons == [None, None, None, "near duplicate", "near duplicate"]


def test_filter_keeps_outputs_to_the_allowed_values():
    task = {**TASK, "values": {"intent": ["volume", "power"]}}
    gate = make_filter(task, {"outputs": ['{"intent":"volume"}']}, [])
    assert gate.admit({"input": "open the menu", "output": '{"intent":"menu"}'}) == (
        "value not allowed"
    )
    assert gate.admit({"input": "louder", "output": '{"intent":"volume"}'}) is None
    assert off_list([{"intent": "menu", "n": 3}], task["values"]) == {"intent": {"menu"}}


def test_the_planner_plans_unless_a_self_hosted_teacher_has_none(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    for name in ("C38_PLANNER_MODEL", "C38_TEACHER_BASE_URL", "C38_TEACHER_MODEL"):
        monkeypatch.delenv(name, raising=False)
    project = Project(tmp_path, {"teacher": DEFAULT_TEACHER})
    meter = llm.Meter("test", 1)
    assert llm.teacher(project, meter, planner=True).think
    assert llm.teacher(project, meter, planner=True).model == DEFAULT_TEACHER["planner"]
    assert llm.teacher(project, meter).model == DEFAULT_TEACHER["model"]
    monkeypatch.setenv("C38_TEACHER_BASE_URL", "http://localhost:8000/v1")
    assert llm.teacher(project, meter, planner=True).model == DEFAULT_TEACHER["model"]


def test_a_session_planner_asks_the_agent_through_files(monkeypatch, tmp_path):
    for name in ("OPENROUTER_API_KEY", "C38_PLANNER_MODEL", "C38_TEACHER_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    project = Project(tmp_path, {"teacher": {**DEFAULT_TEACHER, "planner": "session"}})
    planner = llm.teacher(project, llm.Meter("test", 1), planner=True)
    with pytest.raises(SystemExit, match="answer .*md in .*reply.md"):
        planner.chat("plan", "the task")
    [prompt] = (tmp_path / "planner").glob("*.md")
    assert prompt.read_text() == "# System\n\nplan\n\n# User\n\nthe task\n"
    prompt.with_suffix(".reply.md").write_text('{"areas": []}')
    assert planner.chat("plan", "the task") == '{"areas": []}'
    with pytest.raises(SystemExit):
        planner.chat("plan", "another task")


def test_aimed_batches_avoid_the_inputs_their_value_already_has():
    task = {"values": {"intent": ["volume", "power"]}}
    spec = {
        "categories": [{"name": "c", "description": "d", "weight": 1}],
        "writers": [{"brief": "b", "weight": 1}],
        "styles": ["plain"],
        "edge_cases": [],
    }
    seen = [
        {"input": "louder", "output": '{"intent":"volume"}'},
        {"input": "turn it off", "output": '{"intent":"power"}'},
    ]
    plans = [generate.batch_plan(random.Random(n), task, spec, seen, "") for n in range(40)]
    aimed = [plan for plan in plans if '"intent":"volume"' in plan["category"]]
    assert aimed
    assert all(plan["avoid"] == ["louder"] for plan in aimed)
