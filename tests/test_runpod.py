import json
import sys
import threading
from http.server import ThreadingHTTPServer

import httpx
import pytest

from corrigan38 import net, pipeline, pod, runpod
from corrigan38.project import Project


class FakeRunPod:
    def __init__(self, fail_start: bool = False, full: int = 0, unrouted: int = 0, cpu: int = 0):
        self.fail_start = fail_start
        self.full = full
        self.unrouted = unrouted
        self.cpu = cpu
        self.requests: list[tuple[str, str]] = []
        self.gpus: list[str] = []
        self.polls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.requests.append((request.method, path))
        if request.url.host == "api.runpod.io" and request.method == "POST":
            if self.full:
                self.full -= 1
                return httpx.Response(400, json={"detail": "no capacity"})
            self.gpus.append(json.loads(request.content)["gpu"]["id"])
            return httpx.Response(201, json={"id": "pod1", "cost": 0.36})
        if request.url.host == "api.runpod.io":
            return httpx.Response(204)
        if path.startswith("/upload/") and self.unrouted:
            self.unrouted -= 1
            return httpx.Response(404)
        if path == "/start" and self.fail_start:
            return httpx.Response(400, json={"error": "bad"})
        if path == "/log" and self.cpu:
            self.cpu -= 1
            started = {
                "lines": ['{"info": "start", "device": "cpu"}'],
                "running": True,
                "files": [],
            }
            return httpx.Response(200, json=started)
        if path == "/log":
            self.polls += 1
            running = self.polls < 2
            status = {
                "lines": [f"poll {self.polls}"],
                "running": running,
                "files": [] if running else ["model.bin", "result.json"],
            }
            return httpx.Response(200, json=status)
        if path.startswith("/file/"):
            return httpx.Response(200, content=b"C381" if path.endswith("bin") else b"{}")
        return httpx.Response(200, json={})


@pytest.fixture
def fake_pod(monkeypatch, tmp_path):
    monkeypatch.setenv("RUNPOD_API_KEY", "test-key")
    monkeypatch.setattr(runpod.time, "sleep", lambda seconds: None)
    data = tmp_path / "train.json"
    data.write_text("{}")
    return data


def use(monkeypatch, fake: FakeRunPod) -> None:
    monkeypatch.setattr(net, "http", httpx.Client(transport=httpx.MockTransport(fake)))


def test_trains_downloads_and_deletes_the_pod(monkeypatch, tmp_path, fake_pod):
    fake = FakeRunPod()
    use(monkeypatch, fake)
    runpod.train_on_pod(tmp_path / "run", fake_pod, ["--steps", "5"], None, 30, 1.0)
    assert (tmp_path / "run" / "model.bin").read_bytes() == b"C381"
    assert fake.requests[0] == ("POST", "/v2/pods")
    assert fake.requests[-1] == ("DELETE", "/v2/pods/pod1")
    assert ("POST", "/upload/train.json") in fake.requests


def test_the_pod_is_deleted_when_training_fails(monkeypatch, tmp_path, fake_pod):
    fake = FakeRunPod(fail_start=True)
    use(monkeypatch, fake)
    with pytest.raises(SystemExit):
        runpod.train_on_pod(tmp_path / "run", fake_pod, [], None, 30, 1.0)
    assert fake.requests[-1] == ("DELETE", "/v2/pods/pod1")


def test_a_full_gpu_type_falls_through_to_the_next(monkeypatch, tmp_path, fake_pod):
    fake = FakeRunPod(full=3)
    use(monkeypatch, fake)
    runpod.train_on_pod(tmp_path / "run", fake_pod, [], None, 30, 1.0)
    assert fake.requests[:4] == [("POST", "/v2/pods")] * 4


def test_the_proxy_404s_while_routing_are_retried(monkeypatch, tmp_path, fake_pod):
    fake = FakeRunPod(unrouted=2)
    use(monkeypatch, fake)
    runpod.train_on_pod(tmp_path / "run", fake_pod, [], None, 30, 1.0)
    assert (tmp_path / "run" / "model.bin").read_bytes() == b"C381"


def test_no_free_gpu_anywhere_stops_without_a_pod(monkeypatch, tmp_path, fake_pod):
    fake = FakeRunPod(full=99)
    use(monkeypatch, fake)
    with pytest.raises(SystemExit, match="no capacity"):
        runpod.train_on_pod(tmp_path / "run", fake_pod, [], None, 30, 1.0)
    assert ("DELETE", "/v2/pods/pod1") not in fake.requests


def test_a_pod_whose_gpu_does_not_start_is_replaced(monkeypatch, tmp_path, fake_pod):
    fake = FakeRunPod(cpu=1)
    use(monkeypatch, fake)
    runpod.train_on_pod(tmp_path / "run", fake_pod, [], None, 30, 1.0)
    assert (tmp_path / "run" / "model.bin").read_bytes() == b"C381"
    assert len(fake.gpus) == 2
    assert fake.gpus[0] != fake.gpus[1]
    assert fake.requests.count(("DELETE", "/v2/pods/pod1")) == 2


def test_gives_up_after_pods_without_a_gpu(monkeypatch, tmp_path, fake_pod):
    fake = FakeRunPod(cpu=99)
    use(monkeypatch, fake)
    with pytest.raises(SystemExit, match="CUDA did not start"):
        runpod.train_on_pod(tmp_path / "run", fake_pod, [], None, 30, 1.0)
    assert fake.requests.count(("DELETE", "/v2/pods/pod1")) == runpod.POD_TRIES


def test_pods_that_never_start_are_replaced(monkeypatch, tmp_path, fake_pod):
    fake = FakeRunPod()
    use(monkeypatch, fake)
    monkeypatch.setattr(runpod, "START_MINUTES", 0)
    with pytest.raises(SystemExit, match="did not start within 0 minutes"):
        runpod.train_on_pod(tmp_path / "run", fake_pod, [], None, 30, 1.0)
    assert len(set(fake.gpus)) == runpod.POD_TRIES
    assert fake.requests.count(("DELETE", "/v2/pods/pod1")) == runpod.POD_TRIES


def test_pod_server_runs_the_trainer(monkeypatch, tmp_path):
    monkeypatch.setattr(pod, "ROOT", tmp_path)
    monkeypatch.setattr(pod, "TOKEN", "secret")
    monkeypatch.setattr(pod, "training", {})
    server = ThreadingHTTPServer(("127.0.0.1", 0), pod.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    trainer = b"import os\nos.makedirs('out')\nopen('out/model.bin', 'wb').write(b'C381')\n"
    try:
        assert httpx.get(f"{base}/log").status_code == 401
        net.request("POST", f"{base}/upload/train.py", "secret", "pod", content=trainer)
        net.request("POST", f"{base}/start", "secret", "pod", json={"args": []})
        pod.training["process"].wait(30)
        status = net.request("GET", f"{base}/log", "secret", "pod").json()
        assert status == {"lines": [], "running": False, "files": ["model.bin"]}
        assert net.request("GET", f"{base}/file/model.bin", "secret", "pod").content == b"C381"
    finally:
        server.shutdown()


def test_the_modal_container_streams_the_log_then_returns_the_results(tmp_path):
    modal_gpu = pytest.importorskip("corrigan38.modal_gpu")
    trainer = tmp_path / "train.py"
    trainer.write_text(
        "import os, sys\nprint('{\"step\": 1}')\nos.makedirs('out')\n"
        "open('out/model.bin', 'wb').write(open(sys.argv[1], 'rb').read())\n"
    )
    root = tmp_path / "work"
    command = [sys.executable, str(trainer)]
    items = list(modal_gpu.run_trainer(command, root, {"train.json": b"C381"}, ["train.json"]))
    assert items == ['{"step": 1}', {"model.bin": b"C381"}]


def test_builds_saved_with_a_pod_flag_still_train_on_runpod(tmp_path):
    (tmp_path / "build.json").write_text('{"pod": true}')
    assert pipeline.load_state(Project(tmp_path, {}), {})["gpu"] == "runpod"
    assert pipeline.load_state(Project(tmp_path, {}), {"gpu": "modal"})["gpu"] == "modal"
