"""Train on one RunPod GPU pod: create it, upload the trainer and data, follow the log, download
the model, and always delete the pod."""

import base64
import os
import secrets
import time
from pathlib import Path

import httpx

from . import net

API = "https://api.runpod.io/v2"
IMAGE = "pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime"
GPUS = [
    "NVIDIA RTX A5000",
    "NVIDIA RTX A4000",
    "NVIDIA RTX 4000 Ada Generation",
    "NVIDIA GeForce RTX 3090",
    "NVIDIA RTX A4500",
    "NVIDIA GeForce RTX 4090",
    "NVIDIA A40",
    "NVIDIA L4",
]
CLOUDS = ["COMMUNITY", "SECURE"]
BOOT = "import base64,os;exec(base64.b64decode(os.environ['C38_BOOT']))"
POLL_SECONDS = 10
START_MINUTES = 5
POD_TRIES = 3


class BadPod(Exception):
    """The pod cannot train: it did not start, or CUDA did not start on it."""


def create_pod(key: str, token: str, max_min: float, skip: list[str]) -> dict:
    server = (Path(__file__).parent / "pod.py").read_bytes()
    env = {
        "C38_BOOT": base64.b64encode(server).decode(),
        "C38_TOKEN": token,
        "C38_MAX_MIN": str(max_min),
    }
    detail = ""
    for cloud in CLOUDS:
        for gpu in [gpu for gpu in GPUS if gpu not in skip]:
            body = {
                "name": "corrigan38",
                "image": IMAGE,
                "gpu": {"id": gpu, "count": 1},
                "cloud": cloud,
                "disk": 20,
                "ports": ["8000/http"],
                "cmd": ["python", "-c", BOOT],
                "env": env,
            }
            # RunPod v2 places one GPU type per request and answers 400 when it has none free
            response = net.request("POST", f"{API}/pods", key, "RunPod", (400,), json=body)
            if response.status_code != 400:
                return {**response.json(), "gpu_type": gpu}
            detail = response.json().get("detail", response.text[:200])
    tried = len(CLOUDS) * len(GPUS)
    raise SystemExit(f"RunPod placed no pod on any of {tried} GPU choices; last answer: {detail}")


def delete_pod(key: str, pod_id: str) -> None:
    try:
        net.request("DELETE", f"{API}/pods/{pod_id}", key, "RunPod")
    except SystemExit as error:
        raise SystemExit(
            f"could not delete pod {pod_id}: delete it by hand at "
            f"https://www.runpod.io/console/pods ({error})"
        ) from error


def pod_request(method: str, url: str, token: str, **kwargs) -> httpx.Response:
    # the proxy answers 404 with no body until every edge routes to the pod's server
    return net.request(method, url, token, "pod", retry=(404,), **kwargs)


def wait_until_up(base: str) -> None:
    deadline = time.time() + START_MINUTES * 60
    answered = 0
    while time.time() < deadline:
        try:
            ok = net.http.get(f"{base}/ping", timeout=10).status_code == 200
        except httpx.TransportError:
            ok = False
        answered = answered + 1 if ok else 0
        if answered == 3:
            return
        time.sleep(POLL_SECONDS)
    raise BadPod(f"it did not start within {START_MINUTES} minutes")


def follow(base: str, token: str, deadline: float, spent) -> dict:
    since = 0
    while True:
        status = pod_request("GET", f"{base}/log", token, params={"since": since}).json()
        for line in status["lines"]:
            print(line, flush=True)
            if '"device": "cpu"' in line:
                raise BadPod("CUDA did not start on it, so it would train on the CPU")
        since += len(status["lines"])
        if not status["running"]:
            return status
        if time.time() > deadline or spent():
            print("time or cost cap reached: keeping the best model so far")
            return status
        time.sleep(POLL_SECONDS)


def run_on_pod(
    base: str, token: str, run: Path, uploads: dict, args: list[str], deadline, spent
) -> None:
    wait_until_up(base)
    for name, path in uploads.items():
        pod_request("POST", f"{base}/upload/{name}", token, content=path.read_bytes())
    pod_request("POST", f"{base}/start", token, json={"args": args})
    status = follow(base, token, deadline, spent)
    if "model.bin" not in status["files"]:
        raise SystemExit("training on the pod produced no model; its log is above")
    run.mkdir(parents=True, exist_ok=True)
    for name in status["files"]:
        (run / name).write_bytes(pod_request("GET", f"{base}/file/{name}", token).content)
    if "result.json" not in status["files"]:
        (run / "result.json").write_text('{"done": false}')


def one_pod(
    key: str, run: Path, uploads: dict, args: list[str], max_min: float, max_cost: float, skip
) -> tuple[float, str]:
    """Trains on a new pod and always deletes it. Returns its approximate cost in dollars, and
    why the pod could not train, else ""; the GPU type of such a pod is added to `skip`."""
    token = secrets.token_hex(16)
    started = time.time()
    pod = create_pod(key, token, max_min, skip)
    per_hour = float(pod.get("cost") or 0)
    print(f"pod {pod['id']} ({pod['gpu_type']}) created at ${per_hour}/hour")

    def cost() -> float:
        return (time.time() - started) / 3600 * per_hour

    failed = ""
    try:
        base = f"https://{pod['id']}-8000.proxy.runpod.net"
        deadline = started + max_min * 60
        run_on_pod(base, token, run, uploads, args, deadline, lambda: cost() >= max_cost)
    except BadPod as error:
        failed = f"the {pod['gpu_type']} pod failed: {error}"
        skip.append(pod["gpu_type"])
    finally:
        delete_pod(key, pod["id"])
        print(f"pod deleted after {(time.time() - started) / 60:.0f} min, about ${cost():.3f}")
    return cost(), failed


def train_on_pod(
    run: Path, data: Path, args: list[str], init: Path | None, max_min: float, max_cost: float
) -> float:
    """Trains on a new pod, always deletes it, and returns its approximate cost in dollars. A pod
    that does not start, or whose GPU does not, is replaced by one of another GPU type."""
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("RUNPOD_API_KEY is not set: fill the line RUNPOD_API_KEY= in .env")
    uploads = {"train.py": Path(__file__).parent / "train.py", "train.json": data}
    pod_args = [
        "--data",
        "train.json",
        "--out",
        "out",
        *args,
        "--max-min",
        str(max(1, max_min - 10)),
    ]
    if init:
        uploads["init.pt"] = init
        pod_args += ["--init", "init.pt"]
    spent, skip = 0.0, []
    for _ in range(POD_TRIES):
        cost, failed = one_pod(key, run, uploads, pod_args, max_min, max_cost - spent, skip)
        spent += cost
        if not failed:
            return spent
        print(f"{failed}; trying another GPU type")
    raise SystemExit(f"no working pod in {POD_TRIES} tries ({failed}); try again later")
