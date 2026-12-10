"""Runs on the RunPod pod (standard library only): takes the trainer and data, runs training, and
serves its log and results. Every request but /ping needs the token from the pod's environment."""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(os.environ.get("C38_ROOT", "/root/c38"))
TOKEN = os.environ.get("C38_TOKEN", "")
MAX_MIN = float(os.environ.get("C38_MAX_MIN", "60"))
UPLOADS = ("train.py", "train.json", "init.pt")
RESULTS = ("model.bin", "ckpt.pt", "result.json")
training: dict = {}


def delete_self() -> None:
    key, pod = os.environ.get("RUNPOD_API_KEY"), os.environ.get("RUNPOD_POD_ID")
    if key and pod:
        url = f"https://rest.runpod.io/v1/pods/{pod}"
        headers = {"Authorization": f"Bearer {key}"}
        urllib.request.urlopen(urllib.request.Request(url, method="DELETE", headers=headers))


def watchdog() -> None:
    """The time cap, in case the computer that started the pod is gone."""
    time.sleep((MAX_MIN + 5) * 60)
    try:
        delete_self()
    finally:
        os._exit(0)


def status(since: int) -> dict:
    log = ROOT / "train.out"
    lines = log.read_text(errors="replace").splitlines() if log.exists() else []
    process = training.get("process")
    return {
        "lines": lines[since:],
        "running": process is not None and process.poll() is None,
        "files": [name for name in RESULTS if (ROOT / "out" / name).exists()],
    }


class Handler(BaseHTTPRequestHandler):
    def reply(self, code: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def allowed(self) -> bool:
        if TOKEN and self.headers.get("Authorization") == f"Bearer {TOKEN}":
            return True
        self.reply(401, b'{"error": "bad token"}')
        return False

    def do_GET(self) -> None:
        url = urllib.parse.urlparse(self.path)
        if url.path == "/ping":
            return self.reply(200, b"{}")
        if not self.allowed():
            return
        if url.path == "/log":
            since = int(urllib.parse.parse_qs(url.query).get("since", ["0"])[0])
            return self.reply(200, json.dumps(status(since)).encode())
        name = url.path.removeprefix("/file/")
        if name in RESULTS and (ROOT / "out" / name).exists():
            return self.reply(200, (ROOT / "out" / name).read_bytes(), "application/octet-stream")
        self.reply(404, b'{"error": "not found"}')

    def do_POST(self) -> None:
        if not self.allowed():
            return
        body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        name = self.path.removeprefix("/upload/")
        if name in UPLOADS:
            (ROOT / name).write_bytes(body)
            return self.reply(200, b"{}")
        if self.path != "/start" or "process" in training:
            return self.reply(400, b'{"error": "unknown request, or already started"}')
        command = [sys.executable, "train.py", *json.loads(body)["args"]]
        with open(ROOT / "train.out", "w") as log:
            training["process"] = subprocess.Popen(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )
        self.reply(200, b"{}")


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=watchdog, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", 8000), Handler).serve_forever()
