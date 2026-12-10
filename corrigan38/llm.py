"""The teacher: any OpenAI-compatible /chat/completions endpoint, with tokens and cost counted."""

import os
import re
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field

from . import net
from .project import Project


@dataclass
class Meter:
    stage: str
    max_cost: float
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, tokens_in: int, tokens_out: int, cost: float) -> None:
        with self.lock:
            self.calls += 1
            self.tokens_in += tokens_in
            self.tokens_out += tokens_out
            self.cost += cost

    def spent(self) -> bool:
        return self.cost >= self.max_cost

    def report(self) -> str:
        return (
            f"{self.stage}: {self.calls} calls, {self.tokens_in:,} tokens in, "
            f"{self.tokens_out:,} out, ${self.cost:.4f}"
        )


@dataclass
class Teacher:
    url: str
    model: str
    key: str | None
    price: list[float]
    meter: Meter

    def chat(
        self, system: str, user: str, temperature: float = 0.8, max_tokens: int = 4000
    ) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        reply = net.request("POST", self.url, self.key, f"teacher {self.url}", json=body).json()
        usage = reply.get("usage") or {}
        tokens_in = usage.get("prompt_tokens", 0)
        tokens_out = usage.get("completion_tokens", 0)
        cost = usage.get("cost")
        if cost is None:
            cost = (tokens_in * self.price[0] + tokens_out * self.price[1]) / 1e6
        self.meter.add(tokens_in, tokens_out, cost)
        text = reply["choices"][0]["message"].get("content") or ""
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S)


def teacher(project: Project, meter: Meter) -> Teacher:
    config = project.task["teacher"]
    base_url = os.environ.get("C38_TEACHER_BASE_URL") or config["base_url"]
    model = os.environ.get("C38_TEACHER_MODEL") or config["model"]
    key_name = config.get("api_key_env") or ""
    key = os.environ.get(key_name) if key_name else None
    if not key and "openrouter.ai" in base_url:
        raise SystemExit(f"{key_name or 'OPENROUTER_API_KEY'} is not set (see .env.example)")
    url = base_url.rstrip("/") + "/chat/completions"
    return Teacher(url, model, key, config.get("price") or [0.0, 0.0], meter)


def parallel(jobs: Iterator, work: Callable, workers: int, meter: Meter, handle: Callable) -> None:
    """Runs work(job) on up to `workers` threads and calls handle(job, result) on this thread."""
    with ThreadPoolExecutor(workers) as pool:
        running: dict = {}
        while True:
            while len(running) < workers and not meter.spent():
                job = next(jobs, None)
                if job is None:
                    break
                running[pool.submit(work, job)] = job
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                handle(running.pop(future), future.result())
    if meter.spent():
        print(f"stopped at --max-cost ${meter.max_cost:g}; run again to continue")
