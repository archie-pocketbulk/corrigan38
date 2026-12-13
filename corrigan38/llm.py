"""The teacher: any OpenAI-compatible /chat/completions endpoint, with tokens and cost counted."""

import hashlib
import os
import re
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

from . import net
from .project import Project

THINKING_TOKENS = 16000


@dataclass
class Meter:
    stage: str
    max_cost: float
    calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost: float = 0.0
    first_guess: float = 0.002
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, tokens_in: int, tokens_out: int, cost: float) -> None:
        with self.lock:
            self.calls += 1
            self.tokens_in += tokens_in
            self.tokens_out += tokens_out
            self.cost += cost

    def charge(self, cost: float) -> None:
        with self.lock:
            self.cost += cost

    def spent(self, pending: int = 0) -> bool:
        """Whether the cost, with `pending` more calls at the average cost so far, reaches the
        limit; so calls in flight cannot take a stage over it."""
        per_call = self.cost / self.calls if self.calls else self.first_guess
        return self.cost + pending * per_call >= self.max_cost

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
    think: bool = False
    asks: Path | None = None

    def chat(
        self, system: str, user: str, temperature: float = 0.8, max_tokens: int = 4000
    ) -> str:
        if self.asks:
            return answered(self.asks, system, user)
        if self.meter.cost >= self.meter.max_cost:
            limit = f"${self.meter.max_cost:.2f}"
            raise SystemExit(f"{self.meter.stage}: its {limit} budget is spent; raise --max-cost")
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens + THINKING_TOKENS if self.think else max_tokens,
        }
        if not self.think:
            # Qwen4 reasons by default: slower, and it can use up max_tokens before the JSON
            body["reasoning"] = {"enabled": False}
            body["chat_template_kwargs"] = {"enable_thinking": False}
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


def teacher(project: Project, meter: Meter, planner: bool = False) -> Teacher:
    """The bulk teacher, or with `planner` the stronger model that plans, when one is set."""
    config = project.task["teacher"]
    base_url = os.environ.get("C38_TEACHER_BASE_URL") or config["base_url"]
    model = os.environ.get("C38_TEACHER_MODEL") or config["model"]
    price = config.get("price") or [0.0, 0.0]
    # a self-hosted teacher has no hosted planner unless one is named for it
    named = os.environ.get("C38_PLANNER_MODEL")
    if not named and not os.environ.get("C38_TEACHER_BASE_URL"):
        named = config.get("planner")
    if planner and named == "session":
        return Teacher("", named, None, [0.0, 0.0], meter, asks=project.path("planner"))
    if planner and named:
        model, price = named, config.get("planner_price") or [0.0, 0.0]
    key_name = config.get("api_key_env") or ""
    key = os.environ.get(key_name) if key_name else None
    if not key and "openrouter.ai" in base_url:
        name = key_name or "OPENROUTER_API_KEY"
        raise SystemExit(f"{name} is not set: fill the line {name}= in .env (see .env.example)")
    url = base_url.rstrip("/") + "/chat/completions"
    return Teacher(url, model, key, price, meter, bool(planner and named))


def answered(folder: Path, system: str, user: str) -> str:
    """The planner "session": the reply the user's agent wrote to this prompt. The first time, the
    prompt goes to a file and the command stops; run again, it reads the reply and goes on."""
    prompt = f"# System\n\n{system}\n\n# User\n\n{user}\n"
    name = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    reply = folder / f"{name}.reply.md"
    if reply.exists():
        return reply.read_text()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.md").write_text(prompt)
    asked = f"the planner is your agent session: answer {folder / name}.md in {reply}"
    raise SystemExit(f"{asked}, then run the same command again")


def parallel(jobs: Iterator, work: Callable, workers: int, meter: Meter, handle: Callable) -> None:
    """Runs work(job) on up to `workers` threads and calls handle(job, result) on this thread."""
    with ThreadPoolExecutor(workers) as pool:
        running: dict = {}
        while True:
            while len(running) < workers and not meter.spent(len(running) + 1):
                job = next(jobs, None)
                if job is None:
                    break
                running[pool.submit(work, job)] = job
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                handle(running.pop(future), future.result())
    if meter.spent(1):
        print(f"stopped at the ${meter.max_cost:.2f} limit; run again with more to continue")
