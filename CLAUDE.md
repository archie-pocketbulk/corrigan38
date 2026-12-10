# corrigan38

Distil a large open model into a tiny ternary transformer that runs on an ESP32.
Scope: `docs/REQUIREMENTS.md`. Arithmetic and file format: `docs/MODEL.md`.

## Commands

- Install: `uv sync`
- Test: `uv run pytest -q` (offline, no keys, under 2 minutes)
- Lint: `uv run ruff check . && uv run ruff format --check .`
- C warnings: the tests compile the runtime with `cc -std=c99 -Wall -Wextra -Werror`

## Code rules

1. Write the smallest change that fully works. Add no options, layers, wrappers or "for later" code that nobody asked for. Delete code before you add more.
2. Keep one implementation of each thing. Python is the reference, the C runtime matches it, and a test proves they agree. Never copy a file to a second place.
3. Make code read like prose. Names say what a thing is (`pairs`, `vocab`, `weights`). The only short names allowed are the model symbols from `docs/MODEL.md` (`V d L H KV ffn T`).
4. Put one statement on a line. Never chain statements with `;`. Keep lines under 100 characters, functions under 40 lines, files under 300 lines.
5. Write no comment that repeats the code. Add a comment only for a why that the code cannot show, in one line. Do not write section banners, commented-out code, or docstrings that restate the function name.
6. Use type hints on public functions. Use plain functions, dataclasses and dicts. Do not use class hierarchies or frameworks.
7. Dependencies are the standard library, `numpy`, `torch`, `pyyaml` and `httpx`. A new dependency needs a reason in the commit message.
8. Fail loudly with a message the user can act on, for example "OPENROUTER_API_KEY is not set". Retry only network calls (429 and 5xx) with backoff. Never swallow an exception.
9. Read secrets only from env vars or `.env`. Never write them to disk, logs, project files or exports.
10. Make every stage resumable: it reads files, writes files and skips work that is already done.
11. Paid calls (LLM, RunPod) print their cost and respect `--max-cost`. A RunPod pod is always deleted in a `finally` block and has a time cap.
12. Tests are offline and use a fake teacher. Anything that exists in both Python and C gets a parity test.
13. C code is C99 with the `c38_` prefix. Runtime headers use no malloc and no file I/O, and compile clean with `-Wall -Wextra`.
14. `README.md` is for users. Keep it in step with the CLI. Use plain English and short sentences.
