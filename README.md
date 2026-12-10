# corrigan38

Describe a task in plain words and get a tiny model that runs offline on an ESP32.

A large open model, the teacher, writes and checks the training data. corrigan38 trains a
ternary (1.58-bit) transformer of about 100 thousand to 2 million parameters on it, and exports
plain C for the board. It never needs the teacher again after training.

There are two kinds of model:

| Kind | Input | Output | Example |
|---|---|---|---|
| `generate` | short text | short text or JSON | "turn off the kitchen light" gives `{"actions":[...]}` |
| `decide` | short text | an answer per question, with probabilities | a support message gives `team: billing 0.91, urgent: no 0.97` |

Both kinds can also learn to find values in the text, such as a room, a name or a product.

## What you need

- Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).
- A teacher: an [OpenRouter](https://openrouter.ai) key, or your own OpenAI-compatible server.
- For training: a CUDA GPU, a laptop CPU for small models, or a [RunPod](https://www.runpod.io) key.
- To run on a board: an ESP32 or ESP32-S3 and the Arduino IDE.

## Install

    git clone <this repository> corrigan38
    cd corrigan38
    uv sync
    cp .env.example .env      # then fill in your keys

Run `uv run corrigan38 --help` to see every command.

## Make a model

Start from an example, or run `uv run corrigan38 new my-task` (add `--kind decide` for a decide
model) and edit `my-task/task.yaml`.

    cp -r examples/smart-home my-task
    uv run corrigan38 design my-task              # the teacher writes my-task/spec.json
    uv run corrigan38 generate my-task --n 5000   # the teacher writes example pairs
    uv run corrigan38 check my-task               # the teacher re-checks every label
    uv run corrigan38 prepare my-task             # tokenizer, model size, training rows
    uv run corrigan38 train my-task               # trains into my-task/runs/1/
    uv run corrigan38 eval my-task                # accuracy on held-out pairs, and the misses
    uv run corrigan38 run my-task "turn on the hall fan"
    uv run corrigan38 export my-task              # C code for the board in my-task/export/

Read `spec.json` after `design`. It holds the writer briefs, the valid outputs, the rules and the
entity types. You can edit it before you generate.

Every stage reads files and writes files. Run a stage again and it continues where it stopped,
so a crash or a cost limit loses nothing.

### Cost

`design`, `generate`, `check` and `improve` call the teacher. Each one prints its tokens and
cost, and stops at `--max-cost` dollars (default 1). Run it again with a higher limit to go on.
`--workers` sets how many requests run at once (default 16).

### Make it better

    uv run corrigan38 improve my-task --note "it mixes up the fan and the heater"

`improve` sends the misses and your note to the teacher, adds targeted pairs, trains again from
the best round's weights and keeps the best round. `export` and `run` always use the best round.

`eval` checks the surface of the outputs. Such checks overstate quality about twofold, so read
a sample of the outputs yourself before you trust the numbers.

## Describe a task

    name: ticket-triage
    kind: decide
    description: |
      Read one customer support message and answer the questions about it.
    questions:
      - id: team
        type: choice
        instructions: Which team should handle this message?
        options: [billing, technical, account, sales, other]
      - id: urgent
        type: yes_no
        instructions: Is this an outage, lost money, a security problem or an angry customer?
      - id: product
        type: entities
        instructions: Every product, plan or app of ours that the message names.
        types: [PRODUCT]
    input_max: 160

A `decide` model answers every `yes_no` and `choice` question in one pass each, with a
probability for each option. An optional `entities` question makes it find values as well.

A `generate` model writes text or JSON. `design` proposes entity types for it, such as `ROOM`
and `DEVICE`. The model finds them, swaps them for markers such as `<ROOM_1>`, writes its answer
with the markers, and the code puts the values back. So the model handles rooms and devices it
never saw in training.

`check: false` in `task.yaml` skips the re-check. `check --votes 3` asks the teacher three times
per input of a decide task, and the model learns the vote shares, so its probabilities mean more.

## Pick a teacher

The default teacher is Qwen4-35B-A3B. Any server with an OpenAI-compatible `/chat/completions`
works.

**OpenRouter.** Put your key in `.env` as `OPENROUTER_API_KEY`. Check that the model id in
`task.yaml` matches the one on openrouter.ai.

**Your own GPU.** Serve the model with [vLLM](https://docs.vllm.ai), then point corrigan38 at it:

    vllm serve Qwen/Qwen4-35B-A3B --port 8000

    # in .env
    C38_TEACHER_BASE_URL=http://localhost:8000/v1
    C38_TEACHER_MODEL=Qwen/Qwen4-35B-A3B

No key is needed for a local server. Ollama, llama.cpp and LM Studio work the same way. Set
`teacher.price` in `task.yaml` if you want a cost figure for a server that does not report one.

## Train on RunPod

Put your key in `.env` as `RUNPOD_API_KEY`, then:

    uv run corrigan38 train my-task --runpod --max-min 60 --max-cost 1

This creates one pod on a cheap 16 to 24 GB card, uploads the trainer and the data, prints the
training log, and downloads the model. The pod is always deleted at the end, also after an error
or Ctrl-C. As a backstop, the pod stops itself after `--max-min` plus 5 minutes, in case your
computer goes away. Check https://www.runpod.io/console/pods if a run ends with a message that
the delete failed.

## Run it on an ESP32

`export` writes `my-task/export/`:

- `corrigan38/` is an Arduino sketch folder: `corrigan38.ino`, the model in `model.h`, the
  vocabulary in `vocab.h` and the runtime headers.
- `pc.c` runs the same code on your computer.
- `README.md` lists the flash and RAM the model needs.

Try it on your computer first:

    cd my-task/export
    cc -O2 pc.c -o pc -lm
    echo "turn on the kitchen light" | ./pc

Then flash the board:

1. Install the Arduino IDE and the esp32 boards package by Espressif.
2. Open `my-task/export/corrigan38/corrigan38.ino`.
3. Pick your board (for example "ESP32S3 Dev Module") and its port, then click Upload.
4. Open the Serial Monitor at 115200 baud, set the line ending to "Newline", and type an input.

The board prints the answer and how many tokens per second it ran. Models are sized to fit an
ESP32-S3 without PSRAM. The ESP32-C3 works too, but it has no floating-point unit, so it is
several times slower.

To use the model in your own firmware, copy the `corrigan38/` folder into your project and
call `c38_answer(text, answer, sizeof answer)` from `c38_answer.h`. The comment at the top of
each header shows the lower-level calls, such as `c38_generate`, `c38_decide` and `c38_entities`.

## A project folder

    my-task/
      task.yaml            what you want
      spec.json            how the teacher writes the data (editable)
      data/pairs.jsonl     example pairs
      data/checked.jsonl   the teacher's verdicts
      data/train.json      training rows and the model size
      runs/1/              model.bin, ckpt.pt, train_log.jsonl, eval.json
      export/              C code for the board

Keys stay in `.env` or your environment. corrigan38 never writes them to a project or an export.

## Develop

    uv run pytest -q
    uv run ruff check . && uv run ruff format --check .

The tests run offline with a fake teacher and compile the C runtime with
`cc -std=c99 -Wall -Wextra -Werror`. The file format and the arithmetic are in `docs/MODEL.md`.

## License

MIT, see `LICENSE`.
