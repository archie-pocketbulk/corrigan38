# corrigan38

Describe a task in plain words and get a tiny model that runs offline on an ESP32.

**[Try the TV remote demo](https://archie-pocketbulk.github.io/corrigan38/)**: a 1M-parameter
model made with corrigan38, running in your browser as 530 KB of WebAssembly built from the same C
code as the ESP32 runtime. The page is `docs/index.html`; GitHub Pages serves it from `docs/`.

A strong model, the planner, plans the work in a few calls: the task, the data design, the test
areas and what is missing. A cheap open model, the teacher, writes and checks thousands of
training pairs. corrigan38 trains a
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

    uv run corrigan38 train

It checks your keys, then asks what you want to build: the answer format (JSON, plain text or a
decision), a JSON example or the labels, a few questions the teacher writes to fill the gaps, and
example inputs you care about. You can skip any question. The planner drafts `task.yaml` from
your answers, with `values`: every allowed value of each JSON key that comes from a fixed set
(for a TV remote, every action people ask for, not only the ones you mentioned). Output with any
other value is rejected. Press enter to use it, describe a change in words, or type `q` to quit.
Then it
asks for a spend limit (default $2) and where to train (this computer, Modal or RunPod).

The project goes to `models/<name>/`, and every step runs on one live panel: the stage, the
pairs accepted and rejected, the teacher calls and the cost against your limit, the training
loss, and at the end the accuracy per test area. It ends with the next commands.

If it stops (Ctrl-C, a crash, the limit), run it again on the project. Finished steps are
skipped, and a model that is already trained on the same data is not trained again:

    uv run corrigan38 train models/smart-home

On a finished build this only prints the summary. After you edit `task.yaml` or `spec.json`, run
the steps you want again by hand (see "Step by step" below).

### What it does

| Step | What happens |
|---|---|
| design | the planner writes `spec.json`: writer briefs, valid outputs, rules, entity types |
| areas | the planner lists 15 to 20 test areas; the teacher writes about 10 test pairs for each |
| generate | the teacher writes example pairs (20,000 by default, `--n` to change); most batches aim at one allowed value and are shown the inputs it already has, so every value gets many differently worded inputs |
| check | the teacher re-checks every label and drops the wrong ones |
| prepare | tokenizer, model size and training rows |
| train | trains into `runs/1/`, and stops early once the held-out loss stops improving |
| eval | accuracy on held-out pairs, per test area, and on your fail cases |
| improve | when under 95% right: targeted pairs for the misses and the weakest areas, then training on from the best weights |

The test pairs of the areas and your fail cases are never trained on.

### Fix what it gets wrong

    uv run corrigan38 fix models/smart-home

Paste the inputs it gets wrong, one per line. The planner answers each one and you see the
model's answer next to it; inputs the model already gets right are skipped. Press enter to accept
the answers, or type a number and say what that answer should be in your own words ("it should
go to channel 102"). If an answer needs a value the task does not allow yet, it asks before
adding it to `task.yaml`. The cases go to `data/fails.jsonl`.

Then it offers to improve:

1. The teacher re-checks the training pairs most like each case against your answers and drops
   the ones that disagree.
2. The planner names the gaps the cases show, such as "channel numbers said as words". Each gap
   becomes a new test area with its own test pairs.
3. The teacher writes 300 varied pairs for each gap and 10 rephrasings of each case.
4. The model trains on from the best weights, and the best round is kept.

`eval` reports the fail cases every time, as a regression test.

### Try it, export it

    uv run corrigan38 run models/smart-home "turn on the hall fan"
    uv run corrigan38 export models/smart-home      # C code for the board in export/

`export` and `run` always use the best round.

### Cost

The spend limit is split across the steps that call the teacher, and money a step does not use
goes to the later ones. 2% is kept back, so the last call of a step cannot take the total over
the limit. The spend so far is kept in `build.json`. Run `train` again with `--max-cost` to raise
the limit. `--workers` sets how many requests run at once (default 16).

`eval` checks the surface of the outputs. Such checks overstate quality about twofold, so read
a sample of the outputs yourself before you trust the numbers.

### Step by step

Each step is also a command, for when you want to look at or edit the files in between.
`uv run corrigan38 new my-task` (add `--kind decide`) writes a `task.yaml` to fill in, or copy
one of the examples.

    uv run corrigan38 design my-task              # then read and edit my-task/spec.json
    uv run corrigan38 areas my-task
    uv run corrigan38 generate my-task --n 5000
    uv run corrigan38 check my-task
    uv run corrigan38 prepare my-task
    uv run corrigan38 train my-task               # runs the steps that are left
    uv run corrigan38 eval my-task
    uv run corrigan38 improve my-task --note "it mixes up the fan and the heater"

Each paid step prints its tokens and cost, and stops at `--max-cost` dollars (default 1). Run a
step again and it continues where it stopped, so a crash or a cost limit loses nothing.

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

The default teacher is Qwen4-35B-A3B and the default planner is Gemini 4 Neon, both through
OpenRouter. The planner makes a handful of calls per build, about $0.30 to $0.60 in all; every
bulk call goes to the teacher. Set `teacher.planner` in `task.yaml`, or `C38_PLANNER_MODEL` in
`.env`, to use another planner. Any server with an OpenAI-compatible `/chat/completions` works.

**OpenRouter.** Put your key in `.env` as `OPENROUTER_API_KEY`. Check that the model id in
`task.yaml` matches the one on openrouter.ai.

**Your own GPU.** Serve the model with [vLLM](https://docs.vllm.ai), then point corrigan38 at it:

    vllm serve Qwen/Qwen4-35B-A3B --port 8000

    # in .env
    C38_TEACHER_BASE_URL=http://localhost:8000/v1
    C38_TEACHER_MODEL=Qwen/Qwen4-35B-A3B

No key is needed for a local server, and it plans too unless you set `C38_PLANNER_MODEL`.
Ollama, llama.cpp and LM Studio work the same way. Set
`teacher.price` in `task.yaml` if you want a cost figure for a server that does not report one.

## Train on Modal

[Modal](https://modal.com) starts a GPU in seconds and bills per second; its free plan includes
monthly credits, which cover many runs of a model this size. Modal asks for a payment method
before it runs GPUs, even on credits.

    uv sync --extra modal
    # in .env, from https://modal.com/settings/tokens
    MODAL_TOKEN_ID=...
    MODAL_TOKEN_SECRET=...

    uv run corrigan38 train models/smart-home --modal

It trains on one L4 (about $0.90 an hour with the cores and memory it asks for). The first run
also builds the container image, which takes a few minutes; later runs reuse it. `--local` and
`--runpod` switch a build back, and `fix` trains where the build trained.

## Train on RunPod

Put your key in `.env` as `RUNPOD_API_KEY`, then:

    uv run corrigan38 train models/smart-home --runpod --max-min 60

Or answer "RunPod" in the interview. Each training round creates one pod on a cheap 16 to 24 GB card, uploads the trainer and the data, prints the
training log, and downloads the model. The pod is always deleted at the end, also after an error
or Ctrl-C. As a backstop, the pod stops itself after `--max-min` plus 5 minutes, in case your
computer goes away. Check https://www.runpod.io/console/pods if a run ends with a message that
the delete failed.

## Run it on an ESP32

`export` writes `export/` in the project:

- `corrigan38/` is an Arduino sketch folder: `corrigan38.ino`, the model in `model.h`, the
  vocabulary in `vocab.h` and the runtime headers.
- `pc.c` runs the same code on your computer.
- `README.md` lists the flash and RAM the model needs.

Try it on your computer first:

    cd models/smart-home/export
    cc -O2 pc.c -o pc -lm
    echo "turn on the kitchen light" | ./pc

Then flash the board:

1. Install the Arduino IDE and the esp32 boards package by Espressif.
2. Open `models/smart-home/export/corrigan38/corrigan38.ino`.
3. Pick your board (for example "ESP32S3 Dev Module") and its port, then click Upload.
4. Open the Serial Monitor at 115200 baud, set the line ending to "Newline", and type an input.

The board prints the answer and how many tokens per second it ran. Models are sized to fit an
ESP32-S3 without PSRAM. The ESP32-C3 works too, but it has no floating-point unit, so it is
several times slower.

To use the model in your own firmware, copy the `corrigan38/` folder into your project and
call `c38_answer(text, answer, sizeof answer)` from `c38_answer.h`. The comment at the top of
each header shows the lower-level calls, such as `c38_generate`, `c38_decide` and `c38_entities`.

## A project folder

    models/smart-home/
      task.yaml            what you want
      build.json           the steps done, the limit and the spend so far
      spec.json            how the teacher writes the data (editable)
      data/areas.json      the test areas
      data/probes.jsonl    test pairs for each area (never trained on)
      data/fails.jsonl     the fail cases from `fix` (never trained on)
      data/pairs.jsonl     example pairs
      data/checked.jsonl   the teacher's verdicts
      data/train.json      training rows and the model size
      runs/1/              model.bin, ckpt.pt, tokenizer.json, train_log.jsonl, eval.json
      export/              C code for the board

Keys stay in `.env` or your environment. corrigan38 never writes them to a project or an export.

## Develop

    uv run pytest -q
    uv run ruff check . && uv run ruff format --check .

The tests run offline with a fake teacher and compile the C runtime with
`cc -std=c99 -Wall -Wextra -Werror`. The file format and the arithmetic are in `docs/MODEL.md`.

## License

MIT, see `LICENSE`.
