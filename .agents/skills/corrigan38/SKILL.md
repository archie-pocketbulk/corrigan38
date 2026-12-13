---
name: corrigan38
description: Build a tiny offline language model, and optionally a speech-to-text model in front of it, that runs on an ESP32, with the corrigan38 CLI. Use when someone wants to train their own small on-device model from plain-language requirements (text or voice commands to JSON, or sorting messages into answers), try it, fix what it gets wrong, export C for a board, or benchmark it.
---

# corrigan38

corrigan38 turns a task described in plain words into a ternary transformer of about 0.1 to 2
million parameters. A planner model plans the data. A cheap teacher model writes and checks
thousands of training pairs. corrigan38 trains on them and exports plain C for an ESP32. A
speech model can be trained to hear the words the text model knows.

## Rules for the agent

- **Money.** `train`, `design`, `areas`, `generate`, `check`, `improve` and `listen` call paid
  models or GPUs. Before each one, tell the user the command, the `--max-cost` limit and where it
  trains, and wait for a yes. Always pass `--max-cost`. Each command prints what it spent.
- **Keys.** Never read, print, copy or write an API key. The user puts keys in `.env`. To check
  one, test only that it is set:
  `grep -q '^OPENROUTER_API_KEY=.' .env && echo set || echo missing`.
- **Resuming.** Every step writes files and skips finished work. After a crash, Ctrl-C or the
  spend limit, run the same command again. Raise the limit with a larger `--max-cost`.
- **Long runs.** Training takes minutes to hours. Run it in the background and read its output.
- **Hardware.** Ask before you flash a board. Before you copy into an existing Arduino sketch
  folder, back it up: `cp -R <sketch> <sketch>-backup-$(date +%Y%m%d)`.
- **Honesty.** `eval` checks the shape of answers and overstates quality about twofold. Read
  real outputs before you call a model good.

## 1. Set up

Work in a corrigan38 checkout, the folder whose `pyproject.toml` has `name = "corrigan38"`. If
there is none, clone it:

    git clone https://github.com/archie-pocketbulk/corrigan38.git
    cd corrigan38
    uv sync                    # add --extra modal for Modal training or for speech
    cp .env.example .env       # the user fills in the keys
    uv run corrigan38 --help

Keys in `.env`:

| Key | Needed for |
|---|---|
| `OPENROUTER_API_KEY` | the hosted planner and teacher (the default) |
| `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET` | `--modal` training, and always for `listen` |
| `RUNPOD_API_KEY` | `--runpod` training |
| `C38_TEACHER_BASE_URL`, `C38_TEACHER_MODEL` | your own OpenAI-compatible server instead |

## 2. Turn the requirements into task.yaml

`uv run corrigan38 train` with no project runs an interview in the terminal. That is for a
person. As an agent, ask the user what is missing, then write `models/<name>/task.yaml`
yourself:

1. What comes in: typed text or speech, and how long at most.
2. What goes out. `generate` writes text or JSON. `decide` answers fixed questions
   (`choice`, `yes_no`), with a probability for each option.
3. For JSON: one example output, and every allowed value of each key that comes from a fixed
   set. List them all, not only the ones the user named. Output with other values is rejected.
4. What to answer for input it cannot handle, such as chit-chat or an unsupported request.
5. A few real inputs the user cares about.
6. The board (ESP32 or ESP32-S3), whether it needs speech, the spend limit, and where to
   train: this computer, Modal or RunPod.

Start from `uv run corrigan38 new models/<name>` (add `--kind decide`), or copy
`examples/smart-home/task.yaml` or `examples/ticket-triage/task.yaml`. The fields:

    name: smart-home
    kind: generate                 # or decide
    description: |
      Plain words: the input, the exact output format, the rules, and the answer for
      unsupported input. Name the values to find in the text, such as DEVICE and ROOM.
    input_max: 120                 # characters
    output_max: 200                # generate only
    values:                        # generate with JSON: every allowed value of each key
      action: [on, off, open, close, set, increase, decrease]
    examples:
      - turn on the kitchen light
    teacher:                       # write every key, or the teacher has no address
      base_url: https://openrouter.ai/api/v1
      model: qwen/qwen4-35b-a3b
      api_key_env: OPENROUTER_API_KEY
      price: [0.024, 0.144]
      planner: session             # you plan (see step 3)
    check: true                    # the teacher re-checks every label

A `decide` task has `questions` instead of `values`:

    questions:
      - id: team
        type: choice               # or yes_no
        instructions: Which team should handle this message?
        options: [billing, technical, account, sales, other]
      - id: product
        type: entities             # optional: find values in the text
        instructions: Every product the message names.
        types: [PRODUCT]

Check the file offline, then show it to the user before any paid step:

    uv run python -c "from corrigan38 import project; project.load('models/<name>')"

## 3. Pick the models that teach

The teacher writes thousands of pairs, so keep it cheap: the default `qwen/qwen4-35b-a3b`
through OpenRouter costs cents per build. The planner makes only a few calls, but it shapes all
the data, so it should be a top model. Modal's free plan includes monthly credits, enough for
many trainings and for `listen`.

**Plan it yourself.** You are already a top model the user pays for, so do not make them pay
twice. Add `planner: session` under `teacher:` in `task.yaml`, and keep the other `teacher`
keys. Then a planning step stops with:

    the planner is your agent session: answer <project>/planner/<id>.md in <project>/planner/<id>.reply.md, then run the same command again

Read the prompt file. Write your answer to the reply file in exactly the format the prompt asks
for, usually one JSON object and nothing else. Then run the same command again. Answers are
kept, so each prompt is asked once. Expect this at `design`, at `areas` and at each `improve`
round. `fix` asks the planner while the user waits, so for `fix` use an OpenRouter planner.

Other choices:

- A hosted top model, such as one from Anthropic, OpenAI or Google: set `teacher.planner` in
  `task.yaml` to its OpenRouter id. Look the id up on openrouter.ai. Do not guess it.
  `C38_PLANNER_MODEL` in `.env` overrides `teacher.planner`.
- A different teacher: set `teacher.model`. A strong teacher costs far more, because it writes
  every pair.
- Your own server (vLLM, Ollama, llama.cpp, LM Studio): set `C38_TEACHER_BASE_URL` and
  `C38_TEACHER_MODEL` in `.env`. It plans too, unless `C38_PLANNER_MODEL` is set. Set
  `teacher.price` in `task.yaml` for a cost figure if the server reports none.

## 4. Build the text model

    uv run corrigan38 train models/<name> --max-cost 2 --local      # or --modal, or --runpod --max-min 60

This runs design, areas, generate (20,000 pairs, `--n` to change), check, prepare, train, eval
and improve. It ends with the accuracy and the spend. To look at or edit files in between, run
the steps one by one: `design`, `areas`, `generate --n 5000`, `check`, `prepare`, `train`,
`eval`. Read and edit `spec.json` after `design`.

## 5. Check it and improve it

    uv run corrigan38 run models/<name> "an input"
    uv run corrigan38 eval models/<name>

Try the user's own inputs and the hard cases: unsupported requests, numbers said as words, two
commands in one input. Show the user what you found.

- `uv run corrigan38 fix models/<name>` asks questions in the terminal. Ask the user to run it
  themselves: they paste the wrong inputs and say what the answers should be.
- Without the user, run `improve` with a note on what it gets wrong. It writes pairs for the
  misses and the weakest areas, then trains again:

      uv run corrigan38 improve models/<name> --note "it mixes up the fan and the heater" --max-cost 1

## 6. Add speech to text (optional)

Speech trains on a Modal GPU for up to 3 hours, so it needs `uv sync --extra modal` and the
Modal token.

    uv run corrigan38 listen models/<name> --max-cost 5
    uv run corrigan38 run models/<name> --wav clip.wav

- The speech model hears only words the text model knows. Numbers become digits ("volume fifty
  six" becomes `volume 56`). A word it does not know can be spelled with the NATO alphabet.
- To test the user's own voice, put 16-bit WAV files in `models/<name>/recordings/`, each with
  a `.txt` of the words, and run `listen` again. Recordings are only measured, never trained on.
- `uv run python -m corrigan38.speech_report models/<name>` reports offline, at no cost.

## 7. Run it on a board

    uv run corrigan38 export models/<name>
    cc -O2 models/<name>/export/pc.c -o pc -lm && echo "an input" | ./pc

`export/corrigan38/` is an Arduino sketch. Flash it with the Arduino IDE, or with
`arduino-cli`. Use the board `esp32:esp32:esp32s3` for an ESP32-S3, or
`esp32:esp32:esp32:PartitionScheme=huge_app` for a classic ESP32 with speech. In firmware,
`c38_answer(text, answer, size)` answers text and `c38_hear(&hearing, samples, count, text, max)`
hears a 16 kHz clip. `docs/MODEL.md` has the C interface and the memory limits. The board
answers from a recorded clip; live microphone capture is not wired up yet.

## 8. Benchmark the TV remote

For the `tv-remote-actions` project, `corrigan38.bench` times every stage and checks that C
hears and answers as Python does. The ESP32 run flashes the board, so ask first.

    uv run python -m corrigan38.bench mac models/tv-remote-actions
    uv run python -m corrigan38.bench esp32 models/tv-remote-actions --port <port>

Results go to `benchmarks/`. The README's Benchmarks section explains them.

## Report back

After each step, tell the user in a few lines: what ran, the accuracy, the spend against the
limit, what you saw it get wrong, and the next command you propose.
