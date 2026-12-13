# corrigan38

Describe a task in plain words and get a tiny model that runs offline on an ESP32.

> **Work in progress.** corrigan38 is an experiment. It is not perfect, and it may turn out to
> be useless for what you need. If you find a use for it, go for it.

**[Try the voice remote](https://archie-pocketbulk.github.io/corrigan38/)**.
Speech to text and a tiny command language model run locally in your browser.
The models and lookup tables take 804.3 KB. The first microphone tap also downloads
the browser runtime. Your audio stays on your device.

Edit `docs/demo.html`, `docs/style.css`, `docs/wave.js` and `docs/app.js` directly.
GitHub Pages serves `docs/`. To try the demo locally, run the following command
and open [demo.html](http://127.0.0.1:8042/demo.html).

    python3 -m http.server 8042 --bind 127.0.0.1 --directory docs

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

## Use it with an agent

`.agents/skills/corrigan38/SKILL.md` is a skill in the open Agent Skills format. It teaches a
coding agent to run corrigan38 for you. The agent asks about your requirements, writes
`task.yaml`, picks the teacher, then builds, checks and improves the model. It can add speech
to text and export C for the board. It asks before every paid step and every flash, and it
never reads your keys.

Open your agent in this folder and say what you want, for example "build a model that turns
coffee orders into JSON, with speech". The agent can also do the planning itself, so you do not
pay for a second top model (see "Pick a teacher").

- Claude Code finds the skill through `.claude/skills/corrigan38`, a link to the same folder.
- Codex and Gemini CLI find it in `.agents/skills/`.

To use it from any folder, link it into your own skills:

    mkdir -p ~/.claude/skills ~/.agents/skills
    ln -s "$PWD/.agents/skills/corrigan38" ~/.claude/skills/corrigan38    # Claude Code
    ln -s "$PWD/.agents/skills/corrigan38" ~/.agents/skills/corrigan38    # Codex and Gemini CLI

To teach with Claude, GPT or Gemini models instead of the defaults, see "Pick a teacher" below.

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

**Pay as little as you can.**

- Modal's free plan includes monthly credits. They cover many trainings of a model this size,
  and `listen`.
- The teacher writes thousands of pairs, so keep it cheap. Qwen through OpenRouter, the
  default, costs cents per build.
- The planner makes only a few calls, but it should be a top model. If you already pay for an
  agent such as Claude Code, Codex or Gemini CLI, let that session plan, so you do not pay
  twice: add `planner: session` under `teacher:` in `task.yaml`. Otherwise name a top model
  from OpenRouter there.

**Your agent as the planner.** With `planner: session`, each planning call writes its prompt to
`planner/<id>.md` in the project, and the command stops. The agent writes its answer to
`planner/<id>.reply.md` and runs the same command again. Answers are kept, so each prompt is
asked only once. A build stops this way at `design`, at `areas` and at each `improve` round.
`fix` is the exception: there the planner answers your fail cases while you wait, so use an
OpenRouter planner for it.

**OpenRouter.** Put your key in `.env` as `OPENROUTER_API_KEY`. Check that the model id in
`task.yaml` matches the one on openrouter.ai. Any OpenRouter model can teach or plan, including
Claude, GPT and Gemini models: put its id in `teacher.model` or `teacher.planner`. A strong
teacher costs far more, because it writes every pair.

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

## Speech to text

`listen` puts a speech model in front of the text model. You speak, it writes the words, and the
text model answers them. The model hears phonemes, the sounds of speech. A search then keeps only
the words the text model knows, in the orders its inputs use them. Speech recognition runs on
your computer, and the C export runs it on a board from a recorded clip. Live microphone
capture on the board is not wired up yet.

    uv sync --extra modal                     # and a Modal token in .env, as above
    uv run corrigan38 listen models/smart-home
    uv run corrigan38 run models/smart-home --wav clip.wav

- Piper, a text-to-speech program, reads about 60,000 lines on Modal (each training input 2 to
  13 times), in six voices with about 1,070 speakers, men and women: American, British and
  Irish, Scottish, Canadian, Indian, and English as a second language. Piper never goes on the
  board.
- Real people teach it too. From the Multilingual Spoken Words Corpus it takes up to 100
  recordings of each word the text model knows, cut from Common Voice volunteers on their own
  microphones. From LibriTTS it takes about 18,000 short sentences read by 247 people. Both are
  CC BY 4.0. All the audio stays in a Modal Volume.
- About 1,070 more MSWC words, said by people MSWC never trained on, are kept out of training.
  About 500 of them pick the best model while it trains. The rest give the final score. No
  speaker is in both.
- The model trains on a Modal GPU, for up to 3 hours. Each batch adds fresh noise, room echo,
  volume, a random microphone tone and up to a second of silence before and after. Whenever it
  finds a better model, at most every 10 minutes, it writes `speech/model.bin`, so you can try
  each one while it trains on.
- `--max-cost` defaults to $1. The trainer subprocess gets the smaller of the remaining
  estimated spend and `--max-min` (default 180 for training, up to 30 for scoring alone).
  Startup, synthesis, fetching and provider billing can differ from estimates. A timeout
  during scoring preserves completed training. Recheck the budget before resuming.
- To search for a word it does not know, spell it with the NATO alphabet: "search bravo alpha
  tango" becomes `search bat`.
- Inputs with a word the text model does not know, such as a typo or a rare name, are left out.
  The model writes lower-case words with no punctuation.
- Numbers are heard as words and handed to the text model as digits: "volume fifty six" becomes
  `volume 56`. Any whole number up to 999,999 works, even one the data never had.

`export` puts the speech model in `speech.zip` with the Python that hears with it, which a web
page can run with Pyodide, as the demo's Speak button does. The demo's "save" link under each
spoken message downloads it as a WAV file for `recordings/`.

`listen` prints the share of words it gets wrong on held-out inputs, read by speakers it never
heard, in all and for each voice, and how often the text model gives the same answer as for the typed input. It also
prints the share of the real held-out words it hears right. Those voices are synthetic, so the
real test is your own voice. Put 16-bit WAV files in
`models/smart-home/recordings/`, each with a `.txt` of the same name that holds the words, and
run `listen` again. Recordings are only measured, never trained on. Run `listen` after new data
and it only speaks and trains what changed.

### Inspect a speech run offline

    uv run python -m corrigan38.speech_report models/tv-remote-actions

For a side-by-side comparison, add `--baseline PATH` and optionally `--candidate PATH`.
Each directory needs `model.bin` and `lexicon.json`. Both use the current decoder and the
same text run. Use `--text-run 3` to select a run. The report prints local transcripts,
original PCM samples at the rails and typed versus heard actions. Agreement can include two
wrong answers. Add `--gate 183 184 568` to check a two percentage point margin on supplied
correct counts and a common total. Use matching splits and decoder settings. Nothing uploads,
trains or publishes. To replay an existing sweep cache, use `--cache file.npz` with the
matching `file.json` labels and `--split real_val`, `real_test` or `val`. Cached replay
excludes the audio front end. On the TV project, add `--split val --text-run 4` to score
the complete action arrays against `data/heldout.jsonl`. The report separates correct
actions, misses and wrong nonempty answers. False triggers are the subset of wrong answers
on samples that should have produced no action. See [the measurements](FINDINGS_LOG.md).

Training logs in `speech/train_log.jsonl` give loading time, batch size, average milliseconds
per step excluding validation, clips/s, cumulative validation time, best step on `real_val`
and stop reason. Final held-out scoring prints its own duration. Scores include the MSWC
test count, empty and split outputs, and NATO subset. A paid `listen` run re-scores missing,
legacy or mismatched `heard.json` files. Check the budget before running it.

For the `tv-remote-actions` task, short absolute volume requests accept 0 through 100,
including spoken forms. “Up a bit” and “down a bit” mean one volume step. Short incomplete
phrases such as “turn it it” return `[]`. A single alphabetic search term like “search bat”
is copied directly, including a term produced by NATO spelling. An isolated NATO letter or
unknown word returns `[]`. Say “switch to HDMI two” with an explicit port or use a single
direction such as “left” for one navigation step. Short speech with weak or competing
evidence may return no words. The Python and C routers also reject some generated actions
without supporting words, including guesses at power-off, recording and volume changes.
These checks assume the compact JSON format. Validate the full action list and review
the recording report before enabling IR output.

### Try smaller models offline

For an untagged text generator, start in a fresh directory. Keep the checkpoint and the
tokenizer together. The first command preserves training answer pieces and remaps the
input vocabulary. It reports how many examples no longer fit the context. **Fine-tune
before testing.** Pruning alone lost accuracy in the TV experiment.

    uv run python -m corrigan38.compact models/tv-remote-actions --run 4 --pieces 1100 --out trial
    uv run python -m corrigan38.train --data trial/train.json --init trial/init.pt --out trial \
        --batch 64 --steps 3000 --lr 0.00025 --seed 38 --eval-every 150 --patience 1050 --max-min 4

For speech, use a matching floating-point checkpoint and a local cache of the actual
`.npz` files. The part manifests alone are insufficient. The optional second pass
changes the duration of some training examples. Both use only training and real validation
data and keep the starting checkpoint if validation never improves.

    uv run python -m corrigan38.adapt --data speech/data.json --parts /path/to/cache \
        --init speech/ckpt.pt --out first --max-min 13
    uv run python -m corrigan38.adapt --data speech/data.json --parts /path/to/cache \
        --init first/ckpt.pt --out second --stretch --max-min 13

These are local commands. The time limits cover the training loop. Allow extra time for
loading and validation. Use the original speech lexicon with both outputs and compare
the exported weights on separate recordings before selecting a model.

### Collect casual TV commands

Open [the recorder](examples/tv-remote/record.html) in a browser. If microphone access
is unavailable from a file, serve just that directory on localhost.

    python3 -m http.server 8039 --bind 127.0.0.1 --directory examples/tv-remote

Visit [the recorder on localhost](http://127.0.0.1:8039/record.html). The 15 short
prompts cover normal distance, relaxed speech and background sound. Review each take.
Repeat a prompt if you changed its words. Download the session before closing the tab.
It contains mono WAVs, transcripts and expected command arrays. Nothing is uploaded.

The default is **Test only**. Keep a separate speaker or recording session out of
training. Compare two models with the same ZIP by running this once per project.

    uv run python -m corrigan38.field path/to/project remote-test-xxxxxxxx.zip

To collect separate training clips, choose **Training** before starting a new session.
Pass `--session remote-train-xxxxxxxx.zip` to the local `corrigan38.adapt` command above.
It uses `lexicon.json` next to the speech data and reports the number of added examples.
Test ZIPs are refused. The recognizer learns the words spoken, including incomplete
commands that the text router should reject. Keep private recordings out of version control.

To train against recorded room sound, add `--background room.wav` for each background-only
16-bit PCM WAV you have permission to use. Supply at least six seconds per file for the TV
model. The trainer mixes the sounds into 30% of batches, with occasional high-frequency
attenuation. Reserve different background recordings for evaluation. This changes training
only and adds no audio assets to the board.

## Run it on an ESP32

`export` writes `export/` in the project:

- `corrigan38/` is an Arduino sketch folder: `corrigan38.ino`, the model in `model.h`, the
  vocabulary in `vocab.h` and the runtime headers.
- `pc.c` runs the same code on your computer.
- `README.md` lists the flash and RAM the model needs.
- With speech, `speech.bin` and `lexicon.bin` are separate firmware assets, and the sketch
  folder has them in `speech.h`. `c38_hear(&hearing, samples, count, text, max)` from
  `c38_hear.h` turns a 16 kHz clip into the words for the text model. The sketch itself
  runs the text model only. See [the C interfaces and memory limits](docs/MODEL.md).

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

## Benchmarks

`corrigan38.bench` times speech to text and command routing for the TV remote. It also checks
that the C code hears and answers each clip as the Python does.

### Back up your own sketch first

The benchmark builds in `models/tv-remote-actions/bench/`. It never writes to your Arduino
sketchbook. But if you keep a sketch of your own, such as `~/Documents/Arduino/tv-remote-oled`
with its own `speech.h`, copy it before you export or copy anything into it:

    cp -R ~/Documents/Arduino/tv-remote-oled ~/Documents/Arduino/tv-remote-oled-backup-$(date +%Y%m%d)

### On your Mac

    uv run python -m corrigan38.bench mac models/tv-remote-actions
    uv run pytest -q --bench

The first command exports the project, compiles `corrigan38/runtime/bench.c` and runs Python
and C on the same 30 clips and 8 typed samples. The clips are 11 phrases said by the macOS
voice, the 17 recordings in `recordings/`, and "mute the tv" padded with silence to the
longest clip the board hears and to 10 ms more. The second command runs the same benchmark as a
test. It fails if C and Python hear or answer any clip differently.

### On the ESP32

This needs an ESP32 with an SSD1306 OLED on SDA 5 and SCL 4, such as the HW-724 board.

1. Install the tools once:

       brew install arduino-cli
       arduino-cli core install esp32:esp32
       arduino-cli lib install "Adafruit SSD1306"

2. Plug in the board and find its port with `arduino-cli board list`.
3. Run the benchmark:

       uv run python -m corrigan38.bench esp32 models/tv-remote-actions --port /dev/cu.usbserial-0001

It builds `examples/tv-remote/board.ino` for `esp32:esp32:esp32:PartitionScheme=huge_app`
with 12 clips, flashes it, sends `bench` over serial and reads the results. This replaces the
firmware on the board. To go back to your own sketch, upload it again from the Arduino IDE.

### Use the board

After the benchmark the board keeps running the demo, and the screen shows what to press:

- Click BOOT: the text model answers the next typed sample.
- Hold BOOT for 0.6 s, or double-click it: the board hears the next recorded clip.
- The screen shows the words, the time they took and the action.
- In the Serial Monitor (115200 baud, "Newline"), type a command, or `bench` to time everything.

### Read and compare the results

Each run writes to `benchmarks/`: `summary.md`, and a `.md`, `.json` and `.csv` for each of
`python`, `mac-c` and `esp32`. Each file records the commit and whether you had changes. To see
what a change does, run the benchmark before and after it and compare the files with `git diff`.

- The front end is timed alone. `c38_hear` runs it twice, once to level the clip and once to
  hear it, so the speech model and search take the hearing time less two front-end passes.
- Tokens per second count only the answers the text model writes. Some commands, such as
  "volume 56", are answered by a rule, with no tokens.
- The heap on the board is measured after each clip, and before and after the whole run.
  The lowest free heap covers the time in between.

### Baseline

Measured on 13 December 2026 at commit 2b44a3b with the changes that added the benchmark. The
models are `models/tv-remote-actions`, text run 4. The Mac has an Apple M4. The board
is an ESP32-D0WD-V3 at 240 MHz. Times are the mean per clip.

| Measure | Python, Mac | C, Mac | C, ESP32 |
|---|---:|---:|---:|
| Clips (seconds of audio) | 30 (54.3) | 30 (54.3) | 12 (21.7) |
| Front end, one pass | 0.5 ms | 0.4 ms | 124 ms |
| Speech model and search | 27.9 ms | 7.1 ms | 3,742 ms |
| Text routing | 3.2 ms | 1.4 ms | 935 ms |
| End to end | 31.6 ms | 9.4 ms | 4,925 ms |
| Time / audio (real-time factor) | 0.02 | 0.01 | 2.99 |
| Typed sample | 6.0 ms | 2.1 ms | 1,237 ms |
| Text model tokens/s | — | 7,633 | 13.6 |
| Transcript same as Python | — | 28/28 | 11/11 |
| Action same as Python | — | 28/28 | 11/11 |
| Too long to hear | 0 | 2 | 1 |
| Word error rate | 0.54 | 0.57 | 0.20 |
| Action same as the typed words | 14/30 | 13/30 | 10/12 |
| No action, where one was wanted | 12 | 13 | 2 |
| Wrong action | 4 | 4 | 0 |

| Memory on the ESP32 | Bytes |
|---|---:|
| Flash used, of 3,145,728 for the app | 1,992,017 |
| Static RAM | 120,064 |
| Shared workspace, `C38_WORKSPACE_BYTES` | 92,000 |
| Text model needs | 72,348 |
| Whole speech model needs | 133,360 |
| Search and front end, on the heap | 46,144 |
| Free heap before and after the run | 114,508 and 114,516 |
| Lowest free heap during the run | 85,728 |
| Largest free block after the run | 65,524 |

The 92,000-byte workspace holds 96 of the speech model's 144 steps. So C hears clips up to
3.54 s, where the whole workspace would hear 5.46 s. Python always uses the whole model.
`arduino-cli` reports 327,680 bytes for static RAM, but a classic ESP32 with Bluetooth has
only about 124 KB for static data. That is why the workspace is not 133,360 bytes.

### Known edge cases

- "open netflix" and "pause" in the macOS voice are heard as nothing, so no action is taken.
- "channel one hundred and five" is heard right, as "channel 105". The text model gives `[]`
  for it, even when it is typed.
- "skip forward" is heard right and gives `skip_forward` with a count of 3, as the typed words do.
- On the Mac only: "turn off the tv" is heard as "toggle the tv" and toggles the power. "go to
  settings" is heard as "go to sense" and switches the input. "search bravo alpha tango"
  searches for "ben" when no action was wanted.
- Near the cap, "mute the tv" padded to 3.555 s is heard. 10 ms more returns −1 and no action.
  The 3.66 s recording "Thank you." is too long for C. Python hears it.
- Most casual recordings, such as "It's too loud.", are heard as nothing, so no action is taken.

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
      speech/              the speech model, its words and phonemes, its eval
      recordings/          your own WAV files and their words, to test speech
      export/              C code for the board

Keys stay in `.env` or your environment. corrigan38 never writes them to a project or an export.

## Develop

    uv run pytest -q
    uv run ruff check . && uv run ruff format --check .

The tests run offline with a fake teacher and compile the C runtime with
`cc -std=c99 -Wall -Wextra -Werror`. The file format and the arithmetic are in `docs/MODEL.md`.

## License

MIT, see `LICENSE`.

For the 300-take study, start at [round 1](http://127.0.0.1:8039/record.html#1).
Save each ten-take ZIP separately. Continue through round 30 at your own pace.
Each condition has four training rounds and a fifth reserved for testing with
different phrases. Keep the microphone and button timing close to actual use.
Speak naturally, including quiet endings, and redo takes if the transcript is wrong.
Evaluate the original and adapted projects on the same six test ZIPs.

    uv run python -m corrigan38.field path/to/project remote-test-*.zip

Repeat `--session` once per training ZIP for local adaptation. Never use the
test results for checkpoint selection. The original 15-prompt session remains
available without a round number.
