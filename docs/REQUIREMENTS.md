# corrigan38 requirements

Extracted from the `microLlm` prototype (root email LLM, `forge/`, `esp-builder/`), which proved the ideas but grew three copies of everything. This file is the scope for the clean rewrite. MUST is v1, SHOULD is v1 if it stays small, WON'T is out.

## Goal

Describe a task in plain words, get a tiny model that runs offline on an ESP32. A large open model (the teacher) writes and checks the training data, a GPU trains a 1.58-bit (ternary) transformer, and the repo exports plain C for the board.

Two kinds of model, one architecture:

| Kind | In | Out | Example |
|---|---|---|---|
| `generate` (micro LLM) | short text | short text or JSON | "turn off the kitchen light at 10pm" -> `{"actions":[...]}` |
| `decide` (micro-Jev) | short text plus a question id | a typed answer with probabilities, one forward pass, no sampling | support message + `team` -> `billing 0.91, technical 0.06, ...`; + `urgent` -> `yes 0.97` |

`decide` copies the idea of TypeSafe's Jev decision model at ESP32 size: a fixed set of typed questions (`yes_no` or `choice`) asked about one input, each answered with probabilities. One model answers every question of a task. Jev itself is never called; the teacher LLM labels the data.

## Users

Developers with: an OpenRouter key or a self-hosted OpenAI-compatible server; a GPU of their own or a RunPod key; an ESP32 board and the Arduino IDE or ESP-IDF.

## Pipeline

A project is a folder. Each stage reads files, writes files, can be rerun alone, and resumes where it stopped.

```
corrigan38 new my-task                 # my-task/task.yaml from a template
corrigan38 design my-task              # teacher writes spec.json: briefs, valid outputs, rules, edge cases (user may edit)
corrigan38 generate my-task --n 5000   # teacher writes data/pairs.jsonl, every pair filtered
corrigan38 check my-task               # judge scores each label, low scores dropped (optional)
corrigan38 prepare my-task             # placeholders, tokenizer, split, model size -> data/train.json
corrigan38 train my-task [--runpod]    # -> runs/<n>/model.bin
corrigan38 eval my-task                # held-out accuracy and the misses
corrigan38 improve my-task             # misses -> targeted data -> train again (SHOULD)
corrigan38 export my-task              # -> export/: C headers, Arduino sketch, PC test program
corrigan38 run my-task "some input"    # try the model on the PC
```

### task.yaml

```yaml
name: smart-home
kind: generate            # or decide
description: |
  Turn each message into JSON: {"actions":[{"target":"...","action":"...","value":"..."}]} ...
questions:                # decide only
  - id: team
    type: choice
    instructions: Which team should handle this message?
    options: [billing, technical, account, sales, other]
  - id: urgent
    type: yes_no
    instructions: Is this an outage, lost money, a security problem or an angry customer?
input_max: 160            # characters
output_max: 200           # generate only
teacher:
  base_url: https://openrouter.ai/api/v1      # or http://localhost:8000/v1 (vLLM, Ollama, llama.cpp, LM Studio)
  model: qwen/qwen4-35b-a3b                   # verify the id; self-hosted: Qwen/Qwen4-35B-A3B
  api_key_env: OPENROUTER_API_KEY
check: true               # teacher re-checks each label
```

## Requirements

### Guided CLI

The stage commands stay for power users. A new user needs only two commands.

`corrigan38 train` (no project) is an interview, then the whole pipeline:

```
$ corrigan38 train
What would you like to build?
> a coffee ordering model: people say what coffee they want, it returns a standard format
Should it answer with JSON, plain text, or a decision (yes/no or one of a few labels)?
> json
Paste an example of the JSON you want (empty line to finish), or press enter and the teacher will propose one:
> {"drinks":[{"size":"medium","drink":"latte","milk":"oat","shots":1}]}
A few questions so the data is right (press enter to let the teacher decide):
  1. Which drinks should it know? ...
  2. What should it return for something that is not an order? ...
Any example inputs you care about? (empty line to finish)
> two large flat whites one with oat
Here is the task: ... (the drafted task.yaml)
Spend limit in dollars [2]:
Train on this computer or RunPod? [local]:
OK, let's get going. This could take a moment.
```

- MUST ask: what to build; the answer format (JSON, plain text or decision); a JSON example if JSON, or the labels if decision; then up to 4 follow-up questions that the teacher writes to fill gaps (allowed values, defaults, what unsupported input returns); then optional example inputs. Every question can be skipped.
- MUST have the teacher draft `task.yaml` from the answers, show it, and ask the user to confirm it, change it in words, or quit. It is saved to `models/<name>/`.
- MUST check that the keys it needs are set before asking anything, and say which line of `.env` to fill.
- MUST then run every stage without further questions: design, areas, generate, check, prepare, train, eval, and one improve round when accuracy is below 95%. It splits the spend limit across the stages and never exceeds it.
- MUST add an `areas` stage (gap analysis before training, ported from the prototype's `holes.ts`). The teacher lists 15-20 test areas for the task. About 10 probe pairs are written per area and kept out of training. `eval` reports accuracy per area, and `improve` targets the weakest areas.
- MUST show one live progress panel that redraws in place: the stage (for example "3/8 generate"), pairs accepted out of the target and the number rejected, teacher calls, cost so far against the limit, elapsed time, the training step, loss and best validation loss, and at the end the accuracy per area. When stdout is not a terminal, it prints plain lines.
- MUST end with a summary and the next commands (`run`, `fix`, `export`).
- MUST let `corrigan38 train <project>` continue an interrupted build from where it stopped, with the same panel. Finished stages are skipped.

`corrigan38 fix <project>` collects fail cases after the model is built:

- MUST take inputs the user pastes, one per line. The planner answers each, and the user sees the model's answer beside it. Inputs the model already gets right are skipped. The user accepts the list, or changes an answer by number by typing it or saying in words what is wrong (the planner turns the words into an answer they confirm). An answer that needs a value outside `values` is offered for adding to `task.yaml`. Accepted cases are appended to `data/fails.jsonl`.
- MUST then offer to improve now. The teacher re-checks the training pairs most like each case against the confirmed answers (prepare drops those it rejects). The planner names the gaps in the data that the cases show; each gap becomes a new test area with probes, and the teacher writes 300 varied pairs per gap and rephrasings of each case. The model retrains from the best weights, is evaluated, and the best round is kept, all with the same panel.
- MUST keep fail cases as a permanent regression set that `eval` always reports, and never train on them directly.

### Teacher

- MUST talk to any OpenAI-compatible `/chat/completions` endpoint: base URL, model, key from an env var. Default teacher is Qwen4-35B-A3B (Apache-2.0, open weights since 2026-12-04, 3B active parameters, so one GPU can self-host it).
- MUST NOT call Jev or any other paid decision API. The teacher writes, labels and checks all data.
- MUST send the few planning calls (drafting the task, follow-up questions, design, test areas, improve diagnosis, gaps and fail-case answers) to a stronger planner model with reasoning on; default Gemini 4 Neon on OpenRouter, set by `teacher.planner` or `C38_PLANNER_MODEL`. Bulk calls (generate, check, probes, rephrasings, re-checks) stay on the teacher. With a self-hosted teacher and no planner named, the teacher plans.
- MUST let `check` ask the teacher, in batches, whether each label is right, and drop the pairs it rejects (writers make labelling mistakes that format checks miss).
- SHOULD, for `decide` tasks, label each input several times (`--votes k`) and store the vote shares as soft labels, so the model learns uncertainty, not only the top answer.
- MUST run requests concurrently (configurable, default 16), retry 429 and 5xx with backoff, and stop at once on 401, 402 or 403 with a clear message.
- MUST count tokens and cost per stage, print them, and stop at `--max-cost`.
- MUST read keys from env vars or a `.env` file only, and ship a `.env.example` listing every variable (`OPENROUTER_API_KEY`, `RUNPOD_API_KEY`, the self-host base URL and model, and `C38_PLANNER_MODEL`) with a one-line note each. Keys never go into project files, logs or exports.

### Data

Lessons from the prototype, kept as rules:

- MUST let the teacher design the generator from `task.yaml`: 8-14 writer briefs, 8-14 valid outputs that use every JSON key, categories with weights, input styles, edge cases, output rules, banned regexes. The user may edit `spec.json` before generating.
- MUST filter every pair: length limits, exact duplicates, near duplicates (same sentence with only values swapped, a few per shape), banned regexes, output parses as JSON when the valid outputs are JSON, JSON keys only from the valid outputs, values of keys listed in `task.yaml` `values` only from their lists, `decide` answers present for every question and only from its options.
- MUST have the drafted task list, in `values`, every allowed value of each JSON key with a fixed set, covering everything real users of that kind of product ask for, not only the interview's examples (the prototype's TV remote got 7 intents and labelled 40% of its data "unknown").
- MUST spread generation over the allowed values: most batches aim at one value and are shown inputs that already have it, to write differently worded ones. Default 20,000 pairs.
- MUST show writers a sample of already accepted inputs so parallel calls stop writing the same message (31k of 78k were duplicates without this).
- MUST give rare situations (questions, negation, corrections, missing parts, unsupported, off topic, typos, one-word inputs) a small fixed share (about 3% each) and ordinary inputs most of the data. Steering by ratio made the prototype call ordinary requests unsupported.
- MUST generate concrete values (numbers, times, names) in code where possible, not from prompt examples: examples leak ("kayak" ended up in 2% of emails).
- MUST add typo, capitalisation, filler-word and punctuation noise to inputs in code during `prepare`. It is free and typos were the top failure.
- MUST append to `pairs.jsonl` as batches arrive, so a crash or `--max-cost` stop loses nothing and the next run continues.

### Placeholders, tokenizer, size

- MUST keep the placeholder marker scheme in `docs/MODEL.md` (`<NAME_1>` numbering, same value reuses its marker, fill afterwards), but find the values with the learned entity layer below instead of dictionary matching.

### Entity layer (learned, on the board)

The prototype found entities with hand-written rules (an email name parser, dictionary lists). Instead, the same model learns to tag them, so "Hi john" becomes "Hi <NAME_1>" for any name, chosen by the task.

- MUST let `design` have the teacher propose the entity types for the task (for example NAME, TIME and AMOUNT for emails, or DEVICE and ROOM for smart home), each with a one-line description. The user may edit them in `spec.json`.
- MUST have writers return each pair's entities as `[{"text": "john", "type": "NAME"}]`. Code finds each text in the input, then swaps the values for markers in the input and output. If a listed text is not in the input, the pair is dropped.
- MUST train tagging in the same model, as a micro-Jev question type `entities`. A tag row is `[bos, <tag>, sep, input, sep, input]`. The input is given twice so the second copy sees the whole sentence, which a causal model otherwise cannot. At each token of the second copy, the target is a BIO tag token (`<O>`, `<B:NAME>`, `<I:NAME>`, ...). The loss is on those positions only, and words spelled as bytes are tagged per byte.
- MUST mix tag rows into training for every task that has entity types: `generate` tasks with placeholders, and `decide` tasks that list an `entities` question (for example `product` in ticket triage).
- MUST provide `c38_entities(&m, text, spans, max)` in C. It runs the tag pass and scores only the tag rows of the tied output layer, which costs less than a generated token. It merges B/I runs into spans. The existing marker and fill code then builds the slotted input, `c38_generate` runs, and the values go back in. No extra weights are needed; the extra cost is one prefill of twice the input length.
- MUST report entity precision and recall in `eval`, and must have a parity test proving that Python and C give the same spans.
- MUST keep the `wb1` tokenizer: specials 0-4, 256 byte ids, then whole-word pieces.
- MUST size the model from the data: context from the 97th-percentile example length, about `150k + tokens/3` parameters (x1.5 for JSON), between 100k and 2M, grouped-query attention and an int8 KV cache, and it must fit an ESP32-S3 without PSRAM.

### Training

- MUST be one standalone file (`train.py`, torch and numpy only) that runs on CPU, any CUDA GPU or a pod. It supports `--init` to continue from earlier weights, `--max-min` as a time cap, keeps the best checkpoint by validation loss, stops early after `--patience` steps (default 1500) with no better validation loss, and logs progress as JSON lines.
- MUST train `decide` models with one row per (input, question): the prompt is a question token plus the input, the loss is on the answer token only, and it uses soft-label cross-entropy when vote shares exist. Each question and each option is one vocabulary token.
- MUST run locally by default, on CUDA, Apple GPUs (MPS) or the CPU. `--runpod` creates one pod on a cheap 16-24 GB card, uploads the trainer and data, streams the log, downloads `model.bin`, and always deletes the pod (try/finally plus the time cap); a pod that does not start within 5 minutes, or whose trainer reports the CPU, is replaced by another GPU type, up to 3 pods.
- SHOULD offer `--modal` (optional extra `modal`, tokens in `.env`): one L4 container runs the trainer, streams its log back line by line, and returns the results; the time cap comes from the spend left. `--local`, `--runpod` and `--modal` set where a build trains, kept in `build.json`; `fix` trains in the same place.
- MUST keep the tests away from real keys: they run in a temporary folder without the key variables.
- MUST include a self-test: exporter output equals an independent numpy forward pass.

### Model and runtime

- MUST keep the architecture and arithmetic in `docs/MODEL.md`: ternary `{-1,0,+1}` matrices packed 4 per byte, int8 activations, int8 embedding tied to the output, RMSNorm, RoPE, SwiGLU, GQA, int8 KV cache. Rename the file magic and every C prefix to corrigan38 names (`c38_`), update `docs/MODEL.md` to match, and keep the byte layout.
- MUST ship the C runtime as C99 headers (`c38_infer.h`, `c38_tok.h`, `c38_slots.h`): no malloc, no file I/O, one static workspace with a compile-time size macro, weights read from flash in place.
- MUST provide `c38_generate` (greedy or top-k) and `c38_decide` (given a question and the input, softmax over that question's option tokens at the first output position, so each answer costs one pass). The export has a generated table of questions, types and options, so firmware can call `c38_decide(&m, "urgent", text, probs)`.
- MUST target ESP32 and ESP32-S3. The ESP32-C3 has no FPU: it must work, and the README must say it is several times slower.

### Export

- MUST write `export/` with `model.h` (aligned const array), `vocab.h`, `slots.h` when used, the runtime headers, an Arduino sketch that reads a line from Serial and prints the answer and tokens per second, a `pc.c` that runs the same code on a desktop, and a short README with flash and RAM sizes.

### Quality and verification

- MUST test offline, without keys, in under 2 minutes on a laptop CPU: tokenizer, slots, filters, sizing, a fake-teacher end-to-end run with a tiny CPU training run, and export.
- MUST prove that PyTorch, the numpy reference and the C runtime agree (same greedy output, logits within tolerance). The C is compiled on the host in the tests.
- MUST prove the Python and C tokenizer and slots agree on a fixed corpus.
- SHOULD have `improve`: evaluate, send misses and an optional user note to the teacher, generate targeted pairs, retrain from the weights, keep the best round.
- SHOULD report "clean" metrics with the caveat the prototype found: surface checks overstate quality about twofold, so read a sample by hand or with the judge.

### Examples

- MUST ship `examples/smart-home` (`generate`, JSON output, placeholders) and `examples/ticket-triage` (`decide`, with the `team` choice and `urgent` yes/no questions shown above).

## Won't (dropped from the prototype)

Calls to Jev or any decision API, browser apps (SvelteKit `forge/`, `esp-builder/`), in-browser training (TF.js) and WebLLM, the WASM, AVX2 and relaxed-SIMD email engine with its web demo and profiler, Cloudflare functions and the leaderboard, the experts, router and field-extractor pipelines, the learned splitter and schedule parser, adapters, ORPO, the Enron/spaCy path, the notebook-to-script sync, ESP32 speed estimates (the sketch prints the real figure), `explore/`, `gemini/` and `.backup_before_quality_pass/`.

The email writer becomes possible as a `generate` task, but its hand-tuned name parser is not ported.

## Reference in the prototype (read for logic, do not copy the style)

| Topic | Files in `/Users/archie/code/microLlm` |
|---|---|
| Model spec | `esp-builder/docs/MODEL.md` |
| Trainer, exporter, numpy reference | `esp-builder/agent/forge_train.py` |
| C runtime | `esp-builder/runtime/forge_infer.h`, `forge_tok.h`, `forge_slots.h` |
| Tokenizer, slots | `esp-builder/src/lib/core/tokenizer.ts`, `slots.ts`, `spec.ts` |
| Sizing | `esp-builder/src/lib/builder/size.ts`, `src/lib/core/spec.ts` |
| Prompts, generation loop, filters | `esp-builder/src/lib/gen/prompts.ts`, `generator.ts`, `shape.ts`, `behaviours.ts`, `parse.ts` |
| Typed-question idea (not the API calls) | `esp-builder/src/lib/llm/jev.ts` |
| Improve loop | `esp-builder/src/lib/builder/holes.ts`, `gen/generator.ts` (`planFix`) |
| Export bundle, Arduino sketch | `esp-builder/src/lib/export/files.ts`, `cvocab.ts`, `cslots.ts` |
| RunPod | `scripts/train/runpod_train.py` (pod + ssh), `esp-builder/agent/pod_server.py` |
| Example tasks | `esp-builder/src/lib/examples.ts` |
| Data lessons | `README.md` (v2-v5 and quality audit sections), `esp-builder/README.md` |
