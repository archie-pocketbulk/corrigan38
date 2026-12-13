# TV remote capacity and training duration, 13 December 2026

**Keep the 312,516-byte speech model and 364,088-byte text router for now.**
A 4.29 MB speech model recovered 14 positive commands over the matched small
model out of 738, at about 14 times the median host speech compute time.
The 20k and 40k small checkpoints beat every larger model on this short suite
but introduced more false triggers and a wrong action on the 17 clips.
There is no demonstrated minimum size for reliable use here. No weights promoted.
The practical next experiment is better in-domain audio and explicit rejection
of noncommands. This is an engineering comparison, with no claim of novelty.

[Interactive comparison](CAPACITY.html) · [Machine-readable per-condition results](CAPACITY_BENCHMARK.csv) include
weight hashes, timing and separate positive, negative and error counts.
Local scripts, checkpoints and detailed outputs below are in
`models/tv-remote-actions/experiments/ptt-03`. The experiments folder is
git-ignored. Each evaluation record is in `tiers/<id>/*-rows.json`.
No personal audio was uploaded. Source recordings and frozen features stay local.

### Positive commands, C speech and C router

Each condition has 246 positives and 60 negative examples. Correct requires the
entire ordered action array including numbers. Wrong below excludes false triggers.
The 738 positives and 180 negatives repeat phrases and audio across conditions.

| Speech | Clean | Music | Kitchen | Correct /738 | Miss | Wrong on positives | False /180 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous 313 KB |216|134|100|450 (61.0%)|186|102|9|
| Matched 313 KB |214|137|100|451 (61.1%)|184|103|9|
| Tier 1, 534 KB |215|133|94|442 (59.9%)|194|102|11|
| Tier 2, 1.20 MB |216|135|106|457 (61.9%)|177|104|8|
| Tier 3, 4.29 MB |215|142|108|465 (63.0%)|178|95|10|
| 313 KB at 9k |218|141|110|469 (63.6%)|171|98|14|
| 313 KB at 20k |217|152|109|478 (64.8%)|164|96|13|
| 313 KB at 30k |211|129|107|447 (60.6%)|193|98|11|
| 313 KB at 40k |217|139|120|476 (64.5%)|170|92|14|

### What was controlled

- `tiers_fit.py` and `tiers_run.py` tested wider feed-forward layers with 6
  layers, d=128, 4 query heads, 2 KV heads, T=144, 43 classes. Kept the same
  ptt-02 speech checkpoint, 192,139 training clips including 5,698 AMI
  clips, 750 validation examples, FFN replication factors 1/2/5/19, seed 494,
  batch 32, 120-step warmup, cosine LR 0.00004 and EMA 0.01. Repeated the gated
  channels, divided outgoing weights and their learning rate by replication
  factor, and perturbed latent weights within quantization margins. Initial
  losses differed slightly. These short warm starts test adaptation of a widened
  network. They cannot establish fully trained performance at each capacity.
- Four parallel L4 jobs overlapped for about 84 seconds. All processed 57,600
  examples in 1,800 steps. SHA-256 digests of batch indices matched across
  workers every 300 steps. Pick minimum validation CTC loss among trained EMA
  checkpoints, stopping after 900 steps without improvement. No tier improved
  on its initialization. Reported results deliberately show the trained weights
  to avoid silently comparing four copies of the original model. Retain the
  original as fallback. The longer training comparison is separate, seed 492.
- `freeze.py` locked one array and `tier_eval.py` checked its SHA-256 before
  each run. 1,476 clips, including 51 prompts × six speakers × three conditions,
  200 overlapping background windows, 341 AMI clips and 17 local WAVs.
  Unseen short subset has 38 prompts × six voices × three conditions, including
  negatives. `frozen.json` contains indices. For unseen slices, exclude normalized
  wording found in the speech training manifest, ptt-02 synthetic additions,
  training text pairs and selected AMI training clips. Training and AMI test
  speakers are disjoint. Matching wording is lexical, not semantic.
- The 17 are excluded from training but repeatedly inspected. Their targets are
  typed router responses, including one empty response. A new personal holdout
  requires the human recordings described below. The 60 designated test takes
  are still empty. Tier 1 mapped one Netflix request to an input switch, and
  the matched control mapped “it's too loud” to stop.
- `forward.c` compiles the real C99 streaming speech kernel with -O3.
  Python handles mel features and beam decoding. The same ptt-02 desktop C
  executable routes all transcripts. C float rounding can change decisions
  near a boundary. Earlier Python room results 273/192/157 compare with C
  273/190/158. Use a single backend for comparisons.
- `paired.py` resampled 51 prompt clusters with replacement 20,000 times,
  seed 494, keeping voices and conditions together. Paired changes in overall
  correctness vs matched control were −1.20 pp (95% interval −3.38 to +0.98),
  +0.76 (−1.31 to +2.83) and +1.42 (−0.44 to +3.38). Tier 3 over Tier 2
  gained 37 cases and lost 31, +0.65 pp (−0.98 to +2.61), using 3,096,576
  extra weight bytes. Tier 3 lost two unseen cases relative to Tier 2.
  This is a single seed. Intervals do not capture training variance or
  generalization to new microphones.

### Complete outcomes and memory

In the next table, each slash group for short commands or mic means
correct including silence / missed / wrong including false / false subset.
Each short column has 306 examples. AMI WER is word edits/reference words.
The AMI action column counts nonempty or invalid replies on conversational
transcripts without TV intent labels. Do not treat it as labelled accuracy.
`ami_router.py` found 117/341 nonempty replies even on correct AMI transcripts.
Tier 3 returned 127 actions including 69 where the correct transcript led to
silence. The 40k row includes one invalid reply. This is a substantial risk
when holding the button near other speakers.

| Model | Clean | Music | Kitchen | Total /918 | Unseen /684 | Mic /17 | BG false /200 | AMI WER | AMI actions /341 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Room reference | 273/23/10/3 | 190/74/42/4 | 158/89/59/2 | 621 | 474 | 10/7/0/0 | 0 | 1513/1766 | 135 |
| Matched 313 KB | 272/17/17/2 | 193/73/40/4 | 157/94/55/3 | 622 | 474 | 11/5/1/0 | 0 | 1470/1766 | 127 |
| Tier 1 | 271/21/14/4 | 190/72/44/3 | 150/101/55/4 | 611 | 466 | 10/6/1/0 | 0 | 1459/1766 | 124 |
| Tier 2 | 272/20/14/4 | 191/65/50/4 | 166/92/48/0 | 629 | 485 | 9/8/0/0 | 0 | 1465/1766 | 127 |
| Tier 3 | 273/20/13/2 | 197/69/40/5 | 165/89/52/3 | 635 | 483 | 10/7/0/0 | 0 | 1456/1766 | 127 |
| 9k | 272/18/16/6 | 197/69/40/4 | 166/84/56/4 | 635 | 485 | 10/7/0/0 | 0 | 1449/1766 | 133 |
| 20k | 271/21/14/6 | 209/55/42/3 | 165/88/53/4 | 645 | 487 | 9/7/1/0 | 0 | 1422/1766 | 147 |
| 30k | 265/24/17/6 | 186/74/46/3 | 165/95/46/2 | 616 | 474 | 10/7/0/0 | 0 | 1416/1766 | 132 |
| 40k | 271/20/15/6 | 196/71/39/3 | 175/79/52/5 | 642 | 487 | 9/7/1/0 | 0 | 1403/1766 | 123 |

| Model | Speech B | Whole flash B | Arena B | Internal used/free B | External used/free B | Host p50/p95 ms | S3 scenario ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Room reference | 312516 | 804340 | 133360 | 177040/42960 | 0/0 | 4.15/6.52 | 495–990 |
| Matched 313 KB | 312516 | 804340 | 133360 | 177040/42960 | 0/0 | 4.11/6.63 | 495–990 |
| Tier 1 | 533700 | 1025524 | 138352 | 182032/37968 | 0/0 | 7.00/10.74 | 860–1720 |
| Tier 2 | 1197252 | 1689076 | 153328 | 153328/66672 | 1240932/856220 | 15.80/24.22 | 1955–3910 |
| Tier 3 | 4293828 | 4785652 | 223216 | 112624/107376 | 4448100/3940508 | 57.53/92.83 | 7064–14128 |
| 9k | 312516 | 804340 | 133360 | 177040/42960 | 0/0 | 4.28/6.70 | 495–990 |
| 20k | 312516 | 804340 | 133360 | 177040/42960 | 0/0 | 4.24/6.75 | 495–990 |
| 30k | 312516 | 804340 | 133360 | 177040/42960 | 0/0 | 4.31/6.86 | 495–990 |
| 40k | 312516 | 804340 | 133360 | 177040/42960 | 0/0 | 4.22/6.81 | 495–990 |

| Model | FFN | Steps | Best step | Initial → best trained loss | Loop s | Eval s | ms/step | Worker USD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Matched 313 KB | 384 | 1800 | 1500 | 1.40699 → 1.43029 | 75.531 | 1.397 | 41.186 | 0.028544 |
| Tier 1 | 768 | 1800 | 900 | 1.40688 → 1.42302 | 73.232 | 1.381 | 39.917 | 0.027627 |
| Tier 2 | 1920 | 1800 | 1800 | 1.40764 → 1.42617 | 76.762 | 1.589 | 41.763 | 0.02516 |
| Tier 3 | 7296 | 1800 | 1800 | 1.40705 → 1.41786 | 176.023 | 4.537 | 95.27 | 0.054881 |

**Allocation assumptions.** Weight file sizes and C workspace requirements were
checked on the actual exports. Flash totals include speech, text, packed lexicon
114,643 B, text vocabulary 10,497 B and routing tables 2,596 B, excluding code.
Tier 3 exceeds the 3 MB project flash allowance by 1,785,652 B before code.
It needs additional persistent storage even with PSRAM. Text and speech execute
sequentially and share an arena. The text workspace is 68,748 B.

Internal numbers are planned peak buffer bytes / remaining project allowance
out of 220,000 B. They are not measured free heap. Reserve 36 KiB of the
remainder for DMA (4 KiB), audio ring (8 KiB), stacks (12 KiB), and FFT,
beam and margin (12 KiB). Tier 1 is the largest integer widening in this
family that clears that reserve with a 43,680 B mel buffer. Factor three
leaves 32,976 B and fails. Tier 1 clears it by only 1,104 B. Verify stack
high-water marks and heap fragmentation before treating this as comfortable.

Baseline and Tier 1 map weights in flash. Tier 2 plans a 2 MiB PSRAM pool,
Tier 3 an 8 MiB pool. Both copy speech weights and store mel features there.
Tier 3 also moves 110,592 B of KV cache there, with an attendant bandwidth
risk. This needs an allocator change. The current C runtime uses one contiguous
arena. Tier 3's unsplit arena alone exceeds the internal allowance. No board
allocation or firmware deployment was performed.

**Timing assumptions.** Host columns are median / 95th percentile across
918 speech forwards, excluding FFT, beam and router. The S3 column is an
uncalibrated sensitivity calculation for the packed matrix loop only. Use the
33-step median clean length, 240 MHz and hypothetical 12 or 24 cycles per
packed byte for the scalar loop. Bytes per step are 5,120 plus six times
(3 × 128² + 3 × 128 × FFN) / 4. These are scenarios, not hardware measurements
or bounds. Attention, activation functions, text routing and memory stalls
add time. See [Espressif's external memory restrictions](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/external-ram.html).
No confirmed physical S3 test target was available. `dur_report.py`,
`export_report.py`, `paired.json` and `tiers-cost.json` retain the evidence.

### Full learning curve

`full_run.py` and `full_fit.py` restarted ptt-02/trial from the same starting
weights, seed 492, batch 64, 192,139 clips, LR 0.00005 and cosine schedule
without the plateau stop. EMA snapshots at 9k/20k/30k/40k. Full 40,000
steps took 1,695.958 s, 2,559,311 examples (13.32 passes), 17.683 s evaluation,
41.957 ms/step outside evaluation and 1,524.97 clips/s. Load 7.027 s. EMA
CTC loss 1.44938 / 1.45293 / 1.43113 / 1.43051, all worse than 1.406992.
The 9k cutoff missed later command gains. The 20k C model gained 72 cases
and lost 48 vs room, but misheard a subtitles request as power-on. At 40k a
Netflix request triggered a power toggle. Neither is suitable to promote.

`progress_eval.py`, `duration.py`, `complete.py` and `all_unseen.py` use
the earlier Python speech path and C router. In this supplemental table the
slash order follows the historical log below, correct / wrong including false /
miss / false. Mic is correct / wrong / miss. The unseen slice here excludes
AMI training text only, 342 clips. The main capacity table above applies the
stricter 341-clip filter. See the next study for denominators.

| Model | Val | Test | NATO | Mic | Mic WER | AMI WER | Unseen WER | AMI exact | Words | Music words | Short | Music | Kitchen | BG false |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| room | 258 | 270 | 3+2 | 10/0/7 | 29/46 | 1684/1959 | 1511/1768 | 2 | 488 | 370 | 273/10/23/3 | 192/42/72/4 | 157/59/90/2 | 0 |
| ema9000 | 246 | 256 | 2+2 | 10/0/7 | 25/46 | 1608/1959 | 1450/1768 | 6 | 508 | 387 | 272/16/18/6 | 198/40/68/4 | 166/57/83/4 | 0 |
| ema20000 | 252 | 258 | 2+2 | 9/0/8 | 29/46 | 1585/1959 | 1424/1768 | 5 | 510 | 378 | 270/15/21/6 | 210/42/54/3 | 167/53/86/4 | 0 |
| ema30000 | 245 | 258 | 3+1 | 10/0/7 | 28/46 | 1577/1959 | 1418/1768 | 5 | 520 | 377 | 265/17/24/6 | 184/46/76/4 | 164/46/96/2 | 0 |
| ema40000 | 253 | 266 | 3+1 | 9/1/7 | 27/46 | 1558/1959 | 1406/1768 | 8 | 517 | 389 | 271/15/20/6 | 197/38/71/3 | 175/51/80/5 | 0 |

| Step | Long correct /2325 | Wrong | Miss | False | Word errors /23469 | C router s |
|---|---:|---:|---:|---:|---:|---:|
| room | 1786 | 413 | 126 | 38 | 2545 | 9.0194 |
| ema9000 | 1770 | 432 | 123 | 41 | 2562 | 9.4316 |
| ema20000 | 1787 | 400 | 138 | 37 | 2548 | 9.1738 |
| ema30000 | 1793 | 400 | 132 | 39 | 2461 | 9.1464 |
| ema40000 | 1785 | 399 | 141 | 38 | 2487 | 9.1145 |

### Compute and safeguards

| Stage | Timeout s per call | Wall s | Measured timing estimate USD |
|---|---:|---:|---:|
| 15 AMI CPU tasks |350|98.472|0.001367|
| Matched pilots and early stop |2130|630.450|0.168784|
| Fixed comparisons |350|220.599|0.059059|
| Missing control repeat |200|103.762|0.027779|
| Text fine-tune |360|59.717|0.015987|
| 33 CPU replays |480|215.915|0.022939|
| Full 40k |2130|1746.246|0.467505|
| 4 parallel capacity jobs |540|292.209|0.136212|
| 25 CPU duration replays |480|335.294|0.038206|

Estimated incremental **US$0.937837**, cumulative **US$1.281552** including
US$0.343715 from prior work. Based on [Modal rates](https://modal.com/pricing),
using client wall for single GPU launches, summed worker seconds for parallel
tasks. The two replay batches took 1,307.790 and 2,178.194 worker seconds,
including 6.237 and 11.837 s loading. All calls allowed 180 s startup.
Subprocess watchdogs were 2,070 / 310 / 165 / 300 / 2,070 / 510 s in GPU
launch order. Individual launch ceilings in table order were US$0.20, 0.65,
0.15, 0.11, 0.15, 0.60, 0.65, 0.79 and 0.34. Closed job reservations were
replaced with timing estimates before further commitments. No open training
jobs. No invoice, tax, currency conversion, transfer charges, idle time or local
power measured. See `*-cost.json`, `text/cost.json` and reservation files.

The only tracked-path runtime changes from this study concern training,
recording and evaluation. Existing export files are unchanged. All tested
speech models have the same packed lexicon. The existing 367,945 B speech ZIP
remains in place. No ZIP or firmware release was made for rejected tiers.
84 tests passed including the isolated loopback test. Ruff and whitespace
checks passed. The dashboard thresholds are examples. No acceptance target
was assumed for the hardware decision.

---

# Conversational speech and joint training study, 13 December 2026

**Keep the ptt-02 noisy-room pair as the local reference. No public release.**
All paths in this section are under `models/tv-remote-actions/experiments/ptt-03`
unless qualified. Trial files are local and git-ignored. No new human recordings
or weights deployed. These are practical experiments, with no novelty claim.

## Where does the command fail?

`oracle.py` runs the existing C router twice. It compares speech-style reference
text with the actual recognized text. The targets for the 17 are the same fixed
typed run 4 proxy as before, including one empty response. For the short set
there are 51 prompts repeated across six voices, including 60 negatives.
The three audio conditions reuse prompts. These are development diagnostics.

| Set | Reference correct | Heard correct | Lost through speech | Gained | Both failed |
|---|---:|---:|---:|---:|---:|
| Microphone / 17 | 17 | 10 | 7 | 0 | 0 |
| Short / 306 | 300 | 273 | 28 | 1 | 5 |
| Music / 306 | 300 | 192 | 110 | 2 | 4 |
| Kitchen / 306 | 300 | 157 | 145 | 2 | 4 |
| Longer Piper / 2,325 | 2,003 | 1,786 | 240 | 23 | 299 |

The six clean short failures repeat “I cannot hear it”. “It's too loud” became
“store” on a real clip. Recovering an action from that alone would invite false
triggers. The prior direct listening notes below still apply. Never uploaded or
trained on the 17. Per-row evidence is in `*-oracle.json` and `room/clips.json`.

## Text fine-tune

Hypothesis — exposure to normalized training transcripts reduces the gap on
longer commands. `textprep.py` added 22,854 unambiguous training rows after
spoken word, NATO and digit normalization, excluding held-out and probe wording.
44,844 → 67,698 training rows. Same 2,622 validation rows. `router.py` and
`text_job.py` started at ptt-01/text, seed 493, batch 64, LR 0.000045,
validation every 150, patience 750, max 1,800. Stopped at 1,200 in 36.3 s
(30.25 ms/step including validation), best step 450. Best reported validation
loss 0.0623 → 0.0617. `router_eval.py` built a separate C99 executable in
`candidate/export` with the same context checks and the ptt-02 speech model.

| Complete C action matches | Old | Fine-tuned | New desktop seconds |
|---|---:|---:|---:|
| Held-out text / 2,625 | 2,141 | 2,148 | 12.152 |
| Probes / 180 | 149 | 150 | 0.6381 |
| Reference Piper text / 2,325 | 2,003 | 2,002 | 9.8992 |
| Heard Piper / 2,325 | 1,786 | 1,787 | 9.7792 |
| Short / music / kitchen, each 306 | 273 / 192 / 157 | 272 / 190 / 157 | 0.4068 / 0.3831 / 0.4342 |
| Real proxy / 17 | 10 | 10 | 0.0298 |
| Background abstentions / 200 | 200 | 200 | 0.0035 |

**Reject replacement.** On heard Piper, 32 gains and 31 losses, wrong actions
413 → 410, misses 126 → 128, false triggers 38 → 36. On clean normalized
Piper, false triggers rose 17 → 23. Both routers returned level 10 for “turn
the volume 10” and “set the volume 10”, one increase for “up a bit”, and silence
for “turn it it”, “store”, bare “off” and “set the volume”. See `router.log`
and `candidate/metrics.json`. Same speech, so no WER change.

## Data and training

- `ami.py` and `input.py` tested whether real casual dialogue transfers to TV
  commands. [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/),
  CC BY 4.0, [headset audio](https://huggingface.co/datasets/edinburghcstr/ami/tree/main/ihm),
  resampled to log-mels. Train shards 0,3,…,39 and test shard 0. Filtered
  0.45–4.5 seconds, 2–10 in-vocabulary words, up to 420 rows per shard,
  prioritizing remote-related terms. Used first dictionary pronunciations.
  Training excludes test speaker IDs and duplicate audio hashes. 5,698 added
  clips from 104 speakers, 4,742 unique texts. Test 420 from four other speakers.
  This pilot falls short of 50–100k. These meetings lack TV action labels.
  4,459,059,550 source bytes, 37.436 worker seconds downloading within 69.167 s
  total preparation. Cached features avoid decoding per epoch.
- `corrigan38/listen_train.py` exposes shared features and CTC loss. New
  `corrigan38/intent.py` adds a training-only 45-class mean-pooled classifier
  on 15,754 labelled rows. Unknown labels masked. No change to speech inference.
  `launch.py` and `fit.py` start at ptt-02/trial, 192,139 clips, batch 64,
  seed 491, LR 0.00006, warmup 120, cosine decay, EMA 0.01. Selection on
  500 real validation clips and 250 degraded copies. Lower CTC loss wins.
  Baseline 1.406992. Control and auxiliary (weight 0.10) at 2,400 steps
  reached EMA 1.43237 and 1.42557 in 101.797 and 102.141 s, including
  1.728 and 1.691 s validation. 41.695 vs 41.854 ms/step outside validation.
  Both selected step zero. Longer control continuation (seed 492, LR 0.00005)
  stopped at 9,000 of 40,000 after no improvement, minimum 9,000 and patience
  5,000. EMA 1.43756, 575,894 clips, 365.913 s including 3.860 s evaluation,
  40.228 ms/step and 1,590.63 clips/s vs prior 29.081 ms and 2,200.2 clips/s.
  Different mix and hardware scheduling confound throughput. Initial load
  21.349 s. Selected exports byte-identical to ptt-02. Reject longer training
  under these settings. `long/train_log.jsonl` is the structured record.
- To compare actual adaptations, `endpoints.py` and `fixed.py` retained final
  EMA at 1,200 steps with a new 1,200-step cosine schedule. Same seed, batch
  and LR. Plain excludes AMI, control adds it, joint adds intent supervision.
  Dataset size changes the shuffle. Initial run logged all three but omitted
  plain from the download. `recovery.py` repeated plain only. See `fixed.jsonl`
  and `recovery.jsonl`. The auxiliary comparison uses matched batches.

The three 1,200-step runs took 50.222 / 48.953 / 49.885 s at 41.141 /
40.094 / 40.878 ms per step excluding validation (0.853 / 0.840 / 0.832 s).
EMA losses 1.43924 / 1.43486 / 1.42552. Plain repeat 56.090 s, 45.931 ms,
0.974 s evaluation and 1.43222 EMA. The reported plain test uses that repeat.
Seed matching did not give deterministic training. Small differences need replication.

## Speech benchmark

`score.py`, `local.sh`, `bench.py`, `unseen.py` and `table.py`. The room replay
matched all nine earlier transcript files byte for byte. Same ptt-02 C router.
Val /500, test /568, NATO val /4 + test /3. Mic correct/wrong/missed of 17.
WER cells show word edits/reference words. AMI exact /420. Unseen excludes 78
AMI recordings whose wording was in the AMI supplement. Words /700. Short
commands show correct/wrong/missed/false, with false included in wrong.
Background false /200 overlapping windows. Validation and test speech labels
are separate. Short prompts and the 17 have been used for diagnosis repeatedly.

| Model | Val | Test | NATO | Mic | Mic WER | AMI WER | Unseen WER | AMI exact | Words | Music words | Short | Music | Kitchen | BG false |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| room | 258 | 270 | 3+2 | 10/0/7 | 29/46 | 1684/1959 | 1511/1768 | 2 | 488 | 370 | 273/10/23/3 | 192/42/72/4 | 157/59/90/2 | 0 |
| plain | 255 | 264 | 3+2 | 9/0/8 | 25/46 | 1667/1959 | 1496/1768 | 2 | 499 | 364 | 274/13/19/4 | 203/35/68/3 | 159/48/99/1 | 1 |
| control | 255 | 264 | 3+2 | 10/0/7 | 28/46 | 1625/1959 | 1461/1768 | 4 | 492 | 354 | 274/12/20/2 | 186/50/70/2 | 153/55/98/4 | 0 |
| joint | 260 | 266 | 3+1 | 9/0/8 | 26/46 | 1627/1959 | 1459/1768 | 4 | 502 | 365 | 276/13/17/3 | 185/41/80/5 | 157/62/87/2 | 0 |

**Hold all three.** AMI reduced errors vs plain on new wording, 1,496 → 1,461,
but music commands fell 203 → 186. Adding intent improved short accuracy
274 → 276 but lost one real proxy match and one NATO word. The plain control
gained 11 music commands over room, with a new background trigger. No arm
reached the 282/568 target for a two-point gain. Validation loss alone does
not measure action reliability. Local microphone inference across 17 clips
took 684.48 / 618.14 / 602.06 / 633.96 ms, desktop only.

## Decoder alternatives

`score.py` captures up to two distinct alternatives within 0.5 score units
after standard decoder guards. Scores are uncalibrated. `veto.py` compares
the complete C JSON including numeric values. A conflict can only suppress
the top action. Sensitive mode checks power, recording, channel set, volume set
and input switching. `room/*-diffs.json` contains each conflict.

| Set | Original | Veto any conflict | Veto sensitive | Extra C calls / wall s for all |
|---|---|---|---|---|
| Microphone | 10/0/7/0 | 9/0/8/0 | 10/0/7/0 | 2 / 0.0104 |
| Short | 273/10/23/3 | 269/10/27/3 | 272/10/24/3 | 15 / 0.0193 |
| Music | 192/42/72/4 | 180/31/95/2 | 188/39/79/4 | 44 / 0.0756 |
| Kitchen | 157/59/90/2 | 147/43/116/1 | 153/56/97/2 | 44 / 0.0971 |
| Longer Piper | 1786/413/126/38 | 1760/354/211/33 | 1778/396/151/37 | 489 / 2.0793 |
| Background | 200/0/0/0 | 200/0/0/0 | 200/0/0/0 | 0 / 0 |

**Reject default veto.** Blanket veto suppressed a correct “yo it's too loud”
action. On longer requests it prevented 59 wrong actions but added 85 misses.
The targeted version still added 25 misses. No deployed decoder or WER change.

## Personal audio

`examples/tv-remote/record.html` and README implement 30 ten-take rounds, six
conditions, every fifth round reserved. `corrigan38/field.py` aggregates by
condition and checks duplicate rounds and wrong splits. `corrigan38/adapt.py`
accepts repeated training ZIPs. `test_record.mjs` and `records.py` verified 240
training and 60 test slots with generated WAVs, no wording overlap between
these sets, no unknown words. Human takes 0/300. Personal WER and accuracy
pending. Test infrastructure only. No model bytes, upload or paid compute.

---

# Noisy-room pilot, 13 December 2026

**Keep as an explicit local alternative for short commands. Hold general release.**
The previous compact pair remains in place. The new speech weights gain seven MSWC
words over the previous candidate, below the 12 needed for a two-point improvement.
They beat the public 110,000 snapshot by 45 words. The biggest gains came with
background sound. Real conversational mumbling remains unresolved. These are practical
engineering results, with no claim of a new algorithm.

All trial paths below are under `models/tv-remote-actions/experiments/ptt-02`
unless otherwise specified. Weights, raw measurements, scripts and feature caches
are local and git-ignored. `candidate/export` contains the new pair.
Serve the existing preview folder as described below and visit
[room.html](http://127.0.0.1:8038/room.html) for an acoustic comparison.
Both sides use the new router. The comparison table instead uses each complete
pair, with a middle column that isolates the speech change.

### Evidence

| Evaluation | Previous compact | New speech, old router | New pair |
|---|---:|---:|---:|
| Real MSWC validation / 500 | 250 | 258 | 258 |
| Real MSWC test / 568 | 263 | 270 | 270 |
| NATO validation + test | 2/4 + 1/3 | 3/4 + 2/3 | 3/4 + 2/3 |
| Google words clean / 700 | 407 | 488 | 488 |
| Google words with music and roll-off / 700 | 178 | 370 | 370 |
| Short clean exact actions / 306 | 261 | 264 | 273 |
| Short music exact actions / 306 | 142 | 190 | 192 |
| Short kitchen exact actions / 306 | 99 | 154 | 157 |
| Background-only wrong activations / 200 | 9 | 0 | 0 |
| Existing long Piper exact actions / 2,325 | 1,803 | 1,786 | 1,786 |
| Existing Piper edits / 23,469 | 2,509 | 2,545 | 2,545 |
| User WAV edits / 46 | 30 | 29 | 29 |
| User WAV matching nonempty / wrong / misses | 9 / 0 / 7 | 8 / 1 / 7 | 9 / 0 / 7 |

The 17 still include one shared silence. Same fixed run 4 typed targets as below.
No personal recordings were uploaded or used as training examples. The browser and
native pipelines agreed on 17 final actions despite two transcript differences.
C speech forward agreed with Python on all 1,020 frame winners and 17 decoded
transcripts using Python search. Maximum logit difference was 0.76648.
Final Python speech time was 667.02 ms for 17 vs 619.20 ms previously, C text
31.4 vs 39.2 ms. Single desktop passes. See `final/clips.json`, `candidate/parity.txt`.

Each short condition uses the same 51 labelled prompts and six held-out Piper voices
per prompt. There are 246 commands and 60 negative examples. The dirty conditions
mix held-out recorded sound at 8 dB in mel power and attenuate high bands by up
to 18 dB above band 21. They simulate a muffled mic. No physical mic measurements.
Clean/music/kitchen edits out of 876 were 159/513/732 → 134/385/515.
Correct nonempty actions were 203/91/45 → 216/136/99. Wrong actions were
25/74/98 → 10/42/59. Misses were 20/90/109 → 23/72/90. Negative triggers
were 2/9/6 → 3/4/2. Background windows overlap by half and come from only
two recordings. Zero observed triggers gives no general guarantee.
Final short C times were 0.3638/0.3682/0.3869 seconds vs 0.4223/0.4660/0.4384.
Final long Piper wrong/missed/false were 413/126/38 vs 395/127/33, C time
9.9297 vs 9.0224 s. Clean router remained 2,141/2,625 and 149/180
in 11.6136 and 0.5941 s. See `base`, `trial`, `final` metrics and `bench.py`.

### Changes and decisions

* **Keep real short words plus recorded backgrounds for noisy use.** `prepare.py`
  verified the full Google Speech Commands v0.02 archive against the TensorFlow
  checksum. 20 balanced words, 420 each for training and 35 each for testing.
  1,828 train speakers, 200 test speakers, zero ID overlap. All official validation
  and test speakers excluded from training. This is a custom subset, not the
  standard benchmark. Attribution to Pete Warden and Google, [Speech Commands](https://arxiv.org/abs/1804.03209),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Used running tap and
  exercise bike for training and dishes only for testing. Music via librosa by
  Kevin MacLeod, [Vibe Ace](https://freemusicarchive.org/music/Kevin_MacLeod/Jazz_Sampler/Vibe_Ace)
  for training and a separate validation segment, [Dance of the Sugar Plum Fairy](https://freemusicarchive.org/music/Kevin_MacLeod/Classical_Sampler/Dance_of_the_Sugar_Plum_Fairy)
  for testing, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
  Audio was resampled, converted to log-mels and mixed. The noncommercial track
  was skipped. See `metadata.json`. No stream scraping.
* **Keep short phrase coverage.** `phrases.py` generated 3,456 training utterances
  with 2,645 distinct text strings excluding normalized probes, held-out text and
  local recording transcripts. The previous corpus had just 16 two-word examples
  containing loud, Netflix, subtitles, Amazon or volume. `learn.py` used 163,317
  old examples, 8,400 new words, four copies of the 3,456 short utterances and
  900 background-only examples with empty CTC targets. `corrigan38/room.py` mixes
  log-mel powers at 5–22 dB in 30% of batches, with occasional high-band attenuation.
  `corrigan38/adapt.py` preserves the old path without recordings. Warm start
  ptt-01/speech2, batch 64, seed 117, LR 0.00008, stretch on, 6,600 steps,
  patience 3,000. Selection on 500 validation clips plus 250 degraded versions,
  initial 1.514967 → 1.406968 at step 6,000 EMA. Bundled intervention, no
  independent causal attribution to any single data source.
* **Reject a blanket limit on single-word rescoring.** `beam.py` showed “it's too”
  losing to “store” after rescore. `rescore.py` and `rules.py` tried restoring
  multiword winners ahead by over three log units. Music and kitchen exact counts
  rose 190 → 193 and 154 → 155 but wrong actions rose 48 → 49 and 68 → 70.
  No decoder or cache change. Also rejected a broad app cue list that lost three
  clean and eleven long Piper answers. These local replays cost no Modal time.
* **Keep narrower controls.** `corrigan38/tv.py`, `runner.py`, `export.py`,
  `rounds.py` (tv-4 cache) and `runtime/c38_tv.h` handle dropped articles in
  volume steps, limited loudness complaints and incomplete phrases, and check
  power-on and channel evidence. Only the candidate task sets
  `tv_require_context: true` to reject bare “off” and “store”. Say “turn the TV off”
  or “open the store”. This trades two shortcuts for fewer unwanted actions.
  The probes and 17 clips informed these checks, so the final routing results
  are development results. The unchanged speech weights still hear “store”.
* **Keep a local recorder for actual mumbling.** `examples/tv-remote/record.html`,
  `corrigan38/field.py`, `README.md` and the opt-in adaptation flags support
  separate train and test ZIPs. Node produced a synthetic 15-take ZIP read by
  Python. Tests check split rejection, WAV and mel mixing, and C parity.
  No live microphone or personal training trial. No new runtime assets for this tool.

### Resources and cost

Speech 312,516 B, text 364,088 B, packed lexicon 114,643 B unchanged.
Routing tables 2,487 → 2,596 B, total model/table flash 804,231 → 804,340 B.
WASM 425,548 → 427,327 B, speech ZIP 367,923 → 367,945 B. Shared workspace
133,360 B unchanged, leaving 42,960 B after proposed mel storage and before FFT,
beam, stacks, DMA and drivers. No board verification or all-C speech decoder yet.

| Modal stage | Wall s | Worker s or loop | Estimated USD |
|---|---:|---:|---:|
| Feature preparation | 47.339 | 38.888 | 0.002081 |
| 13 synthesis jobs | 101.843 | 586.255 | 0.010283 |
| One L4 | 244.654 | 198.771 | 0.065499 |
| 30 replay jobs | 130.666 | 827.873 | 0.014521 |

Training load 20.383 s, validation 6.837 s, 422,290 clips, 29.081 ms/step
and 2,200.2 clips/s outside validation vs 41.722 ms and 1,533.9 previously.
More short inputs, different augmentation and hardware scheduling may explain
the difference. No isolated kernel speed claim. Source WAV decode is paid once.
Cache size 62,462,274 B. `fetch.py` and `run.py` capped new reservations at
$0.04 and $0.69. Preparation timeout 540 s, synthesis 350 s each, replay 370 s
each, L4 timeout 780 s with 720 s subprocess watchdog and 540 s loop limit.
Each allowed 180 s startup. Rejected generator retry setting removed before
GPU launch and completed synthesis reused. No repeated paid training.
Total incremental estimate **$0.092384**, cumulative **$0.343715** of compute,
cumulative reservation $1.952665. Uses the [Modal rates](https://modal.com/pricing)
below and the same mixed client/worker timing convention. Excludes possible egress,
tax, currency conversion and unmeasured platform overhead. No invoice read.

---


# TV remote findings, 13 December 2026

**Keep the compact text model and the second speech fine-tune as a local candidate.**
They improved complete action sequences and freed 127,315 bytes of model and table
flash against the previous run 4 preview. The biggest remaining problem is missed real
commands. Of 17 familiar recordings, only one more request produced a matching action
than in the previous preview. Seven still got no action. The models are experimental.
No public files, active checkpoints, labels, recordings or device firmware were replaced.

The measurements below are practical engineering results. They give no evidence of a
new algorithm or a breakthrough in general speech recognition. The changes combine
known techniques, and several were evaluated on the same sets more than once.

### What to try

The root of this trial is `models/tv-remote-actions/experiments/ptt-01/`, called
the trial directory below. The complete local export is in `candidate/export/`.
The C99 text executable is `pc`. The model files and training logs live under the
git-ignored `models/` tree. Back up that directory before moving to another machine.

    .venv/bin/python -m http.server 8038 --bind 127.0.0.1 --directory models/tv-remote-actions/preview

Open [the local comparison](http://127.0.0.1:8038/candidate.html). Each WAV or
push-to-talk utterance runs through both pairs of models. Typing compares only the
routers. No IR output. `preview/candidate.html` loads the existing run 4 WASM and
110,000 speech weights alongside `compact.wasm` and `adapted.zip`. The original
`index.html` is untouched. `candidate/clips.json` lists all 17 transcripts,
actions, fixed targets, errors, rail counts and timings. `candidate/report.txt`
summarizes differences. `candidate/wasm-metrics.json` and `published/wasm-metrics.json`
contain the separate Node replays. See `README.md` for the offline training commands.

### Protocol and promotion decision

* **Published** means the current `docs/tv-remote-speech.zip` (step 110,000,
  model SHA-256 prefix `3069bee232e6`) and `docs/tv-remote.wasm` (run 3).
  **Previous preview** means that speech snapshot and run 4 with existing TV routing.
  Use the latter to measure the incremental gains from this trial. The starting
  floating-point speech checkpoint was 144,750, the available warm start.
* Input fingerprints, first 14 SHA-256 characters, are `87ed228b01c310` for
  `speech/ckpt.pt`, `4095a8b7a096a7` for `runs/4/ckpt.pt`, `c60f7e014af79e`
  for `speech/data.json` and `c278d82de44c45` for `data/train.json`.
  The 17 WAVs remained local, out of training. MSWC test words were excluded
  from fine-tuning. The speech jobs received training and real_val only.
* Both fine-tunes pass the existing +2 percentage point real_test gate, which needs
  237/568 against 225/568. The second model scores **263/568 (+6.69 points)**.
  It retains two fewer test words than the first model but does better on multiword
  speech and complete commands. The previous best single-word snapshot 140,500 had
  232/568. None of these comparisons constitutes a fresh blind test.
* No automatic release. Validation and test measure isolated real words, and only
  seven are NATO examples. Synthetic voices repeat sentences. Most labelled
  text evaluation rows were used for validation loss. The local recordings were
  revisited during guard design. Retest on new people, rooms and complete commands
  with expected actions labelled independently, including garble and negative presses.

### Speech recognition

Same 312,516-byte model shape, inference code, 43 classes, 1,497 words, lexicon and
decoder settings for all rows. Real splits are MSWC. Piper is cached synthetic audio.
The 2,325-utterance comparison includes the same 52 overlength utterances truncated to
fit the model as the earlier work. Old cache replay bypasses waveform processing.
New scoring used the cached mel parts, not live microphone capture.

| Weights | real_val / 500 | real_test / 568 | Test empty / split | NATO val + test | Piper edits / 23,469 | WER | Exact / 2,325 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Published 110,000 | 218 | 225 (39.61%) | 70 / 7 | 2/4 + 1/3 | 3,510 | 14.96% | 1,012 |
| Warm start 144,750 | 235 | 224 (39.44%) | 82 / 3 | 3/4 + 1/3 | 3,269 | 13.93% | 1,059 |
| First fine-tune | 254 | 265 (46.65%) | 80 / 7 | 2/4 + 1/3 | 2,628 | 11.20% | 1,214 |
| Second fine-tune | 250 | 263 (46.30%) | 73 / 7 | 2/4 + 1/3 | 2,509 | 10.69% | 1,250 |

The second model recovered 62 test words and lost 24 versus 110,000. The first
recovered 65 and lost 25. No NATO gain over 110,000. Exact single-word accuracy is
still below half. Keep the first weights for isolated-word comparisons.

**First pass, kept as warm start.** The hypothesis was that length grouping shrinks
padding and matching the end-of-speech context helps the learner finish words.
`adapt.py` in the trial directory used 163,317 cached clips, batch 64, shuffled
groups of ten batches sorted internally by length, 0–40 leading frames, 50% clean
and 50% augmented clips. CTC lengths stop at the clip end plus the 30-frame inference
tail. Validation has no random lead. A moving average of the weights with update
fraction 0.01 competed with the raw weights every 300 steps on 500 real_val clips.
Seed 38, learning rate 0.00015, patience 2,400, 6,000 steps. Initial loss
1.461985 fell to 1.360553 at step 6,000 with averaged weights, versus raw 1.36845
at that step. The loss definition differs from the historical full-padding metric.

**Second pass, preferred for commands.** `adapt2.py` started from the first best
checkpoint, seed 72, learning rate 0.00009, patience 3,000, 8,000 steps. Half the
batches were linearly interpolated in time by a uniform factor 0.87–1.15, rounded
to stacks of four frames and capped at 576 frames. The best average was step
6,900, loss 1.352388, against raw 1.35726 at that step. Further training ended at
1.36414 averaged. No isolated attribution to speed perturbation, extra training,
averaging or any individual setting.

### Complete action sequences and text ablations

Each Piper transcript goes through spelling and number conversion, then the router.
Compare the entire ordered JSON array to `data/heldout.jsonl` via normalized labels.
There are 2,017 positive utterances and 308 negatives. Exact includes correct silences.
Wrong includes malformed output. False triggers are the subset on negatives.
Times below measure desktop text routing only, one pass, including process overhead.
Use rows from the same backend to compare timings.

| Speech | Text | Exact / 2,325 | Wrong | Missed | False | Invalid | Seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| 110,000 | Published run 3 WASM | 1,623 | 590 | 112 | 50 | 0 | 22.0651 |
| Second | Final compact WASM | 1,803 | 395 | 127 | 33 | 0 | 20.0627 |
| 110,000 | Previous run 4 C | 1,659 | 538 | 128 | 44 | 2 | 10.1712 |
| 110,000 | Pruned only C | 1,527 | 593 | 205 | 48 | 1 | 8.5242 |
| 110,000 | Compact C | 1,682 | 540 | 103 | 53 | 1 | 9.0671 |
| 110,000 | Final compact C | 1,684 | 500 | 141 | 50 | 1 | 9.3012 |
| First | Run 4 C | 1,752 | 445 | 128 | 33 | 0 | 10.9433 |
| First | Compact C | 1,772 | 456 | 97 | 47 | 0 | 9.5812 |
| First | Extra text training C | 1,736 | 412 | 177 | 41 | 0 | 8.8450 |
| First | Final compact C | 1,779 | 418 | 128 | 40 | 0 | 9.7004 |
| Second | Run 4 C | 1,773 | 434 | 118 | 29 | 0 | 10.4477 |
| Second | Compact C | 1,800 | 426 | 99 | 37 | 0 | 9.2386 |
| Second | First checks, compact C | 1,803 | 404 | 118 | 33 | 0 | 9.6268 |
| Second | Final compact C | 1,803 | 395 | 127 | 33 | 0 | 9.1551 |

The final C pair went **71.35% → 77.55%** versus the preview, with 300 recovered
and 156 regressed sequences. Correct nonempty actions rose from 1,395 to 1,528.
Versus the published WASM the gain is 180 sequences, with 15 more misses. The
second speech model with the larger run 4 text model has fewer false triggers
(29 versus 33). Keep that control for comparisons where false activation matters most.

| Text router | Exact / 2,625 | First 500 | Probes / 180 | Held-out false / 334 | Probe false / 25 | Full text seconds |
|---|---:|---:|---:|---:|---:|---:|
| Published WASM | 2,073 | 415 | 144 | 32 | 7 | 27.1908 |
| Previous run 4 C | 2,084 | 424 | 147 | 27 | 5 | 13.0144 |
| Pruned only C | 1,889 | 383 | 140 | 29 | 5 | 10.9924 |
| Compact C | 2,139 | 428 | 149 | 30 | 6 | 11.4298 |
| Extra text training C | 2,114 | 419 | 147 | 30 | 4 | 11.3246 |
| Final compact C | 2,141 | 428 | 149 | 28 | 6 | 11.8811 |
| Final compact WASM | 2,141 | 428 | 149 | 28 | 6 | 24.9690 |

**Keep pruning with fine-tuning only.** `corrigan38/compact.py` and the trial's
`compact.py` preserve all 487 answer pieces observed in training and rank other pieces
by occurrences times bytes saved. Reduce 2,000 learned pieces to 1,100 and total
vocabulary 2,261 → 1,361. Retain the matching tied embedding rows and use UTF-8 bytes
for other inputs. Context stays 96. Of 44,877 training rows, 33 no longer fit.
All 2,622 validation rows fit. The reusable tool reproduced the saved initialization.
`text_job.py` used run 4, seed 38, batch 64, LR 0.00025, evaluation every 150,
patience 1,050, 3,000 steps. Best step 2,250, loss 0.0623 vs run 4's 0.0653.
Vocabulary changes also change the loss scale. Use action results for selection.
The final model gained 186 and lost 129 clean labels versus run 4. One additional
negative fired in each clean set. Do not infer an across-the-board safety gain.

**Reject the supplemental text pass.** `robust.py` seed 72 added 5,994 normalized
examples, 3,200 fragments and 2,883 short templates, excluding normalized held-out
and probe inputs. `text2` retrained from `text` on 56,921 rows at LR 0.00015,
seed 38, planned 2,100 steps. Stopped at 1,350, best 300, loss 0.0633. Fewer wrong
actions on first-pass speech came at the cost of 80 extra misses. Same model size.

**Reject blanket confidence filtering.** `conf.py` measured the smallest top-two
logit gap over generated tokens. Threshold 0.3 on first-pass speech with compact
text changed 1,772 → 1,753 exact, 456 → 373 wrong, 97 → 199 missed and 47 → 41
false. The wrong power-off for “shut eye so some please” had gap 3.9667. This
test-only instrumentation did not enter the runtime. See `margins.txt`.

**Keep targeted checks.** `corrigan38/tv.py`, `runner.py`, `export.py`,
`runtime/c38_tv.h`, `runtime/c38_answer.h` and `rounds.py` (cache key tv-3)
check generated compact JSON after the existing short-command path. First checks
reject incomplete arrays, power-off and recording guesses without supporting words,
and a missing, invalid or unsupported level. Final checks add volume and input cues.
On second-pass speech this last addition traded nine wrong actions for nine silences.
The 17-clip review motivated it, including an accidental correct volume-down for
“it's 10” and an unwanted input change for “component on please”. Explicit “switch
to component” still works. A wider rule vetoing all multiword source changes without
a cue would have lost five correct clean cases. Literal app-name matching would lose
231, largely aliases. Both were rejected in `safety.py`. All these checks use the
same model, with no further training spend. They can reject unusual phrasing, accept
a wrong spoken number or miss malformed JSON. They are not a complete schema check.
Validate the full action list and numeric ranges before any IR transmission.

### Real recordings and browser verification

The 17 fixed comparison targets are the pre-trial run 4 answers to the typed
transcripts. They are proxies for intent. This prevents moving the target when the
router changes. For example “subtitles” alone has an ambiguous direction, and the
target for the faltering “l loud” is volume-down. The first audit below documents
the direct listening and waveform checks. No new microphone audio was collected.

| Pair | Edits / 46 | WER | Same / 17 | Matching nonempty | Wrong nonempty | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Published 110,000 + run 3, Node | 34 | 73.91% | 6 | 5 | 5 | 6 |
| Previous 110,000 + run 4 | 34 | 73.91% | 9 | 8 | 0 | 8 |
| First + compact, unchecked | 31 | 67.39% | 9 | 8 | 4 | 4 |
| Second + compact, unchecked | 30 | 65.22% | 11 | 10 | 2 | 4 |
| Second + compact, first checks | 30 | 65.22% | 11 | 10 | 1 | 5 |
| Second + compact, final checks | 30 | 65.22% | 10 | 9 | 0 | 7 |

One matching silence is the noise-labelled “thank you”. The only changed final
action versus run 4 was `clip-um-is`, now opening Prime Video for the third
“Amazon”. The longer Netflix request, four loudness complaints, one captions
request and the HDMI port remain unanswered. Using each model's own typed targets
instead gives 9/17 published and 11/17 candidate, including two empty matches for
the candidate. Do not call that 11 successful actions.

The browser WASM passed 505/505 typed digit and 505/505 typed spoken volume cases
(five prefixes, levels 0–100), versus 463 and 301 published. Run 4 already had
the short grammar. “turn the volume 10” and “set the volume 10” both set 10.
“up a bit” raises volume once. “turn it it” and “shut eye so some please” abstain
instead of powering off. There are no numeric-volume or “up a bit” WAVs in this set.

Native C99 and WASM agreed on all 2,625 clean labels, 2,325 synthetic inputs and
17 recording actions. One probe (zero-based 164, long recipe search) gave nonsense
search text in C and silence in WASM. Both were wrong. Pyodide differed from native
Python on one transcript per pair, with unchanged action. In Node with local Pyodide
the median per-clip sum of speech and text time was 98.73 → 101.49 ms and max was
142.94 → 189.25 ms. This is one desktop pass with different model warm-up states.
Native Python speech took 625.38 ms total for the candidate in the export check.
The comparison page's loading and typed routing were checked in Node with a mock DOM.
The new live microphone path was not exercised.

### Footprint and the C path

| Bytes | Previous run 4 preview with 110,000 | Final |
|---|---:|---:|
| Text weights | 482,888 | 364,088 |
| Vocabulary strings and indexes | 19,494 | 10,497 |
| TV tables | 2,005 | 2,487 |
| Speech weights | 312,516 | 312,516 |
| Lexicon JSON / packed in flash | 900,801 / 114,643 | 900,801 / 114,643 |
| Model and table flash | 931,546 | 804,231 |
| Text-only workspace | 72,348 | 68,748 |
| Shared inference workspace | 133,360 | 133,360 |
| Speech ZIP, 110,000 published vs final | 368,131 | 367,923 |
| Text WASM, previous preview vs final | 548,538 | 425,548 |

Text weights fell 24.60%. The published run 3 WASM is 542,759 bytes. ZIP and WASM
are desktop assets. No new lexicon compression, speech parameters, heap or persistent
speech buffers. Final SHA-256 prefixes for text, speech and packed lexicon are
`9689761a2956`, `1bfa1ab53424` and `3bdaedc236aa`. The added word scanner
uses a 16-byte local buffer. No measured board stack watermark.

Project budgets leave 2,195,769 of 3,000,000 flash bytes before code and 42,960
of 220,000 RAM bytes after sharing the larger workspace and reserving a proposed
43,680-byte int16 mel buffer. Separate workspaces plus that buffer need 245,788
bytes and exceed the project limit. The estimates exclude firmware, stack, beam,
FFT, DMA, audio and IR. No physical no-PSRAM board timing, memory or IR verification.
Text routing, speech forward and packed lookup run in C. Capture, feature extraction,
bounded CTC beam search, number/NATO postprocessing and PTT/IR integration still need
board work. Desktop C forward had the same 1,020/1,020 frame winners as Python
(max logit difference 0.303225) and the same 17 decoded results with Python search.
All 1,497 words, 5,025 trie nodes and 25,148 sampled word pairs checked, maximum
absolute score difference 8.59e-7. See `candidate/parity.txt`.

### Time, cost and observability

The total authorized ceiling was £5 across both requests. The trial used a tighter
USD reservation limit of $1.50. All paid work has finished. No new teacher, voice
generation or storage provisioning. Client and worker clocks below have different
scopes. These are rate estimates, excluding exchange fees, tax and unrelated services.
No invoice was read and no exact charge in sterling is claimed.

| Job | Loop seconds | Eval inside loop | Load seconds | Wall seconds | Estimated USD | Reserved USD |
|---|---:|---:|---:|---:|---:|---:|
| Speech first | 257.490 | 6.118 | 35.739 | 314.664 | 0.084242 | 0.3052008 |
| Text compact | 90.0 | included | unmeasured | 111.901 | 0.029958 | 0.1606320 |
| First CPU scoring | 434.619 worker sum | separate | 8.059 sum | 81.691 | 0.007623 | 0.1620696 |
| Text supplement | 42.9 | included | unmeasured | 64.501 | 0.017268 | 0.1445688 |
| Speech second | 341.645 | 7.869 | 31.679 | 393.045 | 0.105226 | 0.3052008 |
| Second CPU scoring | 399.904 worker sum | separate | 8.551 sum | 82.536 | 0.007014 | 0.1620696 |
| Total | | | | 1,048.338 summed | **0.251332** | **1.2397416** |

Rates from [Modal pricing](https://modal.com/pricing) were $0.000206/L4-second,
$0.0000131/physical CPU-second and $0.00000222/GiB-second. The GPU estimate uses
884.111 client seconds at one L4, two CPUs, 16 GiB ($0.00026772/s), including setup.
CPU replay uses 834.523 worker seconds at one CPU, 2 GiB ($0.00001754/s), excluding
platform startup and idle. Reservation includes startup and timeout allowances.
No additional Modal spend for local diagnostics, C builds, replay comparisons or tests.
Local CPU electricity and host peak RSS were not measured.

`launch.py`, `round2.py`, `score_speech.py` and each job's reservation files
record caps. GPU subprocess watchdogs were 900 s per speech run, 360 s for text,
300 s for the supplement, with a further 60 s function timeout allowance and 180 s
startup. Training loop limits were 13, 4 and 3 minutes respectively. CPU scoring
used 14 calls per model, up to eight at once, timeout 480 s and startup 180 s.
The preflight found all 282 cached parts. There was no per-epoch WAV decoding.

* Historical L4 batch 32 used 42.091 ms/step including validation, about 760 clips/s.
  First and second passes at batch 64 took 42.915 and 42.706 ms/step including
  validation, 1,491.2 and 1,498.5 clips/s. Excluding validation, 41.895 and
  41.722 ms/step, 1,527.5 and 1,533.9 clips/s. Roughly double the throughput at
  similar step time, with different objectives and inputs. No isolated GPU kernel
  profile or claim of halving the time to a given accuracy. Compact text took
  30.00 ms/step vs historical run 4's 30.56. Supplement took 31.78 ms/step.
* `adapt2.py` reused its running clip counter for a time dimension. Its printed
  clips/s is wrong. Raw logs remain intact. Reconstructed `throughput.json`
  from 163,317 examples per 2,552 batches, including the partial batch, plus
  the full remaining batches. Counts were 383,978 and 511,967. No change to loss,
  weights, clocks or costs. `corrigan38/adapt.py` counts actual batch rows, checks
  finite loss, compares the original checkpoint with raw and moving-average
  weights, requires a positive loop limit and writes to a fresh output directory.
  `listen_train.ctc_loss` retains full lengths by default. The reusable version
  was smoke tested on a tiny synthetic batch. The measured L4 runs used the trial
  scripts. No extra paid rerun to benchmark that refactor.
* Per-job `train_log.jsonl`, `result.json`, `cost.json`, `score.json`,
  `*-heard.json` and the router folders' `metrics.json` and `*-answers.json`
  preserve results where applicable. `score_text.py`, `recorded.py`,
  `measure.py`, `report.py` and `bundle.py` were the local checks. Some
  historical replay scripts reference scratch caches and intermediate executables.
  Use the saved metrics before rebuilding. All 78 tests passed, including the
  loopback trainer test run separately, plus Ruff lint and format checks.

---


# TV remote findings, 12 December 2026

**Browser update, about 23:45.** At the user's request, `docs/tv-remote-speech.zip` now holds
step 110,000 with the newest decoder (the follow-up below), for the user's microphone trials.
Browser text is still run 3 without the new routing. See
`models/tv-remote-actions/speech/HANDOFF.md`.

## Follow-up on command accuracy

**Use 110,000 for the next microphone trial. Keep the candidates local.** It returned
eight matching nonempty answers and no different nonempty answers on 17 WAVs. Eight
intended actions were missed. Step 144,750 performed better on synthetic sentences.
Step 140,500 had the best real-word score. The preview compares all three.

**Current browser baseline checked at 23:31.** A separate update moved the published
speech ZIP to 140,500 during this work. Its model hash starts with `bfe11b86e915`.
Its decoder, speech and number sources match the baseline here byte for byte.
The published text WASM is still run 3. The new 140,500 cache became available after
the decoder settings were chosen. With unchanged weights the real_test count rises
**211 → 232** (+3.70 points), passing the 223-word bar. With this decoder on all
snapshots, a replacement for 140,500 would need 244/568. Neither alternative clears
that bar. Real recordings also expose regressions on 140,500. I left the published
assets as found at this check. The first audit below is historical.

| Current 140,500 speech weights | Browser decoder → candidate |
|---|---:|
| real_val, real_test | 213/500 → 225/500, 211/568 → 232/568 |
| real_test accuracy | 37.15% → 40.85% |
| Test recovered / previously right lost | 42 / 21 |
| Test empty / split | 11 / 6 → 83 / 8 |
| Previously correct test words now empty | 10 |
| NATO, validation and test | 2/4 and 1/3 → 2/4 and 2/3 |
| Piper errors / 23,469, WER | 4,339 → 3,565, 18.49% → 15.19% |
| Exact transcripts / 2,325 | 832 → 973 |
| Decoder seconds, real_val | 1.9864 → 1.1129 |
| Decoder seconds, real_test | 2.3864 → 1.2984 |
| Decoder seconds, Piper | 53.9785 → 27.5838 |
| speech.zip | 367,781 → 368,043 B |

The actual run 3 WASM (542,759 B) with the old 140,500 decoder scored **1,523/2,325**
labelled Piper sequences, 1,271 correct nonempty, 655 wrong nonempty, 147 misses,
56 false triggers and 1 malformed JSON. Text took 22.306 s in Node. The new decoder
with run 4 on that speech checkpoint scored **1,646/2,325**. This is a combined
comparison. See the run 4 controls below to isolate the decoder. On the 17 WAVs, the
actual browser assets in Node had 30 errors, 8 typed agreements, 7 nonempty agreements,
3 different actions and 6 misses. Run 3 maps “amazon” to the browser even on clean
text, so three matching answers are questionable. Run 4 routes it to Prime Video.

### Protocol

Baseline here means the first audit's candidate, with single-word multiplier 0.5,
unadjusted blanks, window 10, beam 32, LM and bonus 0.5 and text run 4. All comparisons
keep the weights, classes, features and splits fixed. Small local CPU checks used the
existing recordings or cached logits. No new training, data generation, Modal calls or
deployment. Cost **$0 cloud**, local energy unmetered. Training steps and GPU time are
inapplicable throughout this follow-up. No new model parameters or larger KV caches.
Timings are single host runs with variable load. No board latency or peak SRAM claims.
All retained changes are practical engineering. There is no evidence of research novelty.

### Decoder results

Hypothesis: rare commands lose both at quiet phonemes and at sentence boundaries.
Keep the `corrigan38/lexicon.py` changes as a local candidate. Subtract 1.0 from the
blank only during decoding. Keep 5% of the two LM boundary terms for completed single
words. Do not rescore an empty winner. Require an original phone-over-blank peak of at
least 1.5 and reject a single word with a distinct runner-up less than 0.1 behind.
Keep 32 beams. Reduce the phone expansion window from 10 to 7. No second forward pass
or copied logits. `speech_metrics.py` includes all four changed constants and the window
in the cache fingerprint. Old hearing results require a fresh score.

| Cached metric | 110,000 before → now | 144,750 before → now |
|---|---:|---:|
| real_val exact / 500 | 195 → 218 | 198 → 235 |
| real_test exact / 568 | 209 → 225 | 210 → 224 |
| real_test accuracy | 36.80% → 39.61% | 36.97% → 39.44% |
| Test recovered / previously right lost | 38 / 22 | 38 / 24 |
| Test empty / split | 14 / 11 → 70 / 7 | 15 / 5 → 82 / 3 |
| Previously correct test words now empty | 9 | 12 |
| NATO val and test | 2/4 and 1/3 unchanged | 3/4 and 1/3 unchanged |
| Piper errors / 23,469 words | 3,999 → 3,510 | 3,790 → 3,269 |
| Piper WER | 17.04% → 14.96% | 16.15% → 13.93% |
| Piper exact transcripts / 2,325 | 900 → 1,012 | 949 → 1,059 |
| Decoder seconds real_val | 2.2095 → 1.2117 | 1.9904 → 1.0489 |
| Decoder seconds real_test | 2.9086 → 1.3626 | 2.3216 → 1.2157 |
| Decoder seconds Piper | 66.3811 → 29.4237 | 51.7860 → 27.0170 |

Above wall times exclude cache reading and text routing. Thresholds were explored on
real_val, every tenth Piper clip and the repeated 17 recordings. Test comparisons are
descriptive. Cache labels matched the manifest. Legacy caches lack model hashes, skip
microphone processing and include 52 truncated Piper samples. The seven NATO examples
cannot establish spelling reliability. The other two checkpoints are tabulated above.

### Full action sequences

Hypothesis: a transcription improvement only helps if the complete action sequence is
correct. Keep the new `corrigan38/speech_report.py` comparison. Each of the 2,325
synthetic utterances matched a held-out label via `speech.as_transcript`. Compare decoded
JSON arrays in order against those labels, after NATO spelling and number conversion.
Conflicting or missing labels fail the check. There are 308 negative examples and 2,017
positive examples with repeated voices. The corpus contains some questionable labels.
Wrong includes malformed JSON. False triggers are the wrong answers on negatives alone.

| Step | Decoder / router | Exact | Correct nonempty | Wrong nonempty | Missed | False triggers | Invalid JSON | Native C text seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 110,000 | old / old | 1,585 | 1,324 | 604 | 136 | 47 | 0 | 10.9527 |
| 110,000 | new / old | 1,649 | 1,391 | 550 | 126 | 50 | 2 | 11.0010 |
| 110,000 | old / new | 1,595 | 1,328 | 592 | 138 | 41 | 0 | 10.7719 |
| 110,000 | new / new | 1,659 | 1,395 | 538 | 128 | 44 | 2 | 10.9200 |
| 140,500 | old / old | 1,555 | 1,300 | 607 | 163 | 53 | 1 | 10.9286 |
| 140,500 | new / old | 1,635 | 1,375 | 553 | 137 | 48 | 0 | 11.0896 |
| 140,500 | old / new | 1,566 | 1,305 | 593 | 166 | 47 | 1 | 10.8262 |
| 140,500 | new / new | 1,646 | 1,381 | 540 | 139 | 43 | 0 | 11.4522 |
| 144,750 | old / old | 1,600 | 1,334 | 597 | 128 | 42 | 1 | 10.9071 |
| 144,750 | new / old | 1,667 | 1,403 | 529 | 129 | 44 | 0 | 10.9343 |
| 144,750 | old / new | 1,611 | 1,340 | 585 | 129 | 37 | 1 | 11.1500 |
| 144,750 | new / new | 1,679 | 1,409 | 516 | 130 | 38 | 0 | 10.7598 |

At 144,750, 124 sequences became correct and 45 regressed. At 110,000, 121 improved
and 47 regressed. The two invalid 110,000 outputs were a broken search string and an
unquoted level. **Never send malformed or unvalidated output to IR.** Python replay
confirmed the final C totals for 110,000 and 144,750. Including file reads, Python decode and text
took 29.474 + 24.483 s at 110,000 and 31.653 + 25.112 s at 144,750.

### Real microphone results

WAV through transcript in native Python. Text run 4. Typed agreement is a proxy.
Each row has one correct empty answer. The reference for bare “subtitles” yields
captions off, which may be unintended. No human action labels exist here.

| Step | Errors / 46 | WER | Same / 17 | Same nonempty | Wrong nonempty | Missed | Speech ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| 110,000 | 37 → 34 | 80.43% → 73.91% | 7 → 9 | 6 → 8 | 3 → 0 | 7 → 8 | 825.09 → 697.43 |
| 140,500 | 30 → 32 | 65.22% → 69.57% | 8 → 7 | 7 → 6 | 2 → 3 | 7 → 7 | 774.10 → 696.44 |
| 144,750 | 39 → 35 | 84.78% → 76.09% | 4 → 6 | 3 → 5 | 3 → 1 | 10 → 10 | 767.37 → 621.62 |

110,000 recovered “Netflix” and “Netflix on”. It stopped guessing HDMI 1 for an unclear
port. It still missed “can we put Netflix on please” and several loudness complaints.
144,750 recovered “put Netflix on” and “yo it's too loud”, but still chose component
for the longer Netflix request. **Hold the 140,500 release** based on
this small check. It turned “it's too loud” into an actionable stop. The original 54 synthetic silence, tone, impulse and noise controls
gave zero transcripts and zero actions before and after at both other steps. Wall time
was 1.456 → 0.683 s and 1.366 → 0.684 s, respectively. Measure real negative presses next.

### Router and footprint

Hypothesis: the generator extrapolates from isolated unrelated words and incomplete
input numbers. Keep the bounded grammar in `corrigan38/tv.py` and `runtime/c38_tv.h`.
`export.py` shares the word lists with C. `rounds.py` uses cache version tv-2. Fifteen
literal actions and four one-step directions bypass generation. Other isolated alphabetic
words must be in the supported standalone list. This can reject uncommon aliases.
HDMI 1–4 accepts digits, words and spaced letters. Blank, split and garbled short ports
abstain. No unconstrained fuzzy app matching. The 128-byte ASCII fast path still defers
longer and non-ASCII inputs. The preexisting volume and search rules remain.

| C run 4, same model | Exact before → now | Seconds before → now |
|---|---:|---:|
| First 500 held-out | 423 → 424 | 3.1904 → 2.6518 |
| Full 2,625 held-out | 2,083 → 2,084 | 16.4256 → 13.4153 |
| 180 probes | 147 → 147 | 0.8627 → 0.6911 |
| 43 single-word examples from pairs, diagnostic | 37 → 39 | 0.1112 → 0.0738 |
| Isolated NATO words returning no action | 14/26 → 26/26 | 0.2082 → 0.2543 |
| 16 ambiguous inputs returning no action | 7 → 16 | 0.0418 → 0.0042 |
| 19 literal and direction commands | 14 → 19 | 0.0518 → 0.0036 |
| 64 clear HDMI commands | 64 → 64 | 0.3045 → 0.0038 |
| 404 numeric and 101 spoken volume commands | 505 → 505 | 0.0079 → 0.0077 |

Only “left” changed across the full text holdout, from three presses to one.
The controls include stuck, power, barely, item, please, step, move, turn, turn it it,
and seven invalid or missing HDMI forms. The full text holdout still contains two invalid
outputs. The same 630 control cases and all recorded transcripts agreed between C and
Python. Reported times include process startup and vary with host load.

* Speech model 312,516 B, text model 482,888 B, lexicon 900,801 B raw and 114,643 B
  packed, all unchanged. TV tables 1,377 → 2,005 B. Model and table flash 930,918 →
  931,546 B, leaving 2,068,454 B before firmware. Text WASM 546,711 → 548,538 B.
  Final speech.zip 367,717 → 367,979 B. The 110,000 ZIP is 368,131 B.
* Shared workspace 133,360 B and proposed 16-bit mel storage 43,680 B still leave
  42,960 B of the 220,000 B allowance before FFT, audio, beam, stack and drivers.
  C routing uses the existing 128-byte input scratch and flash tables. No new heap.
  CTC search remains Python. No ESP32-S3 firmware build, memory high-water or latency
  was measured. Do not count the desktop preview as a firmware asset.

### Rejected experiments and the trial table

[Trial measurements](FINDINGS_TRIALS.csv) retain 378 rows including baselines and
repeated settings. Empty cells mean unmeasured. All are local inference experiments
using the previous router, zero cloud cost and unchanged deployed bytes and workspaces.
Runtime RAM of temporary host transforms was unmeasured. The working scripts were
outside the repository. Each feature trial starts from the same precomputed mels.
WER uses 46, 500 or 2,329 words respectively for clips, real_val or Piper stride 10.
The typed columns compare the model to its own typed answers. Do not interpret them
as human labels.

* **Reject global audio corrections.** In the level rows, l changes LEVEL, dynamic
  multiplies log-mels, tilt adds a linear band ramp from minus the stated value to plus
  that value, floor clamps relative to the global maximum, speed changes the assumed
  sample rate and stretch interpolates in time. The feature rows try frequency warping,
  single echoes at the given frame delay with log power offset −1.5, dropping 1–3 frames,
  frame gain compensation up to 6 log units times the coefficient, temporal interpolation
  and replacing the lowest 3 or 6 bands by frame mean minus 4. At stride 0.8, 110,000
  improved from 37 to 28 errors but lost an exact transcript and took 0.832 vs 0.672 s.
  Extending all clips would reduce the usable time window. No paired raw MSWC check.
* **Reject unrestricted blank penalties.** At 144,750, penalties 0/1/2/3/4/5 on the
  17 WAV logits gave 39/33/34/36/36/38 errors and 3/3/6/8/7/9 wrong actions.
  Timing of this isolated sweep was unmeasured. The weights and prior rows vary blank
  penalty and the single-word multiplier. Compare 244/500 with penalty 1 and multiplier
  zero against 198/500 originally. Removing all prior information creates homophone ties.
* **Reject weak confidence proxies.** Rejection rows test the raw peak over blank,
  margin over another finished transcript, acoustic advantage over an unfinished prefix
  or combined score margin over either competitor. Threshold −99 gives the control.
  At blank 1 and multiplier 0.05, an unconditional margin of 0.5 dropped 176/500
  transcripts. A 0.1 margin limited to single words plus peak 1.5 retains 235 correct,
  with 71 empty. Combined rows vary the single-word guard and window around this point.
* **Keep narrower phone expansion, reject smaller beams.** Pruning rows hold peak 1.5,
  margin 0.15 and multiplier 0.1. Window 10 → 7 with 32 beams kept 232 validation
  words and cut decoder time 2.333 → 1.154 s. Piper stride 10 errors rose 303 → 305.
  At window 8, 16 beams gave 353 errors vs 305 at 32 beams. No beam RAM saving claimed.
* **Reject guessing channels from bare numbers.** This would recover ten synthetic
  digit-only cases per checkpoint, but the new 144,750 decoder heard “can” as ten,
  “like” as nine and “moment” as one in MSWC. No activation rule shipped.
  **Reject blanket negation matching.** Of 93 held-out lines containing don't, dont,
  do not or never, 44 have nonempty labels. These two checks were corpus inspections
  with no runtime or training change.

### Reproduction and next check

Run from the repository root. S below reads only the existing cache location from the
project script. The local preview is an ignored artifact for this machine, with no
recordings included. It uses the existing browser UI, three sets of speech weights, one lexicon,
the new text WASM and a local copy of the cached Pyodide 0.28.3 and NumPy files.
It takes 16,927,084 host bytes, including 15,372,577 for that runtime. Each press runs
three models for comparison. Use only one checkpoint on the remote.

```sh
P=models/tv-remote-actions
S=$(sed -n 's/^S=//p' "$P/speech/tools/release.sh")
.venv/bin/python -m corrigan38.speech_report "$P" --baseline "$P/speech/snapshots/fix-140500" --gate 232 224 568
.venv/bin/python -m corrigan38.speech_report "$P" --cache "$S/cache-144750.npz" --split val --text-run 4
.venv/bin/python -m corrigan38.speech_report "$P" --cache "$S/cache-140500.npz" --split real_test --candidate "$P/speech/snapshots/fix-140500"
.venv/bin/python -m http.server 8038 --bind 127.0.0.1 --directory "$P/preview"
```

Open http://127.0.0.1:8038/ and use Speak or Open WAV. A headless Chrome check with
external name resolution disabled loaded the entire page locally. The Netflix WAV
produced Netflix at 110,000, silence at 140,500 and “nex” with no action at 144,750. In Node, Pyodide and
WASM agreed with the native actions on 50/51 checkpoint/clip combinations. Four
transcripts differed. Three differences yielded no action on either backend. On
140,500, Node abstained where native Python heard “stop” in “it's too loud”.
Host and browser decisions near a threshold are sensitive to numeric differences.
No new live microphone or IR test. 72 offline tests passed in 72.57 s, the localhost
test passed separately in 0.61 s, and Ruff lint and format checks passed.

For the next measurement, record fresh PTT sessions with explicit action labels and
include negative presses as well as successful commands. Compare valid actions per
positive press, false triggers per negative press, and misses separately. Reserve a
session for the final comparison. Keep all 17 existing clips out of training.

---

## First audit, historical baseline

**Update, about 23:15.** At the user's request, the browser speech model is now step 140,500
with this candidate decoder. With that decoder it scored 213/500 on real_val, 211/568 on
real_test, and 8/17 on the recordings. Browser text is still run 3. `export-candidate/model.wasm`
holds run 4 weights, not run 3. See `models/tv-remote-actions/speech/HANDOFF.md`.

**Keep the code changes as a candidate. Hold the browser release.** With the same
new decoder, step 144,750 beats 110,000 by **one** real word. The project requires at least
12 more on this 568-word set. Real sentence recognition remains the largest risk. No firmware
was flashed, no IR was emitted, and no new paid jobs or remote evaluations were started.

## Evidence and scope

The project is `models/tv-remote-actions`. The starting tree was already modified relative
to 6732886. Local sources include [the handoff](models/tv-remote-actions/speech/HANDOFF.md),
[snapshot scores](models/tv-remote-actions/speech/snapshots/scores.json),
[the final job](models/tv-remote-actions/speech/result.json),
[run 3](models/tv-remote-actions/runs/3/eval.json) and [run 4](models/tv-remote-actions/runs/4/eval.json).
These paths and the [candidate build](models/tv-remote-actions/export-candidate/README.md)
are in the ignored local project. The code, documentation and synthetic tests stand on their
own. The original export, docs binaries, project labels and training weights were left intact.

* Browser speech is step 110,000 and browser text is run 3. Local speech was 140,500 at
  inspection. The previously running job finished during the audit and saved 144,750.
  Local best text is run 4. Speech SHA-256 prefixes in that order are
  `3069bee232e6`, `bfe11b86e915`, `c726254a60bb`. Lexicon prefix is `12697be32259`.
* Baseline below uses beam 32, LM 0.5, word bonus 0.5 and loudest-10 levelling to 0.5.
  The original 110,000 entry in scores.json used LM 1.0. Its 120/568 must not be used
  to claim a gain here. The job's own [eval.json](models/tv-remote-actions/speech/eval.json)
  used the old decoder for remote results, scoring 135/568, 22 empty, NATO 1/3 on test,
  19.12% Piper WER and 72.42% typed agreement on 2,273 Piper clips.
* The separate cached sweep includes 2,325 Piper items, including 52 beyond the normal
  inference limit with the tail. Those cached logits were truncated at T. The training
  manifest contains 163,317 clips, plus 500 real validation and 568 real test words.
  MSWC validation and test use disjoint speakers. The final checkpoint was selected by
  real validation CTC loss. Repeated release comparisons mean test is no longer pristine.
* New measurements used local Python 3.12 on arm64 macOS, C99 with cc -O2 and native
  WebAssembly checks using Zig and Node. Every new experiment below cost **$0 in cloud
  charges**. Laptop electricity was unmetered. All weights and model workspaces were
  unchanged. Inference-only and reporting changes have no measured training-step delta.
  Timings are host observations, never board latency. Missing measurements are marked
  explicitly. **All wins are practical engineering. No research novelty is established.**

## 1. Accuracy and command reliability

### Completed one-word hypotheses

I tested whether two sentence-boundary penalties suppress rare standalone words.
In `corrigan38/lexicon.py`, keep the original beam and original decision to return blank.
If nonempty, rerank completed one-word hypotheses with `SINGLE_WEIGHT=0.5` on both boundary
log probabilities, effective weight 0.25. Keep the insertion bonus. No new model parameters.

The old sweep's cached arrays and labels were available as `cache-110000` and `cache-144750`
(.npz and .json), alongside `base-110000.json` and `base-144750.json` in the scratch directory
referenced by the project's `speech/tools/release.sh`. Their original real-word results were
reproduced before reranking. Labels match the local manifest. These legacy files lack embedded
model hashes. Replay tests **decoding only** and bypasses the new audio guard.

| Measure | 110,000 baseline → candidate | 144,750 baseline → candidate |
|---|---:|---:|
| real_val right / 500 | 169 → 195 | 176 → 198 |
| real_test right / 568 | 183 → 209 | 184 → 210 |
| real_test accuracy | 32.22% → 36.80% | 32.39% → 36.97% |
| Empty / split real_test outputs | 14 / 36 → 14 / 11 | 15 / 25 → 15 / 5 |
| NATO, validation + test | 2/4 + 1/3 → unchanged | 3/4 + 1/3 → unchanged |
| Piper WER, 2,325 cached | 17.03% → 17.04% | 16.14% → 16.15% |
| Piper exact word sequences | 901 → 900 | 951 → 949 |
| Real-test replay wall, new | 2.480 s | 2.256 s |
| Full Piper replay wall, new | 55.799 s | 50.505 s |

**Keep with trade-off.** Both checkpoints gained 26 words (+4.58 percentage points).
Four and three Piper transcripts changed respectively. NATO has only seven examples and
the test recognizer still gets only golf among charlie, golf and mike. No gain on acoustic
spelling has been demonstrated. Old gate 183 → 184 needs 195. Rebased gate 209 → 210
needs 221. The shipped browser still uses the original 183-word decoder.

**Rejected variants.** On final real_val, subtracting 25% or 50% of the one-word LM
penalty without protecting blank decisions gave 188 or 198 right, versus 176. On 110,000
test they gave 195 or 211 right, leaving 7 or 1 empty versus 14. On 144,750 test they
gave 196 or 211, leaving 11 or 1 versus 15. The stronger version changed original
abstentions and generated an extra action in the 110,000 synthetic controls. Blank
preservation was added after inspection, so these are exploratory comparisons.

### Direct listening and control cases

Listened to all 17 recordings at normalized playback gain only. Scoring uses original WAVs.
Labels remain untouched. “Netflix” and “can we put Netflix on please” are intelligible,
yet 140,500's greedy phonemes for the former stop at `nɛt` and the latter decodes to
“component”. “It's too loud” ends abruptly. “It is way too loud” has strong low-frequency
distortion. The three Amazon clips have similar audible starts but different word splits.
`clip-it` has a faltering onset before “loud”. `clip-up` is dominated by handling noise.
Its “thank you” label is uncertain and “thank” is out of vocabulary. There is no labelled
“up a bit” or numeric-volume WAV here. Those were text checks only.

Eight original 44.1 kHz WAVs have at least one exact signed PCM endpoint (82 samples total).
The existing resampled near-rail test, abs ≥ 0.999, flags nine. Neither count proves
where clipping occurred. Four clips end within 50 ms of the energy threshold and two
start within 50 ms. A near-edge event can be a handling transient.

| Snapshot | Errors / 46, before → after | WER | Same typed answer / 17 | Different, nonempty / 17 | Speech wall for 17 |
|---|---:|---:|---:|---:|---:|
| 110,000 | 37 → 37 | 80.43% → 80.43% | 7 → 7 | 5 → 3 | 785 → 736 ms |
| 140,500 | 32 → 30 | 69.57% → 65.22% | 7 → 8 | 4 → 2 | 736 → 741 ms |
| 144,750 | 40 → 39 | 86.96% → 84.78% | 3 → 4 | 5 → 3 | 711 → 688 ms |

These include both decoder and router changes, use text run 4 throughout and time WAV read
through transcript once per file. Agreement compares the model to itself on typed labels.
Two empty answers can agree. Remaining wrong actions on 144,750 include “source” for
“subtitles”, “component” for the Netflix request, and “yo 2” triggering navigation.
140,500 had the best local result of these three, but only its baseline real_test score
(192/568, 11 empty) is available. Do not promote on these 17 clips.

| Experiment and location | Results and disposition |
|---|---|
| Reject steady signals in `speech.py`, peak log-mel range <0.01 before levelling | Keep. Synthetic silence, one impulse, four tones (60/120/440/1000 Hz), and three Gaussian draws at each RMS 0.0001/0.001/0.01/0.1, seed 38, at 0.3/1/2 s. On 110,000 nonempty transcripts went 1 → 0, actions 0 → 0, 1.726 → 1.187 s. On final, transcripts 4 → 0, actions 2 false mutes → 0, 1.696 → 1.157 s. No guard rejection on the 17. Raw MSWC audio unavailable locally. Real room noise still needs testing. |
| First-order 100 Hz high pass before log-mels, offline only | Reject. 140,500 errors 32 → 32 and same 7, 1.026 → 1.079 s. 110,000 errors 37 → 38 and same 7, 0.989 → 1.044 s. |
| Trim to mean log-mel above 10th percentile + 3 with 20 frames of margin, offline only | Reject. Errors 32 → 33 on 140,500, 37 → 31 on 110,000. Both same 7. Same wall test 1.026 → 0.918 s and 0.989 → 0.905 s respectively. These two experiments include both text answers in the timing. |

For the next data experiment, collect speaker-separated PTT positives and matched no-command
negatives including clipped edges, casual requests, numeric levels and spelled searches.
Measure unintended actions per negative press and correct full action sequences with human
labels. Never train on the 17. Check capture gain and pre-roll before adding synthetic
distortion to training. No data generation or label edits in this pass.

### TV routing

`corrigan38/tv.py`, `runner.py`, `rounds.py`, `export.py`, `runtime/c38_tv.h` and
`runtime/c38_answer.h` apply bounded matching for the named action schema, cache the
new text evaluation separately by version, and generate shared C word lists. Unmatched
inputs retain model inference. “Up/down a bit” is assumed to mean one volume step.
Search terms of 2–32 ASCII letters are copied in lower case after speech spelling.
Spoken numbers outside the explicit grammar and longer sentences still rely on the model.

| Check | Run 3 baseline → candidate | Run 4 baseline → candidate |
|---|---:|---:|
| First 500 held-out, JSON equality | 415 → 415 (83.0%) | 423 → 423 (84.6%) |
| 180 area probes | 144 → 146 | 146 → 147 |
| Digits, 0–100 after turn the volume, set the volume, volume, set volume to | 368/404 → 404/404 | 389/404 → 404/404 |
| Set the volume + 101 canonical spoken numbers | 57 → 101 | 57 → 101 |
| Fragment and invalid-level abstentions | 7/24 → 24/24 | 9/24 → 24/24 |
| Up/down a bit | 0/2 → 2/2 | 0/2 → 2/2 |
| Search bat, bbc, cats, dune, jaws, xyz after spelling | 0/6 → 6/6 | 0/6 → 6/6 |

Both “turn the volume 10” and “set the volume 10” were empty in the demo but correct in
run 4. Both previously powered off for “turn it it”. Both now abstain and still turn off for
“turn it off”. Run 3 probe fixes were “volume at 68” and “set volume to one”. Run 4 fixed
“set volume to forty one”. Historical general search scores were 19/40 and 15/40.
The original 40-case harness was not rerun. The six spelling examples test query copying only.

The 24 negative inputs were empty text, turn it it, turn it, turn, turn it it it, turn the,
switch it, switch it it, turn the tv, uh turn it, please turn it it, this, move, it, um is in,
volume -10, set volume 101, volume 999, volume 1 0, set the volume 10.5, set the volume -1,
turn the volume, set volume and volume. This is a targeted regression set.

Native C run 3 timings including process startup for 404 numeric requests were 1.59843 →
0.00357 s. Held-out 500 took 3.01622 → 3.01869 s. Candidate run 4 took 0.00289 s
and 2.80013 s respectively. C matched all aggregate counts. One run 3 held-out output
differed between Python and C both before and after. Run 4 matched on all 680 and all
404 numeric requests. C99 routing tests additionally exercise all five prefixes in both
spoken and numeric forms, controls and fall-throughs.

## 2. Flash, SRAM and the C path

**Keep lossless packing.** `corrigan38/packing.py`, `export.py` and
`runtime/c38_lexicon.h` replace repeated strings and JSON objects on the target with a
breadth-first trie, contiguous terminal IDs, string offsets and sorted delta/count varints.
C reads flash directly. Checked all 1,497 words, 5,025 nodes, 2,240 endings and 23,649
observed bigrams plus 1,499 diagonal queries against Python. Largest absolute log-score
difference was 8.59e−7 or less. Warm host driver including I/O took 12.9 ms for the check.
There was no earlier C lookup time. Start-word lookup scans a potentially long row.
The lexicon struct is 88 bytes on this 64-bit host, projected 52 on a 32-bit ABI.
There is no heap copy. The binary assumes trusted, paired export assets.

| Asset or allocation | Before | Candidate |
|---|---:|---:|
| Speech weights, V43 d128 L6 H4 KV2 ffn384 T144 | 312,516 B | 312,516 B |
| Lexicon, raw source vs flash asset | 900,801 B | 114,643 B (−87.27%) |
| JSON inside browser archive, before compression | 900,801 B | 385,199 B |
| Browser zip, same 110,000 weights | 385,685 B | 367,869 B |
| Local final snapshot zip vs new export, 144,750 | 385,567 B | 367,717 B |
| Text weights, both runs | 482,888 B | 482,888 B |
| Text vocabulary arrays | 19,494 B | 19,494 B |
| TV routing tables | 0 B | 1,377 B |
| Run 3 WASM rebuilt with Zig -O2 -s | 542,759 B | 546,711 B (+3,952 B) |
| Model and table flash assuming raw JSON before | 1,715,699 B | 930,918 B |
| Speech / text workspace | 133,360 / 72,348 B | unchanged |
| Both workspaces live vs sequential reuse | 205,708 B | 133,360 B |

The 378,885-byte original `export/speech.zip` is an older build. The candidate zip keeps
the browser API and minifies JSON. With updated code and pretty JSON the 144,750 zip would
be 385,874 B. Compared parsed JSON and model bytes. The archive, its extracted members and
the text WASM are distribution formats and are excluded from firmware totals. Flash totals
also exclude code, other constants and alignment. Current source is documented in
[MODEL.md](docs/MODEL.md).

**Keep C acoustic inference and workspace reuse.** `runtime/c38_infer.h` shares the transformer
between text and `c38_speech.h`. `c38_answer.h` allows a larger shared workspace. A host C99
and C++17 check ran text → all 144 speech positions → text using the same 133,360 bytes.
Both text results were power_off. `tests/c/speech_main.c` and `tests/test_remote.py` cover
lookup and logits. On 140,500 and 144,750 the host C forward passes each matched 1,019/1,020
frame argmaxes and all 17 decoded transcripts using the Python beam. Max absolute logit
differences were 0.330 and 0.355. Host C forward including 17 subprocess launches took
0.2015 and 0.2013 s. Floating-point output is not bit-identical.

**Prototype only.** At 546 audio frames, 40 mel bands and a generated tail, float32
needs 87,360 B. Even a shared workspace then totals 220,720 B, 720 B above the project
budget before other buffers. A 16-bit feature buffer needs 43,680 B. Testing storage
round trips before levelling gave these word errors and typed matches, in step order
110,000 / 140,500 / 144,750.

| Buffer | Errors out of 46 | Same out of 17 | Transcripts changed | Host transcription seconds |
|---|---|---|---|---|
| Float32 | 37 / 30 / 39 | 7 / 8 / 4 | 0 / 0 / 0 | 0.707 / 0.648 / 0.634 |
| Float16 | 38 / 30 / 39 | 7 / 8 / 4 | 2 / 0 / 0 | 0.692 / 0.647 / 0.657 |
| Signed int16, round(x × 1024) | 37 / 30 / 39 | 8 / 8 / 4 | 5 / 0 / 1 | 0.680 / 0.649 / 0.633 |

Keep the reference in float32. The int16 prototype needs independent audio and range checks.
The stored training features below were already float16 before this work.

**Headroom is conditional.** Under `sizing.ESP32_S3` limits of 3,000,000 B flash and
220,000 B RAM, there are 2,069,082 B of flash before code and 42,960 B of RAM if features
are 16-bit and workspaces shared. Separate workspaces plus those features exceed the RAM
budget by 29,388 B. A 5.46 s mono PCM16 buffer alone needs 174,720 B. Stream into features
during PTT. Avoid retaining the full PCM recording. A 1 MiB app slot would leave only
117,658 B before code if all assets were embedded. Check the actual
[partition layout](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/partition-tables.html).
No S3 build, board timing or free-heap measurement was available. On board, check
`idf.py size`, internal 8-bit minimum free heap and largest free block under capture, decode
and IR load as described in [Espressif's memory guide](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-reference/system/mem_alloc.html).
Missing C pieces include capture, window/FFT/mel extraction, levelling, bounded CTC search,
number and NATO conversion, PTT and the 940 nm IR driver. Reserve stack, beam, DMA and
driver buffers before claiming a fit. Measure button release to IR and false actions per press.

## 3. Training speed and cost

**Historical run.** Existing L4 job completed 150,000 steps at batch 32 and LR 0.002.
Best real_val loss 1.4511 at 144,750. Training loop 6,313.6 s (42.091 ms/step including
validation). Remote wall reported 119 min, estimated $1.912, whole listen stage $2.2495.
Piper $0.329 and $0.338 cumulative through real data are included. The earlier sweep cost
$0.298 separately. These estimates belong to the existing job.

**Keep compact storage and remove per-step host round trips.** `voices.py` and `corpora.py`
already compute log-mels once per part. `speech.read_part(compact=True)` and
`listen_train.load_set` now keep float16 until the float32 batch copy. Scoring casts a
clip to float32. For the 28,152,488 source train frames referenced by the manifest,
backing arrays go from 4,504,398,080 to 2,252,199,040 B before tensor and Python overhead.
The estimate uses part lengths. Peak RSS was not measured. No GPU allocation reduction assumed.
Noise windows use tensor indexing, levelling counts frames independently per clip without
extracting a device scalar, and the loss crosses to the host on reporting steps. Retain
the original random offset, batch and augmentation distributions.

Bounded CPU microbenchmarks used two Torch threads, seed 38, the real speech shape, batch 32,
four sorted cached .npz files from the separate `tv-remote-command-parser` project
(1,024 clips), fixed dummy targets 1 through 10, fresh weights, 10 updates per process
and a 90-second process alarm. The first run per implementation and a before/after/after/before
repeat used 60 total local updates. No saved weights. All ten losses matched to five decimals
in each run, from 48.76917 to 6.70687. No WER inference follows from these dummy targets.

| Phase | Paired baseline medians, ms | Paired candidate medians, ms |
|---|---:|---:|
| Load four feature parts | 3.164, 3.407 | 2.282, 3.737 |
| Form a batch | 0.376, 0.229 | 0.280, 0.264 |
| Augment | 15.736, 15.167 | 15.126, 15.552 |
| Forward, CTC, backward and optimizer | 164.631, 143.727 | 143.881, 143.409 |
| Total step | 180.454, 159.427 | 160.723, 158.654 |
| Validation batch of 32 | 56.463, 56.283 | 55.690, 55.538 |

Medians omit the first observation. Nine timed steps totaled 1.637 and 1.452 s before,
1.442 and 1.453 s after. Speed variation precludes claiming faster GPU training.
For a separate host inference breakdown on 140,500, median WAV read/resample, mel,
forward and beam were 2.670, 0.472, 25.238 and 13.076 ms before versus 2.680,
0.454, 25.084 and 11.530 ms after in the adjacent pair.

**Keep the beam implementation cleanup.** Combine repeat and blank contributions, skip
unneeded negative-infinity merges and avoid word expansion on blank-only frames.
Before changing the scoring rule, four alternating runs on 97 cached 91,500 examples
(17 local, first 40 Piper and first 40 real_val) gave identical transcripts and median
1.392 → 1.257 s (−9.7%). This speeds CPU evaluation. No change to the number of training steps.

**Deferred.** The handoff's L4 profile measured 1.4 ms batching, 4.6 ms augmentation,
34.8 ms model, 40.8 ms total and 32% GPU activity. Use CUDA events on a capped future
run to separate kernels from host work. The following projections use the repository
estimate of $0.00026772/s, fixed 4.8 million clip presentations and exclude evaluation,
startup and data prep. They are neither quotes nor measurements of convergence.

| Batch | Observed historical clips/s | Projected steps | Seconds | Estimated L4 |
|---|---:|---:|---:|---:|
| 32 | 784.3 | 150,000 | 6,120 | $1.638 |
| 64 | 1,464 | 75,000 | 3,279 | $0.878 |
| 128 | 1,639 | 37,500 | 2,929 | $0.784 |

Test 64 first with equal examples, matched validation cadence and patience in examples,
then compare real_val loss and Piper WER. Larger batches change update count and mixing.
Length buckets could reduce padding but would also change the babble source. No default
batch change, DDP, second cache or additional training job. Historical beam 64 took
57.2 vs 27.7 ms/clip at 91,500, improved Piper WER 17.8% → 15.9% but kept 154/568 and
9/17. Rebalanced counts yielded 156/568. Neither was adopted.

## 4. Training UX, failure inspection and safeguards

* **Keep** `listen_train.py`, `listen.py`, `speech_metrics.py` and `modal_gpu.py` changes.
  Previously the remote log stayed in the container and a stale score could be reused.
  The trainer now returns train_log.jsonl, reports device, batch, steps, startup/load time,
  loss, LR, average step ms and clips/s excluding validation, cumulative validation seconds,
  ETA, best step and stop reason. Held-out time prints separately. Nonfinite loss fails.
  A fingerprint covers the weights, lexicon, manifest and decoder settings. Incomplete
  real_test fails scoring. A subsequent paid listen can re-score legacy files.
* **Keep** the `cli.py` time cap for listen, temporary job directories and a trainer subprocess
  watchdog. Previously a 10-second budget could request a minimum 60 seconds of training.
  A fake call now gives 8 seconds to the schedule and 10 seconds to the subprocess.
  A sleeping test process is stopped at the configured 0.1-second cap. Nonzero exits fail,
  and a separate test preserves completed weights if scoring times out. Provider startup,
  data preparation, parallel synthesis, pronunciation and billing are outside this watchdog.
  Budget accounting remains an estimate. No live Modal billing or GPU timing was tested.
* **Keep** `speech_report.py` and the updated README and model spec. Reports show WAV
  references, transcripts, rail counts, edits and actual vs typed actions only on request.
  Cache replay validates alignment and class count. The gate reports exact counts and makes
  no release. No user recordings, tokens or credentials go into the export.
* **Verification.** 70 offline tests passed in 67.23 s. The sandbox blocked the existing
  localhost server test, which passed separately in 0.63 s with socket permission.
  Ruff lint and formatting passed. The fake speech pipeline exercises 20 local steps,
  scoring, zip isolation and resume. No real project training was launched.

Reproduce locally from the repository root with the existing project. The gate counts
below are for the matched candidate decoder. The last command needs the original cached
.npz and companion .json labels at the path provided by the caller.

```sh
P=models/tv-remote-actions
uv run python -m corrigan38.speech_report "$P" --baseline "$P/speech/snapshots/fix-110000" --gate 209 210 568
uv run python -m corrigan38.speech_report "$P" --baseline "$P/speech/snapshots/fix-140500"
uv run pytest -q tests/test_remote.py tests/test_speech.py
uv run python -m corrigan38.speech_report "$P" --cache "$CACHE" --split real_test
```

### Local browser trial, 13 December 2026

[Try the 20k comparison](http://127.0.0.1:8041/trial-20k.html). Served from
`models/tv-remote-actions/preview` on loopback. `trial-20k.html` compares
`speech-20k.bin` (312,516 bytes, ema20000) with the existing room.zip model
on the same input and room.wasm router. Selected for 478/738 positive matches
vs 450/738, with 13 vs 9 false triggers out of 180. Local Chrome WAV smoke
test recognized Netflix on both models (110 vs 86 ms, single browser run).
“Turn it it” returned an empty array. Microphone capture was not tested.
No firmware, default model, device memory or paid compute change.

### Browser release d241c90, 13 December 2026

After the user's local trial and explicit deployment request, published the
20k checkpoint and compact router to GitHub Pages. This supersedes the
earlier browser hold. The hardware recommendation is unchanged. Browser
only, no IR. Existing accuracy and false-trigger trade-offs above apply.
`docs/app.js` and `docs/index.html` use versioned URLs. Speech ZIP
368,131 → 367,920 B, WASM 542,759 → 427,327 B. Local Chrome using cached
Pyodide returned Netflix for the sample WAV (100 ms speech, 9.1 ms routing)
and rejected “turn it it”. All four live files matched the tested release
byte for byte. No training or compute charges.

### Local demo redesign

The new `docs/demo.html` puts the size claim and voice controls first.
`docs/index.html` forwards existing links. `docs/style.css`, `docs/wave.js`
and `docs/app.js` add the responsive interface and a live mic signal.
Tested Chrome at 1280 and 390 px, simulated mic start/stop, recorded Netflix
WAV and typed volume example. Both published model files remain byte-identical.
No training, new inference dependency, board memory change or paid compute.
