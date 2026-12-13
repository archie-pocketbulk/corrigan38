# corrigan38 model spec v1

One architecture, implemented three times: the PyTorch trainer `corrigan38/train.py`, the numpy reference `corrigan38/reference.py` and the C runtime `corrigan38/runtime/c38_infer.h`.
They must agree; `tests/test_parity.py` checks them against each other.

## Config
`V` vocabulary, `d` width, `L` layers, `H` query heads (head size `hd = d/H`, even), `KV` key/value heads (optional, default `H`; `H` must be a multiple of `KV`), `ffn` hidden width, `T` context. `d` and `ffn` are multiples of 4.
With `KV < H` (grouped-query attention) query head `h` reads key/value head `h / (H/KV)`; the key/value cache shrinks by `H/KV`.
Special ids: `0 pad`, `1 bos`, `2 eos`, `3 sep`, `4 body`. Ids `5..260` are the 256 raw bytes, ids `261..` are whole-word pieces (see the tokenizer, `wb1`).
The input and the output are each encoded with one leading space.

A `generate` sequence is `[bos, sep, ...input..., body, ...output..., eos]`. Generation feeds `[bos, sep, ...input..., body]` and samples until `eos` or `T`.

A `decide` sequence is `[bos, sep, question, ...input..., body, answer, eos]` for each `yes_no` or `choice` question. `question` is the piece `[id]` of one of the task's questions and `answer` is the piece ` option` of one of its options (a `yes_no` question has the options `yes` and `no`). Both are always single pieces. A decision feeds `[bos, sep, question, ...input..., body]` and takes the softmax over the logits of that question's option tokens: one pass, no sampling. Training puts the loss on the answer token only.

## Weights
* Embedding `E`: int8 `[V][d]` with a float32 scale per row `s[v]`; the float embedding is `E[v][j] * s[v]`. The output head is the same matrix (tied).
* Per layer: RMSNorm gains `n1[d]`, `n2[d]` (f32); four ternary matrices `qkv [d + 2*KV*hd][d]`, `wo [d][d]`, `w13 [2ffn][d]`, `w2 [d][ffn]` with one f32 scale `gamma` each.
  A ternary weight is -1, 0 or +1. `gamma` is the mean |W| of the latent weights they were rounded from.
* Final RMSNorm gain `nf[d]` (f32).

## Forward pass for one token at position `pos`
```
x = E[token] * s[token]                                   (float32, d)
for each layer:
    h = rmsnorm(x, n1)
    qkv = tmatvec(qkv, h)                                 # q = qkv[0:d] (H heads), k = qkv[d:d+KV*hd], v = qkv[d+KV*hd:] (KV heads each)
    rope(q), rope(k)  per head, position pos
    cache k, v (int8, see below);  per query head h with kv head j = h/(H/KV): a = softmax(q_h . k_j,t / sqrt(hd)) over t <= pos;  o_h = sum a_t v_j,t
    x = x + tmatvec(wo, o)
    h = rmsnorm(x, n2)
    ab = tmatvec(w13, h);  g = ab[0:ffn];  u = ab[ffn:2ffn]
    x = x + tmatvec(w2, silu(g) * u)
logits[v] = s[v] * sum_j E[v][j] * rmsnorm(x, nf)[j]
```
* `rmsnorm(x, w) = x * (mean(x^2) + 1e-6)^-1/2 * w`
* `tmatvec(W, h)`: quantise the input `s = 127 / max(max|h|, 1e-5)`, `q_j = clamp(round_half_even(h_j * s), -128, 127)`;
  `out_r = gamma * (1/s) * sum_j W[r][j] * q_j`  (the sum is an exact integer).
* `rope`: for each head, `i in 0..hd/2`: `f = 10000^(-2i/hd)`, `a = pos*f`, `(x_i, x_{i+hd/2}) -> (x_i cos a - x_{i+hd/2} sin a, x_i sin a + x_{i+hd/2} cos a)`.
* `silu(z) = z / (1 + e^-z)`.

## The key/value cache
Each token's key (after rope) and value are stored per key/value head as int8 with one float32 scale: `sc = max(max|x|, 1e-8) / 127`, `q = clamp(round_half_even(x / sc), -127, 127)`, and attention reads `q * sc`. (The numpy reference can also run a float32 cache, `kv8=False`, which matches PyTorch exactly; the trained model does not depend on the choice.)

## File `model.bin` (little endian, every section padded to 4 bytes)
```
"C381", u32 version = 1, i32[10] = V d L H ffn T bos eos sep body       (version 2 appends i32 KV, and the data starts at byte 52 instead of 48; version 1 means KV = H)
emb   int8[V*d] | emb_scale f32[V]
per layer: n1 f32[d] | n2 f32[d] | gamma f32[4] (qkv wo w13 w2) | qkv | wo | w13 | w2
nf    f32[d]
```
Ternary matrices are row-major with `(w + 1)` in two bits, four inputs per byte: byte `j` of a row holds inputs `4j..4j+3` in bits `0-1, 2-3, 4-5, 6-7`.
Row length in bytes is `in/4`.

## Memory on a microcontroller
Flash: the whole file, `48 or 52 + pad4(V*d) + 4V + L*(8d + 16 + pad4((d+2*KV*hd)*d/4) + pad4(d*d/4) + pad4(2*ffn*d/4) + pad4(d*ffn/4)) + 4d` bytes.
RAM: one workspace, `C38_WS_BYTES_FOR(V, d, L, ffn, T, KV, hd)` in `c38_infer.h` =
`4*(2*L*T*KV + 5d + 2*KV*hd + 3ffn + T + V + hd) + max(d, ffn) + 2*L*T*KV*hd + 4` bytes:
the int8 key/value cache with one float scale per token and head, plus the activation vectors. `corrigan38/sizing.py` uses the same formulas and the tests check both against the C.

## Entities (learned tagging)
A task may name entity types (`NAME`, `ROOM`, ...; at most 5). The same model then learns to find them, with no extra weights. The tag pieces are `<O>`, then `<B:TYPE>` and `<I:TYPE>` for each type in order; tag number `0` is O, `2t+1` is B and `2t+2` is I of type `t`.

A tag sequence is `[bos, tag, sep, ...input..., sep, ...input..., eos]`, where `tag` is the piece `<tag>` (generate tasks) or `[id]` of the task's `entities` question (decide tasks), and the input is encoded with one leading space, twice. The second copy can see the whole first copy, so a causal model tags with context from both sides. Training puts the loss on the second copy only: at the position of each of its tokens, a softmax over the tag pieces' logits with that token's tag as the target. `eos` is never learned; it only lets the last token have a logit. Words spelled as bytes are tagged per byte. The input is cut to `(T - 3) / 2` tokens.

Each token covers bytes of the input: its own bytes, minus the leading space of a word piece. A token that is only white space is always O. The tail bytes of a UTF-8 character (`10xxxxxx`) take the I tag of the open span, or O when none is open, so a span never splits a character. Spans are built left to right: B starts a span; I extends the open span when it has the same type and otherwise starts one; O closes it.

`c38_entities` runs the tag sequence and, at the second copy, scores only the tag rows of the tied output layer, so tagging costs one prefill of about twice the input. `corrigan38/entities.py` and `reference.tags` do the same in Python; `tests/test_entities.py` checks that both give the same spans.

Training data: the teacher lists each pair's entities as `{"text", "type"}`. Code finds every whole-word occurrence of each text in the input (ASCII case-insensitive; a word character is a letter, a digit or a non-ASCII byte; longer texts first). A pair is dropped when a text is not in the input, when a span cuts through a token, or when it holds a white space token.

## Placeholders (`generate` tasks with entities)
The model only ever sees and writes markers such as `<DEVICE_1>`, `<ROOM_1>`; the surrounding code finds the values with the tag pass, swaps them for markers before the model runs and puts them back afterwards. The tokenizer treats `<NAME_k>` (optionally preceded by a space) as one piece.
* Spans are replaced left to right. A value (its exact bytes) gets the next free index of its type (`k = 1, 2, 3`) the first time it appears; the same value reuses its marker. A value beyond the third of its type stays literal.
* The answer to a training pair is rewritten with the same markers: each value of the input, matched as a whole word and ASCII case-insensitive, becomes its marker. A value the input did not have stays literal.
* Filling replaces `<NAME_k>` in the model's reply with the value as written in the input. Unknown markers stay as written.
`corrigan38/runtime/c38_slots.h` and `corrigan38/slots.py` implement exactly this; `tests/test_entities.py` checks they agree.

## Speech to text
`corrigan38/speech.py` is the numpy reference, `corrigan38/lexicon.py` turns phonemes into words and `corrigan38/listen_train.py` trains the model; `tests/test_speech.py` checks they agree. The C acoustic step and packed lexicon are described below.

Front end: 16 kHz mono audio in [-1, 1]. Frame `n` is samples `160n .. 160n+399` times a symmetric Hann window (`np.hanning(400)`), zero-padded to a 512-point real FFT. The power `|X_k|^2`, `k = 0..256`, goes through 40 triangular filters evenly spaced on the mel scale `2595 log10(1 + f/700)` from 20 to 7600 Hz: 42 edges, filter `m` rises from edge `m` to `m+1` and falls to `m+2`. A frame's features are `ln(mel power + 1e-6)`. Before the model hears a clip (with its silent tail, below), every feature is shifted by the same amount so that the mean energy of the clip's 10 loudest frames (a frame's energy is the mean of its 40 features) is 0.5. A quiet microphone then sounds like the training audio. The tail is `ln 1e-6`, the lowest a feature can be, so it is never among the 10 while the clip has sound; in training the silence and noise put around a clip are left out of the 10 by position, so a short word is levelled the same way in training as when it is heard.

Model: four frames side by side (160 values, frame after frame) make one step of 40 ms. `x = tmatvec(proj, frames)`, then the layers of the forward pass above (causal, rope, int8 key/value cache), then `logits[v] = s[v] * sum_j E[v][j] * rmsnorm(x, nf)[j]`. Class 0 is the CTC blank and class `n` is phoneme `n` of `classes` in `speech/lexicon.json`. 30 frames of silence (`ln 1e-6`) follow the audio, because a causal model writes a phoneme just after it hears it.

Phonemes are Piper's espeak-ng IPA, one Unicode code point each after NFD, without combining marks, stress `ˈˌ`, length `ː`, linking `ʲ` and punctuation. A training target is the phonemes of the whole line run together with no word gaps, because espeak itself runs words together (`on the` is `ɔnðə`). Training picks the model with the lowest CTC loss on about 500 real MSWC test clips whose speakers MSWC never trained on, and stops after 20,000 steps with no better one; the rest of those speakers' clips (about 570) are only heard, for the share of real words right. Real recordings get espeak's phonemes for their text: an MSWC word clip gets the American voice's form of the word alone, and a LibriTTS sentence (at most 5 s) the American voice's phonemes for its normalized text.

Words (`corrigan38/lexicon.py`): the vocabulary is the text model's word pieces in lower case without punctuation, plus the number words and the NATO alphabet (`alpha` .. `zulu`, with `juliet` and `xray`). Each word's pronunciations are each voice's for the word alone (American `en-us` and British `en-gb-x-rp` espeak) and each form Piper used for it at least twice, within `max(1, len // 3)` edits of one of those, inside a training line where the words and the space-separated phoneme groups line up one to one. The pronunciations make a trie; a node lists the words that end there. A bigram over the training inputs, with start and end marks and Witten-Bell smoothing (`P(w|v) = (c(v,w) + T(v) P(w)) / (c(v) + T(v))`, `T(v)` the number of different words after `v`, `P(w) = (c(w) + 1) / (N + V + 2)`), scores word sequences.

Decoding uses a CTC prefix beam search over hypotheses `(words, trie node)`. Each stores
blank and non-blank log scores. Keep the 32 best by acoustic score plus LM. At each step,
subtract 1.0 from the blank log probability. Extend with phones strictly less than 7.0
below the best adjusted score. Blank and repetitions remain possible regardless of that
cutoff. A new phone moves down the trie or starts a new word after a word end. Committing
a word adds `0.5 * log P(w|v) + 0.5`. At completion only the root or a word end qualifies.
Add `0.5 * log P(end|w)` before the final selection below.

Numbers (`corrigan38/spoken_numbers.py`): the speech model knows no digits. Before Piper reads an input and before it becomes a target, each run of digits becomes words: `0..999999` as `one hundred forty three` (no "and"), and a run with a leading zero or more than six digits digit by digit (`007` is `zero zero seven`). After decoding, number words go back to digits, greedily left to right: `ones` or `teen` may be followed by `hundred` or `thousand`; `tens` by `ones` or `thousand`; `hundred` by `ones`, `teen`, `tens` or `thousand`; `thousand` by `ones`, `teen` or `tens`; `zero` by nothing. `hundred` needs the number so far below 20, `thousand` may come once, and `and` is skipped between `hundred`/`thousand` and a word that may follow it. Any other word ends the number, so `five six` is `5 6`. Before the numbers, each run of two or more NATO words becomes the word of their first letters (`bravo alpha tango` is `bat`); one alone stays a word. The bigram also counts every pair of NATO words as a sentence of its own.

File `speech/model.bin`: a model.bin (V = phonemes + 1, `bos eos sep body` = 0) whose embedding rows are the CTC head, followed by `gamma f32` and the ternary projection `[d][160]` in the same 2-bit packing (`40d` bytes). Flash is the model.bin formula plus `4 + 40d`, plus the lexicon and bigram; RAM is the workspace above plus the front end's buffers and the beam.


### Speech export and board integration

Require at least one frame in which a phoneme exceeds the unadjusted blank by 1.5 or more.
If the adjusted beam chooses silence, return an empty transcript. Otherwise rescore the
finished hypotheses once. A single word keeps 5% of the original start and end LM terms
and the full word bonus. Reject a single word if any different completed transcript is
less than 0.1 log units behind. Alternate pronunciations of the same word do not compete.
These thresholds are empirical. They do not estimate the probability of a correct action.
Speech with no frames or a range below 0.01 in the per-frame maximum log-mel value returns
an empty transcript before levelling. This handles silence and near-constant test tones.

The export supplies `speech.bin` (byte-identical to speech/model.bin) and `lexicon.bin`.
Use trusted assets from the same export, memory mapped or embedded in flash. Keep the JSON
source for training and the Python decoder. The C code uses little-endian model data.

* Include `c38_speech.h`. Call `c38_speech_init(&m, bin, bytes, workspace, capacity)` with
  `c38_workspace_bytes(bin)` bytes. A smaller workspace holds fewer steps, so `m.T` drops
  and the model hears shorter clips. This model needs max(d, ffn) of at least 160
  for the projection. A nonzero result indicates failure. For each group of four levelled
  log-mel frames, pass 160 floats to `c38_speech_step(&m, frames, pos)`. Start at position
  zero for each clip and increment by one. Consume the V logits before the next call.
  A position outside [0, T) returns NULL. Append the silent tail before stacking.
* Include `c38_lexicon.h`. Call `c38_lexicon_init(&lex, bytes, size)`, check success (zero)
  and check `lex.classes == m.V`. Start at node zero and use `c38_child` with a class ID.
  Read word IDs with `c38_ending` starting at index zero. Both return −1 if absent.
  `c38_word` returns the spelling in flash. `c38_word_score` returns the natural log
  probability, before LM weighting. The start and end IDs are W and W+1.
* Define `C38_WORKSPACE_BYTES` before including `c38_answer.h` to enlarge its static
  `c38_workspace` for sharing. Size to the larger workspace, use a separate speech
  model struct and run the two phases sequentially. The next phase destroys the prior KV cache.
  The default allocation remains text only. Both headers use caller-owned storage.
* Or include `c38_hear.h`, which does all of the above from 16 kHz 16-bit samples, as
  `speech.hear` does. `c38_mel.h` is the front end and `c38_beam.h` the CTC search. Call
  `c38_hear_init(&h, speech, bytes, lexicon, size, workspace, capacity)` once, then
  `c38_hear(&h, samples, count, text, max)`. It returns 0, −1 for a clip longer than the
  workspace lets the model hear or a full `text`, and −2 when the search holds more than
  1,536 candidates or 24 words. It reads the clip twice, once to level it and once to hear
  it, so it keeps no features. A `c38_hearing` takes about 46 KB beside the workspace.
  Export writes both assets into `speech.h` in the sketch, with `C38_SPEECH_WS_BYTES`.
* `c38_bench.h` times one clip through the front end, `c38_hear` and `c38_answer`, and prints
  the `BENCH` line `corrigan38.bench` reads. `c38_hear` runs the front end twice, so the
  speech model and the search take its time less two front-end passes. `bench.c` runs it on
  a computer and `examples/tv-remote/board.ino` on the board.
* Firmware still needs the microphone and IR driver. See
  [the measured scope](../FINDINGS_LOG.md) for the memory budget and host parity results.
  Measure the linked application on the target board.

#### C3L1 layout

Packed values have no padding. The 20-byte header contains magic `C3L1`, four little-endian
u16 counts (words W, nodes N, terminal word IDs E, classes) and two u32 values (total bigram
count and file size). Class IDs directly index model outputs. The tables follow in this order.

1. N label bytes in breadth-first order, then N+1 u16 child boundaries and N+1 u16
   terminal boundaries. Each pair of adjacent boundaries is a half-open interval.
2. E terminal word IDs (u16), W+1 byte offsets (u16) and NUL-terminated UTF-8 word strings.
3. W+2 rows, each with a u32 byte offset from the pair stream, a u16 follower count,
   a u32 outgoing total and a u32 incoming total.
4. Per row, increasing follower IDs encoded as pairs of unsigned base-128 integers,
   least significant group first, with the high bit indicating continuation. The first
   value is the ID minus the previous ID minus one (previous starts at −1). The second
   is the exact count. A lookup scans only that row and applies Witten-Bell smoothing.

The TV fast path is enabled for the named generate task with the matching actions. Its C
word tables come from `tv.py`. Both paths normalize ASCII case and whitespace for inputs
shorter than 128 bytes, and defer unmatched commands to the model. A search shortcut accepts
one alphabetic term of 2 to 32 characters except “for”, “please” and “now”.
For an isolated alphabetic word (including apostrophes), `DIRECT` names literal actions,
`DIRECTIONS` selects one navigation step and `STANDALONE` admits other known commands
to the text model. Other isolated words yield an empty array. A short HDMI request with
an explicit port 1 through 4 supports either “HDMI” or “H D M I”. Missing or garbled
single-token ports and split digit strings yield an empty array.
