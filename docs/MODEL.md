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
