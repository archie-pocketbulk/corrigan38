/* c38_infer.h: run a corrigan38 model.bin (docs/MODEL.md). C99, no malloc, no file I/O.
 *
 *     static uint8_t ws[C38_WS_BYTES];
 *     c38_model m;
 *     c38_init(&m, c38_model_data, ws, sizeof ws);
 *     int count = c38_generate(&m, prompt, n, out, max_out, 0.0f, 1, 1);
 */
#ifndef C38_INFER_H
#define C38_INFER_H
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define C38_WS_BYTES_FOR(V, d, L, ffn, T, KV, HD)                                              \
    (4 * (2 * (size_t)(L) * (T) * (KV) + 5 * (size_t)(d) + 2 * (size_t)(KV) * (HD) +             \
          3 * (size_t)(ffn) + (size_t)(T) + (size_t)(V) + (size_t)(HD)) +                        \
     ((d) > (ffn) ? (size_t)(d) : (size_t)(ffn)) + 2 * (size_t)(L) * (T) * (KV) * (HD) + 4)

typedef struct {
    int V, d, L, H, KV, ffn, T, bos, eos, sep, body;
    long tokens;
    const uint8_t *emb, *emb_scale, *layers, *final_norm;
    size_t layer_bytes, matrix_offset[4];
    float *k_scale, *v_scale, *x, *h, *qkv, *ab, *o, *tmp, *gu, *att, *logits, *cos, *sin;
    int8_t *q8, *k_cache, *v_cache;
} c38_model;

static inline float c38__f32(const uint8_t *p, size_t i)
{
    float v;
    memcpy(&v, p + 4 * i, 4);
    return v;
}

static inline int c38__i32(const uint8_t *p, size_t i)
{
    int32_t v;
    memcpy(&v, p + 4 * i, 4);
    return (int)v;
}

static inline size_t c38__pad4(size_t n)
{
    return (n + 3) & ~(size_t)3;
}

static inline int c38__kv_heads(const uint8_t *bin)
{
    return c38__i32(bin, 1) == 2 ? c38__i32(bin, 12) : c38__i32(bin, 5);
}

static inline size_t c38_workspace_bytes(const uint8_t *bin)
{
    const int d = c38__i32(bin, 3);
    const int hd = d / c38__i32(bin, 5);
    return C38_WS_BYTES_FOR(c38__i32(bin, 2), d, c38__i32(bin, 4), c38__i32(bin, 6),
                            c38__i32(bin, 7), c38__kv_heads(bin), hd);
}

static inline void c38__map_weights(c38_model *m, const uint8_t *p)
{
    const size_t d = (size_t)m->d, ffn = (size_t)m->ffn;
    const size_t kvd = (size_t)m->KV * (d / (size_t)m->H);
    const size_t rows[4] = {d + 2 * kvd, d, 2 * ffn, d};
    const size_t cols[4] = {d, d, d, ffn};
    size_t offset = 8 * d + 16;
    for (int j = 0; j < 4; j++) {
        m->matrix_offset[j] = offset;
        offset += c38__pad4(rows[j] * cols[j] / 4);
    }
    m->emb = p;
    m->emb_scale = p + c38__pad4((size_t)m->V * d);
    m->layers = m->emb_scale + 4 * (size_t)m->V;
    m->layer_bytes = offset;
    m->final_norm = m->layers + (size_t)m->L * offset;
}

static inline float *c38__take(float **cursor, size_t count)
{
    float *start = *cursor;
    *cursor += count;
    return start;
}

static inline void c38__carve_workspace(c38_model *m, void *ws)
{
    const size_t d = (size_t)m->d, ffn = (size_t)m->ffn, hd = d / (size_t)m->H;
    const size_t kvd = (size_t)m->KV * hd, cache = (size_t)m->L * (size_t)m->T;
    float *f = (float *)(((uintptr_t)ws + 3) & ~(uintptr_t)3);
    m->k_scale = c38__take(&f, cache * (size_t)m->KV);
    m->v_scale = c38__take(&f, cache * (size_t)m->KV);
    m->x = c38__take(&f, d);
    m->h = c38__take(&f, d);
    m->qkv = c38__take(&f, d + 2 * kvd);
    m->ab = c38__take(&f, 2 * ffn);
    m->o = c38__take(&f, d);
    m->tmp = c38__take(&f, d);
    m->gu = c38__take(&f, ffn);
    m->att = c38__take(&f, (size_t)m->T);
    m->logits = c38__take(&f, (size_t)m->V);
    m->cos = c38__take(&f, hd / 2);
    m->sin = c38__take(&f, hd / 2);
    m->q8 = (int8_t *)f;
    m->k_cache = m->q8 + (d > ffn ? d : ffn);
    m->v_cache = m->k_cache + cache * kvd;
}

/* 0 on success, -1 for a file that is not a model, -2 for a workspace that is too small */
static inline int c38_init(c38_model *m, const uint8_t *bin, void *ws, size_t ws_bytes)
{
    int *fields[10] = {&m->V, &m->d, &m->L, &m->H, &m->ffn, &m->T, &m->bos, &m->eos, &m->sep,
                       &m->body};
    const int version = c38__i32(bin, 1);
    if (memcmp(bin, "C381", 4) != 0 || (version != 1 && version != 2))
        return -1;
    if (ws_bytes < c38_workspace_bytes(bin))
        return -2;
    for (int i = 0; i < 10; i++)
        *fields[i] = c38__i32(bin, 2 + (size_t)i);
    m->KV = c38__kv_heads(bin);
    m->tokens = 0;
    c38__map_weights(m, bin + (version == 2 ? 52 : 48));
    c38__carve_workspace(m, ws);
    return 0;
}

static inline void c38__norm(const float *x, const uint8_t *gain, float *out, int d)
{
    float sum = 0;
    for (int i = 0; i < d; i++)
        sum += x[i] * x[i];
    const float r = 1.0f / sqrtf(sum / (float)d + 1e-6f);
    for (int i = 0; i < d; i++)
        out[i] = x[i] * r * c38__f32(gain, (size_t)i);
}

static inline float c38__quantise(int8_t *q, const float *h, int n)
{
    float max = 0;
    for (int j = 0; j < n; j++)
        max = fabsf(h[j]) > max ? fabsf(h[j]) : max;
    const float scale = 127.0f / (max > 1e-5f ? max : 1e-5f);
    for (int j = 0; j < n; j++) {
        const float v = nearbyintf(h[j] * scale);
        q[j] = (int8_t)(v > 127 ? 127 : v < -128 ? -128 : v);
    }
    return scale;
}

/* out[r] = gamma / scale * sum_j W[r][j] * q[j], with W ternary, packed 4 per byte */
static inline void c38__tmv(c38_model *m, const uint8_t *W, int rows, int cols, float gamma,
                            const float *h, float *out)
{
    const float factor = gamma / c38__quantise(m->q8, h, cols);
    const int row_bytes = cols / 4;
    for (int r = 0; r < rows; r++) {
        const uint8_t *row = W + (size_t)r * (size_t)row_bytes;
        int32_t acc = 0;
        for (int b = 0; b < row_bytes; b++) {
            const int8_t *q = m->q8 + 4 * b;
            acc += ((row[b] & 3) - 1) * q[0];
            acc += (((row[b] >> 2) & 3) - 1) * q[1];
            acc += (((row[b] >> 4) & 3) - 1) * q[2];
            acc += ((row[b] >> 6) - 1) * q[3];
        }
        out[r] = (float)acc * factor;
    }
}

static inline const uint8_t *c38__layer(const c38_model *m, int layer)
{
    return m->layers + (size_t)layer * m->layer_bytes;
}

static inline void c38__matvec(c38_model *m, int layer, int j, const float *in, float *out)
{
    const uint8_t *base = c38__layer(m, layer);
    const int d = m->d, kvd = m->KV * (d / m->H);
    const int rows[4] = {d + 2 * kvd, d, 2 * m->ffn, d};
    const int cols[4] = {d, d, d, m->ffn};
    const float gamma = c38__f32(base + 8 * (size_t)d, (size_t)j);
    c38__tmv(m, base + m->matrix_offset[j], rows[j], cols[j], gamma, in, out);
}

static inline void c38__rope(const c38_model *m, float *head, int half)
{
    for (int i = 0; i < half; i++) {
        const float a = head[i], b = head[half + i];
        head[i] = a * m->cos[i] - b * m->sin[i];
        head[half + i] = a * m->sin[i] + b * m->cos[i];
    }
}

static inline float c38__store_int8(int8_t *dst, const float *src, int n)
{
    float max = 0;
    for (int i = 0; i < n; i++)
        max = fabsf(src[i]) > max ? fabsf(src[i]) : max;
    const float scale = (max > 1e-8f ? max : 1e-8f) / 127.0f;
    for (int i = 0; i < n; i++) {
        const float v = nearbyintf(src[i] / scale);
        dst[i] = (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v);
    }
    return scale;
}

static inline void c38__attend_head(c38_model *m, int layer, int head, int pos)
{
    const int hd = m->d / m->H, kvd = m->KV * hd, j = head / (m->H / m->KV);
    const size_t first = (size_t)layer * (size_t)m->T;
    const int8_t *keys = m->k_cache + first * (size_t)kvd + (size_t)(j * hd);
    const int8_t *values = m->v_cache + first * (size_t)kvd + (size_t)(j * hd);
    const float *k_scale = m->k_scale + first * (size_t)m->KV + j;
    const float *v_scale = m->v_scale + first * (size_t)m->KV + j;
    const float *q = m->qkv + head * hd;
    float max = -1e30f, sum = 0;
    for (int t = 0; t <= pos; t++) {
        float dot = 0;
        for (int i = 0; i < hd; i++)
            dot += q[i] * (float)keys[(size_t)t * (size_t)kvd + (size_t)i];
        m->att[t] = dot * k_scale[(size_t)t * (size_t)m->KV] / sqrtf((float)hd);
        max = m->att[t] > max ? m->att[t] : max;
    }
    for (int t = 0; t <= pos; t++) {
        m->att[t] = expf(m->att[t] - max);
        sum += m->att[t];
    }
    for (int i = 0; i < hd; i++) {
        float acc = 0;
        for (int t = 0; t <= pos; t++)
            acc += m->att[t] * v_scale[(size_t)t * (size_t)m->KV] *
                   (float)values[(size_t)t * (size_t)kvd + (size_t)i];
        m->o[head * hd + i] = acc / sum;
    }
}

static inline void c38__attend(c38_model *m, int layer, int pos)
{
    const int d = m->d, hd = d / m->H, kvd = m->KV * hd;
    const size_t slot = (size_t)layer * (size_t)m->T + (size_t)pos;
    for (int j = 0; j < m->KV; j++) {
        int8_t *key = m->k_cache + slot * (size_t)kvd + (size_t)(j * hd);
        int8_t *value = m->v_cache + slot * (size_t)kvd + (size_t)(j * hd);
        m->k_scale[slot * (size_t)m->KV + (size_t)j] = c38__store_int8(key, m->qkv + d + j * hd, hd);
        m->v_scale[slot * (size_t)m->KV + (size_t)j] =
            c38__store_int8(value, m->qkv + d + kvd + j * hd, hd);
    }
    for (int head = 0; head < m->H; head++)
        c38__attend_head(m, layer, head, pos);
}

static inline void c38__layer_forward(c38_model *m, int layer, int pos)
{
    const int d = m->d, hd = d / m->H;
    const uint8_t *gains = c38__layer(m, layer);
    c38__norm(m->x, gains, m->h, d);
    c38__matvec(m, layer, 0, m->h, m->qkv);
    for (int head = 0; head < m->H + m->KV; head++)
        c38__rope(m, m->qkv + head * hd, hd / 2);
    c38__attend(m, layer, pos);
    c38__matvec(m, layer, 1, m->o, m->tmp);
    for (int j = 0; j < d; j++)
        m->x[j] += m->tmp[j];
    c38__norm(m->x, gains + 4 * (size_t)d, m->h, d);
    c38__matvec(m, layer, 2, m->h, m->ab);
    for (int j = 0; j < m->ffn; j++)
        m->gu[j] = m->ab[j] / (1.0f + expf(-m->ab[j])) * m->ab[m->ffn + j];
    c38__matvec(m, layer, 3, m->gu, m->tmp);
    for (int j = 0; j < d; j++)
        m->x[j] += m->tmp[j];
}

/* one token at position pos; returns the logits for the next token */
static inline const float *c38_forward(c38_model *m, int token, int pos)
{
    const int d = m->d, hd = d / m->H;
    const int8_t *emb = (const int8_t *)m->emb;
    const float scale = c38__f32(m->emb_scale, (size_t)token);
    for (int j = 0; j < d; j++)
        m->x[j] = (float)emb[(size_t)token * (size_t)d + (size_t)j] * scale;
    for (int i = 0; i < hd / 2; i++) {
        const float angle = (float)pos * powf(10000.0f, -2.0f * (float)i / (float)hd);
        m->cos[i] = cosf(angle);
        m->sin[i] = sinf(angle);
    }
    for (int layer = 0; layer < m->L; layer++)
        c38__layer_forward(m, layer, pos);
    c38__norm(m->x, m->final_norm, m->h, d);
    for (int v = 0; v < m->V; v++) {
        float acc = 0;
        for (int j = 0; j < d; j++)
            acc += (float)emb[(size_t)v * (size_t)d + (size_t)j] * m->h[j];
        m->logits[v] = acc * c38__f32(m->emb_scale, (size_t)v);
    }
    m->tokens++;
    return m->logits;
}

static inline int c38__argmax(const float *logits, int V)
{
    int best = 0;
    for (int v = 1; v < V; v++)
        best = logits[v] > logits[best] ? v : best;
    return best;
}

/* mulberry32 */
static inline uint32_t c38__random(uint32_t *state)
{
    *state += 0x6d2b79f5u;
    uint32_t t = *state;
    t = (t ^ (t >> 15)) * (t | 1u);
    t ^= t + (t ^ (t >> 7)) * (t | 61u);
    return t ^ (t >> 14);
}

static inline int c38__sample(const c38_model *m, float temperature, int top_k, uint32_t *state)
{
    enum { MAX_K = 64 };
    int ids[MAX_K], count = 0;
    float weight[MAX_K], total = 0;
    const int k = top_k < 1 ? 1 : top_k > MAX_K ? MAX_K : top_k;
    for (int v = 0; v < m->V; v++) {
        if ((v < 5 && v != m->eos) || (count == k && m->logits[v] <= weight[k - 1]))
            continue;
        if (count < k)
            count++;
        int j = count - 1;
        for (; j > 0 && weight[j - 1] < m->logits[v]; j--) {
            weight[j] = weight[j - 1];
            ids[j] = ids[j - 1];
        }
        weight[j] = m->logits[v];
        ids[j] = v;
    }
    /* backwards, because weight[0] is the maximum that every other weight needs */
    for (int j = count - 1; j >= 0; j--) {
        weight[j] = expf((weight[j] - weight[0]) / temperature);
        total += weight[j];
    }
    float u = (float)c38__random(state) / 4294967296.0f * total;
    for (int j = 0; j < count; j++) {
        u -= weight[j];
        if (u <= 0)
            return ids[j];
    }
    return ids[count - 1];
}

/* writes up to max_out ids (eos not included) and returns how many; greedy when temperature <= 0 */
static inline int c38_generate(c38_model *m, const int *prompt, int n, int *out, int max_out,
                               float temperature, int top_k, uint32_t seed)
{
    uint32_t state = seed ? seed : 1;
    int count = 0;
    if (n < 1 || n >= m->T)
        return -1;
    for (int i = 0; i < n; i++)
        c38_forward(m, prompt[i], i);
    while (count < max_out && n + count < m->T) {
        const int id = temperature > 0 ? c38__sample(m, temperature, top_k, &state)
                                        : c38__argmax(m->logits, m->V);
        if (id == m->eos)
            break;
        out[count++] = id;
        if (n + count >= m->T)
            break;
        c38_forward(m, id, n + count - 1);
    }
    return count;
}

/* softmax over the option tokens after the prompt; returns the index of the most likely option */
static inline int c38_decide_ids(c38_model *m, const int *prompt, int n, const int *options,
                                 int count, float *probs)
{
    int best = 0;
    float total = 0;
    if (n < 1 || n >= m->T)
        return -1;
    for (int i = 0; i < n; i++)
        c38_forward(m, prompt[i], i);
    for (int i = 1; i < count; i++)
        best = m->logits[options[i]] > m->logits[options[best]] ? i : best;
    for (int i = 0; i < count; i++) {
        probs[i] = expf(m->logits[options[i]] - m->logits[options[best]]);
        total += probs[i];
    }
    for (int i = 0; i < count; i++)
        probs[i] /= total;
    return best;
}
#endif
