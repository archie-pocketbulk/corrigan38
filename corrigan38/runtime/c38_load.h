/* c38_load.h: map a corrigan38 model.bin in place and carve the workspace (docs/MODEL.md).
 * C99, no malloc, no file I/O. */
#ifndef C38_LOAD_H
#define C38_LOAD_H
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

#endif
