/* c38_lexicon.h: read trusted C3L1 tables in place, including unaligned flash. */
#ifndef C38_LEXICON_H
#define C38_LEXICON_H
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int words, nodes, classes;
    uint32_t total;
    const uint8_t *labels, *children, *terminals, *ends, *offsets, *strings, *rows, *pairs, *end;
} c38_lexicon;

static inline uint16_t c38__u16(const uint8_t *p, int i)
{
    return (uint16_t)(p[2 * i] | (p[2 * i + 1] << 8));
}

static inline uint32_t c38__u32(const uint8_t *p)
{
    return c38__u16(p, 0) | ((uint32_t)c38__u16(p, 1) << 16);
}

static inline int c38_lexicon_init(c38_lexicon *l, const uint8_t *data, size_t size)
{
    if (size < 20 || memcmp(data, "C3L1", 4) || c38__u32(data + 16) != size)
        return -1;
    l->words = c38__u16(data, 2);
    l->nodes = c38__u16(data, 3);
    const int ends = c38__u16(data, 4);
    l->classes = c38__u16(data, 5);
    l->total = c38__u32(data + 12);
    const size_t fixed = 24 + 5 * l->nodes + 2 * (ends + l->words + 1);
    if (!l->nodes || size < fixed + 14 * (l->words + 2))
        return -1;
    l->labels = data + 20;
    l->children = l->labels + l->nodes;
    l->terminals = l->children + 2 * (l->nodes + 1);
    l->ends = l->terminals + 2 * (l->nodes + 1);
    l->offsets = l->ends + 2 * ends;
    l->strings = l->offsets + 2 * (l->words + 1);
    const size_t length = c38__u16(l->offsets, l->words);
    if (size < fixed + length + 14 * (l->words + 2))
        return -1;
    l->rows = l->strings + length;
    l->pairs = l->rows + 14 * (l->words + 2);
    l->end = data + size;
    return 0;
}

static inline const char *c38_word(const c38_lexicon *l, int id)
{
    if (id < 0 || id >= l->words)
        return NULL;
    int start = c38__u16(l->offsets, id), end = c38__u16(l->offsets, id + 1);
    if (end <= start || end > l->rows - l->strings || l->strings[end - 1])
        return NULL;
    return (const char *)l->strings + start;
}

static inline int c38_child(const c38_lexicon *l, int node, int label)
{
    if (node < 0 || node >= l->nodes)
        return -1;
    const int end = c38__u16(l->children, node + 1);
    for (int i = c38__u16(l->children, node); i < end && i < l->nodes; i++)
        if (l->labels[i] == label)
            return i;
    return -1;
}

/* Call with index 0, 1, ... until -1. Multiple words can sound alike. */
static inline int c38_ending(const c38_lexicon *l, int node, int index)
{
    if (node < 0 || node >= l->nodes || index < 0)
        return -1;
    int start = c38__u16(l->terminals, node), end = c38__u16(l->terminals, node + 1);
    if (index >= end - start || end > (l->offsets - l->ends) / 2)
        return -1;
    return c38__u16(l->ends, start + index);
}

static inline uint32_t c38__varint(const uint8_t **p, const uint8_t *end)
{
    uint32_t value = 0;
    for (int shift = 0; shift < 32 && *p < end; shift += 7) {
        const uint8_t byte = *(*p)++;
        value |= (uint32_t)(byte & 127) << shift;
        if (!(byte & 128))
            return value;
    }
    return 0;
}

static inline float c38_word_score(const c38_lexicon *l, int previous, int word)
{
    if (previous < 0 || previous > l->words + 1 || word < 0 || word > l->words + 1)
        return -INFINITY;
    const uint8_t *row = l->rows + 14 * previous;
    const uint32_t offset = c38__u32(row);
    if (offset > (size_t)(l->end - l->pairs))
        return -INFINITY;
    const uint8_t *p = l->pairs + offset;
    const int followers = c38__u16(row, 2);
    const float total = (float)c38__u32(row + 6);
    const float seen = (float)c38__u32(l->rows + 14 * word + 10);
    const float prior = (seen + 1) / ((float)l->total + l->words + 2);
    if (!followers)
        return logf(prior);
    uint32_t next = 0;
    for (int i = 0; i < followers; i++) {
        next += c38__varint(&p, l->end);
        const uint32_t count = c38__varint(&p, l->end);
        if (next == (uint32_t)word)
            return logf((count + followers * prior) / (total + followers));
        if (next > (uint32_t)word)
            break;
        next++;
    }
    return logf(followers * prior / (total + followers));
}
#endif
