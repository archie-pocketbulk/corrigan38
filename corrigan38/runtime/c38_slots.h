/* c38_slots.h: placeholders (docs/MODEL.md). Include the generated vocab.h first.
 *
 *     c38_span spans[C38_MAX_SPANS];
 *     c38_slot_values values;
 *     int count = c38_entities(&m, line, spans, C38_MAX_SPANS);
 *     c38_slot_mark(line, spans, count, slotted, sizeof slotted, &values);
 *     ...run the model on slotted, decode its reply...
 *     c38_slot_fill(reply, &values, answer, sizeof answer);
 */
#ifndef C38_SLOTS_H
#define C38_SLOTS_H
#include "c38_tok.h"

#define C38_SLOT_MAXK 3

typedef struct {
    const char *value[C38_NTYPES][C38_SLOT_MAXK];
    int length[C38_NTYPES][C38_SLOT_MAXK];
    int count[C38_NTYPES];
} c38_slot_values;

/* the value's number within its type, added if it is new and there is room, or -1 */
static inline int c38__slot_index(c38_slot_values *values, int t, const char *value, int length)
{
    for (int k = 0; k < values->count[t]; k++)
        if (values->length[t][k] == length &&
            memcmp(values->value[t][k], value, (size_t)length) == 0)
            return k;
    if (values->count[t] == C38_SLOT_MAXK)
        return -1;
    values->value[t][values->count[t]] = value;
    values->length[t][values->count[t]] = length;
    return values->count[t]++;
}

/* writes <NAME_k> at out + w; returns the new length, or -1 when it does not fit */
static inline int c38__write_marker(char *out, int w, int max, int type, int k)
{
    const char *name = c38_entity_type[type];
    if (w + (int)strlen(name) + 4 >= max)
        return -1;
    out[w++] = '<';
    while (*name)
        out[w++] = *name++;
    out[w++] = '_';
    out[w++] = (char)('1' + k);
    out[w++] = '>';
    return w;
}

/* copies in to out with each span replaced by its placeholder, which values remembers */
static inline int c38_slot_mark(const char *in, const c38_span *spans, int count, char *out,
                                int max, c38_slot_values *values)
{
    const int n = (int)strlen(in);
    int i = 0, w = 0;
    memset(values, 0, sizeof *values);
    for (int s = 0; s <= count; s++) {
        const int end = s < count ? spans[s].start : n;
        while (i < end && w < max - 1)
            out[w++] = in[i++];
        if (s == count)
            break;
        const c38_span *span = &spans[s];
        const int k = c38__slot_index(values, span->type, in + span->start, span->length);
        const int next = k < 0 ? -1 : c38__write_marker(out, w, max, span->type, k);
        if (next >= 0) {
            w = next;
            i = span->start + span->length;
        }
    }
    out[w] = 0;
    return w;
}

/* the value a placeholder s..end stands for, or NULL */
static inline const char *c38__slot_lookup(const char *s, const char *end,
                                           const c38_slot_values *values, int *length)
{
    const char *digits = strchr(s, '_') + 1;
    const size_t name_length = (size_t)(digits - s - 2);
    int k = 0;
    if (*digits == '0')
        return NULL;
    for (const char *c = digits; c < end - 1 && k <= C38_SLOT_MAXK; c++)
        k = k * 10 + (*c - '0');
    for (int t = 0; t < C38_NTYPES; t++) {
        const char *name = c38_entity_type[t];
        if (strlen(name) != name_length || memcmp(name, s + 1, name_length) != 0)
            continue;
        if (k < 1 || k > values->count[t])
            return NULL;
        *length = values->length[t][k - 1];
        return values->value[t][k - 1];
    }
    return NULL;
}

/* puts the values back into the model's reply; unknown placeholders stay as written */
static inline int c38_slot_fill(const char *s, const c38_slot_values *values, char *out, int max)
{
    int w = 0;
    while (*s && w < max - 1) {
        const char *end = c38__placeholder_end(s);
        int length = 0;
        const char *value = end ? c38__slot_lookup(s, end, values, &length) : NULL;
        if (!value) {
            out[w++] = *s++;
            continue;
        }
        for (int i = 0; i < length && w < max - 1; i++)
            out[w++] = value[i];
        s = end;
    }
    out[w] = 0;
    return w;
}
#endif
