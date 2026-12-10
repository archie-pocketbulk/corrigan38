/* c38_slots.h: placeholders (docs/MODEL.md). Include the generated vocab.h and slots.h first.
 *
 *     c38_slot_values values;
 *     c38_slot_extract("turn on the kitchen lamp", slotted, sizeof slotted, &values);
 *     ...run the model on slotted, decode its reply...
 *     c38_slot_fill(reply, &values, answer, sizeof answer);
 */
#ifndef C38_SLOTS_H
#define C38_SLOTS_H
#include "c38_tok.h"

typedef struct {
    const char *value[C38_SLOT_NTYPES][C38_SLOT_MAXK];
    int length[C38_SLOT_NTYPES][C38_SLOT_MAXK];
    int count[C38_SLOT_NTYPES];
} c38_slot_values;

typedef struct {
    int type, length;
    const char *value;
    size_t end;
} c38__slot_hit;

static inline int c38__is_word(int c)
{
    return c38__is_alpha(c) || c38__is_digit(c) || c == '_' || c >= 0x80;
}

static inline int c38__lower(int c)
{
    return c >= 'A' && c <= 'Z' ? c + 32 : c;
}

static inline int c38__ends_word(const char *in, size_t i, size_t n)
{
    return i >= n || !c38__is_word((unsigned char)in[i]);
}

static inline int c38__match_form(const char *in, size_t i, size_t n, c38__slot_hit *hit)
{
    for (int f = 0; f < C38_SLOT_NFORMS; f++) {
        const char *form = c38_slot_forms[f].text;
        const size_t length = strlen(form);
        size_t k = 0;
        while (k < length && i + k < n && c38__lower(in[i + k]) == form[k])
            k++;
        if (k == length && c38__ends_word(in, i + length, n)) {
            hit->type = c38_slot_forms[f].type;
            hit->value = c38_slot_forms[f].canonical;
            hit->length = (int)strlen(hit->value);
            hit->end = i + length;
            return 1;
        }
    }
    return 0;
}

static inline int c38__match_number(const char *in, size_t i, size_t n, c38__slot_hit *hit)
{
    size_t end = i;
    hit->type = -1;
    for (int t = 0; t < C38_SLOT_NTYPES && hit->type < 0; t++)
        if (c38_slot_is_number[t])
            hit->type = t;
    if (hit->type < 0 || !c38__is_digit(in[i]))
        return 0;
    while (c38__is_digit(in[end]))
        end++;
    if (in[end] == '.' && c38__is_digit(in[end + 1]))
        for (end++; c38__is_digit(in[end]); end++)
            continue;
    hit->value = in + i;
    hit->length = (int)(end - i);
    hit->end = end;
    return c38__ends_word(in, end, n);
}

/* the value's index within its type, added if it is new and there is room, or -1 */
static inline int c38__slot_index(c38_slot_values *values, const c38__slot_hit *hit)
{
    const int t = hit->type;
    for (int k = 0; k < values->count[t]; k++)
        if (values->length[t][k] == hit->length &&
            memcmp(values->value[t][k], hit->value, (size_t)hit->length) == 0)
            return k;
    if (values->count[t] == C38_SLOT_MAXK)
        return -1;
    values->value[t][values->count[t]] = hit->value;
    values->length[t][values->count[t]] = hit->length;
    return values->count[t]++;
}

/* writes <NAME_k> at out + w; returns the new length, or -1 when it does not fit */
static inline int c38__write_marker(char *out, int w, int max, int type, int k)
{
    const char *name = c38_slot_name[type];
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

/* copies in to out with slot values replaced by placeholders, which values remembers */
static inline int c38_slot_extract(const char *in, char *out, int max, c38_slot_values *values)
{
    const size_t n = strlen(in);
    size_t i = 0;
    int w = 0;
    memset(values, 0, sizeof *values);
    while (i < n && w < max - 1) {
        const char *marker = c38__placeholder_end(in + i);
        if (marker) {
            for (; in + i < marker && w < max - 1; i++)
                out[w++] = in[i];
            continue;
        }
        c38__slot_hit hit;
        const int starts_word = i == 0 || !c38__is_word((unsigned char)in[i - 1]);
        const int found = starts_word && (c38__match_form(in, i, n, &hit) ||
                                          c38__match_number(in, i, n, &hit));
        const int k = found ? c38__slot_index(values, &hit) : -1;
        if (k < 0) {
            out[w++] = in[i++];
            continue;
        }
        const int next = c38__write_marker(out, w, max, hit.type, k);
        if (next < 0)
            break;
        w = next;
        i = hit.end;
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
    for (int t = 0; t < C38_SLOT_NTYPES; t++) {
        const char *name = c38_slot_name[t];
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
