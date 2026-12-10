/* c38_tok.h: the wb1 tokenizer (docs/MODEL.md). Include the generated vocab.h first.
 *
 *     int ids[C38_CONTEXT];
 *     int n = c38_prompt("turn on the light", ids, m.T - 1);
 *     char text[C38_INPUT_MAX];
 *     c38_decode_field(out, count, text, sizeof text);
 */
#ifndef C38_TOK_H
#define C38_TOK_H
#include <string.h>

#include "c38_infer.h"

#define C38_BYTE0 5
#define C38_PIECE0 261
#define C38_INPUT_MAX 512

static inline int c38__is_alpha(int c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static inline int c38__is_digit(int c)
{
    return c >= '0' && c <= '9';
}

static inline int c38__is_space(int c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

/* end of a placeholder such as <ROOM_1> that starts at s, or NULL */
static inline const char *c38__placeholder_end(const char *s)
{
    const char *p = s + 2;
    if (s[0] != '<' || s[1] < 'A' || s[1] > 'Z')
        return NULL;
    while ((*p >= 'A' && *p <= 'Z') || c38__is_digit(*p))
        p++;
    if (*p != '_' || !c38__is_digit(p[1]))
        return NULL;
    for (p++; c38__is_digit(*p); p++)
        continue;
    return *p == '>' ? p + 1 : NULL;
}

/* end of the piece that starts at s: the same rule as tokenizer.split */
static inline const char *c38__piece_end(const char *s)
{
    const char *p = s + (*s == ' ');
    const char *marker = c38__placeholder_end(p);
    if (marker)
        return marker;
    if (c38__is_alpha(*p)) {
        while (c38__is_alpha(*p))
            p++;
        if (*p == '\'' && c38__is_alpha(p[1]))
            for (p++; c38__is_alpha(*p); p++)
                continue;
        return p;
    }
    if (c38__is_digit(*p)) {
        while (c38__is_digit(*p))
            p++;
        return p;
    }
    if (*p && !c38__is_space(*p)) {
        for (p++; (*p & 0xC0) == 0x80; p++)
            continue;
        return p;
    }
    for (p = s; c38__is_space(*p); p++)
        continue;
    return p == s ? s + 1 : p;
}

/* id of the piece s[0..n), or -1 */
static inline int c38__find_piece(const char *s, size_t n)
{
    int low = 0, high = C38_NPIECES - 1;
    while (low <= high) {
        const int middle = (low + high) / 2, k = c38_piece_sorted[middle];
        const size_t length = (size_t)(c38_piece_off[k + 1] - c38_piece_off[k]);
        int order = memcmp(c38_piece_str + c38_piece_off[k], s, length < n ? length : n);
        if (order == 0)
            order = length < n ? -1 : length > n;
        if (order == 0)
            return C38_PIECE0 + k;
        if (order < 0)
            low = middle + 1;
        else
            high = middle - 1;
    }
    return -1;
}

static inline int c38_encode(const char *text, int *ids, int max)
{
    int n = 0;
    while (*text && n < max) {
        const char *end = c38__piece_end(text);
        const int id = c38__find_piece(text, (size_t)(end - text));
        if (id >= 0)
            ids[n++] = id;
        for (const char *c = text; id < 0 && c < end && n < max; c++)
            ids[n++] = C38_BYTE0 + (unsigned char)*c;
        text = end;
    }
    return n;
}

/* [bos, sep, question (if >= 0), " " + input, body]; at most max ids */
static inline int c38__prompt(int question, const char *input, int *ids, int max)
{
    char text[C38_INPUT_MAX];
    size_t length = strlen(input);
    int n = 0;
    if (max < 4)
        return 0;
    if (length > sizeof text - 2)
        length = sizeof text - 2;
    text[0] = ' ';
    memcpy(text + 1, input, length);
    text[length + 1] = 0;
    ids[n++] = 1;
    ids[n++] = 3;
    if (question >= 0)
        ids[n++] = question;
    n += c38_encode(text, ids + n, max - n - 1);
    ids[n++] = 4;
    return n;
}

static inline int c38_prompt(const char *input, int *ids, int max)
{
    return c38__prompt(-1, input, ids, max);
}

/* ids to text, specials skipped; returns the length written, always NUL-terminated */
static inline int c38_decode(const int *ids, int n, char *out, int max)
{
    int w = 0;
    for (int i = 0; i < n; i++) {
        const int k = ids[i] - C38_PIECE0;
        if (k >= 0 && k < C38_NPIECES)
            for (int c = c38_piece_off[k]; c < c38_piece_off[k + 1] && w < max - 1; c++)
                out[w++] = c38_piece_str[c];
        else if (ids[i] >= C38_BYTE0 && ids[i] < C38_PIECE0 && w < max - 1)
            out[w++] = (char)(ids[i] - C38_BYTE0);
    }
    out[w] = 0;
    return w;
}

/* the same, without the leading space that c38_prompt adds to the input */
static inline int c38_decode_field(const int *ids, int n, char *out, int max)
{
    const int w = c38_decode(ids, n, out, max);
    if (w == 0 || out[0] != ' ')
        return w;
    memmove(out, out + 1, (size_t)w);
    return w - 1;
}

#ifdef C38_NQUESTIONS
/* answers one question of a decide model: fills probs in the order of the question's options and
 * returns the index of the most likely one, or a negative number for an unknown question */
static inline int c38_decide(c38_model *m, const char *question, const char *text, float *probs)
{
    int ids[C38_INPUT_MAX];
    for (int q = 0; q < C38_NQUESTIONS; q++) {
        const c38_question *entry = &c38_questions[q];
        if (strcmp(entry->id, question) != 0)
            continue;
        const int n = c38__prompt(entry->token, text, ids, m->T - 1);
        return c38_decide_ids(m, ids, n, entry->options, entry->count, probs);
    }
    return -2;
}
#endif
#endif
