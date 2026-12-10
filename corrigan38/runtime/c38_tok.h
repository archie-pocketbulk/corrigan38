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

/* the ids of text; when starts is not NULL, starts[i] is where id i begins in text and
 * starts[n] where the last one ends */
static inline int c38__encode(const char *text, int *ids, int *starts, int max)
{
    const char *s = text;
    int n = 0;
    while (*s && n < max) {
        const char *end = c38__piece_end(s);
        const int id = c38__find_piece(s, (size_t)(end - s));
        const int count = id < 0 ? (int)(end - s) : 1;
        for (int k = 0; k < count && n < max; k++) {
            if (starts) {
                starts[n] = (int)(s - text) + k;
                starts[n + 1] = id < 0 ? starts[n] + 1 : (int)(end - text);
            }
            ids[n++] = id < 0 ? C38_BYTE0 + (unsigned char)s[k] : id;
        }
        s = end;
    }
    return n;
}

static inline int c38_encode(const char *text, int *ids, int max)
{
    return c38__encode(text, ids, NULL, max);
}

/* " " + input, cut to fit C38_INPUT_MAX */
static inline const char *c38__spaced(const char *input, char *text)
{
    size_t length = strlen(input);
    if (length > C38_INPUT_MAX - 2)
        length = C38_INPUT_MAX - 2;
    text[0] = ' ';
    memcpy(text + 1, input, length);
    text[length + 1] = 0;
    return text;
}

/* [bos, sep, question (if >= 0), " " + input, body]; at most max ids */
static inline int c38__prompt(int question, const char *input, int *ids, int max)
{
    char text[C38_INPUT_MAX];
    int n = 0;
    if (max < 4)
        return 0;
    ids[n++] = 1;
    ids[n++] = 3;
    if (question >= 0)
        ids[n++] = question;
    n += c38_encode(c38__spaced(input, text), ids + n, max - n - 1);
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

#ifdef C38_NTAGS
#define C38_MAX_SPANS 16

/* an entity: its type in c38_entity_type and its bytes in the input */
typedef struct {
    int type, start, length;
} c38_span;

static inline int c38__best_tag(const c38_model *m)
{
    int best = 0;
    float best_score = c38__score(m, c38_tag_tokens[0]);
    for (int t = 1; t < C38_NTAGS; t++) {
        const float score = c38__score(m, c38_tag_tokens[t]);
        if (score > best_score) {
            best = t;
            best_score = score;
        }
    }
    return best;
}

/* the tag of a token that starts with the byte first: white space is O, and the tail of a UTF-8
 * character continues the open span */
static inline int c38__tag_of(const c38_model *m, int first, const c38_span *spans, int count,
                              int open)
{
    if (c38__is_space(first))
        return 0;
    if ((first & 0xC0) != 0x80)
        return c38__best_tag(m);
    return open ? 2 * spans[count - 1].type + 2 : 0;
}

/* adds one token's tag (0 O, 2t+1 B, 2t+2 I) to the spans; returns the new count */
static inline int c38__merge(c38_span *spans, int count, int max, int tag, int start, int end,
                             int *open)
{
    const int type = (tag - 1) / 2;
    if (tag > 0 && tag % 2 == 0 && *open && spans[count - 1].type == type) {
        spans[count - 1].length = end - spans[count - 1].start;
        return count;
    }
    *open = tag > 0 && count < max;
    if (*open)
        spans[count++] = (c38_span){type, start, end - start};
    return count;
}

/* finds the entities in text: one pass over [bos, tag, sep, text, sep, text] that scores only
 * the tag rows at the second copy; writes up to max spans and returns how many. White space
 * tokens are always O, and the tail of a UTF-8 character goes with its first byte. */
static inline int c38_entities(c38_model *m, const char *text, c38_span *spans, int max)
{
    static char spaced[C38_INPUT_MAX];
    static int ids[C38_INPUT_MAX], starts[C38_INPUT_MAX + 1];
    const int n = c38__encode(c38__spaced(text, spaced), ids, starts, (m->T - 3) / 2);
    const int head[3] = {m->bos, C38_TAG_TOKEN, m->sep};
    int pos = 0, count = 0, open = 0;
    for (int i = 0; i < 3; i++)
        c38__hidden(m, head[i], pos++);
    for (int i = 0; i < n; i++)
        c38__hidden(m, ids[i], pos++);
    c38__hidden(m, m->sep, pos++);
    for (int i = 0; i < n; i++) {
        const int start = starts[i], end = starts[i + 1];
        const int word = end - start > 1 && !c38__is_space(spaced[start + 1]);
        const int skip = spaced[start] == ' ' && word;
        c38__hidden(m, ids[i], pos++);
        const int tag = c38__tag_of(m, (unsigned char)spaced[start + skip], spans, count, open);
        count = c38__merge(spans, count, max, tag, start + skip - 1, end - 1, &open);
    }
    return count;
}
#endif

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
