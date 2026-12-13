/* c38_beam.h: the CTC prefix beam search over a c38_lexicon, as lexicon.decode (docs/MODEL.md).
 * C99, no malloc, no file I/O. The caller owns the c38_search.
 *
 *     c38_beam_start(&search);
 *     for each step: c38_beam_step(&search, &lexicon, log_probs);
 *     int count = c38_beam_finish(&search, &lexicon, words);
 */
#ifndef C38_BEAM_H
#define C38_BEAM_H
#include "c38_lexicon.h"

#define C38_BEAM 32
#define C38_BEAM_WORDS 24
#define C38_CANDIDATES 1536
#define C38_HOMOPHONES 8
#define C38_LM_WEIGHT 0.5f
#define C38_WORD_BONUS 0.5f
#define C38_SINGLE_WEIGHT 0.05f
#define C38_BLANK_PENALTY 1.0f
#define C38_PHONE_WINDOW 7.0f
#define C38_MIN_PEAK 1.5f
#define C38_SINGLE_MARGIN 0.1f

typedef struct {
    float blank, voiced, lm;
    int16_t node, count;
    uint16_t words[C38_BEAM_WORDS];
} c38_hypothesis;

/* The words of beam `parent`, then `word` unless it is -1. */
typedef struct {
    float blank, voiced, lm;
    int16_t node, parent, word;
} c38__candidate;

typedef struct {
    int count;
    int word[C38_HOMOPHONES];
    float lm[C38_HOMOPHONES];
} c38__endings;

typedef struct {
    c38_hypothesis beams[C38_BEAM], next[C38_BEAM];
    c38__candidate grown[C38_CANDIDATES];
    int count, grown_count;
    float peak;
} c38_search;

static inline float c38__logadd(float a, float b)
{
    const float high = a > b ? a : b, low = a > b ? b : a;
    return low == -INFINITY ? high : high + log1pf(expf(low - high));
}

static inline int c38__length(const c38_search *s, const c38__candidate *c)
{
    return s->beams[c->parent].count + (c->word >= 0);
}

static inline int c38__word_at(const c38_search *s, const c38__candidate *c, int i)
{
    const c38_hypothesis *parent = &s->beams[c->parent];
    return i < parent->count ? parent->words[i] : c->word;
}

/* Below zero when a's words come before b's, as Python compares tuples. */
static inline int c38__compare_words(const c38_search *s, const c38__candidate *a,
                                     const c38__candidate *b)
{
    const int length_a = c38__length(s, a), length_b = c38__length(s, b);
    for (int i = 0; i < length_a && i < length_b; i++) {
        const int word_a = c38__word_at(s, a, i), word_b = c38__word_at(s, b, i);
        if (word_a != word_b)
            return word_a - word_b;
    }
    return length_a - length_b;
}

static inline c38__candidate c38__candidate_of(float blank, float voiced, float lm, int node,
                                               int parent, int word)
{
    c38__candidate c;
    c.blank = blank;
    c.voiced = voiced;
    c.lm = lm;
    c.node = (int16_t)node;
    c.parent = (int16_t)parent;
    c.word = (int16_t)word;
    return c;
}

static inline int c38__merge(c38_search *s, c38__candidate add)
{
    for (int i = 0; i < s->grown_count; i++) {
        c38__candidate *old = &s->grown[i];
        if (old->node == add.node && !c38__compare_words(s, old, &add)) {
            old->blank = c38__logadd(add.blank, old->blank);
            old->voiced = c38__logadd(add.voiced, old->voiced);
            old->lm = add.lm;
            return 0;
        }
    }
    if (s->grown_count == C38_CANDIDATES || c38__length(s, &add) > C38_BEAM_WORDS)
        return -2;
    s->grown[s->grown_count++] = add;
    return 0;
}

/* The hypothesis with each word that ends at its trie node added, scored by the bigram. */
static inline int c38__committed(const c38_lexicon *l, const c38_hypothesis *h, c38__endings *out)
{
    const int previous = h->count ? h->words[h->count - 1] : l->words;
    out->count = 0;
    for (int i = 0; h->node && c38_ending(l, h->node, i) >= 0; i++) {
        if (i == C38_HOMOPHONES)
            return -2;
        const int word = c38_ending(l, h->node, i);
        out->word[i] = word;
        out->lm[i] = h->lm + (C38_LM_WEIGHT * c38_word_score(l, previous, word) + C38_WORD_BONUS);
        out->count++;
    }
    return 0;
}

static inline int c38__extend(c38_search *s, const c38_lexicon *l, int b, const float *lp,
                              const int *likely, int count)
{
    const c38_hypothesis *h = &s->beams[b];
    const float total = c38__logadd(h->blank, h->voiced);
    const int last = l->labels[h->node];
    const float repeat = last ? h->voiced + lp[last] : -INFINITY;
    const float silence = lp[0] - C38_BLANK_PENALTY;
    int failed = c38__merge(s, c38__candidate_of(total + silence, repeat, h->lm, h->node, b, -1));
    c38__endings endings;
    endings.count = 0;
    if (count)
        failed |= c38__committed(l, h, &endings);
    for (int i = 0; i < count; i++) {
        const int c = likely[i];
        const float spoken = (c == last ? h->blank : total) + lp[c];
        const int child = c38_child(l, h->node, c);
        if (child >= 0)
            failed |= c38__merge(s, c38__candidate_of(-INFINITY, spoken, h->lm, child, b, -1));
        const int root = c38_child(l, 0, c);
        for (int e = 0; root >= 0 && e < endings.count; e++) {
            const float lm = endings.lm[e];
            const int word = endings.word[e];
            failed |= c38__merge(s, c38__candidate_of(-INFINITY, spoken, lm, root, b, word));
        }
    }
    return failed ? -2 : 0;
}

static inline void c38__adopt(const c38_search *s, const c38__candidate *c, c38_hypothesis *h)
{
    *h = s->beams[c->parent];
    h->blank = c->blank;
    h->voiced = c->voiced;
    h->lm = c->lm;
    h->node = c->node;
    if (c->word >= 0)
        h->words[h->count++] = (uint16_t)c->word;
}

/* The C38_BEAM best candidates by acoustic score plus LM, ties in the order they were found. */
static inline void c38__keep_best(c38_search *s)
{
    int kept = 0;
    for (; kept < C38_BEAM && kept < s->grown_count; kept++) {
        int best = -1;
        float score = 0;
        for (int i = 0; i < s->grown_count; i++) {
            const c38__candidate *c = &s->grown[i];
            const float total = c38__logadd(c->blank, c->voiced) + c->lm;
            if (c->node >= 0 && (best < 0 || total > score)) {
                best = i;
                score = total;
            }
        }
        c38__adopt(s, &s->grown[best], &s->next[kept]);
        s->grown[best].node = -1;
    }
    memcpy(s->beams, s->next, sizeof s->beams[0] * (size_t)kept);
    s->count = kept;
}

static inline void c38_beam_start(c38_search *s)
{
    s->count = 1;
    s->beams[0].blank = 0.0f;
    s->beams[0].voiced = -INFINITY;
    s->beams[0].lm = 0.0f;
    s->beams[0].node = 0;
    s->beams[0].count = 0;
    s->peak = -INFINITY;
}

/* lp: the log probability of each class at this step; 0, or -2 when the search is full */
static inline int c38_beam_step(c38_search *s, const c38_lexicon *l, const float *lp)
{
    int likely[256], count = 0;
    float best = lp[1];
    for (int c = 2; c < l->classes; c++)
        best = lp[c] > best ? lp[c] : best;
    s->peak = best - lp[0] > s->peak ? best - lp[0] : s->peak;
    const float silence = lp[0] - C38_BLANK_PENALTY;
    const float cutoff = (silence > best ? silence : best) - C38_PHONE_WINDOW;
    for (int c = 1; c < l->classes; c++)
        if (lp[c] > cutoff)
            likely[count++] = c;
    s->grown_count = 0;
    for (int b = 0; b < s->count; b++)
        if (c38__extend(s, l, b, lp, likely, count))
            return -2;
    c38__keep_best(s);
    return 0;
}

/* Each beam at the root or a word end, with the end of sentence scored, kept in s->grown. */
static inline int c38__finished(c38_search *s, const c38_lexicon *l)
{
    s->grown_count = 0;
    for (int b = 0; b < s->count; b++) {
        const c38_hypothesis *h = &s->beams[b];
        c38__endings endings;
        if (c38__committed(l, h, &endings))
            return -2;
        if (!h->node) {
            endings.count = 1;
            endings.word[0] = -1;
            endings.lm[0] = h->lm;
        }
        for (int e = 0; e < endings.count; e++) {
            c38__candidate done = c38__candidate_of(0, 0, 0, 0, b, endings.word[e]);
            const int length = c38__length(s, &done);
            if (length > C38_BEAM_WORDS)
                return -2;
            const int last = length ? c38__word_at(s, &done, length - 1) : l->words;
            const float closing = C38_LM_WEIGHT * c38_word_score(l, last, l->words + 1);
            done.lm = c38__logadd(h->blank, h->voiced) + endings.lm[e] + closing;
            s->grown[s->grown_count++] = done;
        }
    }
    return 0;
}

/* The highest score, then the later words, as Python's max over (score, words). */
static inline int c38__best_finished(const c38_search *s)
{
    int best = 0;
    for (int i = 1; i < s->grown_count; i++) {
        const c38__candidate *a = &s->grown[i], *b = &s->grown[best];
        if (a->lm > b->lm || (a->lm == b->lm && c38__compare_words(s, a, b) > 0))
            best = i;
    }
    return best;
}

/* A word said alone keeps C38_SINGLE_WEIGHT of its start and end LM terms. */
static inline void c38__rescore(c38_search *s, const c38_lexicon *l)
{
    for (int i = 0; i < s->grown_count; i++) {
        c38__candidate *c = &s->grown[i];
        if (c38__length(s, c) != 1)
            continue;
        const int word = c38__word_at(s, c, 0);
        const float prior = c38_word_score(l, l->words, word) +
                            c38_word_score(l, word, l->words + 1);
        c->lm += (C38_SINGLE_WEIGHT - 1) * C38_LM_WEIGHT * prior;
    }
}

/* Writes the word ids heard into words (C38_BEAM_WORDS of room); returns how many, 0 when the
 * clip says nothing the lexicon knows, or -2 when the search is full. */
static inline int c38_beam_finish(c38_search *s, const c38_lexicon *l, int *words)
{
    if (c38__finished(s, l))
        return -2;
    if (s->peak < C38_MIN_PEAK || !s->grown_count)
        return 0;
    if (!c38__length(s, &s->grown[c38__best_finished(s)]))
        return 0;
    c38__rescore(s, l);
    const c38__candidate *best = &s->grown[c38__best_finished(s)];
    const int length = c38__length(s, best);
    for (int i = 0; length == 1 && i < s->grown_count; i++) {
        const c38__candidate *other = &s->grown[i];
        if (c38__compare_words(s, other, best) && other->lm > best->lm - C38_SINGLE_MARGIN)
            return 0;
    }
    for (int i = 0; i < length; i++)
        words[i] = c38__word_at(s, best, i);
    return length;
}
#endif
