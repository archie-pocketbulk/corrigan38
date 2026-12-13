/* c38_hear.h: what a clip of 16 kHz audio says, as speech.hear (docs/MODEL.md). C99, no malloc,
 * no file I/O. The two models can share one workspace, as they run one after the other.
 *
 *     static c38_hearing hearing;
 *     c38_hear_init(&hearing, speech_bin, speech_bytes, lexicon_bin, lexicon_bytes, ws, size);
 *     c38_hear(&hearing, samples, count, text, sizeof text);
 */
#ifndef C38_HEAR_H
#define C38_HEAR_H
#include <stdio.h>
#include <string.h>

#include "c38_beam.h"
#include "c38_mel.h"
#include "c38_speech.h"

#define C38_STACK 4
#define C38_TAIL 30
#define C38_LEVEL 0.5f
#define C38_LOUDEST 10
#define C38_MIN_PEAK_RANGE 0.01f
#define C38_SPELLED_MAX 512

/* The kinds of number word, as bits. */
#define C38__ZERO 1
#define C38__ONES 2
#define C38__TEEN 4
#define C38__TENS 8
#define C38__HUNDRED 16
#define C38__THOUSAND 32
#define C38__NUMBER (C38__ZERO | C38__ONES | C38__TEEN | C38__TENS)

typedef struct {
    c38_model model;
    c38_lexicon lexicon;
    c38_mel mel;
    c38_search search;
    float frames[C38_STACK * C38_MELS];
    char spelled[C38_SPELLED_MAX];
} c38_hearing;

static const char *const c38__nato[26] = {
    "alpha", "bravo",  "charlie", "delta", "echo",    "foxtrot", "golf",  "hotel", "india",
    "juliet", "kilo",  "lima",    "mike",  "november", "oscar",  "papa",  "quebec", "romeo",
    "sierra", "tango", "uniform", "victor", "whiskey", "xray",   "yankee", "zulu"};

static const char *const c38__number_words[28] = {
    "zero",    "one",     "two",       "three",    "four",     "five",    "six",
    "seven",   "eight",   "nine",      "ten",      "eleven",   "twelve",  "thirteen",
    "fourteen", "fifteen", "sixteen",  "seventeen", "eighteen", "nineteen", "twenty",
    "thirty",  "forty",   "fifty",     "sixty",    "seventy",  "eighty",  "ninety"};

/* 0 on success; -1 when speech.bin and lexicon.bin are not a matching pair from one export */
static inline int c38_hear_init(c38_hearing *h, const uint8_t *speech, size_t speech_bytes,
                                const uint8_t *lexicon, size_t lexicon_bytes, void *workspace,
                                size_t capacity)
{
    if (c38_speech_init(&h->model, speech, speech_bytes, workspace, capacity))
        return -1;
    if (c38_lexicon_init(&h->lexicon, lexicon, lexicon_bytes))
        return -1;
    if (h->lexicon.classes != h->model.V)
        return -1;
    c38_mel_init(&h->mel);
    return 0;
}

static inline int c38__is(const char *word, size_t length, const char *name)
{
    return strlen(name) == length && !memcmp(word, name, length);
}

static inline int c38__spelling(const char *word)
{
    for (int n = 0; n < 26; n++)
        if (!strcmp(word, c38__nato[n]))
            return 1;
    return 0;
}

/* Adds a space and the word, or the word alone at the start; -1 when out has no room. */
static inline int c38__add(char *out, int *written, int max, const char *word, int length)
{
    const int needed = *written + (*written > 0) + length;
    if (needed >= max)
        return -1;
    if (*written)
        out[(*written)++] = ' ';
    memcpy(out + *written, word, (size_t)length);
    *written = needed;
    out[needed] = 0;
    return 0;
}

/* Each run of two or more NATO words as the word it spells, as speech.spelled. */
static inline int c38__spelled(const c38_lexicon *l, const int *words, int count, char *out,
                               int max)
{
    int written = 0;
    out[0] = 0;
    for (int i = 0; i < count;) {
        int run = 0;
        char letters[C38_BEAM_WORDS];
        while (i + run < count && c38__spelling(c38_word(l, words[i + run]))) {
            letters[run] = c38_word(l, words[i + run])[0];
            run++;
        }
        const char *word = run > 1 ? letters : c38_word(l, words[i]);
        const int length = run > 1 ? run : (int)strlen(word);
        if (c38__add(out, &written, max, word, length))
            return -1;
        i += run > 1 ? run : 1;
    }
    return 0;
}

static inline int c38__number_kind(const char *word, size_t length, int *value)
{
    if (c38__is(word, length, "hundred"))
        return C38__HUNDRED;
    if (c38__is(word, length, "thousand"))
        return C38__THOUSAND;
    for (int n = 0; n < 28; n++) {
        if (!c38__is(word, length, c38__number_words[n]))
            continue;
        *value = n < 20 ? n : 20 + 10 * (n - 20);
        if (!*value)
            return C38__ZERO;
        return *value < 10 ? C38__ONES : *value < 20 ? C38__TEEN : C38__TENS;
    }
    return 0;
}

/* The kinds of number word that may come next inside one number. */
static inline int c38__follows(int kind)
{
    if (kind == C38__ONES || kind == C38__TEEN)
        return C38__HUNDRED | C38__THOUSAND;
    if (kind == C38__TENS)
        return C38__ONES | C38__THOUSAND;
    if (kind == C38__HUNDRED)
        return C38__ONES | C38__TEEN | C38__TENS | C38__THOUSAND;
    return kind == C38__THOUSAND ? C38__ONES | C38__TEEN | C38__TENS : 0;
}

/* The number so far is thousands * 1000 + rest. */
static inline int c38__fits(long thousands, long rest, int last, int kind)
{
    if (!(kind & c38__follows(last)))
        return 0;
    return !(kind == C38__HUNDRED && rest >= 20) && !(kind == C38__THOUSAND && thousands);
}

static inline int c38__add_number(char *out, int *written, int max, long thousands, long rest)
{
    char digits[16];
    const int length = snprintf(digits, sizeof digits, "%ld", thousands * 1000 + rest);
    return c38__add(out, written, max, digits, length);
}

/* Spoken whole numbers back to digits, as spoken_numbers.words_to_digits. */
static inline int c38__digits(const char *text, char *out, int max)
{
    long thousands = 0, rest = 0;
    int number = 0, last = 0, written = 0, failed = 0;
    out[0] = 0;
    for (const char *word = text; *word;) {
        const size_t length = strcspn(word, " ");
        const char *next = word + length + (word[length] == ' ');
        int value = 0, unused = 0;
        const int kind = c38__number_kind(word, length, &value);
        const int after = c38__number_kind(next, strcspn(next, " "), &unused);
        const int joins = number && (last & (C38__HUNDRED | C38__THOUSAND));
        if (c38__is(word, length, "and") && joins && (after & c38__follows(last))) {
            word = next;
            continue;
        }
        if (number && c38__fits(thousands, rest, last, kind)) {
            thousands = kind == C38__THOUSAND ? rest : thousands;
            rest = kind == C38__HUNDRED ? rest * 100 : kind == C38__THOUSAND ? 0 : rest + value;
        } else {
            if (number)
                failed |= c38__add_number(out, &written, max, thousands, rest);
            number = kind & C38__NUMBER;
            thousands = 0;
            rest = value;
            if (!number)
                failed |= c38__add(out, &written, max, word, (int)length);
        }
        last = kind;
        word = next;
    }
    if (number)
        failed |= c38__add_number(out, &written, max, thousands, rest);
    return failed ? -1 : 0;
}

/* The shift that puts the mean energy of the loudest frames at C38_LEVEL; NAN for a clip too
 * steady to hear. The silent tail counts among the loudest only in a clip of under ten frames. */
static inline float c38__level(c38_hearing *h, const int16_t *samples, int frames)
{
    float loudest[C38_LOUDEST], features[C38_MELS], low = INFINITY, high = -INFINITY;
    for (int i = 0; i < C38_LOUDEST; i++)
        loudest[i] = (float)log(1e-6);
    for (int f = 0; f < frames; f++) {
        c38_log_mel(&h->mel, samples, f, features);
        float energy = 0, peak = features[0];
        for (int m = 0; m < C38_MELS; m++) {
            energy += features[m];
            peak = features[m] > peak ? features[m] : peak;
        }
        low = peak < low ? peak : low;
        high = peak > high ? peak : high;
        int quietest = 0;
        for (int i = 1; i < C38_LOUDEST; i++)
            quietest = loudest[i] < loudest[quietest] ? i : quietest;
        if (energy / C38_MELS > loudest[quietest])
            loudest[quietest] = energy / C38_MELS;
    }
    if (!frames || high - low < C38_MIN_PEAK_RANGE)
        return NAN;
    float loud = 0;
    for (int i = 0; i < C38_LOUDEST; i++)
        loud += loudest[i];
    return C38_LEVEL - loud / C38_LOUDEST;
}

static inline void c38__log_softmax(float *logits, int V)
{
    float peak = logits[0], sum = 0;
    for (int v = 1; v < V; v++)
        peak = logits[v] > peak ? logits[v] : peak;
    for (int v = 0; v < V; v++)
        sum += expf(logits[v] - peak);
    const float log_sum = logf(sum);
    for (int v = 0; v < V; v++)
        logits[v] = logits[v] - peak - log_sum;
}

/* Feeds four levelled frames per step, then the silent tail, to the model and the search. */
static inline int c38__listen(c38_hearing *h, const int16_t *samples, int frames, float shift)
{
    const float tail = (float)log(1e-6);
    c38_beam_start(&h->search);
    for (int step = 0; step < (frames + C38_TAIL) / C38_STACK; step++) {
        for (int i = 0; i < C38_STACK; i++) {
            float *out = h->frames + i * C38_MELS;
            const int f = step * C38_STACK + i;
            if (f < frames)
                c38_log_mel(&h->mel, samples, f, out);
            for (int m = 0; m < C38_MELS; m++)
                out[m] = (f < frames ? out[m] : tail) + shift;
        }
        if (!c38_speech_step(&h->model, h->frames, step))
            return -1;
        c38__log_softmax(h->model.logits, h->model.V);
        if (c38_beam_step(&h->search, &h->lexicon, h->model.logits))
            return -2;
    }
    return 0;
}

/* The 10 ms frames of a clip of count samples, as speech.log_mel makes them. */
static inline int c38__frames(int count)
{
    return count < C38_WINDOW ? 0 : 1 + (count - C38_WINDOW) / C38_HOP;
}

/* Writes what the clip says into text: lower-case words, numbers in digits. Returns 0; -1 when
 * the clip is longer than the model hears or text is too small; -2 when the search is full. */
static inline int c38_hear(c38_hearing *h, const int16_t *samples, int count, char *text, int max)
{
    const int frames = c38__frames(count);
    int words[C38_BEAM_WORDS];
    text[0] = 0;
    if (frames > h->model.T * C38_STACK - C38_TAIL)
        return -1;
    const float shift = c38__level(h, samples, frames);
    if (isnan(shift))
        return 0;
    const int status = c38__listen(h, samples, frames, shift);
    const int found = status ? status : c38_beam_finish(&h->search, &h->lexicon, words);
    if (found < 0)
        return found;
    if (c38__spelled(&h->lexicon, words, found, h->spelled, C38_SPELLED_MAX))
        return -1;
    return c38__digits(h->spelled, text, max);
}
#endif
