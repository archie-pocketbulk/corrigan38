/* c38_answer.h: one line of text in, the model's answer out. Shared by corrigan38.ino and pc.c;
 * export writes model.h and vocab.h next to it. */
#ifndef C38_ANSWER_H
#define C38_ANSWER_H
#include <stdarg.h>
#include <stdio.h>

#include "model.h"
#include "vocab.h"
#include "c38_tok.h"
#ifdef C38_TV_PREFIXES
#include "c38_tv.h"
#endif
#if C38_SLOTS
#include "c38_slots.h"
#endif

#ifndef C38_WORKSPACE_BYTES
#define C38_WORKSPACE_BYTES C38_WS_BYTES
#endif
static uint8_t c38_workspace[C38_WORKSPACE_BYTES];
static c38_model c38_m;

static inline int c38__append(char *out, int written, int max, const char *format, ...)
{
    va_list args;
    if (written >= max)
        return written;
    va_start(args, format);
    written += vsnprintf(out + written, (size_t)(max - written), format, args);
    va_end(args);
    return written;
}

#ifdef C38_NQUESTIONS
/* "question: option probability" for every question, then the entities, comma separated */
static inline int c38__answer(const char *line, char *answer, int max)
{
    float probs[C38_MAX_OPTIONS];
    int written = 0;
    answer[0] = 0;
    for (int q = 0; q < C38_NQUESTIONS; q++) {
        const c38_question *question = &c38_questions[q];
        const int best = c38_decide(&c38_m, question->id, line, probs);
        if (best < 0)
            return best;
        written = c38__append(answer, written, max, "%s%s: %s %.2f", q ? ", " : "",
                              question->id, question->names[best], (double)probs[best]);
    }
#ifdef C38_TAG_QUESTION
    c38_span spans[C38_MAX_SPANS];
    const int count = c38_entities(&c38_m, line, spans, C38_MAX_SPANS);
    written = c38__append(answer, written, max, ", %s: %s", C38_TAG_QUESTION, count ? "" : "none");
    for (int s = 0; s < count; s++)
        written = c38__append(answer, written, max, "%s%s \"%.*s\"", s ? "; " : "",
                              c38_entity_type[spans[s].type], spans[s].length,
                              line + spans[s].start);
#endif
    return 0;
}
#else
static inline int c38__answer(const char *line, char *answer, int max)
{
    static char slotted[C38_INPUT_MAX];
    static int ids[C38_CONTEXT], out[C38_CONTEXT];
#if C38_SLOTS
    static char reply[C38_INPUT_MAX];
    c38_span spans[C38_MAX_SPANS];
    c38_slot_values values;
    const int found = c38_entities(&c38_m, line, spans, C38_MAX_SPANS);
    c38_slot_mark(line, spans, found, slotted, sizeof slotted, &values);
#else
    snprintf(slotted, sizeof slotted, "%s", line);
#endif
    const int n = c38_prompt(slotted, ids, c38_m.T - 1);
    const int count = c38_generate(&c38_m, ids, n, out, c38_m.T - n, 0.0f, 1, 1);
    if (count < 0)
        return count;
#if C38_SLOTS
    c38_decode_field(out, count, reply, sizeof reply);
    c38_slot_fill(reply, &values, answer, max);
#else
    c38_decode_field(out, count, answer, max);
#endif
    return 0;
}
#endif

/* writes the model's answer to line into answer; returns 0, or a negative number on failure */
static inline int c38_answer(const char *line, char *answer, int max)
{
    if (c38_m.V == 0 && c38_init(&c38_m, c38_model_data, c38_workspace, sizeof c38_workspace))
        return -1;
#ifdef C38_TV_PREFIXES
    const int written = c38__tv_route(line, answer, max);
    if (written)
        return written < 0 || written >= max ? -1 : 0;
#endif
    const int status = c38__answer(line, answer, max);
#ifdef C38_TV_POWER_WORDS
    if (!status && max > 0 && !c38__tv_supported(line, answer)) {
        if (max < 3)
            return -1;
        memcpy(answer, "[]", 3);
    }
#endif
    return status;
}
#endif
