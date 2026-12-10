/* c38_answer.h: one line of text in, the model's answer out. Shared by corrigan38.ino and pc.c;
 * export writes model.h, vocab.h and, with placeholders, slots.h next to it. */
#ifndef C38_ANSWER_H
#define C38_ANSWER_H
#include <stdio.h>

#include "model.h"
#include "vocab.h"
#include "c38_tok.h"
#if C38_SLOTS
#include "slots.h"
#include "c38_slots.h"
#endif

static uint8_t c38_workspace[C38_WS_BYTES];
static c38_model c38_m;

#ifdef C38_NQUESTIONS
/* "question: option probability" for every question, comma separated */
static inline int c38__answer(const char *line, char *answer, int max)
{
    float probs[C38_MAX_OPTIONS];
    int written = 0;
    answer[0] = 0;
    for (int q = 0; q < C38_NQUESTIONS && written < max; q++) {
        const c38_question *question = &c38_questions[q];
        const int best = c38_decide(&c38_m, question->id, line, probs);
        if (best < 0)
            return best;
        written += snprintf(answer + written, (size_t)(max - written), "%s%s: %s %.2f",
                            q ? ", " : "", question->id, question->names[best], (double)probs[best]);
    }
    return 0;
}
#else
static inline int c38__answer(const char *line, char *answer, int max)
{
    static char slotted[C38_INPUT_MAX];
    static int ids[C38_CONTEXT], out[C38_CONTEXT];
#if C38_SLOTS
    static char reply[C38_INPUT_MAX];
    c38_slot_values values;
    c38_slot_extract(line, slotted, sizeof slotted, &values);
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
    return c38__answer(line, answer, max);
}
#endif
