/* c38_bench.h: time each stage of hearing a clip and answering it, in the lines corrigan38.bench
 * reads. C99, no malloc, no file I/O. Needs an export with speech; the caller gives a clock.
 *
 *     c38_bench_row row = {0};
 *     row.name = "mute the tv";
 *     c38_bench(&hearing, samples, count, clock_us, &row);   (or no samples and row.heard set)
 *     c38_bench_line(&row, line, sizeof line);
 */
#ifndef C38_BENCH_H
#define C38_BENCH_H
#include <stdint.h>
#include <stdio.h>

/* With Bluetooth a classic ESP32 has about 124 KB for static data. 92 KB holds the TV text
 * model and 96 of the speech model's 144 steps, so the board hears clips up to 3.5 s. */
#ifndef C38_WORKSPACE_BYTES
#define C38_WORKSPACE_BYTES 92000
#endif
#include "c38_answer.h"
#include "speech.h"

/* heap_* stay -1 where the caller cannot measure the heap. status: 0, or c38_hear's -1 and -2,
 * or -3 when the text model could not answer. */
typedef struct {
    const char *name;
    long audio_us, front_us, hear_us, text_us, tokens;
    int status;
    long heap_free, heap_min, heap_largest;
    char heard[256];
    char answer[C38_INPUT_MAX];
} c38_bench_row;

typedef uint64_t (*c38_clock)(void);

/* The front end alone, which c38_hear runs twice, then hearing, then answering what was heard.
 * With no samples it answers row->heard as typed. */
static inline void c38_bench(c38_hearing *h, const int16_t *samples, int count, c38_clock clock,
                             c38_bench_row *row)
{
    row->audio_us = (long)((int64_t)count * 1000000 / C38_RATE);
    row->heap_free = -1;
    row->heap_min = -1;
    row->heap_largest = -1;
    if (samples) {
        uint64_t start = clock();
        c38__level(h, samples, c38__frames(count));
        row->front_us = (long)(clock() - start);
        start = clock();
        row->status = c38_hear(h, samples, count, row->heard, sizeof row->heard);
        row->hear_us = (long)(clock() - start);
    }
    const long before = c38_m.tokens;
    const uint64_t start = clock();
    if (!row->status && c38_answer(row->heard, row->answer, sizeof row->answer) < 0)
        row->status = -3;
    row->text_us = (long)(clock() - start);
    row->tokens = c38_m.tokens - before;
}

static inline int c38_bench_line(const c38_bench_row *r, char *out, size_t max)
{
    return snprintf(out, max, "BENCH\t%s\t%ld\t%ld\t%ld\t%ld\t%ld\t%d\t%ld\t%ld\t%ld\t%s\t%s",
                    r->name, r->audio_us, r->front_us, r->hear_us, r->text_us, r->tokens,
                    r->status, r->heap_free, r->heap_min, r->heap_largest, r->heard, r->answer);
}

/* The shared workspace, the text model's and the whole speech model's needs, the steps the
 * speech model got, the longest clip it hears in samples and the bytes of a c38_hearing. */
static inline int c38_bench_info(const c38_hearing *h, char *out, size_t max)
{
    const long longest = C38_WINDOW + (long)C38_HOP * (h->model.T * C38_STACK - C38_TAIL - 1);
    return snprintf(out, max, "INFO\t%ld\t%ld\t%ld\t%d\t%ld\t%ld", (long)C38_WORKSPACE_BYTES,
                    (long)C38_WS_BYTES, (long)C38_SPEECH_WS_BYTES, h->model.T, longest,
                    (long)sizeof *h);
}
#endif
