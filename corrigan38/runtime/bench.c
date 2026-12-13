/* bench.c: corrigan38.bench on this computer. Each argument is a clip of 16 kHz 16-bit raw
 * samples and each line on stdin a typed command; it prints the lines the board prints.
 *
 *     cc -std=c99 -O2 -Icorrigan38 bench.c -o bench -lm && ./bench clip.raw < typed.txt */
#define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "c38_bench.h"

static c38_hearing hearing;
static int16_t samples[16000 * 30];
static c38_bench_row row;
static char line[2048];

static uint64_t clock_us(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000000u + (uint64_t)now.tv_nsec / 1000u;
}

static void print_row(void)
{
    c38_bench_line(&row, line, sizeof line);
    puts(line);
}

int main(int argc, char **argv)
{
    if (c38_hear_init(&hearing, c38_speech_data, sizeof c38_speech_data, c38_lexicon_data,
                      sizeof c38_lexicon_data, c38_workspace, sizeof c38_workspace))
        return 2;
    c38_bench_info(&hearing, line, sizeof line);
    puts(line);
    for (int i = 1; i < argc; i++) {
        FILE *file = fopen(argv[i], "rb");
        if (!file)
            return 3;
        const size_t room = sizeof samples / sizeof samples[0];
        const int count = (int)fread(samples, sizeof samples[0], room, file);
        fclose(file);
        memset(&row, 0, sizeof row);
        row.name = argv[i];
        c38_bench(&hearing, samples, count, clock_us, &row);
        print_row();
    }
    char typed[256];
    while (fgets(typed, sizeof typed, stdin)) {
        typed[strcspn(typed, "\n")] = 0;
        memset(&row, 0, sizeof row);
        row.name = typed;
        snprintf(row.heard, sizeof row.heard, "%s", typed);
        c38_bench(&hearing, NULL, 0, clock_us, &row);
        print_row();
    }
    return 0;
}
