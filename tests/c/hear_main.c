/* Host-only driver for c38_hear.h. Samples are 16-bit PCM on stdin. Exit 11: clip too long.
 *   hear_main mel                          features of each frame, float32, to stdout
 *   hear_main decode lexicon.bin           float32 log probabilities in, word ids out
 *   hear_main spoken lexicon.bin           lines of words in, spelled and in digits out
 *   hear_main hear speech.bin lexicon.bin  the transcript */
#include <stdio.h>
#include <string.h>

#include "c38_hear.h"

static uint8_t speech[1024 * 1024], lexicon[1024 * 1024], workspace[220000];
static int16_t samples[16000 * 20];
static c38_hearing hearing;

static size_t read_file(const char *path, uint8_t *data, size_t room)
{
    FILE *file = fopen(path, "rb");
    if (!file)
        return 0;
    const size_t size = fread(data, 1, room, file);
    fclose(file);
    return size;
}

static int mel(void)
{
    const int count = (int)fread(samples, sizeof samples[0], 16000 * 20, stdin);
    float features[C38_MELS];
    c38_mel_init(&hearing.mel);
    for (int f = 0; count >= C38_WINDOW && f <= (count - C38_WINDOW) / C38_HOP; f++) {
        c38_log_mel(&hearing.mel, samples, f, features);
        fwrite(features, sizeof features[0], C38_MELS, stdout);
    }
    return 0;
}

static int decode(c38_lexicon *l)
{
    float lp[256];
    int words[C38_BEAM_WORDS];
    c38_beam_start(&hearing.search);
    while (fread(lp, sizeof lp[0], (size_t)l->classes, stdin) == (size_t)l->classes)
        if (c38_beam_step(&hearing.search, l, lp))
            return 3;
    const int count = c38_beam_finish(&hearing.search, l, words);
    for (int i = 0; i < count; i++)
        printf("%d ", words[i]);
    puts("");
    return count < 0 ? 3 : 0;
}

static int spoken(c38_lexicon *l)
{
    char line[512], text[512];
    while (fgets(line, sizeof line, stdin)) {
        int words[C38_BEAM_WORDS], count = 0;
        for (char *word = strtok(line, " \n"); word; word = strtok(NULL, " \n"))
            for (int id = 0; id < l->words; id++)
                if (!strcmp(c38_word(l, id), word))
                    words[count++] = id;
        if (c38__spelled(l, words, count, hearing.spelled, C38_SPELLED_MAX))
            return 4;
        if (c38__digits(hearing.spelled, text, sizeof text))
            return 4;
        puts(text);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 2)
        return mel();
    const size_t lexicon_bytes = read_file(argv[argc - 1], lexicon, sizeof lexicon);
    if (c38_lexicon_init(&hearing.lexicon, lexicon, lexicon_bytes))
        return 2;
    if (!strcmp(argv[1], "decode"))
        return decode(&hearing.lexicon);
    if (!strcmp(argv[1], "spoken"))
        return spoken(&hearing.lexicon);
    const size_t speech_bytes = read_file(argv[2], speech, sizeof speech);
    if (c38_hear_init(&hearing, speech, speech_bytes, lexicon, lexicon_bytes, workspace,
                      sizeof workspace))
        return 2;
    const int count = (int)fread(samples, sizeof samples[0], 16000 * 20, stdin);
    char text[512];
    const int status = c38_hear(&hearing, samples, count, text, sizeof text);
    puts(text);
    return status ? 10 - status : 0;
}
