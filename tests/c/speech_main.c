/* Host-only driver for the two flash assets. */
#include <stdio.h>
#include "c38_lexicon.h"
#include "c38_speech.h"

static uint8_t data[1024 * 1024], workspace[220000];

static int search(size_t size)
{
    c38_lexicon l;
    if (c38_lexicon_init(&l, data, size) || !c38_lexicon_init(&l, data, size - 1))
        return 1;
    for (int i = 0; i < l.words; i++)
        puts(c38_word(&l, i));
    int a, b;
    while (scanf("%d%d", &a, &b) == 2) {
        if (a >= 0)
            printf("%.9g\n", c38_word_score(&l, a, b));
        else {
            int node = 0, label;
            for (int i = 0; i < b; i++) {
                if (scanf("%d", &label) != 1)
                    return 2;
                node = c38_child(&l, node, label);
            }
            for (int i = 0; c38_ending(&l, node, i) >= 0; i++)
                printf("%d ", c38_ending(&l, node, i));
            puts("");
        }
    }
    return 0;
}

int main(int argc, char **argv)
{
    FILE *file = fopen(argv[1], "rb");
    if (!file)
        return 1;
    size_t size = fread(data, 1, sizeof data, file);
    fclose(file);
    if (argc == 2)
        return search(size);
    c38_model m;
    size_t capacity = c38_workspace_bytes(data);
    if (capacity > sizeof workspace || !c38_speech_init(&m, data, size - 1, workspace, capacity)
        || c38_speech_init(&m, data, size, workspace, capacity))
        return 2;
    float frame[C38_FRAME_VALUES];
    int pos = 0;
    while (fread(frame, sizeof(float), C38_FRAME_VALUES, stdin) == C38_FRAME_VALUES) {
        const float *logits = c38_speech_step(&m, frame, pos++);
        if (!logits)
            return 3;
        fwrite(logits, sizeof(float), m.V, stdout);
    }
    return c38_speech_step(&m, frame, m.T) != NULL;
}
