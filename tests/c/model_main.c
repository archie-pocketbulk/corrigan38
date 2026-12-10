/* Test driver: model.bin path, then prompt ids. Prints the workspace size, the logits after the
 * prompt, the greedy continuation, and the decision over the options 5 6 7, then 7 6 5. */
#include <stdio.h>
#include <stdlib.h>

#include "c38_infer.h"

static uint8_t *read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    const long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *data = malloc((size_t)size);
    if (fread(data, 1, (size_t)size, f) != (size_t)size)
        data = NULL;
    fclose(f);
    return data;
}

int main(int argc, char **argv)
{
    const uint8_t *bin = read_file(argv[1]);
    const size_t ws_bytes = bin ? c38_workspace_bytes(bin) : 0;
    c38_model m;
    int prompt[256], out[256];
    const int options[3] = {5, 6, 7}, reversed[3] = {7, 6, 5};
    float probs[3];
    const int n = argc - 2;
    if (!bin || c38_init(&m, bin, malloc(ws_bytes), ws_bytes))
        return 1;
    for (int i = 0; i < n; i++)
        prompt[i] = atoi(argv[2 + i]);
    printf("%zu\n", ws_bytes);
    for (int i = 0; i < n; i++)
        c38_forward(&m, prompt[i], i);
    for (int v = 0; v < m.V; v++)
        printf("%.7g ", m.logits[v]);
    printf("\n");
    const int count = c38_generate(&m, prompt, n, out, 256, 0.0f, 1, 1);
    for (int i = 0; i < count; i++)
        printf("%d ", out[i]);
    printf("\n");
    c38_decide_ids(&m, prompt, n, options, 3, probs);
    printf("%.7g %.7g %.7g\n", probs[0], probs[1], probs[2]);
    c38_decide_ids(&m, prompt, n, reversed, 3, probs);
    printf("%.7g %.7g %.7g\n", probs[0], probs[1], probs[2]);
    return 0;
}
