/* Test driver: for each line of stdin print the token ids and the decoded ids. */
#include <stdio.h>
#include <string.h>

#include "vocab.h"
#include "c38_tok.h"

int main(void)
{
    char line[C38_INPUT_MAX], decoded[C38_INPUT_MAX];
    int ids[C38_INPUT_MAX];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\n")] = 0;
        const int n = c38_encode(line, ids, C38_INPUT_MAX);
        for (int i = 0; i < n; i++)
            printf("%d ", ids[i]);
        c38_decode(ids, n, decoded, sizeof decoded);
        printf("\n%s\n", decoded);
    }
    return 0;
}
