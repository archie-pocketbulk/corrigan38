/* pc.c: the exported model on a desktop, one answer per line of input.
 *     cc -O2 pc.c -o pc -lm && echo "your input" | ./pc */
#include <stdio.h>
#include <string.h>

#include "corrigan38/c38_answer.h"

int main(void)
{
    static char line[C38_INPUT_MAX], answer[C38_INPUT_MAX];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        if (c38_answer(line, answer, sizeof answer) < 0) {
            fprintf(stderr, "the model could not answer\n");
            return 1;
        }
        printf("%s\n", answer);
    }
    return 0;
}
