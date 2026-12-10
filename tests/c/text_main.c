/* Test driver: for each line of stdin print the token ids, the decoded ids, the line with
 * placeholders, and that line with the values filled back in. */
#include <stdio.h>
#include <string.h>

#include "vocab.h"
#include "slots.h"
#include "c38_slots.h"

int main(void)
{
    char line[C38_INPUT_MAX], decoded[C38_INPUT_MAX], slotted[C38_INPUT_MAX], filled[C38_INPUT_MAX];
    int ids[C38_INPUT_MAX];
    c38_slot_values values;
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\n")] = 0;
        const int n = c38_encode(line, ids, C38_INPUT_MAX);
        for (int i = 0; i < n; i++)
            printf("%d ", ids[i]);
        c38_decode(ids, n, decoded, sizeof decoded);
        c38_slot_extract(line, slotted, sizeof slotted, &values);
        c38_slot_fill(slotted, &values, filled, sizeof filled);
        printf("\n%s\n%s\n%s\n", decoded, slotted, filled);
    }
    return 0;
}
