/* Test driver: for each line of stdin print the entity spans as "type start length", the line
 * with placeholders, and that line with the values filled back in. */
#include <stdio.h>
#include <string.h>

#include "model.h"
#include "vocab.h"
#include "c38_slots.h"

static uint8_t workspace[C38_WS_BYTES];

int main(void)
{
    char line[C38_INPUT_MAX], slotted[C38_INPUT_MAX], filled[C38_INPUT_MAX];
    c38_span spans[C38_MAX_SPANS];
    c38_slot_values values;
    c38_model m;
    if (c38_init(&m, c38_model_data, workspace, sizeof workspace))
        return 1;
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\n")] = 0;
        const int count = c38_entities(&m, line, spans, C38_MAX_SPANS);
        for (int s = 0; s < count; s++)
            printf("%d %d %d ", spans[s].type, spans[s].start, spans[s].length);
        c38_slot_mark(line, spans, count, slotted, sizeof slotted, &values);
        c38_slot_fill(slotted, &values, filled, sizeof filled);
        printf("\n%s\n%s\n", slotted, filled);
    }
    return 0;
}
