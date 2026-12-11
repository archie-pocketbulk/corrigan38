/* wasm.c: the exported model in a web page. The page writes one input as UTF-8 into the buffer
 * c38_input() returns, then c38_run() answers it and returns the answer, NUL-terminated.
 *     zig cc -target wasm32-wasi -mexec-model=reactor -O2 wasm.c -o model.wasm */
#include "corrigan38/c38_answer.h"

static char input[C38_INPUT_MAX], answer[C38_INPUT_MAX];

__attribute__((export_name("c38_input"))) char *c38_input(void)
{
    return input;
}

__attribute__((export_name("c38_run"))) const char *c38_run(void)
{
    return c38_answer(input, answer, sizeof answer) < 0 ? "" : answer;
}
