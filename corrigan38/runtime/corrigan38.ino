// Type a line in the Serial Monitor (115200 baud, Newline). The board prints the model's answer
// and how many tokens per second it ran.
#include "c38_answer.h"

static char answer[C38_INPUT_MAX];

void setup()
{
    Serial.begin(115200);
    Serial.println("ready");
}

void loop()
{
    if (!Serial.available())
        return;
    String line = Serial.readStringUntil('\n');
    line.trim();
    const long tokens = c38_m.tokens;
    const unsigned long start = micros();
    if (c38_answer(line.c_str(), answer, sizeof answer) < 0) {
        Serial.println("the model could not answer");
        return;
    }
    const float seconds = (micros() - start) / 1e6f;
    Serial.printf("%s  (%.1f tokens/s)\n", answer, (c38_m.tokens - tokens) / seconds);
}
