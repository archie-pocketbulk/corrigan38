// TV remote on an HW-724 board: an ESP32 with a 0.96" SSD1306 OLED on SDA 5 and SCL 4.
// `uv run python -m corrigan38.bench esp32` builds it with an export, c38_bench.h and clips.h.
// Click BOOT: the next typed sample goes to the text model. Hold BOOT or double-click it: the
// board hears the next clip. Or type a command in the Serial Monitor (115200 baud, Newline), or
// "bench" to time every clip and sample.
#include <Adafruit_SSD1306.h>
#include <esp_heap_caps.h>
#include <esp_timer.h>

#include "c38_bench.h"
#include "clips.h"

// The HW-724 wires its OLED to these pins, not the ESP32 default of 21 and 22
static const int OLED_SDA = 5;
static const int OLED_SCL = 4;
static const int BOOT_BUTTON = 0;
static const unsigned long HOLD_MS = 600;
static const unsigned long DOUBLE_MS = 350;
static const unsigned long SETTLE_MS = 30;
static const int CLIP_COUNT = sizeof CLIPS / sizeof CLIPS[0];
static const int SAMPLE_COUNT = sizeof SAMPLES / sizeof SAMPLES[0];

enum press { NO_PRESS, CLICK, HOLD_OR_DOUBLE };

static Adafruit_SSD1306 display(128, 64, &Wire, -1);
static c38_hearing *hearing;
static bool can_hear = false;
static c38_bench_row row;
static char line[1024];
static int next_clip = 0;
static int next_sample = 0;

static uint64_t clock_us()
{
    return (uint64_t)esp_timer_get_time();
}

static void screen(const String &text)
{
    display.clearDisplay();
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.print(text);
    display.display();
}

static void home()
{
    const float longest = can_hear ? (hearing->model.T * C38_STACK - C38_TAIL) / 100.0f : 0;
    screen("TV remote\n\nClick: typed sample\nHold or 2x: hear clip\nSerial: type, bench\n\n" +
           String(CLIP_COUNT) + " clips, up to " + String(longest, 1) + " s");
}

// "[{"action":"volume_set","level":56}]" becomes "volume" and "set" big, then "level 56" small
static void show_actions(const char *json)
{
    String text = json;
    for (const char *mark : {"[", "]", "{", "}", "\""})
        text.replace(mark, "");
    display.setCursor(0, 20);
    if (text.isEmpty())
        display.print("no action");
    int start = 0;
    while (start < (int)text.length()) {
        int end = text.indexOf(',', start);
        if (end < 0)
            end = text.length();
        const String pair = text.substring(start, end);
        const int colon = pair.indexOf(':');
        String value = pair.substring(colon + 1);
        if (pair.startsWith("action:")) {
            value.replace("_", "\n");
            display.setTextSize(2);
            display.println(value);
        } else {
            display.setTextSize(1);
            display.println(pair.substring(0, colon) + " " + value);
        }
        start = end + 1;
    }
}

// The words on top, then their time, then the action
static void show_row()
{
    const String speed = row.tokens ? String(row.tokens * 1e6f / row.text_us, 1) + " tok/s" : "";
    String timing = String(row.text_us / 1000) + " ms  " + (row.tokens ? speed : "by rule");
    const String heard = String(row.hear_us / 1e6f, 1) + "s +" + String(row.text_us / 1e6f, 1);
    if (row.hear_us)
        timing = "heard " + heard + "s";
    if (row.status)
        timing = row.status == -1 ? "too long to hear" : "could not answer";
    screen(String(row.heard[0] ? row.heard : "(heard nothing)").substring(0, 21) + "\n" + timing);
    display.drawFastHLine(0, 17, display.width(), SSD1306_WHITE);
    show_actions(row.answer);
    display.display();
}

static void measure(const int16_t *samples, int count, const char *name)
{
    memset(&row, 0, sizeof row);
    row.name = name;
    if (!samples)
        snprintf(row.heard, sizeof row.heard, "%s", name);
    c38_bench(hearing, samples, count, clock_us, &row);
    row.heap_free = (long)heap_caps_get_free_size(MALLOC_CAP_8BIT);
    row.heap_min = (long)heap_caps_get_minimum_free_size(MALLOC_CAP_8BIT);
    row.heap_largest = (long)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT);
    c38_bench_line(&row, line, sizeof line);
    Serial.println(line);
    show_row();
}

static void hear_clip(int index)
{
    screen("Hearing clip " + String(index + 1) + "/" + String(CLIP_COUNT) + "\n\n" +
           CLIPS[index].name);
    measure(CLIPS[index].samples, CLIPS[index].count, CLIPS[index].name);
}

static void answer_text(const char *text)
{
    screen(String("Thinking\n\n") + text);
    measure(NULL, 0, text);
}

static void print_heap(const char *when)
{
    Serial.printf("HEAP\t%s\t%u\t%u\t%u\n", when, heap_caps_get_free_size(MALLOC_CAP_8BIT),
                  heap_caps_get_minimum_free_size(MALLOC_CAP_8BIT),
                  heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
}

static void bench()
{
    if (can_hear) {
        c38_bench_info(hearing, line, sizeof line);
        Serial.println(line);
    }
    print_heap("before");
    for (int i = 0; can_hear && i < CLIP_COUNT; i++)
        hear_clip(i);
    for (int i = 0; i < SAMPLE_COUNT; i++)
        answer_text(SAMPLES[i]);
    print_heap("after");
    Serial.println("BENCH END");
}

// A press of HOLD_MS fires at once; a short click waits DOUBLE_MS for a second one
static press read_button()
{
    static bool down = false, fired = false, waiting = false;
    static unsigned long changed = 0, released = 0;
    const bool pressed = digitalRead(BOOT_BUTTON) == LOW;
    const unsigned long now = millis();
    if (pressed != down && now - changed > SETTLE_MS) {
        down = pressed;
        changed = now;
        if (down)
            fired = false;
        else if (!fired && waiting) {
            waiting = false;
            return HOLD_OR_DOUBLE;
        } else if (!fired) {
            waiting = true;
            released = now;
        }
    }
    if (down && !fired && now - changed >= HOLD_MS) {
        fired = true;
        waiting = false;
        return HOLD_OR_DOUBLE;
    }
    if (!down && waiting && now - released > DOUBLE_MS) {
        waiting = false;
        return CLICK;
    }
    return NO_PRESS;
}

void setup()
{
    Serial.begin(115200);
    pinMode(BOOT_BUTTON, INPUT_PULLUP);
    Wire.begin(OLED_SDA, OLED_SCL);
    if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C))
        Serial.println("no OLED at address 0x3C on SDA 5, SCL 4: check the pins of your board");
    display.setTextColor(SSD1306_WHITE);
    hearing = (c38_hearing *)malloc(sizeof *hearing);
    can_hear = hearing && !c38_hear_init(hearing, c38_speech_data, sizeof c38_speech_data,
                                         c38_lexicon_data, sizeof c38_lexicon_data,
                                         c38_workspace, sizeof c38_workspace);
    if (!can_hear)
        Serial.println("no room for the speech model, or speech.h does not match: export again");
    home();
    Serial.println("ready");
}

void loop()
{
    const press pressed = read_button();
    if (pressed == CLICK) {
        answer_text(SAMPLES[next_sample]);
        next_sample = (next_sample + 1) % SAMPLE_COUNT;
    }
    if (pressed == HOLD_OR_DOUBLE && can_hear) {
        hear_clip(next_clip);
        next_clip = (next_clip + 1) % CLIP_COUNT;
    }
    if (!Serial.available())
        return;
    String typed = Serial.readStringUntil('\n');
    typed.trim();
    if (typed == "bench")
        bench();
    else if (typed.length())
        answer_text(typed.c_str());
}
