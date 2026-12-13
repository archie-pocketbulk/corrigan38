/* Only exported for tv-remote-actions. Return 0 to defer to the transformer. */
#ifndef C38_TV_H
#define C38_TV_H
#include <stdio.h>
#include <string.h>

static inline int c38__member(const char *list, const char *word, size_t size)
{
    while (*list) {
        size_t n = strcspn(list, " ");
        if (n == size && !memcmp(list, word, n))
            return 1;
        list += n + (list[n] != 0);
    }
    return 0;
}

static inline int c38__all_words(const char *text, const char *list)
{
    while (*text) {
        size_t n = strcspn(text, " ");
        if (!c38__member(list, text, n))
            return 0;
        text += n + (text[n] != 0);
    }
    return 1;
}

static inline int c38__tv_has_word(const char *text, const char *list)
{
    char word[16];
    size_t n = 0;
    for (;;) {
        unsigned char c = (unsigned char)*text++;
        if (c >= 'A' && c <= 'Z')
            c += 'a' - 'A';
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            if (n < sizeof word)
                word[n++] = (char)c;
        } else {
            if (n && n < sizeof word && c38__member(list, word, n))
                return 1;
            if (!c)
                return 0;
            n = 0;
        }
    }
}

static inline int c38__tv_levels_supported(const char *text, const char *out)
{
    int count = 0;
    for (const char *p = out; (p = strstr(p, "\"action\":\"volume_set\"")); p++)
        count++;
    if (!count)
        return 1;
    const int spoken = c38__tv_has_word(text, C38_TV_NUMBERS);
    for (const char *p = out; (p = strstr(p, "\"level\":")); ) {
        p += 8;
        size_t n = strspn(p, "0123456789");
        if (!n || n > 3 || p[n] != '}' || (n > 1 && *p == '0'))
            return 0;
        if (n == 3 && memcmp(p, "100", 3))
            return 0;
        char number[4] = {0};
        memcpy(number, p, n);
        if (!spoken && !c38__tv_has_word(text, number))
            return 0;
        count--;
    }
    return count == 0;
}

static inline int c38__tv_supported(const char *text, const char *out)
{
    if (*out != '[' || out[strlen(out) - 1] != ']')
        return 0;
    if (strstr(out, "\"action\":\"power_off\"") && !c38__tv_has_word(text, C38_TV_POWER_WORDS))
        if (!c38__tv_has_word(text, "down") || !c38__tv_has_word(text, "power shut"))
            return 0;
    if (strstr(out, "\"action\":\"record\"") && !c38__tv_has_word(text, C38_TV_RECORD_WORDS))
        return 0;
    if (strstr(out, "\"input\":\"component\"") && !c38__tv_has_word(text, "component"))
        return 0;
    const char *first = strstr(out, "\"action\":");
    if (first && !strstr(first + 1, "\"action\":") && strstr(first, "\"action\":\"switch_input\"")
        && c38__tv_has_word(text, "on off") && !c38__tv_has_word(text, C38_TV_INPUT_WORDS))
        return 0;
    if (strstr(out, "\"action\":\"volume_") && !c38__tv_has_word(text, C38_TV_VOLUME_WORDS))
        if (!c38__tv_has_word(text, "set") || !strstr(out, "\"action\":\"volume_set\""))
            return 0;
    if (strstr(out, "\"action\":\"power_on\"") && !c38__tv_has_word(text, C38_TV_WAKE_WORDS))
        return 0;
    if (strstr(out, "\"action\":\"channel_set\"") && !strpbrk(text, "0123456789")
        && !c38__tv_has_word(text, C38_TV_NUMBERS))
        return 0;
    return c38__tv_levels_supported(text, out);
}

static inline int c38__tv_volume(char *value, char *out, int max)
{
    if (!strncmp(value, "to ", 3) || !strncmp(value, "at ", 3))
        value += 3;
    size_t n = strlen(value);
    if (n > 7 && !strcmp(value + n - 7, " please"))
        value[n - 7] = 0;
    int level = -1;
    if (*value && strlen(value) <= 3 && !value[strspn(value, "0123456789")]) {
        level = 0;
        for (const char *p = value; *p; p++)
            level = level * 10 + *p - '0';
    } else {
        const char *name = C38_TV_LEVELS;
        for (int i = 0; i <= 100; i++, name += strlen(name) + 1)
            if (!strcmp(value, name)) {
                level = i;
                break;
            }
    }
    if (level >= 0 && level <= 100)
        return snprintf(out, max, "[{\"action\":\"volume_set\",\"level\":%d}]", level);
    if (!strcmp(value, "then") || !strcmp(value, "to") || !strcmp(value, "at") || !value[strspn(value, "-+0123456789. ")]
        || c38__all_words(value, C38_TV_NUMBERS))
        return snprintf(out, max, "[]");
    return 0;
}

static inline int c38__tv_short(const char *word, size_t n, char *out, int max)
{
    if (c38__member(C38_TV_DIRECT, word, n))
        return snprintf(out, max, "[{\"action\":\"%s\"}]", word);
    if (c38__member(C38_TV_DIRECTIONS, word, n))
        return snprintf(out, max, "[{\"action\":\"nav_%s\",\"count\":1}]", word);
    if (!word[strspn(word, "abcdefghijklmnopqrstuvwxyz'")]
        && !c38__member(C38_TV_STANDALONE, word, n))
        return snprintf(out, max, "[]");
    return 0;
}

static inline int c38__tv_hdmi(char *value, char *out, int max)
{
    size_t n = strlen(value);
    if (n > 7 && !strcmp(value + n - 7, " please"))
        value[n - 7] = 0;
    if (strchr(value, ' '))
        return 0;
    int port = 0, index = 1;
    if (*value >= '1' && *value <= '4' && !value[1])
        port = *value - '0';
    for (const char *p = C38_TV_PORTS; *p; p += strlen(p) + 1, index++)
        if (!strcmp(value, p))
            port = index;
    if (!port)
        return snprintf(out, max, "[]");
    return snprintf(out, max, "[{\"action\":\"switch_input\",\"input\":\"hdmi%d\"}]", port);
}

static inline int c38__invalid_port(const char *line)
{
    for (const char *p = line; p; p = strchr(p, ' ')) {
        if (*p == ' ')
            p++;
        const char *value = !strncmp(p, "hdmi ", 5) ? p + 5
                          : !strncmp(p, "h d m i ", 8) ? p + 8 : NULL;
        if (!value || *value < '0' || *value > '9')
            continue;
        char second = value[1 + (value[1] == ' ')];
        if (*value < '1' || *value > '4' || (second >= '0' && second <= '9'))
            return 1;
    }
    return 0;
}

static inline const char *c38__tv_relative(char *line)
{
    size_t n = strlen(line);
    int polite = n > 7 && !strcmp(line + n - 7, " please");
    if (polite)
        line[n -= 7] = 0;
    const char *step = NULL;
    int up = !strncmp(line, "up ", 3);
    if (up || !strncmp(line, "down ", 5)) {
        const char *rest = line + (up ? 3 : 5);
        if (!strcmp(rest, "bit") || !strcmp(rest, "a bit") || !strcmp(rest, "the bit")
            || !strcmp(rest, "to bit") || !strcmp(rest, up ? "up bit" : "down bit"))
            step = up ? "up" : "down";
    }
    if (n >= 7 && !strcmp(line + n - 5, " loud")) {
        line[n - 5] = 0;
        const char *last = strrchr(line, ' ');
        last = last ? last + 1 : line;
        if (c38__all_words(line, C38_TV_COMPLAINT) && (!strcmp(last, "too")
            || (!strcmp(last, "to") && c38__tv_has_word(line, "it"))))
            step = "down";
        line[n - 5] = ' ';
    }
    if (polite)
        line[n] = ' ';
    return step;
}

static inline int c38__tv_normalized(char *line, char *out, int max)
{
    size_t n = strlen(line);
    if (c38__invalid_port(line))
        return snprintf(out, max, "[]");
    char *input = line + (!strncmp(line, "switch to ", 10) ? 10 : 0);
    size_t port = !strncmp(input, "hdmi", 4) ? 4 : !strncmp(input, "h d m i", 7) ? 7 : 0;
    if (port && (!input[port] || input[port] == ' '))
        return c38__tv_hdmi(input + port + (input[port] != 0), out, max);
    if (n && !strchr(line, ' '))
        return c38__tv_short(line, n, out, max);
    if (!strcmp(line, "open the") || !strcmp(line, "turn it a") || !strcmp(line, "turn the bit")
        || !strcmp(line, "turn it out") || !strcmp(line, "can you turn it out"))
        return snprintf(out, max, "[]");
    const char *step = c38__tv_relative(line);
    if (step)
        return snprintf(out, max, "[{\"action\":\"volume_%s\",\"count\":1}]",
                        step);
    if (n >= 9 && n <= 39 && !strncmp(line, "search ", 7)
        && !line[7 + strspn(line + 7, "abcdefghijklmnopqrstuvwxyz")]
        && !c38__member("for please now", line + 7, n - 7))
        return snprintf(out, max, "[{\"action\":\"search\",\"query\":\"%s\"}]", line + 7);
    for (const char *p = C38_TV_PREFIXES; *p; p += strlen(p) + 1) {
        size_t len = strlen(p);
        if (!strncmp(line, p, len) && (!line[len] || line[len] == ' '))
            return c38__tv_volume(line + len + (line[len] != 0), out, max);
    }
    if (strcmp(line, "tv") && c38__all_words(line, C38_TV_FRAGMENTS))
        return snprintf(out, max, "[]");
    return 0;
}

static inline int c38__tv_route(const char *text, char *out, int max)
{
    char line[128];
    size_t n = 0;
    if (strlen(text) >= sizeof line)
        return 0;
    for (; *text; text++) {
        unsigned char c = (unsigned char)*text;
        if (c > 127)
            return 0;
        if (strchr(" \t\r\n\v\f", c)) {
            if (n && line[n - 1] != ' ')
                line[n++] = ' ';
        } else
            line[n++] = (char)(c >= 'A' && c <= 'Z' ? c + 32 : c);
    }
    while (n && strchr(" !?.,", line[n - 1]))
        n--;
    line[n] = 0;
    return c38__tv_normalized(line, out, max);
}
#endif
