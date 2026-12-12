"""Whole numbers as words and back (docs/MODEL.md, Speech to text). Piper reads words and the
speech model writes words, so each number is a few words it knows; the text model reads digits."""

import re

ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
WORDS = [*ONES, *TENS, "hundred", "thousand"]
VALUES = {word: n for n, word in enumerate(ONES)}
VALUES |= {word: 20 + 10 * n for n, word in enumerate(TENS)}
# the kinds of number word that may come next inside one number
FOLLOWS = {
    "zero": set(),
    "ones": {"hundred", "thousand"},
    "teen": {"hundred", "thousand"},
    "tens": {"ones", "thousand"},
    "hundred": {"ones", "teen", "tens", "thousand"},
    "thousand": {"ones", "teen", "tens"},
}


def number_words(n: int) -> list[str]:
    """0 to 999,999 as words: 143 is one hundred forty three."""
    if n >= 1000:
        rest = number_words(n % 1000) if n % 1000 else []
        return [*number_words(n // 1000), "thousand", *rest]
    if n >= 100:
        return [ONES[n // 100], "hundred", *(number_words(n % 100) if n % 100 else [])]
    if n >= 20:
        return [TENS[n // 10 - 2], *([ONES[n % 10]] if n % 10 else [])]
    return [ONES[n]]


def spoken_digits(digits: str) -> str:
    """Digit by digit with a leading zero or more than six digits: 007 is zero zero seven."""
    if len(digits) > 6 or (len(digits) > 1 and digits[0] == "0"):
        return " ".join(ONES[int(digit)] for digit in digits)
    return " ".join(number_words(int(digits)))


def digits_to_words(text: str) -> str:
    spaced = re.sub(r"[0-9]+", lambda match: f" {spoken_digits(match.group())} ", text)
    return re.sub(r"\s+", " ", spaced).strip()


def kind_of(word: str | None) -> str | None:
    if word in ("hundred", "thousand"):
        return word
    value = VALUES.get(word)
    if value is None:
        return None
    return "zero" if value == 0 else "ones" if value < 10 else "teen" if value < 20 else "tens"


def fits(number: list[int], last: str, kind: str | None) -> bool:
    """Whether a word of this kind continues the number: no 2100 from twenty one hundred."""
    if kind not in FOLLOWS[last]:
        return False
    return not (kind == "hundred" and number[1] >= 20) and not (kind == "thousand" and number[0])


def grow(number: list[int], word: str, kind: str) -> None:
    """The number is [thousands, rest]."""
    if kind == "hundred":
        number[1] *= 100
    elif kind == "thousand":
        number[0], number[1] = number[1], 0
    else:
        number[1] += VALUES[word]


def words_to_digits(text: str) -> str:
    """Spoken whole numbers back to digits: volume fifty six is volume 56."""
    words, out, number, last = text.split(), [], None, None
    for n, word in enumerate(words):
        kind = kind_of(word)
        after = kind_of(words[n + 1] if n + 1 < len(words) else None)
        if word == "and" and number and last in ("hundred", "thousand") and after in FOLLOWS[last]:
            continue
        if number and fits(number, last, kind):
            grow(number, word, kind)
        else:
            out += [str(number[0] * 1000 + number[1])] if number else []
            number = [0, VALUES[word]] if kind in ("zero", "ones", "teen", "tens") else None
            out += [] if number else [word]
        last = kind
    out += [str(number[0] * 1000 + number[1])] if number else []
    return " ".join(out)
