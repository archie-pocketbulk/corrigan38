from pathlib import Path

from conftest import RUNTIME, compile_c

from corrigan38 import export, slots, tokenizer

CORPUS = [
    "turn on the kitchen light",
    "Turn ON the Living Room lamp at 7.30 please",
    "set the heater to 21.5 and the fan to 3",
    "don't touch the <ROOM_1> fan",
    "  two  spaces\tand a tab ",
    "café über straße 😀 ok",
    "it's 100% done... right?!",
    "kitchenette is not the kitchen, KITCHN or lounge",
    "lights 1 2 3 4 5 and 2 again",
    "<NUMBER_01> stays and <BOGUS_2> too",
    "x_kitchen kitchen_x 4b kitchen",
    "",
]


def make_tokenizer() -> tokenizer.Tokenizer:
    forced = slots.placeholders(["ROOM", "NUMBER"])
    return tokenizer.build(CORPUS * 2, forced, max_pieces=60)


def test_split_keeps_words_placeholders_and_spaces():
    pieces = tokenizer.split(" don't stop <ROOM_1>!  9am\té")
    assert pieces == [" don't", " stop", " <ROOM_1>", "!", "  ", "9", "am", "\t", "é"]


def test_encode_round_trips_and_falls_back_to_bytes():
    tok = make_tokenizer()
    for text in CORPUS:
        assert tok.decode(tok.encode(text)) == text
    assert tok.encode("~") == [tokenizer.BYTE0 + ord("~")]


def test_build_puts_forced_pieces_first_then_common_ones():
    tok = tokenizer.build(["a b b c c c"], ["[team]"])
    assert tok.pieces == ["[team]", " c", " b"]


def test_prompt_adds_the_question_and_respects_the_limit():
    tok = tokenizer.Tokenizer([" hello"])
    assert tok.prompt("hello", question=300) == [1, 3, 300, 261, 4]
    assert tok.prompt("hello hello hello", limit=4) == [1, 3, 261, 4]
    ids, body = tok.example("hello", "hello")
    assert ids == [1, 3, 261, 4, 261, 2] and body == 3


def test_encode_offsets_point_at_each_token():
    tok = make_tokenizer()
    for text in filter(None, CORPUS):
        ids, starts = tok.encode_offsets(text)
        data = text.encode()
        ends = [*starts[1:], len(data)]
        assert b"".join(data[s:e] for s, e in zip(starts, ends, strict=True)) == data
        assert tok.decode(ids) == text


def test_c_tokenizer_matches_python(tmp_path, run_c):
    tok = make_tokenizer()
    (tmp_path / "vocab.h").write_text(export.vocab_h(tok, [], None))
    source = Path(__file__).parent / "c" / "text_main.c"
    binary = compile_c(source, tmp_path / "text", RUNTIME, tmp_path)
    lines = run_c(binary, stdin="\n".join(CORPUS) + "\n").split("\n")
    for k, text in enumerate(CORPUS):
        ids, decoded = lines[2 * k : 2 * k + 2]
        assert [int(i) for i in ids.split()] == tok.encode(text)
        assert decoded == text
