from pathlib import Path

from conftest import RUNTIME, compile_c

from corrigan38 import export, slots, tokenizer

SLOT_SPECS = [
    {
        "name": "ROOM",
        "kind": "list",
        "values": [
            {"canonical": "kitchen", "forms": ["kitchen", "kitchn"]},
            {"canonical": "living room", "forms": ["lounge"]},
        ],
    },
    {
        "name": "DEVICE",
        "kind": "list",
        "values": [
            {"canonical": "light", "forms": ["lamp", "lights"]},
            {"canonical": "fan"},
        ],
    },
    {"name": "NUMBER", "kind": "number"},
]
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
    forced = slots.placeholders(slots.load(SLOT_SPECS))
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


def test_extract_and_fill():
    table = slots.load(SLOT_SPECS)
    slotted, values = slots.extract(table, "Turn on the Kitchen lamp and the lounge lamp at 21.5")
    assert slotted == "Turn on the <ROOM_1> <DEVICE_1> and the <ROOM_2> <DEVICE_1> at <NUMBER_1>"
    assert values == {
        "<ROOM_1>": "kitchen",
        "<ROOM_2>": "living room",
        "<DEVICE_1>": "light",
        "<NUMBER_1>": "21.5",
    }
    assert slots.fill("<DEVICE_1>.on <ROOM_2> <ROOM_9>", values) == "light.on living room <ROOM_9>"


def test_extract_respects_word_boundaries_and_the_limit():
    table = slots.load(SLOT_SPECS)
    assert slots.extract(table, "kitchenette 4b")[0] == "kitchenette 4b"
    assert slots.extract(table, "1 2 3 4 1")[0] == "<NUMBER_1> <NUMBER_2> <NUMBER_3> 4 <NUMBER_1>"


def test_pair_leaves_values_the_input_lacks_literal():
    table = slots.load(SLOT_SPECS)
    assert slots.slot_pair(table, "kitchen fan on", "fan kitchen light") == (
        "<ROOM_1> <DEVICE_1> on",
        "<DEVICE_1> <ROOM_1> light",
    )


def test_c_tokenizer_and_slots_match_python(tmp_path, run_c):
    tok = make_tokenizer()
    table = slots.load(SLOT_SPECS)
    (tmp_path / "vocab.h").write_text(export.vocab_h(tok, [], slots_used=True))
    (tmp_path / "slots.h").write_text(export.slots_h(table))
    binary = compile_c(
        Path(__file__).parent / "c" / "text_main.c", tmp_path / "text", RUNTIME, tmp_path
    )
    lines = run_c(binary, stdin="\n".join(CORPUS) + "\n").split("\n")
    for k, text in enumerate(CORPUS):
        ids, decoded, slotted, filled = lines[4 * k : 4 * k + 4]
        expected_slotted, values = slots.extract(table, text)
        assert [int(i) for i in ids.split()] == tok.encode(text)
        assert decoded == text
        assert slotted == expected_slotted
        assert filled == slots.fill(expected_slotted, values)
