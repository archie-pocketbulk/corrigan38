from pathlib import Path

from conftest import RUNTIME, compile_c, random_model

from corrigan38 import entities, export, reference, runner, slots, tokenizer

NAMES = ["DEVICE", "ROOM"]
TEXTS = [
    "turn on the kitchen light",
    "Kitchen LIGHT off, then the living room fan and the kitchen light again",
    "set the hall heater to 21",
    "the café lamp in the über room",
    "",
    "lamp lamp lamp lamp lamp lamp lamp lamp lamp lamp lamp lamp lamp lamp lamp lamp lamp end",
]


def make_tokenizer() -> tokenizer.Tokenizer:
    forced = ["<tag>", *entities.tag_pieces(NAMES), *slots.placeholders(NAMES)]
    return tokenizer.build(TEXTS * 2, forced, max_pieces=40)


def test_locate_finds_whole_words_ignoring_case():
    found = [{"text": "kitchen light", "type": "DEVICE"}, {"text": "kitchen", "type": "ROOM"}]
    text = "Kitchen LIGHT off, kitchenette and the kitchen light"
    assert entities.locate(text, found, NAMES) == [(0, 0, 13), (0, 39, 52)]
    assert entities.locate("the fan", [{"text": "fan", "type": "ROOM"}], NAMES) == [(1, 4, 7)]
    assert entities.locate("the fan", [{"text": "fans", "type": "ROOM"}], NAMES) is None
    assert entities.locate("the fan", [{"text": "fan", "type": "TIME"}], NAMES) is None


def test_tags_round_trip_to_the_same_spans():
    tok = make_tokenizer()
    text = "the living room fan and the café lamp"
    found = [
        {"text": "living room", "type": "ROOM"},
        {"text": "fan", "type": "DEVICE"},
        {"text": "café lamp", "type": "DEVICE"},
    ]
    spans = entities.locate(text, found, NAMES)
    assert spans == [(1, 4, 15), (0, 16, 19), (0, 28, 38)]
    ids, ranges = entities.token_ranges(tok, text)
    tags = entities.bio(ranges, spans)
    assert tags is not None and len(tags) == len(ids)
    assert entities.spans_of(tags, ranges) == spans
    assert entities.bio(ranges, [(0, 5, 15)]) is None
    assert entities.bio(entities.token_ranges(tok, "a  b")[1], [(0, 0, 4)]) is None


def test_tag_row_learns_only_the_second_copy():
    tok = make_tokenizer()
    tag_ids = [tok.index[piece] for piece in entities.tag_pieces(NAMES)]
    row = entities.tag_row(tok, "kitchen light", [(1, 0, 7), (0, 8, 13)], 261, tag_ids)
    n = len(row["at"])
    assert row["ids"][: 3 + n + 1] == [1, 261, 3, *row["ids"][3 : 3 + n], 3]
    assert row["ids"][row["at"][0] : row["at"][-1] + 1] == row["ids"][3 : 3 + n]
    assert row["tags"][0] == 3 and row["tags"][-1] in (1, 2)


def test_mark_numbers_values_and_fill_puts_them_back():
    text = "kitchen fan, hall fan, kitchen light"
    spans = [(1, 0, 7), (0, 8, 11), (1, 13, 17), (0, 18, 21), (1, 23, 30), (0, 31, 36)]
    slotted, values = slots.mark(text, spans, NAMES)
    assert slotted == "<ROOM_1> <DEVICE_1>, <ROOM_2> <DEVICE_1>, <ROOM_1> <DEVICE_2>"
    output = slots.mark_output('{"room":"Kitchen","device":"fan","other":"garage"}', values)
    assert output == '{"room":"<ROOM_1>","device":"<DEVICE_1>","other":"garage"}'
    assert slots.fill("<ROOM_2> <ROOM_9> <DEVICE_1>", values) == "hall <ROOM_9> fan"


def test_a_fourth_value_of_a_type_stays_literal():
    text = "a b c d a"
    spans = [(0, i, i + 1) for i in range(0, 9, 2)]
    assert slots.mark(text, spans, NAMES)[0] == "<DEVICE_1> <DEVICE_2> <DEVICE_3> d <DEVICE_1>"


def test_c_entities_match_python(tmp_path, run_c):
    tok = make_tokenizer()
    random_model(tmp_path / "model.bin", 1, V=tok.V, T=64)
    blob = (tmp_path / "model.bin").read_bytes()
    model = runner.Runner({"kind": "generate"}, reference.load(blob), tok, NAMES, "<tag>")
    tag_ids = [tok.index[piece] for piece in entities.tag_pieces(NAMES)]
    tagging = {"entities": NAMES, "tag": tok.index["<tag>"], "tag_ids": tag_ids, "question": None}
    (tmp_path / "model.h").write_text(export.model_h(blob, model.model.config))
    (tmp_path / "vocab.h").write_text(export.vocab_h(tok, [], tagging))
    source = Path(__file__).parent / "c" / "entities_main.c"
    binary = compile_c(source, tmp_path / "entities", RUNTIME, tmp_path)
    lines = run_c(binary, stdin="\n".join(TEXTS) + "\n").split("\n")
    found_any = False
    for k, text in enumerate(TEXTS):
        spans = runner.find_entities(model, text)
        found_any = found_any or bool(spans)
        slotted, values = slots.mark(text, spans, NAMES)
        expected = [str(n) for kind, start, end in spans for n in (kind, start, end - start)]
        assert lines[3 * k].split() == expected
        assert lines[3 * k + 1 : 3 * k + 3] == [slotted, slots.fill(slotted, values)]
    assert found_any
