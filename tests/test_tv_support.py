import json

from conftest import RUNTIME, compile_c

from corrigan38 import export, tv


def test_tv_generated_action_checks_match_c(tmp_path, run_c):
    path = tmp_path / "support.c"
    path.write_text(
        export.tv_header()
        + r"""
#include "c38_tv.h"
int main(void)
{
    char s[512], answer[512];
    while (fgets(s, sizeof s, stdin) && fgets(answer, sizeof answer, stdin)) {
        answer[strcspn(answer, "\n")] = 0;
        puts(c38__tv_supported(s, answer) ? "yes" : "no");
    }
    return 0;
}
"""
    )
    binary = compile_c(path, tmp_path / "support", RUNTIME)
    power = '[{"action":"power_off"}]'
    record = '[{"action":"record"}]'
    source = '[{"action":"switch_input","input":"component"}]'
    lower = '[{"action":"volume_down","count":1}]'
    cases = [
        ("shut I so", power, False),
        ("hit office", power, False),
        ("TV OFF!", power, True),
        ("please power down", power, True),
        ("this part would", record, False),
        ("show recordings", record, False),
        ("start recording", record, True),
        ("capture this", record, True),
        ("it's 10", lower, False),
        ("it's too loud", lower, True),
        ("component on please", source, False),
        ("switch to component please", source, True),
        ("switch to usb", source, False),
        ("component input and turn on captions", source[:-1] + ',{"action":"captions_on"}]', True),
        ("search for that", '[{"action":"search"', False),
        ("", "", False),
        ("", "[]", True),
    ]
    for n in range(101):
        answer = json.dumps([dict(action="volume_set", level=n)], separators=(",", ":"))
        cases.append((f"can you set the level to {n}?", answer, True))
        cases.append((f"can you set it to {n + 1}", answer, False))
        cases.append(("hit set to loud", answer, False))
    cases.append(("turn volume to a hundred", answer, True))
    cases.append(("level 101", answer.replace("100", "101"), False))
    inputs = "".join(f"{s}\n{a}\n" for s, a, _ in cases)
    assert [tv.supported(s, a) for s, a, _ in cases] == [ok for _, _, ok in cases]
    expected = ["yes" if ok else "no" for _, _, ok in cases]
    assert run_c(binary, stdin=inputs).splitlines() == expected


def test_noisy_room_routes(tmp_path, run_c):
    from test_remote import ROUTE_C

    task = {"tv_require_context": True}
    path = tmp_path / "room.c"
    path.write_text(export.tv_header(task) + ROUTE_C)
    binary = compile_c(path, tmp_path / "room", RUNTIME)
    cases = [
        "store",
        "off",
        "open the",
        "turn the volume then",
        "up the bit",
        "down bit",
        "up up bit please",
        "yo it err to loud",
        "it's too loud please",
        "not too loud",
        "open the store",
        "turn the tv off",
        "volume ten please",
    ]
    expected = [tv.route(line, task) or "model" for line in cases]
    assert expected[:4] == ["[]"] * 4
    assert all("volume_" in answer for answer in expected[4:9])
    assert expected[9:12] == ["model"] * 3
    assert tv.route("off") is None and tv.route("store") is None
    assert run_c(binary, stdin="\n".join(cases) + "\n").splitlines() == expected
