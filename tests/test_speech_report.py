import pytest

from corrigan38 import speech_report


def test_action_scores_use_labels_and_count_invalid_json(monkeypatch):
    answers = {"search bat": "[]", "mute": '[{"action":"mute"}]', "noise": "bad"}
    monkeypatch.setattr(speech_report.runner, "answer", lambda model, line: answers[line])
    rows = [
        {"input": "Volume 10!", "output": '[{"action":"volume_set","level":10}]'},
        {"input": "nothing", "output": "[]"},
        {"input": "mute", "output": '[{"action": "mute"}]'},
    ]
    labels = ["volume ten", "nothing", "nothing", "mute"]
    heard = ["search bravo alpha tango", "noise", "mute", "mute"]
    score = speech_report.action_scores(rows, labels, heard, None)
    assert score["exact"] == score["correct_nonempty"] == 1
    assert score["wrong_nonempty"] == score["false_triggers"] == 2
    assert score["missed"] == score["invalid_json"] == 1
    with pytest.raises(ValueError, match="no held-out"):
        speech_report.action_scores(rows, ["unknown"], ["mute"], None)
    rows.append({"input": "volume ten", "output": "[]"})
    with pytest.raises(ValueError, match="conflicting"):
        speech_report.action_scores(rows, labels, heard, None)
