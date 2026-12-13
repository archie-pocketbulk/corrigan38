import re
from pathlib import Path

import yaml

from corrigan38 import cli

SKILL = Path(__file__).parents[1] / ".agents" / "skills" / "corrigan38" / "SKILL.md"
CLAUDE_SKILL = Path(__file__).parents[1] / ".claude" / "skills" / "corrigan38" / "SKILL.md"


def test_the_agent_skill_names_only_real_commands_and_flags():
    text = SKILL.read_text()
    front = yaml.safe_load(text.split("---")[1])
    # the Agent Skills format: the name is the folder's, the description at most 1024 characters
    assert front["name"] == SKILL.parent.name
    assert len(front["description"]) <= 1024
    used = re.findall(r"uv run corrigan38 (\w+)([^\n`]*)", text)
    assert {"train", "improve", "listen", "export"} <= {command for command, _ in used}
    for command, rest in used:
        assert command in cli.COMMANDS, command
        for flag in re.findall(r"--[\w-]+", rest):
            assert flag in cli.COMMANDS[command][1], f"{command} has no {flag}"
    assert CLAUDE_SKILL.resolve() == SKILL.resolve()
