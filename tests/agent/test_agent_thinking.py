"""The model's notes between tool calls: on Opus 5.5 they come back as
thinking blocks, so the session asks for their summary and the transcript
keeps each non-empty one as a "thought" line."""

import pytest

from fibsem.ai.agent import harness as harness_mod
from fibsem.server.agent import transcript as transcript_mod


def test_the_session_asks_for_the_thinking_summary():
    pytest.importorskip("claude_agent_sdk")
    options = harness_mod.build_options(harness_mod.find_checkout())
    assert options.thinking == {"type": "adaptive", "display": "summarized"}


def test_a_note_in_a_thinking_block_is_a_thought_line():
    pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk import (
        AssistantMessage,
        TextBlock,
        ThinkingBlock,
        ToolUseBlock,
    )

    from fibsem.ai.agent.harness import SdkAgent, _show

    agent = SdkAgent(harness_mod.build_options(harness_mod.find_checkout()))
    _show(
        AssistantMessage(
            content=[
                ThinkingBlock("", "sig"),
                ThinkingBlock("Site 3 is on a bar; moving to site 4.", "sig"),
                ToolUseBlock("t1", "mcp__fibsem__stage_get_position", {}),
                TextBlock("Done."),
            ],
            model="m",
        ),
        agent,
    )
    kinds = [(line["kind"], line["text"]) for line in agent.transcript]
    assert kinds[0] == ("thought", "Site 3 is on a bar; moving to site 4.")
    assert kinds[-1] == ("said", "Done.")
    # An empty one (thinking the model keeps to itself) says nothing.
    assert sum(kind == "thought" for kind, _ in kinds) == 1
    assert "thought" in transcript_mod.KINDS
