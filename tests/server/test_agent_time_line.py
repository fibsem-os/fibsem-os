"""The time line in a run: with the playbook's ``time_line`` on, the first
prompt and every wake end with it; off, none does."""

from fibsem.ai.agent.harness import clock
from fibsem.ai.agent.harness import loop as loop_mod
from tests.server.test_agent_handoff import ResettingAgent, _handoff
from tests.server.test_agent_harness import (  # noqa: F401
    _harness,
    _http,
    api_key,
    microscope,
    session,
)
from tests.server.test_agent_watchdog_runs import _line_after_the_first_turn
from tests.waiting import wait_for


def _run(session, agent):
    running = _harness(session, agent, handoff=_handoff())
    _line_after_the_first_turn(running, agent)
    assert wait_for(lambda: len(agent.prompts) >= 2, timeout=20), (
        "timed out waiting for the second turn"
    )
    assert running.stop() == 0
    return agent.prompts


def test_with_the_time_line_on_every_prompt_ends_with_the_time(session, monkeypatch):
    monkeypatch.setattr(loop_mod.Harness, "time_line", clock.TimeLine())
    prompts = _run(session, ResettingAgent())
    for prompt in prompts[:2]:
        last = prompt.rstrip().splitlines()[-1]
        assert last.startswith("Time: ") and "this run started" in last


def test_with_it_off_no_prompt_says_the_time(session):
    prompts = _run(session, ResettingAgent())
    assert not any("Time: " in prompt for prompt in prompts)
