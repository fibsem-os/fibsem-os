"""The watchdog in a run: a silent turn is cut short, then the CLI restarted
in a fresh context that starts from the facts the harness saw; a CLI that
crashes mid-run restarts the same way; past the limit the operator is told."""

import asyncio

from fibsem.ai.agent.harness import TurnEnd
from fibsem.ai.agent.harness import loop as loop_mod
from fibsem.ai.agent.harness import watchdog as dog_mod
from tests.server.test_agent_handoff import ResettingAgent, _handoff
from tests.server.test_agent_harness import (  # noqa: F401
    _harness,
    _http,
    api_key,
    microscope,
    session,
)
from tests.waiting import wait_for


def _fast(running, after_s=0.5, restart_s=0.5, restarts_max=3):
    running.harness._dog = dog_mod.Watchdog(after_s, restart_s, restarts_max)


def _line_after_the_first_turn(running, agent):
    """A line for a second turn, once the first is under way."""
    assert wait_for(lambda: agent.prompts, timeout=20)
    harness = running.harness
    harness._loop.call_soon_threadsafe(harness._put, harness._watcher, "EVENT x")


def test_a_silent_turn_is_checked_then_the_cli_restarted(session, monkeypatch):
    monkeypatch.setattr(loop_mod, "WATCHDOG_POLL_S", 0.05)

    async def reply(prompt):
        if len(agent.prompts) == 1:
            agent.line("step", "beam_acquire_image SEM")
            # A CLI gone silent: an interrupt gets no answer.
            await asyncio.Event().wait()
        return TurnEnd(cost_usd=1.0, session_id="scripted")

    agent = ResettingAgent(reply)
    running = _harness(session, agent, handoff=_handoff())
    _fast(running)
    assert wait_for(lambda: len(agent.prompts) >= 2, timeout=20), (
        "timed out waiting for the restarted context's turn"
    )
    assert running.stop() == 0
    assert agent.interrupts == 1
    assert len(agent.conversations) == 1
    fresh = agent.prompts[1]
    assert "fibsem-agent restarted your CLI (restart 1 of 3 this run)" in fresh
    assert "was step: beam_acquire_image SEM" in fresh
    assert "carry on from your plan's next step" in fresh
    assert running.harness._dog.restarts == 1


def test_a_cli_that_ends_mid_run_restarts_instead_of_ending_the_run(session):
    async def reply(prompt):
        if len(agent.prompts) == 2:
            return TurnEnd(subtype="no_result")
        return TurnEnd(cost_usd=1.0, session_id="scripted")

    agent = ResettingAgent(reply)
    running = _harness(session, agent, handoff=_handoff())
    _line_after_the_first_turn(running, agent)
    assert wait_for(lambda: len(agent.prompts) >= 3, timeout=20), (
        "timed out waiting for the restarted context's turn"
    )
    assert running.stop() == 0
    assert "its process ended in the middle of a turn" in agent.prompts[2]


def test_past_its_restarts_the_operator_is_told_and_the_run_ends(session, caplog):
    async def reply(prompt):
        if len(agent.prompts) == 2:
            return TurnEnd(subtype="no_result")
        return TurnEnd(cost_usd=1.0, session_id="scripted")

    agent = ResettingAgent(reply)
    running = _harness(session, agent, handoff=_handoff())
    _fast(running, restarts_max=0)
    _line_after_the_first_turn(running, agent)
    assert running.ended(20) == 1
    assert not agent.conversations
    (told,) = [r.getMessage() for r in caplog.records if "Watchdog: " in r.getMessage()]
    assert "CLI process ended in the middle of a turn" in told
    assert "restarts this run are used up (0)" in told
    with _http(session) as http:
        events = http.get("/app/events", params={"since": 0}).json()
    assert "restarts this run are used up" in str(events)


def test_a_question_waiting_behind_a_long_turn_is_said_at_the_next_call(
    session, monkeypatch
):
    from fibsem.ai.agent import background
    from fibsem.ai.agent import watch as watch_mod

    monkeypatch.setattr(loop_mod, "WATCHDOG_POLL_S", 0.05)
    told = []

    async def reply(prompt):
        if len(agent.prompts) == 1:
            # A long turn: the question waits behind it, and is said to the
            # agent at its next call instead of cutting it short.
            while not agent.background._foreground:
                await asyncio.sleep(0.05)
            told.extend(agent.background.take_foreground(None))
        return TurnEnd(cost_usd=1.0, session_id="scripted")

    agent = ResettingAgent(reply)
    agent.background = background.Runs()
    running = _harness(session, agent, handoff=_handoff())
    assert wait_for(lambda: agent.prompts, timeout=20)
    harness = running.harness
    harness._questions = dog_mod.Questions(wait_s=0.2)
    line = watch_mod.Wake(watch_mod.PROPOSAL, "PROPOSAL item=01 task=setup")
    harness._loop.call_soon_threadsafe(harness._put, harness._watcher, line)
    assert wait_for(lambda: len(agent.prompts) >= 2, timeout=20)
    assert running.stop() == 0
    assert agent.interrupts == 0
    assert told and told[0].startswith("QUESTION WAITING:") and "item=01" in told[0]
    # The question itself still comes as the next prompt.
    assert "PROPOSAL item=01 task=setup" in agent.prompts[1]


def test_a_declined_turn_is_told_to_the_operator_once_and_the_run_goes_on(session):
    async def reply(prompt):
        if len(agent.prompts) <= 2:
            return TurnEnd(cost_usd=1.0, session_id="scripted", stop_reason="refusal")
        return TurnEnd(cost_usd=1.0, session_id="scripted")

    agent = ResettingAgent(reply)
    running = _harness(session, agent, handoff=_handoff())
    _line_after_the_first_turn(running, agent)
    assert wait_for(lambda: len(agent.prompts) >= 2, timeout=20)
    harness = running.harness
    harness._loop.call_soon_threadsafe(harness._put, harness._watcher, "EVENT y")
    assert wait_for(lambda: len(agent.prompts) >= 3, timeout=20)
    assert running.stop() == 0
    with _http(session) as http:
        events = str(http.get("/app/events", params={"since": 0}).json())
    assert events.count("the model declined its last turn") == 1
