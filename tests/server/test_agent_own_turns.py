"""Turns the CLI starts itself (a background run's answer): a wake waits
for one to end, and its end counts as any turn's (`Harness._until_cli_idle`,
`Harness._turn_ended`)."""

import time

from fibsem.ai.agent import harness as harness_mod
from fibsem.ai.agent import usage
from fibsem.ai.agent.harness import TurnEnd
from fibsem.ai.agent.session import AgentControl
from tests.server.test_agent_harness import (  # noqa: F401
    POLL_S,
    ScriptedAgent,
    _harness,
    api_key,
    microscope,
    session,
)
from tests.waiting import wait_for


def test_a_wake_waits_for_the_turn_the_cli_started_itself(session):
    """A background run's answer starts a turn of the CLI's own: a prompt
    sent into it would be merged, so the wake goes in once the CLI is idle."""
    operator = AgentControl(session)
    agent = ScriptedAgent()
    agent.busy = False

    async def reply(prompt):
        if prompt.startswith("You are"):
            agent.busy = True

    agent._reply = reply
    running = _harness(session, agent)
    assert wait_for(lambda: len(agent.prompts) == 1, timeout=20)
    operator.message("how is it going?")
    time.sleep(10 * POLL_S)
    assert len(agent.prompts) == 1
    agent.busy = False
    assert wait_for(lambda: len(agent.prompts) >= 2, timeout=20), (
        "timed out waiting for the wake after the CLI's own turn"
    )
    assert running.stop() == 0
    assert agent.interrupts == 0
    assert "how is it going?" in agent.prompts[1]


def test_an_urgent_line_cuts_the_clis_own_turn_short(session):
    operator = AgentControl(session)
    agent = ScriptedAgent()
    agent.busy = False

    async def reply(prompt):
        if prompt.startswith("You are"):
            agent.busy = True

    async def interrupt():
        agent.interrupts += 1
        agent.busy = False

    agent._reply = reply
    agent.interrupt = interrupt
    running = _harness(session, agent)
    assert wait_for(lambda: len(agent.prompts) == 1, timeout=20)
    operator.message("/now look at 01")
    assert wait_for(lambda: len(agent.prompts) >= 2, timeout=20), (
        "timed out waiting for the wake after the interrupt"
    )
    assert running.stop() == 0
    assert agent.interrupts == 1
    after = agent.prompts[1]
    assert after.startswith(harness_mod.INTERRUPTED) and "look at 01" in after


def test_the_clis_own_turn_ends_as_any_turn_does(session):
    """Its tokens and context's size count, and a model that can't answer
    in it ends the run as it would after a turn of the harness's."""
    agent = ScriptedAgent()
    running = _harness(session, agent)
    assert wait_for(lambda: len(agent.prompts) == 1, timeout=20)
    harness = running.harness
    counts = {**usage.zero(), "input": 7}
    harness._loop.call_soon_threadsafe(
        harness._own_turn_ended,
        TurnEnd(cost_usd=0.5, tokens=counts, context={"used": 1234}),
    )
    assert wait_for(lambda: harness._context == {"used": 1234}, timeout=10)
    assert harness._tokens["input"] == 7
    harness._loop.call_soon_threadsafe(
        harness._own_turn_ended, TurnEnd(error="authentication_failed")
    )
    assert running.ended(20) == 1
