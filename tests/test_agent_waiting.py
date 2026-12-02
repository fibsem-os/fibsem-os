"""Headless round 12 H3: /chat says which decision a run waits on, and who can
make it."""

from types import SimpleNamespace

from fibsem.acting import AGENT, OPERATOR
from fibsem.ai.agent.session import AgentControl
from fibsem.server.access.levels import AgentLevel
from fibsem.workflows.proposals import ALIGNMENT_AREA, STATE, Proposal


def _agent(level, pending=(), deciders=(), experiment=True):
    experiment = (
        SimpleNamespace(name="r12", pending_proposals=lambda: list(pending))
        if experiment
        else None
    )
    host = SimpleNamespace(running=True, auth=SimpleNamespace(level=level))
    session = SimpleNamespace(
        experiment=experiment, app_server=host, deciders=lambda: set(deciders)
    )
    return AgentControl(session)


def test_the_waiting_decision_and_who_can_make_it():
    item = SimpleNamespace(name="01-meet-tapir")
    proposal = Proposal(kind=ALIGNMENT_AREA, provenance={"task_id": "run-1"})
    pending = [(item, "Setup", proposal)]

    assert _agent(AgentLevel.WATCH).waiting() is None
    waiting = _agent(AgentLevel.WATCH, pending).waiting()
    assert waiting["proposal"] == "01-meet-tapir · Setup · Alignment area"
    assert waiting["who"].startswith("No one here can decide it")
    assert (
        _agent(AgentLevel.WATCH, pending, {OPERATOR}).waiting()["who"]
        == "Decide it in the window."
    )
    assert _agent(AgentLevel.DRIVE, pending).waiting()["who"] == (
        "Waiting on the agent."
    )
    assert _agent(AgentLevel.ASSIST, pending).waiting()["who"] == (
        "The agent will suggest a decision."
    )
    # Drive, listening: the agent decides it, so the page says it is
    # reviewing and never sends the operator to the window, open or not.
    for deciders in ({AGENT}, {AGENT, OPERATOR}):
        waiting = _agent(AgentLevel.DRIVE, pending, deciders).waiting()
        assert waiting["agent_reviewing"] is True
        assert waiting["who"] == "The agent is reviewing it."
    assert (
        _agent(AgentLevel.WATCH, pending, {OPERATOR}).waiting()["agent_reviewing"]
        is False
    )
    # Its request that only decides this proposal is its suggestion, at
    # Assist or put to the operator at Drive.
    for level, deciders in ((AgentLevel.ASSIST, ()), (AgentLevel.DRIVE, {AGENT})):
        agent = _agent(level, pending, deciders)
        agent.current = lambda: _request("proposal_decide", proposal.id)
        waiting = agent.waiting()
        assert waiting["who"] == "The agent suggested a decision."
        assert waiting["agent_reviewing"] is False
    # Any other request, or one on another proposal, is not.
    agent = _agent(AgentLevel.ASSIST, pending)
    for request in (_request("stage_move_relative"), _request("proposal_decide", "p")):
        agent.current = lambda request=request: request
        assert agent.waiting()["who"] == "The agent will suggest a decision."


def _request(tool, proposal_id=""):
    view = {"actions": [{"tool": tool, "arguments": {"proposal_id": proposal_id}}]}
    return SimpleNamespace(status="pending", to_dict=lambda: view)


def test_a_tilt_asked_as_a_position_reads_as_the_tilt():
    item = SimpleNamespace(name="01-meet-tapir")
    tilt = Proposal(kind=STATE, provenance={"task_id": "run-1", "label": "Tilt"})
    waiting = _agent(AgentLevel.DRIVE, [(item, "Setup", tilt)]).waiting()
    assert waiting["proposal"] == "01-meet-tapir · Setup · Tilt"
    # The header names the open experiment, never the session's plain record.
    assert _agent(AgentLevel.DRIVE).experiment_name() == "r12"
    assert _agent(AgentLevel.DRIVE, experiment=False).experiment_name() is None
