"""The agent's requests that older versions saved on the experiment (an
``actions`` proposal about the experiment, not an item): kept as they were
read, so a save doesn't drop them, and one still waiting when that app closed
reads as withdrawn. New requests are on the event record only
(``fibsem.server.agent.requests``)."""

import os

import pytest

from fibsem.acting import Actor
from fibsem.workflows.experiment import FibsemExperiment
from fibsem.workflows.proposals import Decision, DecisionOutcome, Proposal

CALLS = [{"tool": "stage_move_relative", "arguments": {"dx": 1e-6}}]


@pytest.fixture
def experiment(tmp_path):
    exp = FibsemExperiment.create(tmp_path, "plain")
    assert os.path.isdir(exp.path)
    return exp


def _old_request(**decided):
    proposal = Proposal(
        kind="actions",
        values={"actions": CALLS},
        provenance={"reason": "the stage drifted", "asked": True},
        asked_by=Actor.agent("claude"),
    )
    if decided:
        proposal.decisions.append(
            Decision(actor=Actor.operator("op"), proposal_id=proposal.id, **decided)
        )
    return proposal


def test_old_requests_are_kept_and_one_still_waiting_reads_as_withdrawn(experiment):
    decided = _old_request(outcome=DecisionOutcome.Rejected, reason="not now")
    waiting = _old_request()
    experiment.proposals = [decided, waiting]
    experiment.save()

    read = FibsemExperiment.load(experiment.path)
    read.save()
    again = FibsemExperiment.load(experiment.path)

    by_id = {p.id: p for p in again.proposals}
    assert by_id[decided.id].current.reason == "not now"
    assert by_id[waiting.id].withdrawn
    assert by_id[waiting.id].values["actions"] == CALLS
