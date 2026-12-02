"""Setup asks for the point of interest and the alignment area together when
it asks for both: one ``site_placement`` question on one FIB image, whose decision
writes the point through and applies the area. An area left over the milling
at the new point is asked once more, moved clear; an overlap after that is
kept with a warning.

Runs the real task against the Demo microscope, through a real TaskManager.
No Qt.
"""

import threading
import time

import pytest

from fibsem.acting import ActorKind
from fibsem.applications.autolamella.workflows.tasks import select_position
from fibsem.applications.autolamella.workflows.tasks.select_position import (
    SelectMillingPositionTask,
    alignment_area_over_milling,
)
from fibsem.structures.attention import Attention
from fibsem.structures.settings import FibsemRectangle, Point
from fibsem.workflows.interaction import ShowMillingPreview
from fibsem.workflows.proposals import (
    ALIGNMENT_AREA,
    POINT_OF_INTEREST,
    SITE_PLACEMENT,
    STATE,
    Decision,
    DecisionOutcome,
)
from tests.autolamella.test_select_position_review import (  # noqa: F401
    SETUP,
    _experiment,
    _rough_point,
    _run,
    _task,
    microscope,
)

FAR = FibsemRectangle(left=0.05, top=0.05, width=0.2, height=0.2)


def _asked(lamella, kind, count=1, running=None):
    deadline = time.monotonic() + 30
    while True:
        asked = [p for p in lamella.proposals_from(SETUP) if p.kind == kind]
        pending = [p for p in asked if p.asking]
        if len(asked) >= count and pending:
            return pending[-1]
        assert time.monotonic() < deadline, f"{kind} was never asked"
        if running is not None:
            assert running.is_alive(), "the task did not wait for an answer"
        time.sleep(0.01)


def _decide(exp, lamella, question, **values):
    result = exp.decide(
        lamella.id,
        SETUP,
        Decision(
            outcome=DecisionOutcome.Confirmed,
            actor="agent:x",
            proposal_id=question.id,
            values=values,
        ),
    )
    assert result.applied, result.reason


def _supervised(microscope, tmp_path):
    exp = _experiment(tmp_path, microscope, attention=Attention.supervised)
    lamella = exp.positions[0]
    config = lamella.task_config[SETUP]
    config.confirm_position = config.confirm_tilt = False
    task = _task(microscope, exp, deciders=lambda: (ActorKind.agent,))
    running = threading.Thread(target=task.run, daemon=True)
    running.start()
    return exp, lamella, running


def test_both_asked_together_and_written_in_one_decision(microscope, tmp_path):
    exp, lamella, running = _supervised(microscope, tmp_path)
    rough_point = _rough_point(lamella)
    question = _asked(lamella, SITE_PLACEMENT, running=running)
    assert set(question.values) == {"poi", "alignment_area"}
    assert "point of interest and the alignment area" in question.provenance["message"]

    _decide(exp, lamella, question, poi=Point(3e-6, 0.0), alignment_area=FAR)
    running.join(timeout=30)
    assert not running.is_alive(), "the task went on once it was answered"

    assert lamella.poi == Point(3e-6, 0.0)
    assert _rough_point(lamella) != rough_point, "the patterns followed the point"
    assert lamella.alignment_area == FAR
    kinds = [p.kind for p in lamella.proposals_from(SETUP)]
    assert POINT_OF_INTEREST not in kinds and ALIGNMENT_AREA not in kinds
    assert lamella.has_completed_task(SETUP)


def test_an_area_left_over_the_milling_is_asked_once_more_then_kept(
    microscope, tmp_path, monkeypatch, caplog
):
    over = iter([True, True])
    monkeypatch.setattr(
        SelectMillingPositionTask, "_area_over_milling", lambda self: next(over)
    )
    clear = FibsemRectangle(left=0.6, top=0.3, width=0.25, height=0.4)
    monkeypatch.setattr(
        SelectMillingPositionTask, "_area_clear_of_milling", lambda self: clear
    )
    exp, lamella, running = _supervised(microscope, tmp_path)
    first = _asked(lamella, SITE_PLACEMENT, running=running)
    _decide(exp, lamella, first, poi=Point(3e-6, 0.0), alignment_area=FAR)

    again = _asked(lamella, SITE_PLACEMENT, count=2, running=running)
    assert again.values["alignment_area"] == clear, "moved clear of the milling"
    assert "lay over the milling" in again.provenance["message"]
    with caplog.at_level("WARNING"):
        _decide(exp, lamella, again, poi=Point(3e-6, 0.0), alignment_area=FAR)
        running.join(timeout=30)
    assert not running.is_alive()

    assert lamella.alignment_area == FAR, "the second answer is kept"
    assert "kept as decided" in caplog.text
    assert lamella.has_completed_task(SETUP), "an overlap never fails Setup"


def test_automated_the_placement_is_recorded_unasked(microscope, tmp_path):
    exp = _experiment(tmp_path, microscope)
    lamella = exp.positions[0]

    _run(_task(microscope, exp))

    recorded = lamella.proposals_from(SETUP)
    assert [p.kind for p in recorded] == [STATE, STATE, SITE_PLACEMENT]
    assert all(p.current.outcome is DecisionOutcome.Unreviewed for p in recorded)
    assert lamella.has_completed_task(SETUP)


@pytest.mark.parametrize(
    "poi, area, asked",
    [
        (True, True, SITE_PLACEMENT),
        (True, False, POINT_OF_INTEREST),
        (False, True, ALIGNMENT_AREA),
    ],
)
def test_one_switch_on_asks_that_one_alone(poi, area, asked):
    config = select_position.SelectMillingPositionTaskConfig(
        select_poi=poi, confirm_alignment_area=area
    )
    kinds = SelectMillingPositionTask.asks_for(config)
    assert asked in kinds
    others = {SITE_PLACEMENT, POINT_OF_INTEREST, ALIGNMENT_AREA} - {asked}
    assert not others & set(kinds)


def test_an_area_over_the_lamella_s_milling_is_found(microscope, tmp_path):
    exp = _experiment(tmp_path, microscope)
    lamella = exp.positions[0]
    image = microscope.imaging.acquire(beam_type=select_position.BeamType.ION)
    whole = FibsemRectangle(left=0.0, top=0.0, width=1.0, height=1.0)
    lamella.alignment_area = whole
    assert alignment_area_over_milling(image, lamella)
    lamella.alignment_area = FibsemRectangle(left=0.0, top=0.0, width=0.02, height=0.02)
    assert not alignment_area_over_milling(image, lamella)


class _Recorder:
    """A window stand-in: takes every request at once and keeps it."""

    def __init__(self):
        self.requests = []

    def submit(self, request, future):
        self.requests.append(request)
        future.set_result(None)


def test_the_milling_that_follows_the_point_is_drawn_beside_the_question(
    microscope, tmp_path
):
    exp = _experiment(tmp_path, microscope, attention=Attention.supervised)
    lamella = exp.positions[0]
    config = lamella.task_config[SETUP]
    config.confirm_position = config.confirm_tilt = False
    task = _task(microscope, exp, deciders=lambda: (ActorKind.agent,))
    recorder = _Recorder()
    task.task_manager.responder = recorder
    running = threading.Thread(target=task.run, daemon=True)
    running.start()

    question = _asked(lamella, SITE_PLACEMENT, running=running)
    shown = [r for r in recorder.requests if isinstance(r, ShowMillingPreview)]
    assert shown and shown[-1].groups, "drawn before it is asked"
    first = shown[-1].groups[0][0]
    assert first.pattern.point == lamella.poi, "where the point is"
    _decide(exp, lamella, question, poi=Point(3e-6, 0.0), alignment_area=FAR)
    running.join(timeout=30)

    shown = [r for r in recorder.requests if isinstance(r, ShowMillingPreview)]
    assert shown[-1].groups == (), "taken down once it is answered"
