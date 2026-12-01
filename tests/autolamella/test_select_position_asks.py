"""Select Position asks its two confirmations through ``ask``.

The tilt to the milling angle and the move to the milling position are
``state`` questions on the record, whether the review preference is on or
off, each with a switch of its own in the task's settings (``confirm_tilt``,
``confirm_position``). Off, that one question is recorded and not asked.
Automated, nobody is asked, so both go on the record as proposed,
``Unreviewed``; supervised, each waits for an answer, window or not. The alignment area is asked the same way, and the point of
interest is proposed at the end for afterwards, preference or not.

Runs the real task against the Demo microscope, which starts 38° from the
milling angle, so the tilt is asked.
"""

import os
from pathlib import Path

import pytest
from psygnal.containers import EventedDict

from fibsem.applications.autolamella.structures import (
    Experiment,
)
from fibsem.applications.autolamella.workflows.tasks.manager import TaskManager
from fibsem.applications.autolamella.workflows.tasks.rough import MillRoughTaskConfig
from fibsem.applications.autolamella.workflows.tasks.select_position import (
    SelectMillingPositionTask,
    SelectMillingPositionTaskConfig,
)
from fibsem.structures.attention import Attention
from fibsem.structures.settings import FibsemRectangle, FibsemStagePosition
from fibsem.workflows.proposals import (
    ALIGNMENT_AREA,
    DETECTION,
    POINT_OF_INTEREST,
    STATE,
    DecisionOutcome,
)
from tests.answering import answering
from tests.fixtures.microscopes import demo_microscope
from tests.protocols import planned, task_protocol

SETUP = "Setup Lamella Position"
ROUGH = "Rough Milling"
MILLING_ANGLE = 15.0


def _in_run(relpath: str):
    """(task folder, file name) of an image in a run's own folder,
    ``<task>/<YYYYMMDD-HHMMSS>/<file>``."""
    parts = Path(relpath).parts
    assert len(parts) == 3, f"{relpath} is not in a run's folder"
    return parts[0], parts[-1]


microscope = demo_microscope("microscope-configuration.yaml", scope="function")


def _experiment(
    tmp_path: Path, microscope, attention=Attention.automated, **flags
) -> Experiment:
    exp = Experiment(path=tmp_path, name="asks-exp")
    exp.task_protocol = task_protocol(
        planned(name=SETUP, required=True, attention=attention),
        planned(name=ROUGH, required=True, requires=[SETUP]),
    )
    os.makedirs(exp.path, exist_ok=True)
    exp.add_new_lamella(
        microscope.get_state(),
        EventedDict(
            {
                SETUP: SelectMillingPositionTaskConfig(
                    task_name=SETUP,
                    milling_angle=MILLING_ANGLE,
                    auto_milling_alignment=False,
                    use_autofocus=False,
                    select_poi=True,
                    **flags,
                ),
                ROUGH: MillRoughTaskConfig(task_name=ROUGH),
            }
        ),
    )
    lamella = exp.positions[0]
    lamella.path.mkdir(parents=True, exist_ok=True)
    lamella.milling_pose = microscope.get_state()
    return exp


def _task(microscope, exp) -> SelectMillingPositionTask:
    manager = TaskManager(microscope=microscope, experiment=exp)
    lamella = exp.positions[0]
    return SelectMillingPositionTask(
        microscope=microscope,
        config=lamella.task_config[SETUP],
        lamella=lamella,
        task_manager=manager,
    )


def _supervised_in_a_window_less_run(monkeypatch):
    """The task reads "supervised" off the window's protocol; headless there
    is no window, so a supervised run has to be stood up by hand."""
    monkeypatch.setattr(
        SelectMillingPositionTask, "validate", property(lambda self: True)
    )


# ---------------------------------------------------------------------------
# What it declares
# ---------------------------------------------------------------------------


def test_the_flags_take_the_position_question_out_of_the_declaration():
    on = SelectMillingPositionTaskConfig(task_name=SETUP)
    assert on.confirm_position and on.confirm_tilt, "on by default: today's prompts"
    assert on.confirm_alignment_area, "on by default too"
    assert on.select_poi, "and the point of interest"
    assert SelectMillingPositionTask.asks_for(on) == (
        STATE,
        POINT_OF_INTEREST,
        ALIGNMENT_AREA,
    )
    one = SelectMillingPositionTaskConfig(
        task_name=SETUP, confirm_position=False, select_poi=False
    )
    assert SelectMillingPositionTask.asks_for(one) == (STATE, ALIGNMENT_AREA), (
        "the tilt still asks"
    )
    off = SelectMillingPositionTaskConfig(
        task_name=SETUP,
        confirm_position=False,
        confirm_tilt=False,
        confirm_alignment_area=False,
        select_poi=False,
    )
    assert SelectMillingPositionTask.asks_for(off) == ()
    walk = SelectMillingPositionTaskConfig(
        task_name=SETUP,
        confirm_position=False,
        confirm_tilt=False,
        confirm_alignment_area=False,
        select_poi=False,
        auto_milling_alignment=True,
    )
    assert SelectMillingPositionTask.asks_for(walk) == (DETECTION,)


# ---------------------------------------------------------------------------
# With the preference on
# ---------------------------------------------------------------------------


def test_headless_both_confirmations_go_on_the_record_unreviewed(microscope, tmp_path):
    exp = _experiment(tmp_path, microscope)
    lamella = exp.positions[0]
    assert microscope.stage_movement.current_milling_angle() == pytest.approx(38.0), (
        "the Demo stage starts off the angle"
    )
    before = microscope.stage.position.get_value()

    _task(microscope, exp).run()

    tilt, position, point, area = lamella.proposals_from(SETUP)
    assert [p.kind for p in (tilt, position, point, area)] == [
        STATE,
        STATE,
        POINT_OF_INTEREST,
        ALIGNMENT_AREA,
    ], "the tilt, the position, the point, then the alignment area"
    assert (
        tilt.current.outcome is DecisionOutcome.Unreviewed
        and position.current.outcome is DecisionOutcome.Unreviewed
        and point.current.outcome is DecisionOutcome.Unreviewed
    )

    assert "Tilt to the milling angle (15.0" in tilt.provenance["message"]
    assert "38.0" in tilt.provenance["message"], "says where the stage is"
    assert tilt.values["stage_position"].t == pytest.approx(before.t), (
        "proposed before the tilt"
    )
    assert lamella.milling_pose.stage_position.t != pytest.approx(before.t), (
        "and the pose stored at the end is after it"
    )
    assert _in_run(tilt.provenance["reference_image"]) == (
        SETUP,
        f"ref_{SETUP}_start_ib.tif",
    )
    assert microscope.stage_movement.current_milling_angle() == pytest.approx(
        MILLING_ANGLE
    ), "and the task tilted, as it does when nobody answers"

    assert "Double click the image" in position.provenance["message"]
    pose = position.values["stage_position"]
    assert isinstance(pose, FibsemStagePosition)
    assert position.current.values["stage_position"] == pose, "used as proposed"
    assert _in_run(position.provenance["reference_image"]) == (
        SETUP,
        f"ref_{SETUP}_post_tilt_ib.tif",
    ), "sits on the image taken at the milling angle"
    assert os.path.exists(
        os.path.join(str(lamella.path), position.provenance["reference_image"])
    )
    assert lamella.has_completed_task(SETUP), "automated: nothing waits"


def test_a_switched_off_confirmation_is_recorded_and_not_asked(
    microscope, tmp_path, monkeypatch
):
    """Off means that one question behaves as Automated -- and is still on
    the record, so the run can be read afterwards -- while the other is
    asked. Stood up as supervised so the difference is the switch alone."""
    _supervised_in_a_window_less_run(monkeypatch)
    exp = _experiment(
        tmp_path, microscope, attention=Attention.supervised, confirm_tilt=False
    )
    lamella = exp.positions[0]

    with answering(exp) as answered:
        _task(microscope, exp).run()

    tilt, position = [p for p in lamella.proposals_from(SETUP) if p.kind == STATE]
    assert (
        tilt.current.outcome is DecisionOutcome.Unreviewed
        and "turned off" in tilt.current.reason
    )
    assert (
        position in answered
        and position.current.outcome is not DecisionOutcome.Unreviewed
    ), "asked, and it waited for the answer"


# ---------------------------------------------------------------------------
# Supervised, with no window to ask in: the same questions, and they wait
# ---------------------------------------------------------------------------


def test_without_a_window_both_confirmations_wait_for_an_answer(
    microscope, tmp_path, monkeypatch
):
    _supervised_in_a_window_less_run(monkeypatch)
    exp = _experiment(tmp_path, microscope, attention=Attention.supervised)
    lamella = exp.positions[0]

    with answering(exp) as answered:
        _task(microscope, exp).run()

    tilt, position = [p for p in lamella.proposals_from(SETUP) if p.kind == STATE]
    assert "Tilt to the milling angle" in tilt.provenance["message"]
    assert "Double click the image" in position.provenance["message"]
    assert answered[:2] == [tilt, position], "each waited for its answer"
    assert (
        tilt.current.outcome is not DecisionOutcome.Unreviewed
        and position.current.outcome is not DecisionOutcome.Unreviewed
    )
    assert microscope.stage_movement.current_milling_angle() == pytest.approx(
        MILLING_ANGLE
    ), "the tilt was confirmed, so the task tilted"


def test_without_a_window_the_flags_still_switch_the_questions_off(
    microscope, tmp_path, monkeypatch
):
    """Off, the task tilts and carries on, and the record says the question
    was turned off rather than that nobody was there."""
    _supervised_in_a_window_less_run(monkeypatch)
    exp = _experiment(
        tmp_path,
        microscope,
        attention=Attention.supervised,
        confirm_tilt=False,
        confirm_position=False,
    )
    lamella = exp.positions[0]

    with answering(exp):
        _task(microscope, exp).run()

    tilt, position = [p for p in lamella.proposals_from(SETUP) if p.kind == STATE]
    assert "turned off" in tilt.current.reason
    assert "turned off" in position.current.reason
    assert microscope.stage_movement.current_milling_angle() == pytest.approx(
        MILLING_ANGLE
    )


# ---------------------------------------------------------------------------
# The alignment area
# ---------------------------------------------------------------------------


def test_headless_the_alignment_area_goes_on_the_record_unreviewed(
    microscope, tmp_path
):
    """Asked on the last FIB image, right before the alignment reference is
    taken in it; nobody there, so used as proposed."""
    exp = _experiment(tmp_path, microscope)
    lamella = exp.positions[0]
    proposed = FibsemRectangle(left=0.2, top=0.3, width=0.4, height=0.3)
    lamella.alignment_area = proposed

    _task(microscope, exp).run()

    area = lamella.proposal(SETUP, ALIGNMENT_AREA)
    assert area is not None and area.current.outcome is DecisionOutcome.Unreviewed
    assert area.values["alignment_area"] == proposed
    assert area.current.values["alignment_area"] == proposed, "used as proposed"
    assert "alignment area" in area.provenance["message"]
    assert _in_run(area.provenance["reference_image"]) == (
        SETUP,
        f"ref_{SETUP}_post_tilt_ib.tif",
    ), "the last FIB image before the reference is taken"
    assert lamella.alignment_area == proposed


def test_a_switched_off_alignment_area_is_recorded_and_not_asked(
    microscope, tmp_path, monkeypatch
):
    _supervised_in_a_window_less_run(monkeypatch)
    exp = _experiment(
        tmp_path,
        microscope,
        attention=Attention.supervised,
        confirm_alignment_area=False,
    )
    lamella = exp.positions[0]

    with answering(exp):
        _task(microscope, exp).run()

    area = lamella.proposal(SETUP, ALIGNMENT_AREA)
    assert (
        area.current.outcome is DecisionOutcome.Unreviewed
        and "turned off" in area.current.reason
    )
    assert ALIGNMENT_AREA not in SelectMillingPositionTask.asks_for(
        lamella.task_config[SETUP]
    )


def test_without_a_window_the_alignment_area_and_the_point_wait(
    microscope, tmp_path, monkeypatch
):
    _supervised_in_a_window_less_run(monkeypatch)
    exp = _experiment(tmp_path, microscope, attention=Attention.supervised)
    lamella = exp.positions[0]

    with answering(exp) as answered:
        _task(microscope, exp).run()

    area = lamella.proposal(SETUP, ALIGNMENT_AREA)
    assert area in answered and area.current.outcome is not DecisionOutcome.Unreviewed
    point = lamella.proposal(SETUP, POINT_OF_INTEREST)
    assert (
        point in answered and point.current.outcome is not DecisionOutcome.Unreviewed
    ), "asked during the task"
    assert lamella.latest_run_completed(SETUP), "nothing waits after it ends"
