"""Select Position's questions, from real runs on Demo through a real TaskManager.

The tilt to the milling angle and the move to the milling position are
``state`` questions; the point of interest and the alignment area are asked
together as one placement, or apart when one of them is switched off. Each
question has a switch in the task's settings: off, it is recorded and not
asked. Automated, nobody is asked, so everything goes on the record as
proposed, ``Unreviewed``; supervised, each waits for an answer, window or not.

The Demo stage starts 38 degrees from the milling angle, so the tilt is asked.
No Qt: there is no window throughout.
"""

import os
import threading
import time
from pathlib import Path

import pytest
from psygnal.containers import EventedDict

from fibsem.acting import ActorKind
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.applications.autolamella.workflows.tasks.manager import TaskManager
from fibsem.applications.autolamella.workflows.tasks.rough import MillRoughTaskConfig
from fibsem.applications.autolamella.workflows.tasks.select_position import (
    SelectMillingPositionTask,
    SelectMillingPositionTaskConfig,
)
from fibsem.structures.attention import Attention
from fibsem.structures.settings import FibsemRectangle, FibsemStagePosition, Point
from fibsem.workflows.proposals import (
    ALIGNMENT_AREA,
    DETECTION,
    POINT_OF_INTEREST,
    SITE_PLACEMENT,
    STATE,
    Decision,
    DecisionOutcome,
)
from tests.answering import answering
from tests.fixtures.microscopes import demo_microscope
from tests.protocols import planned, task_protocol

SETUP = "Setup Lamella Position"
ROUGH = "Rough Milling"
MILLING_ANGLE = 15.0

microscope = demo_microscope("microscope-configuration.yaml", scope="function")


def _experiment(
    tmp_path: Path, microscope, attention=Attention.automated, **flags
) -> Experiment:
    exp = Experiment(path=tmp_path, name="select-position")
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
                    **flags,
                ),
                ROUGH: MillRoughTaskConfig(task_name=ROUGH),
            }
        ),
    )
    lamella = exp.positions[0]
    lamella.path.mkdir(parents=True, exist_ok=True)
    return exp


def _task(microscope, exp, deciders=None) -> SelectMillingPositionTask:
    manager = TaskManager(microscope=microscope, experiment=exp, deciders=deciders)
    lamella = exp.positions[0]
    return SelectMillingPositionTask(
        microscope=microscope,
        config=lamella.task_config[SETUP],
        lamella=lamella,
        task_manager=manager,
    )


def _run(task: SelectMillingPositionTask) -> None:
    """Run the task with someone there to answer what it asks inline."""
    with answering(task.task_manager.experiment):
        task.run()


def _in_run(relpath: str):
    """(task folder, file name) of an image in a run's own folder,
    ``<task>/<YYYYMMDD-HHMMSS>/<file>``."""
    parts = Path(relpath).parts
    assert len(parts) == 3, f"{relpath} is not in a run's folder"
    return parts[0], parts[-1]


def _rough_point(lamella):
    return lamella.task_config[ROUGH].milling["mill_rough"].stages[0].pattern.point


# ---------------------------------------------------------------------------
# What it declares
# ---------------------------------------------------------------------------

_ALL_OFF = dict(
    confirm_position=False,
    confirm_tilt=False,
    confirm_alignment_area=False,
    select_poi=False,
)


@pytest.mark.parametrize(
    "flags, asks",
    [
        ({}, (STATE, SITE_PLACEMENT)),
        ({"confirm_position": False, "select_poi": False}, (STATE, ALIGNMENT_AREA)),
        (_ALL_OFF, ()),
        ({**_ALL_OFF, "auto_milling_alignment": True}, (DETECTION,)),
    ],
    ids=["defaults", "tilt-and-area", "all-off", "walk"],
)
def test_the_switches_decide_what_it_declares(flags, asks):
    config = SelectMillingPositionTaskConfig(task_name=SETUP, **flags)

    assert SelectMillingPositionTask.asks_for(config) == asks


def test_every_question_is_on_by_default():
    config = SelectMillingPositionTaskConfig(task_name=SETUP)

    assert config.confirm_tilt and config.confirm_position
    assert config.confirm_alignment_area and config.select_poi


# ---------------------------------------------------------------------------
# Automated: nobody is asked
# ---------------------------------------------------------------------------


def test_automated_everything_goes_on_the_record_as_proposed(microscope, tmp_path):
    exp = _experiment(tmp_path, microscope)
    lamella = exp.positions[0]
    area = FibsemRectangle(left=0.2, top=0.3, width=0.4, height=0.3)
    lamella.alignment_area = area
    assert microscope.stage_movement.current_milling_angle() == pytest.approx(38.0)
    before = microscope.stage.position.get_value()
    task = _task(microscope, exp)
    assert task.supervised is False

    task.run()

    tilt, position, placement = lamella.proposals_from(SETUP)
    assert [p.kind for p in (tilt, position, placement)] == [
        STATE,
        STATE,
        SITE_PLACEMENT,
    ]
    for proposal in (tilt, position, placement):
        assert proposal.current.outcome is DecisionOutcome.Unreviewed
        assert proposal.current.values == proposal.values, "used as proposed"
    assert exp.pending_proposals() == []
    assert lamella.has_completed_task(SETUP), "nothing waits"

    # The tilt: proposed before it, on the start image, and done as nobody answered.
    assert "Tilt to the milling angle (15.0" in tilt.provenance["message"]
    assert "38.0" in tilt.provenance["message"], "says where the stage is"
    assert tilt.values["stage_position"].t == pytest.approx(before.t)
    assert _in_run(tilt.provenance["reference_image"]) == (
        SETUP,
        f"ref_{SETUP}_start_ib.tif",
    )
    assert microscope.stage_movement.current_milling_angle() == pytest.approx(
        MILLING_ANGLE
    )
    assert lamella.milling_pose.stage_position.t != pytest.approx(before.t)

    # The position: on the image taken at the milling angle, which is on disk.
    assert "Double click the image" in position.provenance["message"]
    assert isinstance(position.values["stage_position"], FibsemStagePosition)
    assert _in_run(position.provenance["reference_image"]) == (
        SETUP,
        f"ref_{SETUP}_post_tilt_ib.tif",
    )
    assert os.path.exists(Path(lamella.path) / position.provenance["reference_image"])

    # The point and the area, together, on the last FIB image before the
    # alignment reference is taken in it.
    assert placement.values["alignment_area"] == area == lamella.alignment_area
    assert lamella.poi == Point(0.0, 0.0), "the point as it stands"
    assert "alignment area" in placement.provenance["message"]
    assert _in_run(placement.provenance["reference_image"]) == (
        SETUP,
        f"ref_{SETUP}_post_tilt_ib.tif",
    )


# ---------------------------------------------------------------------------
# Supervised: each question waits for an answer; a switched-off one does not
# ---------------------------------------------------------------------------

ASKED, OFF = "asked", "off"


@pytest.mark.parametrize(
    "flags, expected",
    [
        ({}, [(STATE, ASKED), (STATE, ASKED), (SITE_PLACEMENT, ASKED)]),
        (
            {"confirm_tilt": False},
            [(STATE, OFF), (STATE, ASKED), (SITE_PLACEMENT, ASKED)],
        ),
        (
            {"confirm_tilt": False, "confirm_position": False},
            [(STATE, OFF), (STATE, OFF), (SITE_PLACEMENT, ASKED)],
        ),
        (
            {"confirm_alignment_area": False},
            [
                (STATE, ASKED),
                (STATE, ASKED),
                (POINT_OF_INTEREST, ASKED),
                (ALIGNMENT_AREA, OFF),
            ],
        ),
        (
            {"select_poi": False},
            [
                (STATE, ASKED),
                (STATE, ASKED),
                (POINT_OF_INTEREST, OFF),
                (ALIGNMENT_AREA, ASKED),
            ],
        ),
    ],
    ids=["all-on", "tilt-off", "tilt-and-position-off", "area-off", "point-off"],
)
def test_supervised_asks_each_question_that_is_switched_on(
    microscope, tmp_path, flags, expected
):
    exp = _experiment(tmp_path, microscope, attention=Attention.supervised, **flags)
    lamella = exp.positions[0]
    lamella.poi = Point(4e-6, -2e-6)  # set before Setup: correlation, a script
    task = _task(microscope, exp)
    assert task.supervised is True

    with answering(exp) as answered:
        task.run()

    recorded = lamella.proposals_from(SETUP)
    seen = []
    for proposal in recorded:
        if "turned off" in (proposal.current.reason or ""):
            assert proposal.current.outcome is DecisionOutcome.Unreviewed
            assert proposal not in answered
            seen.append((proposal.kind, OFF))
        else:
            assert proposal in answered, "it waited for its answer"
            assert proposal.current.outcome is not DecisionOutcome.Unreviewed
            seen.append((proposal.kind, ASKED))
    assert seen == expected
    # Answered or not, the tilt happens, the point already set is kept, and
    # nothing waits once the task ends.
    assert microscope.stage_movement.current_milling_angle() == pytest.approx(
        MILLING_ANGLE
    )
    assert lamella.poi == Point(4e-6, -2e-6)
    assert lamella.latest_run_completed(SETUP)


def test_the_agent_answers_the_point_while_the_task_waits(microscope, tmp_path):
    """The question stands while the task waits; the decision moves the point
    and the patterns that follow it, and the task carries on to the end."""
    exp = _experiment(
        tmp_path,
        microscope,
        attention=Attention.supervised,
        confirm_position=False,
        confirm_tilt=False,
        confirm_alignment_area=False,
    )
    lamella = exp.positions[0]
    task = _task(microscope, exp, deciders=lambda: (ActorKind.agent,))
    rough_point = _rough_point(lamella)
    running = threading.Thread(target=task.run, daemon=True)
    running.start()
    deadline = time.monotonic() + 30
    while not (
        asked := [
            p
            for p in lamella.proposals_from(SETUP)
            if p.kind == POINT_OF_INTEREST and p.asking
        ]
    ):
        assert time.monotonic() < deadline, "the point was never asked"
        assert running.is_alive(), "the task did not wait for an answer"
        time.sleep(0.01)
    (question,) = asked
    assert question.values == {"poi": Point(0.0, 0.0)}, "the point as it stands"
    assert question.values["poi"] is not lamella.poi, "a copy, not the live point"
    assert "Move the marker" in question.provenance["message"]
    assert _in_run(question.provenance["reference_image"])[0] == SETUP

    result = exp.decide(
        lamella.id,
        SETUP,
        Decision(
            outcome=DecisionOutcome.Confirmed,
            actor="agent:x",
            proposal_id=question.id,
            values={"poi": Point(3e-6, 0.0)},
        ),
    )
    assert result.applied, result.reason
    running.join(timeout=30)
    assert not running.is_alive(), "the task went on once it was answered"

    assert lamella.poi == Point(3e-6, 0.0)
    assert _rough_point(lamella) != rough_point, "the patterns followed it"
    assert lamella.has_completed_task(SETUP)
    assert task.task_manager._defer_reason(lamella, ROUGH) is None


# ---------------------------------------------------------------------------
# The attention, as a protocol file says it
# ---------------------------------------------------------------------------


def _load_protocol(**entry) -> AutoLamellaTaskProtocol:
    """A protocol file whose workflow entry for SETUP carries *entry*."""
    return AutoLamellaTaskProtocol.from_dict(
        {
            "name": "p",
            "tasks": {SETUP: {"task_type": "SELECT_MILLING_POSITION"}},
            "workflow": {"tasks": [{"name": SETUP, "required": True, **entry}]},
        }
    )


@pytest.mark.parametrize(
    "entry, attention",
    [
        ({}, Attention.automated),
        ({"attention": "supervised"}, Attention.supervised),
        # A third mode in builds before 0.6.0: the wait in a different place.
        ({"attention": "review"}, Attention.supervised),
        ({"attention": "review_later"}, Attention.supervised),
        # v0.5.2 wrote `supervise`; `review` beside it never shipped and is dropped.
        ({"supervise": True}, Attention.supervised),
        ({"supervise": False}, Attention.automated),
        ({"review": True}, Attention.automated),
        ({"supervise": True, "review": "gate"}, Attention.supervised),
    ],
)
def test_a_protocol_file_s_attention_reads_as(entry, attention):
    assert _load_protocol(**entry).get_attention(SETUP) is attention


def test_an_unknown_attention_warns_and_does_not_take_the_protocol_down(caplog):
    with caplog.at_level("WARNING"):
        assert (
            _load_protocol(attention="gate").get_attention(SETUP) is Attention.automated
        )
    assert f"Unknown attention 'gate' on task {SETUP!r}" in caplog.text


def test_the_attention_is_saved_in_today_s_spelling():
    saved = _load_protocol(supervise=True).to_dict()
    entry = saved["workflow_config"]["tasks"][0]
    assert entry["attention"] == "supervised" and "supervise" not in entry

    again = AutoLamellaTaskProtocol.from_dict(saved)
    assert again.get_attention(SETUP) is Attention.supervised
    assert again.get_attention("nope") is Attention.automated
