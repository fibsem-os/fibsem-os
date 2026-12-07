"""`plan_absolute_move` and `plan_move_to_slot`: the steps a safe absolute move
takes, listed without moving, and the same steps the move then takes. On the
offset-FM simulator, where a slot move can cross to the FM and back."""

import os

import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.services.stage_route import route_lines
from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import InsertableDeviceState

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")


def _at(microscope, orientation):
    pose = microscope.stage_movement.orientation(orientation)
    return FibsemStagePosition(x=100e-6, y=50e-6, z=0.0, r=pose.r, t=pose.t)


@pytest.fixture
def microscope():
    microscope, _ = utils.setup_session(config_path=IFLM_CONFIG)
    slot = microscope.sample_handling.holder.slots["Slot-01"]
    slot.position = _at(microscope, "SEM")
    microscope.stage_movement.safe_absolute_stage_movement(_at(microscope, "SEM"))
    return microscope


def _taken(microscope, monkeypatch) -> list:
    """The kind of each step the stage then takes, as the plan names them."""
    movement = microscope.stage_movement
    seen: list = []
    move, retract = movement._move_stage, movement._retract_objective_to_move
    insert = microscope.fm.objective.insert

    def moving(position, relative=False):
        axes = {
            a for a in ("x", "y", "z", "r", "t") if getattr(position, a) is not None
        }
        kind = "travel" if relative else {"t"} == axes and "tilt"
        seen.append(kind or ("rotate" if axes == {"r"} else "move"))
        return move(position, relative=relative)

    def retracting(device):
        seen.append("retract")
        return retract(device)

    def inserting(*args, **kwargs):
        seen.append("insert")
        return insert(*args, **kwargs)

    monkeypatch.setattr(movement, "_move_stage", moving)
    monkeypatch.setattr(movement, "_retract_objective_to_move", retracting)
    monkeypatch.setattr(microscope.fm.objective, "insert", inserting)
    return seen


@pytest.mark.parametrize(
    "start, orientation, device",
    [
        ("FIBSEM", "SEM", None),
        ("FIBSEM", "FIB", None),
        ("FIBSEM", None, "FM"),
        ("FM", "SEM", None),
        ("FM", None, "FM"),
    ],
)
def test_the_slot_move_takes_the_planned_steps(
    microscope, monkeypatch, start, orientation, device
):
    handling = microscope.sample_handling
    if start == "FM":
        microscope.stage_movement.move_to_device("FM")
    before = microscope.stage.position.get_value()

    plan = handling.plan_move_to_slot("Slot-01", orientation, device)
    after = microscope.stage.position.get_value()
    for axis in ("x", "y", "z", "r", "t"):
        assert getattr(after, axis) == pytest.approx(getattr(before, axis), abs=1e-12)

    seen = _taken(microscope, monkeypatch)
    handling.move_to_slot("Slot-01", orientation, device)
    assert seen == [step["step"] for step in plan]

    target = handling.slot_target("Slot-01", orientation, device)
    assert plan[-1]["step"] == "move"
    now = microscope.stage.position.get_value()
    for axis in ("x", "y", "z"):
        assert getattr(now, axis) == pytest.approx(getattr(target, axis), abs=1e-6)


def test_a_slot_at_the_fm_goes_out_by_the_safe_route(microscope):
    steps = microscope.sample_handling.plan_move_to_slot("Slot-01", device="FM")
    kinds = [step["step"] for step in steps]
    assert kinds[0] == "retract"
    assert kinds.index("tilt") < kinds.index("travel") < kinds.index("insert")
    assert microscope.fm.objective.state is InsertableDeviceState.RETRACTED

    lines = route_lines(steps)
    assert lines[0] == "1. Retract the objective" or lines[0].startswith(
        "1. Retract the objective to z ="
    )
    assert sum("Retract" in line for line in lines) == 1  # already out: shown once
    assert any("to the FM" in line for line in lines)


def test_a_move_at_the_fm_that_would_rotate_there_is_refused(microscope):
    movement = microscope.stage_movement
    movement.move_to_device("FM")
    turned = microscope.stage.position.get_value()
    turned.r += 1.0
    with pytest.raises(ValueError, match="Cannot rotate the stage"):
        movement.plan_absolute_move(turned)


def test_a_driver_without_the_safe_rotation_plans_none(microscope, monkeypatch):
    movement = microscope.stage_movement
    monkeypatch.setattr(movement, "_rotation_steps", lambda target, current: [])
    steps = movement.plan_absolute_move(_at(microscope, "FIB"))
    assert [step["step"] for step in steps] == ["move"]


def test_the_agent_line_lists_the_plan():
    from fibsem.services.sample_handling import _to_slot_line
    from fibsem.util import wording

    plan = [
        {"step": "retract", "text": "Retract the objective"},
        {"step": "move", "text": "Move to x:1.00mm"},
    ]

    def read(route, kwargs=None):
        if route.endswith("plan_move_to_slot"):
            assert kwargs == {
                "slot_name": "Slot-01",
                "orientation": "SEM",
                "device": None,
            }
            return {"result": plan}
        return None

    line = _to_slot_line(
        {"slot_name": "Slot-01", "orientation": "SEM"},
        wording.ActionContext(read=read),
    )
    assert line["change"].endswith(
        "The stage will:\n1. Retract the objective\n2. Move to x:1.00mm"
    )
