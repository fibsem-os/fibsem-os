"""The safe position a run can end in: the grid under the stage in the SEM
orientation, objective out. The grid under the stage is found at any device and in
any orientation, not only where the slot was calibrated. On the offset-FM
simulator."""

import os

import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.applications.autolamella.workflows.tasks.manager import TaskManager
from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import InsertableDeviceState
from fibsem.workflows.safe_position import return_to_safe_position

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
SLOTS = {"Slot-01": (1e-3, -2e-3), "Slot-02": (-3e-3, 4e-3)}


@pytest.fixture
def microscope():
    microscope, _ = utils.setup_session(config_path=IFLM_CONFIG)
    sem = microscope.stage_movement.orientation("SEM")
    for name, (x, y) in SLOTS.items():
        microscope.sample_handling.holder.slots[name].position = FibsemStagePosition(
            x=x, y=y, z=0.0, r=sem.r, t=sem.t
        )
    return microscope


def _at_slot_in_sem(microscope, name):
    now = microscope.stage.position.get_value()
    slot = microscope.sample_handling.holder.slots[name].position
    assert microscope.stage_movement.current_device() == "FIBSEM"
    assert microscope.stage_movement.stage_orientation() == "SEM"
    for axis in ("x", "y"):
        assert getattr(now, axis) == pytest.approx(getattr(slot, axis), abs=1e-6)


@pytest.mark.parametrize("name", sorted(SLOTS))
@pytest.mark.parametrize(
    "orientation, device", [("SEM", None), ("FIB", None), (None, "FM")]
)
def test_the_slot_under_the_stage_is_found_in_any_pose_and_at_the_fm(
    microscope, name, orientation, device
):
    handling = microscope.sample_handling
    handling.move_to_slot(name, orientation, device)
    position = microscope.stage.position.get_value()
    assert handling.slot_at_position(position).name == name
    assert handling.current_slot.name == name


def test_a_stage_at_the_fm_returns_to_its_grid_at_sem(microscope):
    microscope.sample_handling.move_to_slot("Slot-02", device="FM")
    assert microscope.fm.objective.state is InsertableDeviceState.INSERTED

    return_to_safe_position(microscope, failed=False)

    _at_slot_in_sem(microscope, "Slot-02")
    assert microscope.fm.objective.state is not InsertableDeviceState.INSERTED


def test_after_a_failure_the_stage_stays(microscope):
    microscope.sample_handling.move_to_slot("Slot-01", "FIB")
    before = microscope.stage.position.get_value()

    return_to_safe_position(microscope, failed=True)

    assert microscope.stage.position.get_value().r == pytest.approx(before.r)


def test_with_no_grid_under_the_stage_it_stays(microscope):
    far = microscope.stage_movement.orientation("SEM")
    far.x, far.y, far.z = 10e-3, 10e-3, 0.0
    microscope.stage_movement.safe_absolute_stage_movement(far)

    return_to_safe_position(microscope, failed=False)

    now = microscope.stage.position.get_value()
    assert now.x == pytest.approx(10e-3, abs=1e-9)


@pytest.mark.parametrize("on", [True, False])
def test_a_run_ends_in_the_safe_position_when_the_protocol_says_so(
    microscope, tmp_path, monkeypatch, on
):
    experiment = Experiment(path=tmp_path, name="safe")
    experiment.task_protocol = AutoLamellaTaskProtocol()
    experiment.task_protocol.options.return_to_safe_position = on
    microscope.sample_handling.move_to_slot("Slot-01", device="FM")
    monkeypatch.setattr(TaskManager, "run", lambda self, *a, **k: None)

    TaskManager(microscope, experiment).execute([])

    if on:
        _at_slot_in_sem(microscope, "Slot-01")
    else:
        assert microscope.stage_movement.current_device() == "FM"


def test_a_run_with_an_error_ends_where_it_stopped(microscope, tmp_path, monkeypatch):
    experiment = Experiment(path=tmp_path, name="safe")
    experiment.task_protocol = AutoLamellaTaskProtocol()
    experiment.task_protocol.options.return_to_safe_position = True
    microscope.sample_handling.move_to_slot("Slot-01", device="FM")

    def fails(self, *args, **kwargs):
        raise RuntimeError("a task went wrong")

    monkeypatch.setattr(TaskManager, "run", fails)

    TaskManager(microscope, experiment).execute([])

    assert microscope.stage_movement.current_device() == "FM"


def test_a_stopped_run_still_returns(microscope, tmp_path, monkeypatch):
    from fibsem.cancellation import OperationCancelledError

    experiment = Experiment(path=tmp_path, name="safe")
    experiment.task_protocol = AutoLamellaTaskProtocol()
    experiment.task_protocol.options.return_to_safe_position = True
    microscope.sample_handling.move_to_slot("Slot-01", device="FM")

    def stopped(self, *args, **kwargs):
        raise OperationCancelledError("Stop pressed")

    monkeypatch.setattr(TaskManager, "run", stopped)

    TaskManager(microscope, experiment).execute([])

    _at_slot_in_sem(microscope, "Slot-01")
