"""A GIS deposition position registered per holder slot, and GIS Deposition
refusing a slot without one where the instrument has no fixed position."""

import pytest
import yaml

from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.structures.settings import (
    GIS_DEPOSITION_POSITION,
    FibsemStagePosition,
    GridSlot,
    SampleGrid,
    SlotCalibration,
)
from fibsem.workflows.grid.coating import GisDepositionGridTaskConfig
from fibsem.workflows.grid.manager import GridTaskManager
from fibsem.workflows.grid.runs import check_grid_run
from fibsem.workflows.runner import GRIDS, RunRequest
from fibsem.workflows.status import TaskStatus
from tests.fixtures.demo_stage import demo_session

GIS = "GIS Deposition"
SLOT = "Slot-01"
GRID = "grid-a"


def _position(x=1e-3):
    return FibsemStagePosition(
        x=x, y=2e-4, z=3e-3, r=0.0, t=0.2, coordinate_system="RAW"
    )


def test_a_slot_keeps_its_named_positions_through_its_file():
    slot = GridSlot(
        name=SLOT, index=0, named_positions={GIS_DEPOSITION_POSITION: _position()}
    )
    again = GridSlot.from_dict(slot.to_dict())
    assert again.named_position(GIS_DEPOSITION_POSITION).x == pytest.approx(1e-3)
    old = GridSlot.from_dict({"name": SLOT, "index": 0})
    assert old.named_positions == {}
    assert old.named_position(GIS_DEPOSITION_POSITION) is None


@pytest.fixture
def microscope():
    """The Arctis simulator on a fixed holder, with its GIS and no fixed
    deposition position: what a GIS Deposition needs a registered position on."""
    microscope, _ = demo_session(
        compustage=False, config="sim-arctis-configuration.yaml"
    )
    assert microscope.coating is not None
    microscope.coating._position = None
    slot = microscope.sample_handling.holder.slots[SLOT]
    slot.position = _position(x=-1e-3)
    slot.calibration = SlotCalibration(
        orientation="SEM",
        pre_tilt=0.0,
        rotation_reference=0.0,
        captured_at="2026-11-30T12:00:00",
        fibsem_version="test",
    )
    microscope.sample_handling.assign_grid(SLOT, SampleGrid(name=GRID))
    yield microscope
    microscope.disconnect()


@pytest.fixture
def experiment(tmp_path, microscope):
    exp = Experiment(path=tmp_path, name="exp")
    (tmp_path / "exp").mkdir()
    exp.task_protocol = AutoLamellaTaskProtocol()
    exp.grid_protocol.add(GisDepositionGridTaskConfig(task_name=GIS, seconds=1))
    exp.sync_grids_from_inventory(microscope.sample_handling)
    return exp


def _register(microscope):
    slot = microscope.sample_handling.holder.slots[SLOT]
    slot.named_positions[GIS_DEPOSITION_POSITION] = _position()


def _request(**kw):
    return RunRequest(kind=GRIDS, task_names=(GIS,), names=(GRID,), **kw)


def test_registering_saves_the_stage_position_with_the_holder(microscope):
    microscope.stage_movement.safe_absolute_stage_movement(_position(x=2e-3))
    registered = microscope.sample_handling.set_slot_position(SLOT)
    slot = microscope.sample_handling.holder.slots[SLOT]
    assert slot.named_position(GIS_DEPOSITION_POSITION) is registered
    assert registered.x == pytest.approx(2e-3, abs=1e-6)
    with open(microscope.configuration_path) as f:
        saved = yaml.safe_load(f)["calibration"]
    holder = saved["holders"][saved["active_holder"]]
    named = holder["slots"][SLOT]["named_positions"]
    assert named[GIS_DEPOSITION_POSITION]["x"] == pytest.approx(2e-3, abs=1e-6)


def test_a_grid_run_with_gis_refuses_a_slot_without_one(microscope, experiment):
    checked = check_grid_run(experiment, microscope, _request())
    assert not checked.started
    assert f"No GIS deposition position is registered for {SLOT}" in checked.reason

    _register(microscope)
    assert check_grid_run(experiment, microscope, _request()).started


def test_the_task_refuses_without_one_and_moves_there_with_one(
    microscope, experiment, monkeypatch
):
    grid = experiment.grids[0]
    GridTaskManager(microscope, experiment).run([GIS], [grid.name])
    run = grid.task_history[-1]
    assert run.status is TaskStatus.Failed
    assert "No GIS deposition position" in run.status_message

    _register(microscope)
    before = microscope.stage.position.get_value()
    movement = microscope.stage_movement
    move = movement.safe_absolute_stage_movement
    moves = []
    monkeypatch.setattr(
        movement,
        "safe_absolute_stage_movement",
        lambda position: (moves.append(position), move(position))[1],
    )
    GridTaskManager(microscope, experiment).run([GIS], [grid.name])
    run = grid.task_history[-1]
    assert run.status is TaskStatus.Completed, run.status_message
    # There to deposit, and back to where it was.
    assert moves[0].x == pytest.approx(1e-3, abs=1e-6)
    assert microscope.stage.position.get_value().x == pytest.approx(before.x, abs=1e-6)
