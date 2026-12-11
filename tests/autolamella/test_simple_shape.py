"""The lamella shape: read from and written to the task configs that mill it."""

import copy
from pathlib import Path

import pytest

from fibsem.applications.autolamella.simple.shape import (
    MILL,
    PLACE,
    POLISH,
    is_customised,
    phase_of_tasks,
    read_shape,
    supports_shape,
    write_shape,
)
from fibsem.applications.autolamella.structures import AutoLamellaTaskProtocol

PROTOCOL = (
    Path(__file__).parents[2]
    / "fibsem/applications/autolamella/protocol/task-protocol.yaml"
)


@pytest.fixture(scope="module")
def protocol():
    return AutoLamellaTaskProtocol.load(str(PROTOCOL))


def _copy(configs):
    return {k: copy.deepcopy(v) for k, v in configs.items()}


def test_the_starter_protocol_reads_as_a_shape(protocol):
    base = protocol.task_config
    shape = read_shape(base)
    assert supports_shape(base)
    assert shape.width == pytest.approx(10e-6)
    assert shape.rough_thickness == pytest.approx(1.6e-6)
    assert shape.final_thickness == pytest.approx(300e-9)
    assert shape.trench_height == pytest.approx(3.5e-6)
    assert shape.stress_relief and shape.fiducial
    assert shape.milling_angle == pytest.approx(15)
    assert not is_customised(base, base)


def test_one_width_sets_every_stage_with_its_offset(protocol):
    base = protocol.task_config
    configs = _copy(base)
    shape = read_shape(base)
    shape.width = 14e-6
    write_shape(configs, shape, base)
    rough = configs["Rough Milling"].milling["mill_rough"].stages
    polish = configs["Polishing"].milling["mill_polishing"].stages
    assert rough[0].pattern.width == pytest.approx(14e-6)
    assert rough[1].pattern.width == pytest.approx(13.5e-6)
    assert polish[0].pattern.width == pytest.approx(13e-6)
    assert rough[2].pattern.distance == pytest.approx(14e-6)
    fiducial = configs["Mill Fiducial"].milling["fiducial"].stages[0]
    assert fiducial.pattern.point.x == pytest.approx(27e-6)
    assert read_shape(configs) == shape
    assert not is_customised(configs, base)


def test_thickness_and_toggles(protocol):
    base = protocol.task_config
    configs = _copy(base)
    shape = read_shape(base)
    shape.rough_thickness = 2e-6
    shape.final_thickness = 200e-9
    shape.stress_relief = False
    shape.fiducial = False
    shape.milling_angle = 12
    write_shape(configs, shape, base)
    rough = configs["Rough Milling"].milling["mill_rough"].stages
    assert rough[0].pattern.spacing == pytest.approx(5e-6)  # keeps its 3 um more
    assert rough[1].pattern.spacing == pytest.approx(2e-6)
    assert not rough[2].enabled
    assert not configs["Mill Fiducial"].milling["fiducial"].stages[0].enabled
    assert configs["Setup Lamella Position"].milling_angle == 12
    assert read_shape(configs) == shape


def test_a_stage_edited_by_hand_is_customised(protocol):
    base = protocol.task_config
    configs = _copy(base)
    configs["Polishing"].milling["mill_polishing"].stages[0].pattern.width = 3e-6
    assert is_customised(configs, base)


def test_writing_the_same_shape_changes_nothing(protocol):
    base = protocol.task_config
    configs = _copy(base)
    assert write_shape(configs, read_shape(base), base) == 0


def test_extra_tasks_run_in_the_step_their_place_falls_in(protocol):
    configs = protocol.task_config
    workflow = [t.name for t in protocol.workflow_config.tasks]
    phases = phase_of_tasks(workflow, configs)
    assert phases == {
        PLACE: ["Setup Lamella Position"],
        MILL: ["Mill Fiducial", "Rough Milling"],
        POLISH: ["Polishing"],
    }
    # An unknown task between rough milling and polishing is milled with them.
    extra = workflow[:3] + ["Spot Burn"] + workflow[3:]
    assert phase_of_tasks(extra, configs)[MILL][-1] == "Spot Burn"


def test_moving_the_lamella_moves_every_stage_it_draws(protocol):
    from fibsem.applications.autolamella.simple.shape import lamella_point, move_shape

    base = protocol.task_config
    configs = _copy(base)
    fid_x = configs["Mill Fiducial"].milling["fiducial"].stages[0].pattern.point.x
    assert move_shape(configs, 2e-6, -1e-6) == 4
    assert lamella_point(configs) == pytest.approx((2e-6, -1e-6))
    polish = configs["Polishing"].milling["mill_polishing"].stages[0].pattern.point
    assert (polish.x, polish.y) == pytest.approx((2e-6, -1e-6))
    fid = configs["Mill Fiducial"].milling["fiducial"].stages[0].pattern.point
    assert fid.x == pytest.approx(fid_x)  # the placement's, in its area
    # Moving keeps the shape: nothing reads as customised.
    assert not is_customised(configs, base)


def test_a_fiducial_placed_by_setup_is_not_customised(protocol):
    base = protocol.task_config
    configs = _copy(base)
    fid = configs["Mill Fiducial"].milling["fiducial"].stages[0].pattern.point
    fid.x = 32.5e-6  # Setup centred it in its alignment area
    assert not is_customised(configs, base)
    shape = read_shape(configs)
    shape.width = 14e-6
    write_shape(configs, shape, base)
    assert fid.x == pytest.approx(34.5e-6)  # same gap from the wider edge


def test_a_rough_current_sets_the_second_pass_one_step_below(protocol):
    base = protocol.task_config
    configs = _copy(base)
    shape = read_shape(base)
    shape.rough_current = 3e-9
    write_shape(configs, shape, base, currents=[60e-12, 740e-12, 1e-9, 3e-9])
    rough = configs["Rough Milling"].milling["mill_rough"].stages
    assert rough[0].milling.milling_current == pytest.approx(3e-9)
    assert rough[1].milling.milling_current == pytest.approx(1e-9)
    # Without the FIB's currents the second pass keeps its own.
    configs = _copy(base)
    write_shape(configs, shape, base)
    assert configs["Rough Milling"].milling["mill_rough"].stages[
        1
    ].milling.milling_current == pytest.approx(
        base["Rough Milling"].milling["mill_rough"].stages[1].milling.milling_current
    )
