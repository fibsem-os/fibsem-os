"""The lamella settings: read from and written to the task configs that mill the lamella."""

import copy
from pathlib import Path

import pytest

from fibsem.applications.autolamella.simple.settings import (
    MILL,
    PLACE,
    POLISH,
    is_customised,
    phase_of_tasks,
    read_settings,
    supports_settings,
    write_settings,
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


def test_the_starter_protocol_reads_as_lamella_settings(protocol):
    base = protocol.task_config
    settings = read_settings(base)
    assert supports_settings(base)
    assert settings.width == pytest.approx(10e-6)
    assert settings.rough_thickness == pytest.approx(1.6e-6)
    assert settings.final_thickness == pytest.approx(300e-9)
    assert settings.trench_height == pytest.approx(3.5e-6)
    assert settings.stress_relief and settings.fiducial
    assert settings.milling_angle == pytest.approx(15)
    assert not is_customised(base, base)


def test_one_width_sets_every_stage_with_its_offset(protocol):
    base = protocol.task_config
    configs = _copy(base)
    settings = read_settings(base)
    settings.width = 14e-6
    write_settings(configs, settings, base)
    rough = configs["Rough Milling"].milling["mill_rough"].stages
    polish = configs["Polishing"].milling["mill_polishing"].stages
    assert rough[0].pattern.width == pytest.approx(14e-6)
    assert rough[1].pattern.width == pytest.approx(13.5e-6)
    assert polish[0].pattern.width == pytest.approx(13e-6)
    assert rough[2].pattern.distance == pytest.approx(14e-6)
    fiducial = configs["Mill Fiducial"].milling["fiducial"].stages[0]
    assert fiducial.pattern.point.x == pytest.approx(27e-6)
    assert read_settings(configs) == settings
    assert not is_customised(configs, base)


def test_thickness_and_toggles(protocol):
    base = protocol.task_config
    configs = _copy(base)
    settings = read_settings(base)
    settings.rough_thickness = 2e-6
    settings.final_thickness = 200e-9
    settings.stress_relief = False
    settings.fiducial = False
    settings.milling_angle = 12
    write_settings(configs, settings, base)
    rough = configs["Rough Milling"].milling["mill_rough"].stages
    assert rough[0].pattern.spacing == pytest.approx(5e-6)  # keeps its 3 um more
    assert rough[1].pattern.spacing == pytest.approx(2e-6)
    assert not rough[2].enabled
    assert not configs["Mill Fiducial"].milling["fiducial"].stages[0].enabled
    assert configs["Setup Lamella Position"].milling_angle == 12
    assert read_settings(configs) == settings


def test_a_stage_edited_by_hand_is_customised(protocol):
    base = protocol.task_config
    configs = _copy(base)
    configs["Polishing"].milling["mill_polishing"].stages[0].pattern.width = 3e-6
    assert is_customised(configs, base)


def test_writing_the_same_settings_changes_nothing(protocol):
    base = protocol.task_config
    configs = _copy(base)
    assert write_settings(configs, read_settings(base), base) == 0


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
    from fibsem.applications.autolamella.simple.settings import (
        lamella_point,
        move_lamella,
    )

    base = protocol.task_config
    configs = _copy(base)
    fid_x = configs["Mill Fiducial"].milling["fiducial"].stages[0].pattern.point.x
    assert move_lamella(configs, 2e-6, -1e-6) == 4
    assert lamella_point(configs) == pytest.approx((2e-6, -1e-6))
    polish = configs["Polishing"].milling["mill_polishing"].stages[0].pattern.point
    assert (polish.x, polish.y) == pytest.approx((2e-6, -1e-6))
    fid = configs["Mill Fiducial"].milling["fiducial"].stages[0].pattern.point
    assert fid.x == pytest.approx(fid_x)  # the placement's, in its area
    # Moving keeps the settings: nothing reads as customised.
    assert not is_customised(configs, base)


def test_a_fiducial_placed_by_setup_is_not_customised(protocol):
    base = protocol.task_config
    configs = _copy(base)
    fid = configs["Mill Fiducial"].milling["fiducial"].stages[0].pattern.point
    fid.x = 32.5e-6  # Setup centred it in its alignment area
    assert not is_customised(configs, base)
    settings = read_settings(configs)
    settings.width = 14e-6
    write_settings(configs, settings, base)
    assert fid.x == pytest.approx(34.5e-6)  # same gap from the wider edge


def test_a_rough_current_sets_the_second_pass_one_step_below(protocol):
    base = protocol.task_config
    configs = _copy(base)
    settings = read_settings(base)
    settings.rough_current = 3e-9
    write_settings(configs, settings, base, currents=[60e-12, 740e-12, 1e-9, 3e-9])
    rough = configs["Rough Milling"].milling["mill_rough"].stages
    assert rough[0].milling.milling_current == pytest.approx(3e-9)
    assert rough[1].milling.milling_current == pytest.approx(1e-9)
    # Without the FIB's currents the second pass keeps its own.
    configs = _copy(base)
    write_settings(configs, settings, base)
    assert configs["Rough Milling"].milling["mill_rough"].stages[
        1
    ].milling.milling_current == pytest.approx(
        base["Rough Milling"].milling["mill_rough"].stages[1].milling.milling_current
    )
