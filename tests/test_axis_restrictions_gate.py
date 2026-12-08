"""Which stage axes an absolute move leaves alone, and on which stages.

The Thermo stage's absolute move (`AutoscriptStage._move_absolute`) blanks the axes
the stage movement service's `blocked_axes` says the microscope will refuse. The objective half used to be compustage-gated, because it dropped z and
r, and r is a real rotation axis on an offset mount. A bench check measured the inserted
objective blocking z and t, and that pair was settled (2026-10-05), so the half now
applies on every mount and names z and t (`ObjectiveLens.blocked_axes`).

The predicate is tested rather than the move: AutoScript is not installed in CI, so
`AutoscriptStage._move_absolute` cannot be executed at all.
"""

import os

import pytest
import yaml

import fibsem.config as cfg
from fibsem import utils
from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import FluorescenceSystemSettings

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
ARCTIS_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")


def _microscope(config_path: str):
    microscope, _ = utils.setup_session(config_path=config_path)
    return microscope


def _restricts(microscope, position=None) -> bool:
    """Whether an absolute move to *position* leaves any stage axis alone."""
    return bool(microscope.stage_movement.blocked_axes(position))


def test_a_compustage_with_the_objective_in_still_restricts():
    microscope = _microscope(ARCTIS_CONFIG)
    microscope.stage_movement.move_to_orientation("SEM")
    microscope.fm.objective.insert()

    assert _restricts(microscope) is True
    assert microscope.stage_movement.blocked_axes() == ("z", "t")


def test_a_compustage_with_the_objective_out_does_not():
    microscope = _microscope(ARCTIS_CONFIG)
    microscope.fm.objective.retract()
    microscope.stage_movement.move_to_orientation("SEM")

    assert _restricts(microscope) is False


def test_an_offset_mount_with_the_objective_in_blocks_z_and_t():
    """An iFLM has an objective too. It blocks z and t, and leaves the rotation, which
    is a real axis here, to the move."""
    microscope = _microscope(IFLM_CONFIG)
    microscope.stage_movement.move_to_orientation("FIB")
    microscope.fm.objective.insert()

    assert microscope._fm_is_a_pose() is False
    assert microscope.stage_movement.blocked_axes() == ("z", "t")


def test_a_move_leaves_the_blocked_axes_alone():
    microscope = _microscope(IFLM_CONFIG)
    microscope.stage_movement.move_to_orientation("FIB")
    microscope.fm.objective.insert()
    target = FibsemStagePosition(
        x=1e-3, y=2e-3, z=3e-3, r=0.5, t=0.2, coordinate_system="RAW"
    )

    sent = microscope.stage_movement.without_blocked_axes(target)

    assert (sent.x, sent.y, sent.z, sent.r, sent.t) == (1e-3, 2e-3, None, 0.5, None)
    assert target.z == 3e-3, "the caller's position is not changed"


def test_with_the_objective_out_nothing_is_blocked():
    microscope = _microscope(IFLM_CONFIG)
    microscope.stage_movement.move_to_orientation("FIB")
    microscope.fm.objective.retract()
    target = FibsemStagePosition(x=1e-3, z=3e-3, t=0.2, coordinate_system="RAW")

    assert microscope.stage_movement.without_blocked_axes(target) is target


def _iflm_with(tmp_path, **fm_keys):
    with open(IFLM_CONFIG) as f:
        data = yaml.safe_load(f)
    entry = next(d for d in data["hardware"]["devices"] if d["name"] == "fm")
    entry.update(fm_keys)
    path = tmp_path / "fm-blocked-axes.yaml"
    path.write_text(yaml.safe_dump(data))
    return _microscope(str(path))


def test_a_site_stating_t_keeps_z_in_an_absolute_move(tmp_path):
    """An FM the FIB-SEM does not interlock (a METEOR) states `[t]`: z still moves."""
    microscope = _iflm_with(tmp_path, objective_blocked_axes=["t"])
    microscope.stage_movement.move_to_orientation("FIB")
    microscope.fm.objective.insert()
    target = FibsemStagePosition(
        x=1e-3, y=2e-3, z=3e-3, r=0.5, t=0.2, coordinate_system="RAW"
    )

    assert microscope.stage_movement.blocked_axes() == ("t",)
    sent = microscope.stage_movement.without_blocked_axes(target)
    assert (sent.x, sent.y, sent.z, sent.r, sent.t) == (1e-3, 2e-3, 3e-3, 0.5, None)


def test_the_stated_axes_round_trip_and_absent_is_not_written():
    stated = FluorescenceSystemSettings.from_dict({"objective_blocked_axes": ["t"]})
    assert stated.to_dict()["objective_blocked_axes"] == ["t"]
    assert "objective_blocked_axes" not in FluorescenceSystemSettings().to_dict()


def test_a_stated_axis_that_is_not_a_stage_axis_is_refused():
    with pytest.raises(ValueError, match="objective_blocked_axes"):
        FluorescenceSystemSettings.from_dict({"objective_blocked_axes": ["focus"]})


def test_a_system_with_no_fluorescence_microscope_does_not_restrict():
    """Where every offset system sits today, gate closed."""
    microscope = _microscope(cfg.MICROSCOPE_CONFIGURATION_PATH)

    assert microscope.fm is None
    assert _restricts(microscope) is False


def test_the_orientation_half_needs_no_gate_of_its_own():
    """It is confined to the compustage by the orientations themselves.

    `get_stage_orientation` can never return "FM" on an offset mount -- the FM is a
    device there, and `orientations["FM"]` is a byte-identical copy of the FIB entry,
    which is matched first. So that half is dead off a compustage without anything
    saying so, and gating it would be describing the same fact twice.
    """
    microscope = _microscope(IFLM_CONFIG)
    microscope.stage_movement.move_to_orientation("FIB")
    microscope.stage_movement.move_to_device("FM")

    assert microscope.stage_movement.current_device() == "FM"
    assert microscope.stage_movement.stage_orientation() != "FM"


@pytest.mark.parametrize("config_path", [ARCTIS_CONFIG, IFLM_CONFIG])
def test_the_predicate_reads_the_microscope_rather_than_being_told(config_path: str):
    """It answers from live objective state, so inserting flips it where it applies."""
    microscope = _microscope(config_path)
    microscope.stage_movement.move_to_orientation("SEM")
    microscope.fm.objective.retract()
    before = _restricts(microscope)

    microscope.fm.objective.insert()
    after = _restricts(microscope)

    assert before is False
    assert after is True


def _at_fm_pose(microscope, z: float = 0.5e-3) -> None:
    fm = microscope.stage_movement.orientation("FM")
    microscope.stage.move_absolute(
        FibsemStagePosition(x=0.0, y=0.0, z=z, r=fm.r, t=fm.t, coordinate_system="RAW")
    )
    microscope.fm.objective.retract()
    assert microscope.stage_movement.stage_orientation() == "FM"


def _pose(microscope, orientation: str, z: float) -> FibsemStagePosition:
    o = microscope.stage_movement.orientation(orientation)
    return FibsemStagePosition(
        x=100e-6, y=50e-6, z=z, r=o.r, t=o.t, coordinate_system="RAW"
    )


def test_leaving_the_fluorescence_pose_with_the_objective_out_is_not_restricted():
    """The reported bug. Measured: z and t are both available at t = -180
    once the objective is retracted, so the move out carries its z and lands on the
    first press. Asking the stage's current pose here is what dropped it."""
    microscope = _microscope(ARCTIS_CONFIG)
    _at_fm_pose(microscope, z=0.5e-3)

    target = _pose(microscope, "MILLING", z=12.0e-3)
    assert _restricts(microscope, target) is False


def test_moving_into_the_fluorescence_pose_is_still_restricted():
    """More conservative than the measurement requires, and free: the one path that
    enters the pose sends r and t only."""
    microscope = _microscope(ARCTIS_CONFIG)
    microscope.fm.objective.retract()
    microscope.stage_movement.move_to_orientation("SEM")

    target = _pose(microscope, "FM", z=12.0e-3)
    assert _restricts(microscope, target) is True


def test_a_partial_pose_falls_back_to_where_the_stage_is():
    """The safe move's rotation step sends a bare tilt with no rotation: nothing to read a
    destination from, so the stage's own pose stands in -- what such a move got before."""
    microscope = _microscope(ARCTIS_CONFIG)
    _at_fm_pose(microscope)

    tilt_only = FibsemStagePosition(t=0.0, coordinate_system="RAW")
    assert _restricts(microscope, tilt_only) is True
