"""The FM decisions ask whether the stage reaches the FM by re-posing.

They used to ask `stage_is_compustage`. The question each one means is whether the
stage declares an FM pose: where it does, the objective is under the grid
and the beams and the FM are one place; where it does not, the FM is a place the
stage travels to. Today the two answers agree on every stage, so every answer the
FM tests pin is unchanged; these tests pull the two apart to show which one decides.
"""

import os

import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.devices.stage import flip_stage_poses, rotating_stage_poses
from fibsem.drivers.demo.simulator import STAGE_LIMITS_COMPUSTAGE
from fibsem.structures.settings import FibsemStagePosition

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
ARCTIS_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")


def _microscope(config_path: str):
    microscope, _ = utils.setup_session(config_path=config_path)
    return microscope


def _declare(microscope, poses):
    """Make the stage declare *poses*, whatever type it reported."""
    movement = microscope.stage_movement
    movement.stage_poses = lambda: poses(
        rotation_reference=microscope.system.stage.rotation_reference,
        shuttle_pre_tilt=microscope.system.stage.shuttle_pre_tilt,
        fib_column_tilt=microscope.system.ion.column_tilt,
    )
    movement.update_orientations()


def test_the_fm_is_a_pose_on_a_compustage_and_a_place_on_an_offset_mount():
    assert _microscope(ARCTIS_CONFIG)._fm_is_a_pose()
    assert not _microscope(IFLM_CONFIG)._fm_is_a_pose()


def test_a_stage_that_declares_an_fm_pose_reaches_the_fm_by_re_posing():
    """With its FM at the beams' origin. An FM origin of its own is an offset the
    stage travels by after the flip (`test_device_moves_one_path.py`)."""
    microscope = _microscope(IFLM_CONFIG)
    assert not microscope._fm_is_a_pose()
    _declare(microscope, flip_stage_poses)
    # and the tilt range that reaches them: the offset mount's stops at -10 degrees
    microscope.stage._axis_limits = {
        **microscope.stage._axis_limits,
        "t": STAGE_LIMITS_COMPUSTAGE["t"],
    }
    microscope.stage.position.refresh_metadata()
    microscope.system.stage.devices["FM"].origin = FibsemStagePosition(x=0.0)
    microscope.system.stage.devices["FM"].available_orientations = ["FM"]
    microscope.system.stage.device_calibration = None  # the entry's origin decides
    start = microscope.stage.position.get_value()

    microscope.stage_movement.move_to_device("FM")

    arrived = microscope.stage.position.get_value()
    assert microscope.stage_movement.stage_orientation() == "FM"
    assert (arrived.x, arrived.y) == pytest.approx((start.x, start.y), abs=1e-12)
    translation = microscope._device_translation("FIBSEM", "FM")
    assert not any(getattr(translation, axis) for axis in ("x", "y", "z"))


def test_at_a_pose_there_is_no_parking_at_the_fm_to_refuse_a_rotation_at():
    microscope = _microscope(IFLM_CONFIG)
    movement = microscope.stage_movement
    movement.current_device = lambda *a, **k: "FM"
    position = microscope.stage.position.get_value()
    half_turn = FibsemStagePosition(r=(position.r or 0.0) + 3.14159)

    # Parked at its FM, an offset mount refuses a half turn...
    with pytest.raises(ValueError, match="Cannot rotate the stage"):
        movement._refuse_rotation_at_the_fm(half_turn)

    # ...a stage whose FM is a pose has nowhere to be parked.
    _declare(microscope, flip_stage_poses)
    movement._refuse_rotation_at_the_fm(half_turn)


def test_a_compustage_that_declares_no_fm_pose_travels_to_it():
    microscope = _microscope(ARCTIS_CONFIG)
    assert microscope._fm_is_a_pose()
    _declare(
        microscope,
        lambda **geometry: rotating_stage_poses(**geometry, rotates=False),
    )

    assert not microscope._fm_is_a_pose()
    with pytest.raises(ValueError, match="reaches the FM by travelling"):
        microscope.stage_movement.target_position(
            microscope.stage.position.get_value(), target_orientation="FM"
        )
    # The travelling route, which then finds the FM's declared orientation is not a
    # pose this stage has.
    with pytest.raises(ValueError, match="Orientation FM not supported"):
        with microscope.stage_movement.calibrating():
            microscope.stage_movement.move_to_device("FM")
