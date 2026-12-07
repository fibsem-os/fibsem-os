"""The sample at an offset FM as a real stage position, never the FM's origin.

An offset FM's origin is the travel from the beams (odemis's CALIB dx, dy), not a
place: read as one it put the FM overview's canvas millimetres from the sample.
`sample_at_fm` is the stage's sample converted whole (`StageMovement.to_device`: re-posed,
then the travel), at the sample's height; `sample_height` is that height.
"""

import os
from datetime import datetime, timezone

import numpy as np
import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.geometry.stage_places import sample_at_fm, sample_height
from fibsem.structures.settings import FibsemStagePosition, SlotCalibration

SAMPLE_Z = 32.0e-3


@pytest.fixture
def microscope():
    microscope, _ = utils.setup_session(
        config_path=os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
    )
    return microscope


def test_a_sample_at_the_beams_lands_where_the_move_would(microscope):
    movement = microscope.stage_movement
    fib = movement.orientation("FIB")
    stage = FibsemStagePosition(x=1e-3, y=2e-3, z=SAMPLE_Z, r=fib.r, t=fib.t)

    place = sample_at_fm(microscope, stage)

    expected = movement.to_device(stage, "FM")
    for axis in ("x", "y", "z", "r", "t"):
        assert getattr(place, axis) == pytest.approx(getattr(expected, axis)), axis
    assert movement.is_at_device("FM", place)
    travel = movement._device_translation(movement.current_device(stage), "FM")
    assert place.y == pytest.approx(stage.y + (travel.y or 0.0))


def test_a_sample_in_the_sem_pose_is_re_posed_before_the_travel(microscope):
    """The same point seen in the SEM pose is elsewhere in x/y once turned to the
    FM's imaging pose, so a translation alone would land beside it."""
    movement = microscope.stage_movement
    sem = movement.orientation("SEM")
    stage = FibsemStagePosition(x=1e-3, y=2e-3, z=SAMPLE_Z, r=sem.r, t=sem.t)
    travel = movement._device_translation(movement.current_device(stage), "FM")

    place = sample_at_fm(microscope, stage)

    assert place.y != pytest.approx(stage.y + (travel.y or 0.0), abs=1e-6)
    assert movement.is_at_device("FM", place)


def test_a_stage_already_at_the_fm_is_its_own_place(microscope):
    movement = microscope.stage_movement
    fib = movement.orientation("FIB")
    there = movement.to_device(
        FibsemStagePosition(x=1e-3, y=2e-3, z=SAMPLE_Z, r=fib.r, t=fib.t), "FM"
    )

    place = sample_at_fm(microscope, there)

    assert (place.x, place.y, place.z) == pytest.approx((there.x, there.y, there.z))


def test_the_sample_height_is_a_calibrated_slots(microscope):
    slots = list(microscope.sample_handling.holder.slots.values())
    assert sample_height(microscope) is None, "an uncalibrated holder has no height"

    slot = slots[0]
    slot.position = FibsemStagePosition(
        name=slot.name, x=0.0, y=0.0, z=SAMPLE_Z, r=0.0, t=np.radians(35.0)
    )
    slot.calibration = SlotCalibration(
        orientation="SEM",
        pre_tilt=35.0,
        rotation_reference=0.0,
        captured_at=datetime.now(timezone.utc).isoformat(),
    )
    assert sample_height(microscope) == pytest.approx(SAMPLE_Z)
