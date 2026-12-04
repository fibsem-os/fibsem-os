"""A device's place as a real stage position, never its origin alone.

An offset FM's origin is the travel from the beams (odemis's CALIB dx, dy), not a
place: read as one it put the FM overview's canvas millimetres from the sample. The
place is a sample position carried by that travel, or the travel calibration's own
``fm`` origin. z is the sample's, as odemis takes it from each grid's SAMPLE_CENTERS;
`sample_height` is that z.
"""

import os
from datetime import datetime, timezone

import numpy as np
import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.geometry.stage_places import sample_height
from fibsem.structures.settings import FibsemStagePosition, SlotCalibration

SAMPLE_Z = 32.0e-3


@pytest.fixture
def microscope():
    microscope, _ = utils.setup_session(
        config_path=os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
    )
    return microscope


def test_a_sample_at_the_beams_is_carried_by_the_travel(microscope):
    movement = microscope.stage_movement
    sample = FibsemStagePosition(x=1e-3, y=2e-3, z=SAMPLE_Z, r=0.0, t=0.6)
    assert movement.current_device(sample) != "FM"
    travel = movement._device_translation(movement.current_device(sample), "FM")

    place = movement.device_position("FM", sample)

    assert place.x == pytest.approx(sample.x + (travel.x or 0.0))
    assert place.y == pytest.approx(sample.y + (travel.y or 0.0))
    assert place.z == pytest.approx(SAMPLE_Z), "z invented rather than the sample's"
    assert movement.is_at_device("FM", place)


def test_a_position_already_at_the_fm_is_kept(microscope):
    movement = microscope.stage_movement
    there = movement.device_position(
        "FM", FibsemStagePosition(x=1e-3, y=2e-3, z=SAMPLE_Z, r=0.0, t=0.6)
    )

    again = movement.device_position("FM", there)

    assert (again.x, again.y, again.z) == pytest.approx((there.x, there.y, there.z))


def test_a_calibrated_fm_is_the_calibrations_own_place(microscope):
    from fibsem.structures.system import DeviceCalibration

    stage = microscope.system.stage
    stage.device_calibration = DeviceCalibration(
        fibsem=FibsemStagePosition(x=2.3725e-3, y=-2.73358e-3),
        fm=FibsemStagePosition(x=51.16117e-3, y=-2.83475e-3),
    )
    assert stage.fm_calibrated()

    place = microscope.stage_movement.device_position("FM")

    assert (place.x, place.y) == pytest.approx((51.16117e-3, -2.83475e-3))
    assert place.y != pytest.approx(stage.devices["FM"].offset.y or 0.0, abs=1e-4)


def test_the_pose_is_the_devices_imaging_pose(microscope):
    fib = microscope.stage_movement.orientation("FIB")
    place = microscope.stage_movement.device_position(
        "FM", FibsemStagePosition(x=0.0, y=0.0, z=SAMPLE_Z, r=0.0, t=0.6)
    )
    assert (place.r, place.t) == pytest.approx((fib.r, fib.t))


def test_without_a_calibration_it_is_the_stages_sample(microscope):
    sem = microscope.stage_movement.orientation("SEM")
    microscope.stage.move_absolute(
        FibsemStagePosition(x=0.0, y=0.0, z=SAMPLE_Z, r=sem.r, t=sem.t)
    )
    assert microscope.stage_movement.device_position("FM").z == pytest.approx(SAMPLE_Z)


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
