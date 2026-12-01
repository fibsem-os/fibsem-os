import numpy as np
import pytest

from fibsem import utils
from fibsem.structures.settings import FibsemStagePosition
from tests.fixtures.demo_stage import demo_session


def test_microscope():
    """Test get/set microscope functions."""

    microscope, settings = utils.setup_session(manufacturer="Demo")

    hfw = 150e-6
    microscope.electron.hfw.value = hfw
    assert microscope.electron.hfw.value == hfw

    beam_current = 1e-9
    microscope.ion.current.value = beam_current
    assert microscope.ion.current.value == beam_current


@pytest.mark.parametrize(
    "tilt_deg,expected",
    [
        (0, "SEM"),  # exact SEM position
        (-23, "MILLING"),  # standard milling tilt (below SEM)
        (-10, "MILLING"),  # arbitrary tilt between SEM and -45°
        (15, "MILLING"),  # above SEM tilt
        (-128, "FIB"),  # compustage FIB position
        (-50, "NONE"),  # below -45° floor
    ],
)
def test_get_stage_orientation_compustage(tilt_deg, expected):
    """Test get_stage_orientation for compustage (pretilt=0)."""
    microscope, _ = demo_session(compustage=True)
    microscope.system.stage.shuttle_pre_tilt = 0
    microscope.stage_movement.update_orientations()

    pos = FibsemStagePosition(r=np.radians(0), t=np.radians(tilt_deg))
    assert microscope.stage_movement.stage_orientation(pos) == expected


@pytest.mark.parametrize(
    "rotation_deg,tilt_deg,expected",
    [
        (0, 35, "SEM"),  # exact SEM position
        (0, 12, "MILLING"),  # standard milling tilt (below SEM)
        (0, 20, "MILLING"),  # arbitrary tilt between MILLING and SEM
        (0, 42, "MILLING"),  # above SEM tilt
        (180, 17, "FIB"),  # FIB position (rotation_180=180, col_tilt-pretilt=17)
        (0, -50, "NONE"),  # below -45° floor
    ],
)
def test_get_stage_orientation_non_compustage(rotation_deg, tilt_deg, expected):
    """Test get_stage_orientation for non-compustage (pretilt=35°)."""
    microscope, _ = demo_session(compustage=False)
    microscope.system.stage.shuttle_pre_tilt = 35
    microscope.system.stage.rotation_reference = 0
    microscope.system.stage.rotation = True  # so FIB derives to 180
    microscope.stage_movement.update_orientations()

    pos = FibsemStagePosition(r=np.radians(rotation_deg), t=np.radians(tilt_deg))
    assert microscope.stage_movement.stage_orientation(pos) == expected


@pytest.mark.parametrize("orientation", ["SEM", "FIB", "MILLING"])
def test_move_to_orientation(orientation):
    """Test that move_to_orientation moves the stage to the correct r, t."""
    microscope, _ = utils.setup_session(manufacturer="Demo")
    expected = microscope.stage_movement.orientation(orientation)
    microscope.stage_movement.move_to_orientation(orientation)
    pos = microscope.stage.position.get_value()
    assert np.isclose(pos.r, expected.r, atol=1e-6), f"{orientation}: r mismatch"
    assert np.isclose(pos.t, expected.t, atol=1e-6), f"{orientation}: t mismatch"


def test_move_to_orientation_invalid():
    """Test that an invalid orientation name raises ValueError."""
    microscope, _ = utils.setup_session(manufacturer="Demo")
    with pytest.raises(ValueError):
        microscope.stage_movement.move_to_orientation("INVALID")


@pytest.mark.parametrize("orientation", ["SEM", "FIB", "MILLING"])
def test_move_to_orientation_round_trip(orientation):
    """Test that move_to_orientation and get_stage_orientation are consistent."""
    microscope, _ = utils.setup_session(manufacturer="Demo")
    microscope.stage_movement.move_to_orientation(orientation)
    assert microscope.stage_movement.stage_orientation() == orientation


# ---------------------------------------------------------------------------
# move_to_device: FIBSEM <-> FM on a compustage
# ---------------------------------------------------------------------------


def _compustage_with_fm():
    """A compustage Demo microscope with fluorescence attached."""
    from fibsem.drivers.demo.microscope import DemoFluorescenceMicroscope

    microscope, _ = demo_session(compustage=True)
    microscope.system.stage.shuttle_pre_tilt = 0
    microscope.stage_movement.update_orientations()
    if microscope.fm is None:
        microscope.fm = DemoFluorescenceMicroscope(parent=microscope)
    return microscope


@pytest.mark.parametrize("target,expected", [("FIBSEM", "SEM"), ("FM", "FM")])
def test_move_to_device_on_a_compustage_lands_on_the_named_orientation(
    target, expected
):
    microscope = _compustage_with_fm()

    microscope.stage_movement.move_to_device(target)

    assert microscope.stage_movement.stage_orientation() == expected


def test_move_to_device_on_a_compustage_round_trip():
    microscope = _compustage_with_fm()
    microscope.stage_movement.move_to_device("FM")
    start = microscope.stage.position.get_value()

    microscope.stage_movement.move_to_device("FIBSEM")
    microscope.stage_movement.move_to_device("FM")

    end = microscope.stage.position.get_value()
    assert np.isclose(end.r, start.r, atol=1e-6)
    assert np.isclose(end.t, start.t, atol=1e-6)


def test_get_target_position_milling_to_fm_compustage():
    """MILLING -> FM is now supported on compustage systems."""
    microscope, _ = demo_session(compustage=True)
    microscope.system.stage.shuttle_pre_tilt = 0
    microscope.stage_movement.update_orientations()

    milling_pos = FibsemStagePosition(
        r=np.radians(0), t=np.radians(-23), x=1e-3, y=2e-3, z=0.0
    )
    result = microscope.stage_movement.target_position(
        milling_pos, target_orientation="FM"
    )

    fm_orientation = microscope.stage_movement.orientation("FM")
    assert np.isclose(result.r, fm_orientation.r, atol=1e-6)
    assert np.isclose(result.t, fm_orientation.t, atol=1e-6)
    # x/y coordinates are preserved
    assert np.isclose(result.x, milling_pos.x, atol=1e-9)
    assert np.isclose(result.y, milling_pos.y, atol=1e-9)


def test_get_target_position_fm_to_milling_compustage():
    """FM -> MILLING is now supported on compustage systems."""
    microscope, _ = demo_session(compustage=True)
    microscope.system.stage.shuttle_pre_tilt = 0
    microscope.stage_movement.update_orientations()

    fm_pos = FibsemStagePosition(
        r=np.radians(0), t=np.radians(-180), x=1e-3, y=2e-3, z=0.0
    )
    result = microscope.stage_movement.target_position(
        fm_pos, target_orientation="MILLING"
    )

    milling_orientation = microscope.stage_movement.orientation("MILLING")
    assert np.isclose(result.r, milling_orientation.r, atol=1e-6)
    assert np.isclose(result.t, milling_orientation.t, atol=1e-6)


def test_get_target_position_milling_to_fm_non_compustage_raises():
    """MILLING -> FM still raises on non-compustage systems."""
    microscope, _ = demo_session(compustage=False)
    microscope.system.stage.shuttle_pre_tilt = 35
    microscope.stage_movement.update_orientations()

    milling_pos = FibsemStagePosition(r=np.radians(0), t=np.radians(12))
    with pytest.raises(ValueError, match="reaches the FM by travelling"):
        microscope.stage_movement.target_position(milling_pos, target_orientation="FM")


def test_get_target_position_milling_same_orientation_noop():
    """MILLING -> MILLING returns the position unchanged."""
    microscope, _ = demo_session(compustage=True)
    microscope.system.stage.shuttle_pre_tilt = 0
    microscope.stage_movement.update_orientations()

    milling_pos = FibsemStagePosition(
        r=np.radians(0), t=np.radians(-23), x=5e-3, y=3e-3
    )
    result = microscope.stage_movement.target_position(
        milling_pos, target_orientation="MILLING"
    )
    assert np.isclose(result.r, milling_pos.r, atol=1e-6)
    assert np.isclose(result.t, milling_pos.t, atol=1e-6)
