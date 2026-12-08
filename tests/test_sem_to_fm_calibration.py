"""Fluorescence Microscope Travel calibration on an offset FM: the record, the gate on travel to the
FM, and the calibration's steps, on the offset simulator.

Travel to the FM is refused until the calibration holds for the fitted holder;
the way back is never refused. The calibration's own first trip goes by the FM
entry's nominal origin, and what it measures is what the stage travels by after.
"""

import os
import threading

import numpy as np
import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.acting import ActorKind
from fibsem.fm.sem_to_fm import CalibrationRefused, SemToFmCalibration, Site
from fibsem.structures.settings import BeamType, FibsemStagePosition
from fibsem.structures.system import (
    DeviceCalibration,
    InsertableDeviceState,
    SystemSettings,
)

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
ARCTIS_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")
NOMINAL_X = 48.8e-3


def _uncalibrated(tmp_path, fm_pose=None, **sim):
    """The offset simulator with no Fluorescence Microscope Travel calibration, from a file of its own;
    with *fm_pose* (degrees), its FM images in that pose."""
    settings = utils.load_yaml(IFLM_CONFIG)
    del settings["calibration"]["devices"]
    settings["sim"].update(sim)
    if fm_pose is not None:
        (fm,) = [d for d in settings["hardware"]["devices"] if d["name"] == "fm"]
        # A missing r is the FIB orientation's, 180 on this simulator.
        fm["orientations"] = [{"name": "FM", "r": 180.0, **fm_pose}]
    path = tmp_path / "configuration.yaml"
    utils.save_yaml(path, settings)
    microscope, _ = utils.setup_session(config_path=str(path))
    return microscope, str(path)


def _calibrated(fm_x: float, holder=None) -> DeviceCalibration:
    return DeviceCalibration(
        fibsem=FibsemStagePosition(x=0.0, y=0.0, z=0.0),
        fm=FibsemStagePosition(x=fm_x, y=0.0, z=0.0),
        holder=holder,
    )


# ── the gate ─────────────────────────────────────────────────────────────


def test_travel_to_the_fm_waits_for_the_calibration(tmp_path):
    microscope, _ = _uncalibrated(tmp_path)
    movement = microscope.stage_movement
    microscope.stage_movement.move_to_orientation("FIB")
    before = microscope.stage.position.get_value()

    assert movement.fm_calibration_needed() is True
    with pytest.raises(
        ValueError, match="Calibrate Fluorescence Microscope Travel first"
    ):
        movement.move_to_device("FM")
    assert microscope.stage.position.get_value().x == pytest.approx(before.x)
    # the safe move to a position at the FM goes the same way
    at_the_fm = movement.target_position(before, target_device="FM")
    with pytest.raises(
        ValueError, match="Calibrate Fluorescence Microscope Travel first"
    ):
        movement.safe_absolute_stage_movement(at_the_fm)


def test_the_way_back_is_never_refused(tmp_path):
    microscope, _ = _uncalibrated(tmp_path)
    movement = microscope.stage_movement
    microscope.stage_movement.move_to_orientation("FIB")
    with movement.calibrating():
        movement.move_to_device("FM")

    movement.move_to_device("FIBSEM", orientation="SEM")

    assert movement.current_device() == "FIBSEM"
    assert microscope.fm.objective.state is InsertableDeviceState.RETRACTED


def test_the_calibration_s_travel_is_let_through_on_its_own_thread_only(tmp_path):
    microscope, _ = _uncalibrated(tmp_path)
    movement = microscope.stage_movement
    microscope.stage_movement.move_to_orientation("FIB")
    refused = []

    def elsewhere():
        try:
            movement._refuse_uncalibrated_fm_travel()
        except ValueError as e:
            refused.append(e)

    with movement.calibrating():
        movement._refuse_uncalibrated_fm_travel()  # its own thread: let through
        other = threading.Thread(target=elsewhere)
        other.start()
        other.join()
    assert len(refused) == 1


def test_a_plan_is_empty_while_someone_else_is_in_control(tmp_path):
    microscope, _ = _uncalibrated(tmp_path)
    calibration = SemToFmCalibration(microscope)
    microscope.stage_movement.move_to_orientation("FIB")
    assert calibration.plan("travel")
    with microscope.control.take(ActorKind.agent, "a run"):
        assert calibration.plan("travel") == []


def test_a_return_by_hand_is_not_recorded_as_the_residual():
    site = Site(name="site-01", beams=FibsemStagePosition(x=0, y=0, z=0, r=0, t=0))
    site.residual = (1e-6, 2e-6)
    assert site.to_dict()["residual"] == [1e-6, 2e-6]
    site.returned_by_hand = True
    record = site.to_dict()
    assert record["residual"] is None and record["returned_by_hand"] is True


def test_another_holder_asks_for_a_recheck(tmp_path):
    microscope, _ = _uncalibrated(tmp_path)
    stage = microscope.system.stage
    stage.device_calibration = _calibrated(NOMINAL_X, holder="the other holder")
    microscope.stage_movement.move_to_orientation("FIB")

    with pytest.raises(
        ValueError, match="Recheck Fluorescence Microscope Travel first"
    ):
        microscope.stage_movement.move_to_device("FM")
    stage.device_calibration.holder = stage.active_holder
    microscope.stage_movement.move_to_device("FM")
    assert microscope.stage_movement.current_device() == "FM"


def test_a_compustage_is_not_gated():
    microscope, _ = utils.setup_session(config_path=ARCTIS_CONFIG)
    assert microscope.stage_movement.fm_calibration_needed() is False
    microscope.stage_movement.move_to_device("FM")


# ── the stage travels by what was measured ───────────────────────────────


def test_the_stage_travels_by_the_calibration(tmp_path):
    microscope, _ = _uncalibrated(tmp_path)
    microscope.system.stage.device_calibration = _calibrated(50.0e-3)
    microscope.stage_movement.move_to_orientation("FIB")
    start = microscope.stage.position.get_value()

    microscope.stage_movement.move_to_device("FM")

    assert microscope.stage.position.get_value().x == pytest.approx(start.x + 50.0e-3)
    assert microscope.stage_movement.current_device() == "FM"


def test_the_record_is_written_under_calibration_devices():
    settings = utils.load_yaml(IFLM_CONFIG)
    settings["calibration"]["devices"] = _calibrated(50.0e-3, "Slot holder").to_dict()

    system = SystemSettings.from_dict(settings)
    again = SystemSettings.from_dict(system.to_dict())

    record = again.stage.device_calibration
    assert record.fm.x == pytest.approx(50.0e-3)
    assert record.holder == "Slot holder"
    assert record.translation().x == pytest.approx(50.0e-3)
    # the FM entry keeps its nominal offset, for the calibration's first trip
    assert again.stage.devices["FM"].offset.x == pytest.approx(NOMINAL_X)


# ── the steps ────────────────────────────────────────────────────────────


@pytest.fixture
def calibration(tmp_path, monkeypatch):
    """The steps on an uncalibrated offset simulator whose objective sits 40 µm
    further along x than its entry says. The coincidence label is left out:
    measuring it takes seconds a site, and it is never a gate."""
    microscope, path = _uncalibrated(tmp_path, fm_origin_error={"x": 40.0e-6})
    steps = SemToFmCalibration(microscope, configuration_path=path)
    monkeypatch.setattr(steps, "measure_coincidence", lambda name: {})
    return microscope, steps, path


def _site(microscope, steps, found_x: float):
    """One site: capture at the beams, travel, centre what the FM shows (here
    *found_x* along x), capture, and come back."""
    steps.capture_beams()
    steps.travel_to_fm()
    microscope.stage_movement.move_relative(FibsemStagePosition(x=found_x))
    steps.capture_fm()
    steps.return_to_beams()
    steps.record_residual(0.0, 0.0)


def test_the_rotation_centre_is_the_midpoint_of_the_two_centrings(calibration):
    microscope, steps, _ = calibration
    microscope.stage_movement.move_to_orientation("SEM")
    steps.capture_rotation_reference()
    steps.turn("FIB")

    assert steps.measure_rotation_centre(0.0, 0.0) == pytest.approx((0.0, 0.0))
    assert steps.rotation_centre_correction() == pytest.approx((0.0, 0.0))
    # a mark found off centre after the turn moves the centre half as far
    here = microscope.stage.position.get_value()
    moved = microscope.stage_movement.project_stable_move(
        10e-6, 0.0, BeamType.ELECTRON, here
    )
    centre = steps.measure_rotation_centre(10e-6, 0.0)
    assert centre[0] == pytest.approx((moved.x - here.x) / 2, abs=1e-12)


def test_three_sites_measure_the_travel_and_lift_the_gate(calibration):
    microscope, steps, path = calibration
    movement = microscope.stage_movement
    microscope.stage_movement.move_to_orientation("FIB")

    for dy in (0.0, 1.6e-3, 1.6e-3):
        movement.move_relative(FibsemStagePosition(y=dy))
        _site(microscope, steps, found_x=40.0e-6)
        assert movement.current_device() == "FIBSEM"

    summary = steps.summary()
    assert summary["problems"] == []
    assert summary["travel"]["x"] == pytest.approx(NOMINAL_X + 40.0e-6)
    saved = steps.save()

    assert movement.fm_calibration_needed() is False
    assert saved.translation().x == pytest.approx(NOMINAL_X + 40.0e-6)
    on_disk = utils.load_yaml(path)["calibration"]["devices"]
    assert on_disk["fm"]["origin"]["x"] == pytest.approx(NOMINAL_X + 40.0e-6)
    assert len(on_disk["sites"]) == 3
    assert "checked" not in on_disk


def test_one_site_saves_as_an_unchecked_travel(calibration):
    """In the FIB pose the travel is one translation: one site measures it, and a
    second is its check."""
    microscope, steps, path = calibration
    microscope.stage_movement.move_to_orientation("FIB")
    _site(microscope, steps, found_x=40.0e-6)

    summary = steps.summary()
    assert summary["problems"] == []
    assert summary["checked"] is False
    saved = steps.save()

    assert microscope.stage_movement.fm_calibration_needed() is False
    assert saved.translation().x == pytest.approx(NOMINAL_X + 40.0e-6)
    on_disk = utils.load_yaml(path)["calibration"]["devices"]
    assert on_disk["checked"] is False
    assert DeviceCalibration.from_dict(on_disk).checked is False


def test_a_second_site_is_the_check(calibration):
    microscope, steps, _ = calibration
    microscope.stage_movement.move_to_orientation("FIB")
    _site(microscope, steps, found_x=40e-6)
    _site(microscope, steps, found_x=100e-6)

    summary = steps.summary()
    assert summary["checked"] is True
    assert "rotation centre is likely wrong" in " ".join(summary["problems"])


def test_sites_that_disagree_are_not_offered_for_saving(calibration):
    microscope, steps, _ = calibration
    movement = microscope.stage_movement
    microscope.stage_movement.move_to_orientation("FIB")
    for dy, found_x in ((0.0, 40e-6), (1.6e-3, 40e-6), (1.6e-3, 100e-6)):
        movement.move_relative(FibsemStagePosition(y=dy))
        _site(microscope, steps, found_x=found_x)

    summary = steps.summary()
    assert summary["can_save"] is False
    assert "rotation centre is likely wrong" in " ".join(summary["problems"])
    with pytest.raises(CalibrationRefused):
        steps.save()


def test_an_fm_tilted_from_fib_needs_three_sites_spread_in_y(tmp_path, monkeypatch):
    microscope, path = _uncalibrated(tmp_path, fm_pose={"t": 25.0})
    steps = SemToFmCalibration(microscope, configuration_path=path)
    monkeypatch.setattr(steps, "measure_coincidence", lambda name: {})
    microscope.stage_movement.move_to_orientation("FM")
    assert steps.sites_needed() == 3

    _site(microscope, steps, found_x=0.0)
    assert "1 of 3 sites are captured." in steps.summary()["problems"]
    for _ in range(2):
        _site(microscope, steps, found_x=0.0)

    assert "must be at least 3 mm off" in " ".join(steps.summary()["problems"])


def _fib_pose_degrees(tmp_path):
    microscope, _ = _uncalibrated(tmp_path / "fib")
    fib = microscope.stage_movement.orientation("FIB")
    return float(np.degrees(fib.r)), float(np.degrees(fib.t))


def test_an_fm_a_few_degrees_off_fib_calibrates_from_one_site(tmp_path, monkeypatch):
    """A METEOR imaged 3° off FIB in rotation and 3.3° in tilt (2026-10-29): one site
    saves, unchecked, as in the FIB pose."""
    r, t = _fib_pose_degrees(tmp_path)
    microscope, path = _uncalibrated(tmp_path, fm_pose={"r": r - 3.0, "t": t + 3.3})
    steps = SemToFmCalibration(microscope, configuration_path=path)
    monkeypatch.setattr(steps, "measure_coincidence", lambda name: {})

    assert steps.fm_pose_difference() == pytest.approx((-3.0, 3.3))
    assert steps.sites_needed() == 1

    microscope.stage_movement.move_to_orientation("FM")
    _site(microscope, steps, found_x=0.0)
    summary = steps.summary()

    assert summary["can_save"], summary["problems"]
    assert not summary["checked"]


@pytest.mark.parametrize("dr, refused", [(14.0, False), (16.0, True)])
def test_an_fm_up_to_15_degrees_from_fib_in_rotation_can_be_calibrated(
    tmp_path, dr, refused
):
    r, t = _fib_pose_degrees(tmp_path)
    microscope, path = _uncalibrated(tmp_path, fm_pose={"r": r + dr, "t": t})
    steps = SemToFmCalibration(microscope, configuration_path=path)

    if refused:
        with pytest.raises(CalibrationRefused, match="in rotation, more than 15°"):
            steps.fm_pose_difference()
    else:
        assert steps.fm_pose_difference()[0] == pytest.approx(dr)
        assert steps.sites_needed() == 3


@pytest.mark.parametrize("t, refused", [(30.0, False), (33.0, True)])
def test_an_fm_up_to_15_degrees_from_fib_can_be_calibrated(tmp_path, t, refused):
    microscope, path = _uncalibrated(tmp_path, fm_pose={"t": t})
    steps = SemToFmCalibration(microscope, configuration_path=path)

    if refused:
        with pytest.raises(CalibrationRefused, match="more than 15°"):
            steps.fm_pose_difference()
    else:
        assert steps.fm_pose_difference()[1] == pytest.approx(t - 17.0)


def test_a_capture_away_from_the_fm_pose_is_refused(calibration):
    microscope, steps, _ = calibration
    microscope.stage_movement.move_to_orientation("SEM")
    with pytest.raises(CalibrationRefused, match="this step is taken at FIB"):
        steps.capture_beams()


# ── the simulator's FM sees the sample ───────────────────────────────────


def test_the_offset_objective_sees_the_sample_at_the_beams(tmp_path):
    microscope, _ = _uncalibrated(tmp_path, fm_origin_error={"x": 40.0e-6})
    microscope.stage_movement.move_to_orientation("FIB")
    with microscope.stage_movement.calibrating():
        microscope.stage_movement.move_to_device("FM")
    stage = microscope.stage.position.get_value()

    seen = microscope._connection.scene_stage_position_at_fm()

    assert seen.x == pytest.approx(stage.x - NOMINAL_X - 40.0e-6)
    assert seen.y == pytest.approx(stage.y)
