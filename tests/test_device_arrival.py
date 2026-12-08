"""The stricter arrival rules, on the offset simulator: a device takes only the
orientations it lists, and the stage travels to the FM only in an orientation its
travel was measured in, by that orientation's travel. Off, nothing changes."""

import os

import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.fm.sem_to_fm import CalibrationRefused, SemToFmCalibration, Site
from fibsem.services.device_arrival import arrival_rules, arrival_rules_active
from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import DeviceCalibration, StageSystemSettings

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
FIB_X, MILLING_X = 48.8e-3, 48.9e-3


def _record(fm_x: float, **kwargs) -> DeviceCalibration:
    return DeviceCalibration(
        fibsem=FibsemStagePosition(x=0.0, y=0.0, z=0.0),
        fm=FibsemStagePosition(x=fm_x, y=0.0, z=0.0),
        **kwargs,
    )


def _microscope(tmp_path, listed=("FIB", "MILLING")):
    """The offset simulator, its FM imaging from *listed*, calibrated in FIB."""
    settings = utils.load_yaml(IFLM_CONFIG)
    (fm,) = [d for d in settings["hardware"]["devices"] if d["name"] == "fm"]
    fm["available_orientations"] = list(listed)
    path = tmp_path / "configuration.yaml"
    utils.save_yaml(path, settings)
    microscope, _ = utils.setup_session(config_path=str(path))
    microscope.system.stage.device_calibration = _record(FIB_X)
    return microscope, str(path)


def _travel(steps) -> float:
    (travel,) = [step for step in steps if step["step"] == "travel"]
    return travel["translation"]["x"]


def test_the_rules_are_off_unless_named(monkeypatch):
    monkeypatch.setenv("FIBSEM_STAGE_MODEL", "1")
    assert arrival_rules_active() is False
    monkeypatch.setenv("FIBSEM_STAGE_MODEL", "drawing,arrival")
    assert arrival_rules_active() is True
    with arrival_rules(False):
        assert arrival_rules_active() is False


def test_an_orientation_the_device_does_not_list_is_refused(tmp_path):
    microscope, _ = _microscope(tmp_path, listed=("FIB",))
    movement = microscope.stage_movement
    movement.move_to_orientation("FIB")

    movement.plan_move_to_device("FM", "SEM")  # today: honoured as asked
    with arrival_rules(True):
        with pytest.raises(ValueError, match="images from the FIB orientation"):
            movement.plan_move_to_device("FM", "SEM")
        # the beams take every orientation: every re-pose happens there
        assert movement.plan_move_to_device("FIBSEM", "SEM")


def test_not_asked_the_orientation_is_kept_or_the_first_listed(tmp_path):
    microscope, _ = _microscope(tmp_path)
    movement = microscope.stage_movement
    system = microscope.system.stage
    system.device_calibration.others["MILLING"] = _record(MILLING_X)
    with arrival_rules(True):
        movement.move_to_orientation("MILLING")
        steps = movement.plan_move_to_device("FM")
        assert [s["step"] for s in steps] == ["retract", "travel", "insert"]

        movement.move_to_orientation("SEM")
        steps = movement.plan_move_to_device("FM")
        (turn,) = [s for s in steps if s["step"] == "turn"]
        assert turn["orientation"] == "FIB"


def test_travel_waits_for_the_pair_s_own_calibration(tmp_path):
    microscope, _ = _microscope(tmp_path)
    movement = microscope.stage_movement
    movement.move_to_orientation("MILLING")

    assert _travel(movement.plan_move_to_device("FM")) == pytest.approx(FIB_X)
    with arrival_rules(True):
        with pytest.raises(ValueError, match="in the MILLING orientation first"):
            movement.plan_move_to_device("FM")
        with movement.calibrating():  # the calibration's own trip is let through
            assert _travel(movement.plan_move_to_device("FM")) == pytest.approx(FIB_X)
        movement.move_to_orientation("FIB")
        assert _travel(movement.plan_move_to_device("FM")) == pytest.approx(FIB_X)


def test_each_orientation_travels_by_its_own_measurement(tmp_path):
    microscope, _ = _microscope(tmp_path)
    movement = microscope.stage_movement
    system = microscope.system.stage
    system.device_calibration.others["MILLING"] = _record(MILLING_X)
    with arrival_rules(True):
        movement.move_to_orientation("MILLING")
        assert _travel(movement.plan_move_to_device("FM")) == pytest.approx(MILLING_X)
        movement.move_to_device("FM")
        assert movement.current_device() == "FM"
        back = movement.plan_move_to_device("FIBSEM")
        assert _travel(back) == pytest.approx(-MILLING_X)
        movement.move_to_device("FIBSEM")

        movement.move_to_orientation("FIB")
        assert _travel(movement.plan_move_to_device("FM")) == pytest.approx(FIB_X)
    assert system.device_calibration.translation().x == pytest.approx(FIB_X)


def test_another_holder_s_pair_is_rechecked(tmp_path):
    microscope, _ = _microscope(tmp_path)
    movement = microscope.stage_movement
    system = microscope.system.stage
    system.device_calibration.others["MILLING"] = _record(MILLING_X, holder="other")
    movement.move_to_orientation("MILLING")
    with arrival_rules(True):
        with pytest.raises(ValueError, match="Recheck Fluorescence Microscope Travel"):
            movement.plan_move_to_device("FM")


def test_the_record_keeps_each_orientation_through_the_file():
    record = _record(FIB_X)
    record.others["MILLING"] = _record(MILLING_X, holder="flat")
    stage = StageSystemSettings.from_dict({"device_calibration": record.to_dict()})

    assert stage.calibration_in().translation().x == pytest.approx(FIB_X)
    assert stage.calibration_in("MILLING").translation().x == pytest.approx(MILLING_X)
    assert stage.calibration_in("MILLING").holder == "flat"
    assert stage.calibration_in("SEM") is None
    assert "orientations" not in _record(FIB_X).to_dict()  # today's file, unchanged


def test_the_calibration_measures_a_second_orientation_beside_the_first(
    tmp_path, monkeypatch
):
    microscope, path = _microscope(tmp_path)
    system = microscope.system.stage
    with pytest.raises(CalibrationRefused, match="not SEM"):
        SemToFmCalibration(microscope, path, orientation="SEM").fm_orientation()

    calibration = SemToFmCalibration(microscope, path, orientation="MILLING")
    # far from FIB, which the default orientation would be refused for: three sites
    assert max(abs(d) for d in calibration.fm_pose_difference()) > 15.0
    assert calibration.sites_needed() == 3
    monkeypatch.setattr(calibration, "fm_pose_difference", lambda: (0.0, 0.0))
    calibration.sites = [
        Site(
            name="site-1",
            beams=FibsemStagePosition(x=0.0, y=0.0, z=0.0, r=0.0, t=0.0),
            fm=FibsemStagePosition(x=MILLING_X, y=0.0, z=0.0, r=0.0, t=0.0),
        )
    ]
    saved = calibration.save()

    assert saved.orientation == "MILLING"
    assert system.calibration_in().translation().x == pytest.approx(FIB_X)
    assert system.calibration_in("MILLING").translation().x == pytest.approx(MILLING_X)
    again, _ = utils.setup_session(config_path=path)
    reread = again.system.stage.calibration_in("MILLING")
    assert reread.translation().x == pytest.approx(MILLING_X)
