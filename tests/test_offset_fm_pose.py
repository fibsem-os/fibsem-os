"""An offset FM's own orientation: the FM entry's ``{name: FM, r, t}`` item is the
"FM" orientation, the travel turns to it at the beams, the FM images in it, and the
camera's tilt follows from it. Without one nothing changes: the FM images in the FIB
pose. On the iFLM simulator."""

import copy
import os

import numpy as np
import pytest
import yaml

import fibsem.config as cfg
from fibsem import utils
from fibsem.codec.upgrades.configuration import upgrade
from fibsem.services.stage_movement import fm_camera_tilt
from fibsem.structures.system import DeviceImagingState, MicroscopeSettings

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")


def _config(**fm_keys) -> dict:
    with open(IFLM_CONFIG) as f:
        data = yaml.safe_load(f)
    entry = next(d for d in data["hardware"]["devices"] if d["name"] == "fm")
    entry.pop("orientations")
    entry.update(fm_keys)
    return data


def _session(tmp_path, **fm_keys):
    path = tmp_path / "iflm-fm-pose.yaml"
    path.write_text(yaml.safe_dump(_config(**fm_keys)))
    microscope, _ = utils.setup_session(config_path=str(path))
    microscope.stage_movement.move_to_orientation("SEM")
    return microscope


def _degrees(position):
    return round(float(np.degrees(position.r)), 6), round(
        float(np.degrees(position.t)), 6
    )


def test_a_declared_pose_is_the_fm_orientation_and_the_fms_default():
    data = upgrade(_config(orientations=[{"name": "FM", "r": 180, "t": 10}]))
    fm = MicroscopeSettings.from_dict(data).system.stage.devices["FM"]
    assert fm.available_orientations == ["FM"]
    assert np.degrees(fm.pose.t) == pytest.approx(10)
    assert np.degrees(fm.pose.r) == pytest.approx(180)
    assert fm.to_dict()["orientations"] == [
        {"name": "FM", "r": pytest.approx(180), "t": pytest.approx(10)}
    ]


@pytest.mark.parametrize(
    "old, new",
    [
        ({"pose": {"t": 10}}, "orientations"),
        ({"orientation": {"t": 10}}, "orientations"),
        ({"available_orientations": ["FIB"]}, "orientations"),
        ({"origin": {"x": 48.8e-3}}, "offset"),
    ],
)
def test_an_older_key_is_refused_naming_the_one_to_write(old, new):
    with pytest.raises(ValueError, match=f"no longer read. Write {new}"):
        MicroscopeSettings.from_dict(upgrade(_config(**old)))


def test_only_fm_states_its_own_r_and_t():
    data = upgrade(_config(orientations=[{"name": "FIB", "r": 180, "t": 10}]))
    with pytest.raises(ValueError, match="only FM states its own"):
        MicroscopeSettings.from_dict(data)


def test_an_fm_orientation_states_both_r_and_t():
    data = upgrade(_config(orientations=[{"name": "FM", "t": 10}]))
    with pytest.raises(ValueError, match="takes name, r and t"):
        MicroscopeSettings.from_dict(data)


def test_a_camera_tilt_beside_an_fm_orientation_is_refused():
    data = upgrade(
        _config(orientations=[{"name": "FM", "r": 180, "t": 10}], camera_tilt=45)
    )
    with pytest.raises(ValueError, match="leave camera_tilt out"):
        MicroscopeSettings.from_dict(data)


def test_without_a_pose_nothing_changes(tmp_path):
    microscope = _session(tmp_path, orientations=["FIB"])
    assert "FM" not in microscope.stage_movement.orientations
    assert fm_camera_tilt(microscope) == pytest.approx(52.0)
    microscope.stage_movement.move_to_device("FM")
    assert microscope.stage_movement.stage_orientation() == "FIB"
    assert (
        microscope.stage_movement.device_imaging_state("FM") is DeviceImagingState.READY
    )


def _fm_click(microscope, dx: float):
    movement = microscope.stage_movement
    return movement.project_fm_stable_move(
        dx, 0.0, microscope.stage.position.get_value()
    )


def test_an_fm_pose_off_the_half_turn_is_face_on_so_x_clicks_need_no_height(tmp_path):
    """The FM pose is where the FM sees the shuttle face on: an image-x move there takes
    no y or z, though the pose is 3 degrees short of the beams' half turn."""
    microscope = _session(tmp_path, orientations=[{"name": "FM", "r": 177, "t": 10}])
    microscope.stage_movement.move_to_device("FM")

    before = microscope.stage.position.get_value()
    after = _fm_click(microscope, 100e-6)
    assert after.x - before.x == pytest.approx(100e-6)
    assert after.y - before.y == pytest.approx(0.0, abs=1e-12)
    assert after.z - before.z == pytest.approx(0.0, abs=1e-12)


def test_away_from_the_fm_pose_an_x_click_still_follows_the_lean(tmp_path):
    microscope = _session(tmp_path, orientations=[{"name": "FM", "r": 177, "t": 10}])
    microscope.stage_movement.move_to_device("FM")
    at_pose = _fm_click(microscope, 100e-6)
    position = microscope.stage.position.get_value()
    position.r = np.deg2rad(170)
    microscope.stage.move_absolute(position)

    off_pose = _fm_click(microscope, 100e-6)
    assert abs(off_pose.z - position.z) > 1e-7
    assert at_pose.z != pytest.approx(off_pose.z - position.z)


def test_the_fm_is_travelled_to_in_its_pose_and_left_in_the_fib_pose(tmp_path):
    microscope = _session(tmp_path, orientations=[{"name": "FM", "r": 180, "t": 10}])
    movement = microscope.stage_movement
    assert _degrees(movement.orientation("FM")) == (180.0, 10.0)
    # The camera sees the sample face on there: 10 degrees on a 35 degree shuttle.
    assert fm_camera_tilt(microscope) == pytest.approx(45.0)

    turn = [s for s in movement.plan_move_to_device("FM") if s["step"] == "turn"]
    assert [s["orientation"] for s in turn] == ["FM"]
    movement.move_to_device("FM")
    assert _degrees(microscope.stage.position.get_value()) == (180.0, 10.0)
    assert microscope.stage_movement.stage_orientation() == "FM"
    assert (
        microscope.stage_movement.device_imaging_state("FM") is DeviceImagingState.READY
    )

    # Back at the beams by a tilt to FIB, the turn after the travel.
    steps = [s["step"] for s in movement.plan_move_to_device("FIBSEM")]
    assert steps == ["retract", "travel", "turn"]
    movement.move_to_device("FIBSEM")
    assert _degrees(microscope.stage.position.get_value()) == (180.0, 17.0)
    assert microscope.stage_movement.stage_orientation() == "FIB"


def test_the_fib_pose_at_the_fm_needs_a_repose_when_the_fm_has_its_own(tmp_path):
    microscope = _session(tmp_path, orientations=[{"name": "FM", "r": 180, "t": 10}])
    microscope.stage_movement.move_to_orientation("FIB")
    position = copy.deepcopy(microscope.stage.position.get_value())
    position.x += 48.8e-3
    movement = microscope.stage_movement
    assert movement.stage_orientation(position) == "FIB"
    assert movement.device_imaging_state("FM", position) is (
        DeviceImagingState.NEEDS_REPOSE
    )


def test_a_pose_stated_as_the_fib_pose_is_fm_at_the_fm_and_fib_at_the_beams(
    tmp_path,
):
    microscope = _session(tmp_path, orientations=[{"name": "FM", "r": 180, "t": 17}])
    movement = microscope.stage_movement
    microscope.stage_movement.move_to_orientation("FIB")
    assert microscope.stage_movement.stage_orientation() == "FIB"
    assert (
        microscope.stage_movement.device_imaging_state("FIBSEM")
        is DeviceImagingState.READY
    )
    movement.move_to_device("FM")
    assert microscope.stage_movement.stage_orientation() == "FM"
    assert (
        microscope.stage_movement.device_imaging_state("FM") is DeviceImagingState.READY
    )
    assert fm_camera_tilt(microscope) == pytest.approx(52.0)
