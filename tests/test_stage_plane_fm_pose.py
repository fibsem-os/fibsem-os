"""The stage map's plane draws a position recorded at another rotation turned into its
own by the exact difference: an offset FM's own pose a few degrees from the FIB's
(a Hydra with a METEOR: SEM r -70, FIB r 110, FM r 107 / t 20.3) is drawn where the
half turn would put it, not mirrored through the rotation centre."""

import copy
import math
import os

import pytest
import yaml

import fibsem.config as cfg
from fibsem import utils
from fibsem.geometry.orientations import rotate_about_centre
from fibsem.geometry.stage_places import StagePlane
from fibsem.structures.settings import FibsemStagePosition

MM = 1e-3
CENTRE = (-422.66e-6, 383.17e-6)
TRAVEL = (48.7852e-3, -0.087e-3)
CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")


def _session(tmp_path, rotation_reference=-70.0, fm_pose=(107.0, 20.3)):
    with open(CONFIG) as f:
        data = yaml.safe_load(f)
    devices = data["hardware"]["devices"]
    stage = next(d for d in devices if d["name"] == "stage")
    stage["rotation_reference"] = rotation_reference
    fm = next(d for d in devices if d["name"] == "fm")
    fm.pop("orientations", None)
    fm.update(
        offset={"x": TRAVEL[0], "y": TRAVEL[1]},
        orientations=[{"name": "FM", "r": fm_pose[0], "t": fm_pose[1]}],
        range={"x": 20e-3, "y": 30e-3},
    )
    data["calibration"]["devices"]["fm"] = {"origin": {"x": TRAVEL[0], "y": TRAVEL[1]}}
    path = tmp_path / "hydra-meteor-sim.yaml"
    path.write_text(yaml.safe_dump(data))
    microscope, _ = utils.setup_session(config_path=str(path))
    microscope.rotation_centre = CENTRE
    return microscope


def _drawn(microscope):
    """Where the map draws a lamella at FIB and the stage carried from it to the FM."""
    movement = microscope.stage_movement
    fib = movement.orientation("FIB")
    lamella = FibsemStagePosition(
        x=2.038 * MM, y=-3.013 * MM, z=fib.z, r=fib.r, t=fib.t
    )
    at_fm = movement.to_device(copy.deepcopy(lamella), "FM")
    plane = StagePlane.build(microscope, z=fib.z)
    return plane, at_fm, plane.point(lamella), plane.point(at_fm)


def test_the_stage_at_a_few_degrees_off_fib_is_drawn_on_the_fm_side(tmp_path):
    _, at_fm, lamella, stage = _drawn(_session(tmp_path))
    assert math.degrees(at_fm.r) == pytest.approx(107.0)
    # The travel, on the side the half turn draws it: not mirrored through the centre.
    assert stage[0] - lamella[0] == pytest.approx(-TRAVEL[0], abs=1.5 * MM)
    assert math.dist(stage, lamella) == pytest.approx(math.hypot(*TRAVEL), abs=1.5 * MM)


def test_it_agrees_with_the_same_place_turned_to_the_fib_rotation_first(tmp_path):
    microscope = _session(tmp_path)
    plane, at_fm, _, stage = _drawn(microscope)
    fib = microscope.stage_movement.orientation("FIB")
    at_fib_rotation = rotate_about_centre(at_fm, CENTRE, at_fm.r - fib.r)
    at_fib_rotation.r = fib.r
    expected = plane.projection.to_plane(at_fib_rotation, plane.origin)
    assert stage == pytest.approx(expected, abs=1e-12)


def test_a_half_turn_is_drawn_as_before(tmp_path):
    microscope = _session(tmp_path, rotation_reference=0.0, fm_pose=(180.0, 17.0))
    plane, _, lamella_point, _ = _drawn(microscope)
    fib = microscope.stage_movement.orientation("FIB")
    lamella = FibsemStagePosition(
        x=2.038 * MM, y=-3.013 * MM, z=fib.z, r=fib.r, t=fib.t
    )
    # The projection's own half-turn correction, untouched.
    assert lamella_point == pytest.approx(
        plane.projection.to_plane(lamella, plane.origin), abs=1e-12
    )


def test_a_position_in_the_planes_own_pose_is_left_alone(tmp_path):
    plane, *_ = _drawn(_session(tmp_path))
    place = plane.landmark(3 * MM, -4 * MM)
    assert plane.in_pose(place) is place
