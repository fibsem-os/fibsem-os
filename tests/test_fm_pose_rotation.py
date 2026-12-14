"""An offset FM's own pose a few degrees from FIB's: re-posing into it turns x and y
about the rotation centre by the poses' exact rotation (`repose(exact_rotation=True)`),
and every other pose pair keeps the half turn or nothing.

The measured cases are a Hydra with a METEOR (2026-12-03): FIB r 110 / t 17, FM r 107
/ t 20.3 degrees, AutoScript centre (-422.66, 383.17) um. Each site was centred at
the beams in FIB, re-posed by r and t alone, and centred again at coincidence."""

import copy
import os

import numpy as np
import pytest
import yaml

import fibsem.config as cfg
from fibsem import utils
from fibsem.geometry.orientations import (
    compucentric_rotation,
    repose,
    rotate_about_centre,
)
from fibsem.structures.settings import FibsemStagePosition
from fibsem.structures.system import BEAMS_STAGE_DEVICE

UM = 1e-6
HYDRA_CENTRE = (-422.66 * UM, 383.17 * UM)
FIB = FibsemStagePosition(r=np.radians(110.0), t=np.radians(17.0))
FM = FibsemStagePosition(r=np.radians(107.0), t=np.radians(20.3))

# (x, y) in um: centred in FIB, then centred again in the FM pose at coincidence.
MEASURED = [
    ((2038.00, -3013.42), (2214.42, -2889.58)),
    ((3007.83, -3082.50), (3189.75, -2899.92)),
]


def _at(x_um, y_um, pose):
    return FibsemStagePosition(x=x_um * UM, y=y_um * UM, z=32.12e-3, r=pose.r, t=pose.t)


def test_a_half_turn_about_the_centre_is_the_compucentric_rotation():
    position = _at(2038.0, -3013.42, FIB)
    turned = rotate_about_centre(position, HYDRA_CENTRE, np.pi)
    reflected = compucentric_rotation(position, HYDRA_CENTRE)
    assert turned.x == pytest.approx(reflected.x, abs=1e-12)
    assert turned.y == pytest.approx(reflected.y, abs=1e-12)
    assert (turned.z, turned.r, turned.t) == (position.z, position.r, position.t)


@pytest.mark.parametrize("fib_um, fm_um", MEASURED)
def test_the_fm_pose_is_reached_where_the_hydra_measured_it(fib_um, fm_um):
    moved = repose(_at(*fib_um, FIB), FIB, FM, HYDRA_CENTRE, exact_rotation=True)
    assert np.hypot(moved.x / UM - fm_um[0], moved.y / UM - fm_um[1]) < 12.0
    assert (moved.r, moved.t, moved.z) == (FM.r, FM.t, 32.12e-3)


def test_fib_to_fm_and_back_round_trips():
    start = _at(-3446.50, -2532.92, FIB)
    there = repose(start, FIB, FM, HYDRA_CENTRE, exact_rotation=True)
    back = repose(there, FM, FIB, HYDRA_CENTRE, exact_rotation=True)
    assert back.x == pytest.approx(start.x, abs=1e-12)
    assert back.y == pytest.approx(start.y, abs=1e-12)
    assert (back.r, back.t) == (FIB.r, FIB.t)


@pytest.mark.usefixtures("todays_rules")
def test_without_exact_rotation_the_few_degrees_leave_x_and_y():
    start = _at(2038.0, -3013.42, FIB)
    moved = repose(start, FIB, FM, HYDRA_CENTRE)
    assert (moved.x, moved.y) == (start.x, start.y)


def test_exact_rotation_of_a_half_turn_matches_the_reflection():
    sem = FibsemStagePosition(r=np.radians(-70.0), t=np.radians(35.0))
    start = _at(2038.0, -3013.42, FIB)
    exact = repose(start, FIB, sem, HYDRA_CENTRE, exact_rotation=True)
    half = repose(start, FIB, sem, HYDRA_CENTRE)
    assert exact.x == pytest.approx(half.x, abs=1e-12)
    assert exact.y == pytest.approx(half.y, abs=1e-12)


# -- through the stage movement service, on the iFLM simulator ---------------------

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
CENTRE = (1.0e-3, -2.0e-3)


def _session(tmp_path, **fm_keys):
    with open(IFLM_CONFIG) as f:
        data = yaml.safe_load(f)
    entry = next(d for d in data["hardware"]["devices"] if d["name"] == "fm")
    entry.pop("orientations", None)
    entry.update(fm_keys)
    path = tmp_path / "iflm-fm-pose-rotation.yaml"
    path.write_text(yaml.safe_dump(data))
    microscope, _ = utils.setup_session(config_path=str(path))
    microscope.rotation_centre = CENTRE
    return microscope


def test_the_service_turns_x_and_y_into_the_fm_pose(tmp_path):
    microscope = _session(tmp_path, orientations=[{"name": "FM", "r": 177, "t": 20.3}])
    movement = microscope.stage_movement
    fib = movement.orientation("FIB")
    start = FibsemStagePosition(x=2.0e-3, y=-3.0e-3, z=fib.z, r=fib.r, t=fib.t)
    assert movement.stage_orientation(start) == "FIB"

    moved = movement.target_position(
        copy.deepcopy(start), "FM", target_device=BEAMS_STAGE_DEVICE
    )
    expected = rotate_about_centre(start, CENTRE, np.radians(3.0))
    assert moved.x == pytest.approx(expected.x, abs=1e-12)
    assert moved.y == pytest.approx(expected.y, abs=1e-12)
    assert np.degrees(moved.r) == pytest.approx(177.0)
    assert np.degrees(moved.t) == pytest.approx(20.3)

    back = movement.target_position(
        copy.deepcopy(moved), "FIB", target_device=BEAMS_STAGE_DEVICE
    )
    assert back.x == pytest.approx(start.x, abs=1e-12)
    assert back.y == pytest.approx(start.y, abs=1e-12)


def test_the_service_keeps_the_half_turn_between_sem_and_fib(tmp_path):
    microscope = _session(tmp_path, orientations=[{"name": "FM", "r": 177, "t": 20.3}])
    movement = microscope.stage_movement
    sem = movement.orientation("SEM")
    start = FibsemStagePosition(x=2.0e-3, y=-3.0e-3, z=sem.z, r=sem.r, t=sem.t)
    moved = movement.target_position(copy.deepcopy(start), "FIB")
    expected = compucentric_rotation(start, CENTRE)
    assert moved.x == pytest.approx(expected.x, abs=1e-12)
    assert moved.y == pytest.approx(expected.y, abs=1e-12)
