"""Stage moves while the stage is parked at an offset fluorescence microscope.

On an offset mount the objective is inserted over the sample at the FM, 48.8 mm
from the beams, and the stage rotates about a centre back at the beams. A move
that leaves the FM, or rotates there, with the objective in would drag the
sample under it across the chamber. So through the movement service:
``move_to_device``, the safe move and saved positions retract first; any other
move off the FM, and any rotation there, is refused before anything moves, and
the refusal names the way out. Moves that stay at the FM, a tilt, and the raw
``stage.move_*`` calls are left alone; so is a compustage, whose FM is a flip,
and a system with no FM.

Every case starts at the FM with the objective inserted (on the offset
simulator: FM at r = 180, MILLING at r = 0) and records each stage move the
service makes, with where it went and whether the objective was in.
"""

import os

import numpy as np
import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.structures.settings import BeamType, FibsemStagePosition
from fibsem.structures.system import InsertableDeviceState

IFLM_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
ARCTIS_CONFIG = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")
INSERTED = InsertableDeviceState.INSERTED


@pytest.fixture
def at_the_fm():
    """An offset system at the FM with the objective in, and a log of its moves:
    (device before, device after, objective state) for each stage move."""
    microscope, _ = utils.setup_session(config_path=IFLM_CONFIG)
    movement = microscope.stage_movement
    movement.move_to_orientation("FIB")
    movement.move_to_device("FM")
    assert movement.current_device() == "FM"
    assert microscope.fm.objective.state is INSERTED

    moves = []
    stage = microscope.stage
    for name in ("move_absolute", "move_relative"):
        original = getattr(stage, name)

        def spy(position, _original=original):
            before, state = movement.current_device(), microscope.fm.objective.state
            result = _original(position)
            moves.append((before, movement.current_device(), state))
            return result

        setattr(stage, name, spy)
    return microscope, moves


def _milling(m):
    return m.stage_movement.orientation("MILLING")


REFUSALS = {
    "absolute-to-the-beams": (
        lambda m: m.stage_movement.move_absolute(FibsemStagePosition(x=0.0)),
        "Retract the objective, or use move_to_device",
    ),
    "relative-off-the-fm": (
        lambda m: m.stage_movement.move_relative(FibsemStagePosition(x=-48.8e-3)),
        "Retract the objective, or use move_to_device",
    ),
    "absolute-rotation": (
        lambda m: m.stage_movement.move_absolute(FibsemStagePosition(r=0.0)),
        "Retract the objective, or use move_to_device",
    ),
    "stable-move-off-the-fm": (
        lambda m: m.stage_movement.stable_move(
            dx=48.8e-3, dy=0.0, beam_type=BeamType.ELECTRON
        ),
        "Retract the objective, or use move_to_device",
    ),
    # A half turn from where the FM sits: the pose FM-MILLING wants.
    "re-pose-to-milling": (
        lambda m: m.stage_movement.move_to_orientation("MILLING"),
        r"Cannot rotate the stage while it is at the.*move_to_device\('FIBSEM'\)",
    ),
    "re-pose-to-sem": (
        lambda m: m.stage_movement.move_to_orientation("SEM"),
        "Cannot rotate the stage",
    ),
    # The guard sits under every caller, not only the named one.
    "safe-move-to-milling": (
        lambda m: m.stage_movement.safe_absolute_stage_movement(_milling(m)),
        "Cannot rotate the stage",
    ),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_a_move_off_the_fm_or_a_rotation_there_is_refused_before_anything_moves(
    at_the_fm, name
):
    microscope, moves = at_the_fm
    move, says = REFUSALS[name]
    before = microscope.stage.position.get_value()

    with pytest.raises(ValueError, match=says):
        move(microscope)

    assert moves == []
    after = microscope.stage.position.get_value()
    assert after.x == pytest.approx(before.x)
    assert np.isclose(after.r, before.r) and np.isclose(after.t, before.t)


def _tilt(m, degrees):
    position = m.stage.position.get_value()
    position.t += np.radians(degrees)
    m.stage_movement.safe_absolute_stage_movement(position)


STAYS = {
    "small-moves": lambda m: (
        m.stage_movement.move_relative(FibsemStagePosition(x=0.5e-3)),
        m.stage_movement.move_absolute(FibsemStagePosition(y=0.5e-3)),
        m.stage_movement.stable_move(dx=10e-6, dy=10e-6, beam_type=BeamType.ELECTRON),
        m.stage_movement.vertical_move(dy=5e-6, beam_type=BeamType.ION),
        m.stage_movement.fm_stable_move(dx=10e-6, dy=10e-6),
    ),
    # A real stage never sits at exactly 180.000: the pose it is in is no rotation.
    "the-pose-it-is-in": lambda m: m.stage_movement.move_to_orientation("FIB"),
    # A tilt pivots about the sample; where the objective limits tilt, the
    # microscope refuses it itself.
    "a-tilt": lambda m: _tilt(m, 3),
}


@pytest.mark.parametrize("name", STAYS)
def test_moves_that_stay_at_the_fm_pass(at_the_fm, name):
    microscope, _ = at_the_fm

    STAYS[name](microscope)

    assert microscope.stage_movement.current_device() == "FM"
    assert microscope.fm.objective.state is INSERTED


def _to_the_beams_and_back(m):
    m.stage_movement.move_to_device("FIBSEM")
    m.stage_movement.move_to_orientation("MILLING")  # the refusal's way out
    assert m.stage_movement.stage_orientation() == "MILLING"
    m.stage_movement.move_to_orientation("SEM")
    m.stage_movement.move_to_device("FM")
    assert m.fm.objective.state is INSERTED


def _saved_position_at_the_beams(m):
    movement = m.stage_movement
    beams = movement.target_position(
        m.stage.position.get_value(), target_device="FIBSEM"
    )
    movement.save_position("at the beams", beams)
    movement.move_to_saved_position("at the beams")


def _safe_move_to_the_beams(m):
    movement = m.stage_movement
    beams = movement.target_position(
        m.stage.position.get_value(), target_device="FIBSEM"
    )
    movement.safe_absolute_stage_movement(beams)


def _milling_angle(m):
    try:
        m.stage_movement.move_to_milling_angle(15)
    except ValueError:
        pass


def _insert_at_a_tilt(m):
    m.stage_movement.insert_objective(tilt=m.stage.position.get_value().t + 0.02)
    assert m.fm.objective.state is INSERTED


RETRACTING = {
    "to-the-beams-and-back": (_to_the_beams_and_back, "FM"),
    "a-saved-position-at-the-beams": (_saved_position_at_the_beams, "FIBSEM"),
    "the-safe-move-to-the-beams": (_safe_move_to_the_beams, "FIBSEM"),
    "a-milling-angle": (_milling_angle, None),
    "inserting-at-a-tilt": (_insert_at_a_tilt, "FM"),
}


@pytest.mark.parametrize("name", RETRACTING)
def test_the_routes_off_the_fm_take_the_objective_out_first(at_the_fm, name):
    microscope, moves = at_the_fm
    route, ends_at = RETRACTING[name]

    route(microscope)

    if ends_at is not None:
        assert microscope.stage_movement.current_device() == ends_at
    for before, after, state in moves:
        if state is INSERTED:
            assert before == after == "FM", "never moved off with the objective in"
    if name == "inserting-at-a-tilt":
        assert all(state is not INSERTED for _, _, state in moves)


def test_the_raw_move_is_left_alone(at_the_fm):
    microscope, _ = at_the_fm

    microscope.stage.move_relative(FibsemStagePosition(x=-48.8e-3))

    assert microscope.stage_movement.current_device() == "FIBSEM"


def test_re_posing_at_the_beams_is_untouched():
    microscope, _ = utils.setup_session(config_path=IFLM_CONFIG)

    for orientation in ("SEM", "FIB", "MILLING", "SEM"):
        microscope.stage_movement.move_to_orientation(orientation)
        assert microscope.stage_movement.stage_orientation() == orientation
    assert microscope.stage_movement.current_device() == "FIBSEM"


def test_a_compustage_is_not_affected():
    """Its objective is under the grid: it reaches the FM by flipping, so it is
    never parked at the FM, and it has no rotation axis to swing about."""
    microscope, _ = utils.setup_session(config_path=ARCTIS_CONFIG)
    movement = microscope.stage_movement

    movement.move_to_device("FM")
    movement.move_relative(FibsemStagePosition(x=0.5e-3))
    movement.move_to_orientation("SEM")

    assert movement.stage_orientation() == "SEM"


def test_a_system_with_no_fluorescence_microscope_is_not_affected():
    """Nothing to guard, and nowhere to be parked: the default FM shares the
    beams' origin, so 48.8 mm along x is still the beams."""
    microscope, _ = utils.setup_session(config_path=cfg.MICROSCOPE_CONFIGURATION_PATH)
    assert microscope.fm is None
    microscope.stage_movement.move_to_orientation("FIB")
    microscope.stage.move_relative(
        FibsemStagePosition(x=48.8e-3, y=0.0, z=0.0, r=0.0, t=0.0)
    )

    assert microscope.stage_movement.current_device() == "FIBSEM"
    microscope.stage_movement.move_to_orientation("MILLING")
    assert microscope.stage_movement.stage_orientation() == "MILLING"
