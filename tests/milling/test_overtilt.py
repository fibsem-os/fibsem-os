"""Overtilt trench milling: each side of the lamella milled in one step, the far
trench steeper, read off the instrument rather than assumed."""

from copy import deepcopy

import numpy as np
import pytest

from fibsem import utils
from fibsem.milling import FibsemMillingStage
from fibsem.milling.patterning.patterns import TrenchPattern
from fibsem.milling.strategy.overtilt import (
    DOWN,
    UP,
    OvertiltTrenchMillingStrategy,
    far_side,
    side_tilts,
    trench_sides,
)
from fibsem.structures.settings import BeamType


def _stage(fillet: float = 0.0) -> FibsemMillingStage:
    stage = FibsemMillingStage(
        name="ot",
        pattern=TrenchPattern(
            width=10e-6,
            depth=1e-6,
            spacing=2e-6,
            upper_trench_height=5e-6,
            lower_trench_height=5e-6,
            fillet=fillet,
        ),
    )
    stage.strategy = OvertiltTrenchMillingStrategy()
    return stage


@pytest.fixture
def microscope():
    microscope, _ = utils.setup_session(manufacturer="Demo")
    return microscope


@pytest.fixture
def no_alignment(monkeypatch):
    """Both alignments as no-ops that record their reference image."""
    references = []

    def fake(*args, **kwargs):
        references.append(kwargs.get("ref_image"))

    monkeypatch.setattr(
        "fibsem.milling.strategy.overtilt.alignment.multi_step_alignment_v2", fake
    )
    monkeypatch.setattr("fibsem.alignment.multi_step_alignment_v2", fake)
    return references


def test_fillets_go_with_their_trench():
    sides = trench_sides(_stage(fillet=1e-6))
    assert len(sides[UP]) == len(sides[DOWN]) > 1
    assert all(p.centre_y > 0 for p in sides[UP])
    assert all(p.centre_y < 0 for p in sides[DOWN])


def test_each_side_mills_in_one_step_at_its_own_tilt(microscope, no_alignment):
    stage = _stage(fillet=1e-6)
    t0 = microscope.stage.position.get_value().t
    drawn = []
    real_draw = microscope.milling.draw

    def draw(patterns, *args, **kwargs):
        drawn.append((len(patterns), microscope.stage.position.get_value().t - t0))
        return real_draw(patterns, *args, **kwargs)

    microscope.milling.draw = draw

    result = stage.get_strategy().run(microscope, stage)

    sides = trench_sides(stage)
    assert [n for n, _ in drawn] == [len(sides[UP]), len(sides[DOWN])]
    (_, up_tilt), (_, down_tilt) = drawn
    assert up_tilt == pytest.approx(-down_tilt)
    assert abs(up_tilt) == pytest.approx(np.deg2rad(1.0))
    assert microscope.stage.position.get_value().t == pytest.approx(t0)
    assert result.facts["Sides milled"] == "up, down"


def test_every_alignment_uses_the_reference_taken_before_the_tilt(
    microscope, no_alignment
):
    stage = _stage()
    stage.get_strategy().run(microscope, stage)

    assert no_alignment, "the strategy aligned nothing"
    assert all(ref is no_alignment[0] for ref in no_alignment)
    assert no_alignment[0] is not None
    # Lent to the stage for the run only.
    assert stage.reference_image is None
    assert stage.alignment.enabled is True


def test_the_far_trench_is_milled_steeper(microscope):
    position = microscope.stage.position.get_value()
    far = far_side(microscope, position)
    tilts = side_tilts(microscope, position, 1.0, far)

    tilted = deepcopy(position)
    tilted.t = position.t + tilts[far]
    steeper = microscope.stage_movement.current_milling_angle(tilted)
    assert steeper > microscope.stage_movement.current_milling_angle(position)


def test_a_scan_rotation_of_180_swaps_the_far_trench(microscope):
    position = microscope.stage.position.get_value()
    beam = microscope.beams[BeamType.ION]
    rotation = beam.scan_rotation.value

    first = far_side(microscope, position)
    beam.scan_rotation.set_value((rotation + np.pi) % (2 * np.pi))
    try:
        assert far_side(microscope, position) != first
    finally:
        beam.scan_rotation.set_value(rotation)


def test_a_reversed_tilt_convention_reverses_the_tilts(microscope, monkeypatch):
    position = microscope.stage.position.get_value()
    far = far_side(microscope, position)
    before = side_tilts(microscope, position, 1.0, far)

    angle = microscope.stage_movement.current_milling_angle
    monkeypatch.setattr(
        microscope.stage_movement, "current_milling_angle", lambda p=None: -angle(p)
    )
    after = side_tilts(microscope, position, 1.0, far)

    assert after[UP] == pytest.approx(-before[UP])
    assert after[DOWN] == pytest.approx(-before[DOWN])
