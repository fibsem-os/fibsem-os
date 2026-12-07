"""The dotted fiducial: an X of milled dots, the middle dot milled once."""

import math

import pytest

from fibsem.milling.patterning import get_patterns
from fibsem.milling.patterning.patterns import DottedFiducialPattern
from fibsem.structures.settings import FibsemCircleSettings, Point


def _centres(pattern):
    return sorted(
        (round(s.centre_x, 12), round(s.centre_y, 12)) for s in pattern.define()
    )


def _flat(points):
    """(x, y) pairs as one flat list: pytest.approx takes no nesting on every
    supported pytest."""
    return [v for point in points for v in point]


def test_three_dots_a_line_make_five_dots_in_an_x():
    pattern = DottedFiducialPattern(
        size=10e-6, dots=3, dot_radius=0.5e-6, depth=1e-6, point=Point(1e-6, 2e-6)
    )
    shapes = pattern.define()
    assert len(shapes) == 5
    assert all(isinstance(s, FibsemCircleSettings) for s in shapes)
    assert all(s.radius == 0.5e-6 and s.depth == 1e-6 for s in shapes)
    h = 5e-6 * math.cos(math.radians(45))
    expected = sorted(
        (round(1e-6 + dx, 12), round(2e-6 + dy, 12))
        for dx, dy in ((0, 0), (h, h), (-h, -h), (-h, h), (h, -h))
    )
    assert _flat(_centres(pattern)) == pytest.approx(_flat(expected))


def test_an_even_count_has_no_middle_dot():
    pattern = DottedFiducialPattern(dots=4)
    shapes = pattern.define()
    assert len(shapes) == 8
    assert all(math.hypot(s.centre_x, s.centre_y) > 1e-9 for s in shapes)


def test_no_rotation_gives_a_plus():
    pattern = DottedFiducialPattern(size=10e-6, dots=3, rotation=0.0)
    expected = sorted(
        [(0.0, 0.0), (5e-6, 0.0), (-5e-6, 0.0), (0.0, 5e-6), (0.0, -5e-6)]
    )
    assert _flat(_centres(pattern)) == pytest.approx(_flat(expected), abs=1e-12)


def test_it_is_offered_and_round_trips():
    assert get_patterns()["Dotted Fiducial"] is DottedFiducialPattern
    pattern = DottedFiducialPattern(size=8e-6, dots=5, rotation=30.0)
    again = DottedFiducialPattern.from_dict(pattern.to_dict())
    assert again == pattern
