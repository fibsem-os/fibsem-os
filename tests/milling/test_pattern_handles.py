"""Edge handles: where a drag resizes a pattern from, and what it changes."""

import math

import pytest

from fibsem.milling.patterning import handles as h
from fibsem.milling.patterning.patterns import (
    CirclePattern,
    FiducialPattern,
    LinePattern,
    MicroExpansionPattern,
    RectanglePattern,
    TrenchPattern,
)
from fibsem.milling.patterning.utils import shape_contains
from fibsem.structures.settings import Point

UM = 1e-6


def _on_an_edge(pattern, handle) -> bool:
    """A step either way along the handle's direction: one on the pattern, one
    off it. (An inner trench edge's direction points into the trench, the way
    that widens the lamella.)"""
    step = 0.05 * UM
    shapes = pattern.define()
    on = [
        any(
            shape_contains(
                s,
                handle.x + sign * handle.ux * step,
                handle.y + sign * handle.uy * step,
            )
            for s in shapes
        )
        for sign in (-1, 1)
    ]
    return on[0] != on[1]


@pytest.mark.parametrize(
    "pattern",
    [
        RectanglePattern(width=10 * UM, height=4 * UM, point=Point(2 * UM, 1 * UM)),
        RectanglePattern(width=10 * UM, height=4 * UM, rotation=30.0),
        TrenchPattern(width=12 * UM, spacing=2 * UM, point=Point(0, 3 * UM)),
        CirclePattern(radius=3 * UM, point=Point(-1 * UM, 0)),
        MicroExpansionPattern(width=1 * UM, distance=8 * UM, point=Point(1 * UM, 0)),
    ],
    ids=["rectangle", "rotated-rectangle", "trench", "circle", "microexpansion"],
)
def test_every_handle_sits_on_an_edge(pattern):
    found = h.handles(pattern)
    assert found
    for handle in found:
        assert math.hypot(handle.ux, handle.uy) == pytest.approx(1.0)
        assert _on_an_edge(pattern, handle), handle.part


def test_a_fiducial_handle_is_at_the_end_of_an_arm():
    f = FiducialPattern(height=10 * UM, rotation=45.0)
    (handle,) = h.handles(f)
    assert math.hypot(handle.x, handle.y) == pytest.approx(5 * UM)
    h.resize(f, "size", 1 * UM)
    assert f.height == pytest.approx(12 * UM)


def test_a_rectangle_resizes_evenly():
    r = RectanglePattern(width=10 * UM, height=4 * UM)
    h.resize(r, "right", 1 * UM)
    assert (r.width, r.point.x) == pytest.approx((12 * UM, 0.0))
    h.resize(r, "left", 1 * UM)
    assert (r.width, r.point.x) == pytest.approx((14 * UM, 0.0))
    h.resize(r, "top", -1 * UM)
    assert r.height == pytest.approx(2 * UM)


def test_a_size_never_goes_below_the_smallest():
    r = RectanglePattern(width=1 * UM)
    h.resize(r, "right", -5 * UM)
    assert r.width == h.MIN_SIZE


def test_a_trench_inner_edge_changes_the_lamella_and_keeps_the_outer_edges():
    t = TrenchPattern(
        width=10 * UM,
        spacing=2 * UM,
        upper_trench_height=5 * UM,
        lower_trench_height=5 * UM,
    )

    def outer(t):
        return (
            t.point.y + t.spacing / 2 + t.upper_trench_height,
            t.point.y - t.spacing / 2 - t.lower_trench_height,
        )

    before = outer(t)
    h.resize(t, "spacing_top", 0.5 * UM)
    assert t.spacing == pytest.approx(3 * UM)
    assert outer(t) == pytest.approx(before)
    assert t.point.y == pytest.approx(0.0)

    h.resize(t, "spacing_bottom", 0.5 * UM)
    assert t.spacing == pytest.approx(4 * UM)
    assert outer(t) == pytest.approx(before)
    assert t.point.y == pytest.approx(0.0)


def test_a_trench_outer_edge_changes_only_its_trench():
    t = TrenchPattern(upper_trench_height=5 * UM, lower_trench_height=5 * UM)
    h.resize(t, "top", 2 * UM)
    assert (t.upper_trench_height, t.lower_trench_height) == pytest.approx(
        (7 * UM, 5 * UM)
    )


def test_a_pattern_without_handles_is_left_alone():
    line = LinePattern()
    assert h.handles(line) == []
    assert h.resize(line, "right", 1 * UM) is False
    assert h.shared_sizes(line, "right") == ()


def test_the_sizes_others_follow():
    assert h.shared_sizes(TrenchPattern(), "left") == ("width",)
    assert h.shared_sizes(TrenchPattern(), "spacing_top") == ("spacing",)
    assert h.shared_sizes(RectanglePattern(), "top") == ()


def test_microexpansion_joints_move_apart_evenly():
    m = MicroExpansionPattern(width=1 * UM, distance=8 * UM)
    assert h.resize(m, "right", 2 * UM)
    assert (m.distance, m.point.x) == pytest.approx((10 * UM, 0.0))
    h.resize(m, "left", -50 * UM)  # never onto each other
    assert m.distance > m.width / 2


def test_a_microexpansion_joint_widens_about_its_own_centre():
    m = MicroExpansionPattern(width=1 * UM, distance=8 * UM)
    assert h.resize(m, "joint_width", 0.5 * UM)  # inner side, toward the centre
    assert (m.width, m.distance) == pytest.approx((2 * UM, 8 * UM))
    h.resize(m, "joint_width", 50 * UM)  # never past the centre
    assert m.width < 2 * m.distance


def test_microexpansion_height_grows_evenly():
    m = MicroExpansionPattern(height=10 * UM)
    h.resize(m, "top", 1 * UM)
    assert m.height == pytest.approx(12 * UM)
