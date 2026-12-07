"""Edge handles: where a drag resizes a pattern from, and what it changes."""

import math

import pytest

from fibsem.milling.patterning import handles as h
from fibsem.milling.patterning.patterns import (
    CirclePattern,
    DottedFiducialPattern,
    FiducialPattern,
    HorseshoePattern,
    HorseshoePatternVertical,
    LinePattern,
    MicroExpansionPattern,
    RectanglePattern,
    SerialSectionPattern,
    TrenchPattern,
    UndercutPattern,
    WaffleNotchPattern,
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


# ── the liftout patterns, the notch and the dotted fiducial ────────────────


@pytest.mark.parametrize(
    "pattern",
    [
        HorseshoePattern(point=Point(1 * UM, 2 * UM)),
        HorseshoePattern(inverted=True),
        HorseshoePatternVertical(point=Point(-1 * UM, 0)),
        HorseshoePatternVertical(inverted=True),
        HorseshoePattern(closing_trench_width=4 * UM),
        HorseshoePattern(closing_trench_width=4 * UM, inverted=True),
        HorseshoePatternVertical(closing_trench_height=4 * UM),
        HorseshoePatternVertical(closing_trench_height=4 * UM, inverted=True),
        UndercutPattern(point=Point(0, 1 * UM)),
        WaffleNotchPattern(point=Point(1 * UM, 0)),
        WaffleNotchPattern(inverted=True),
    ],
    ids=[
        "horseshoe",
        "horseshoe-inverted",
        "horseshoe-vertical",
        "horseshoe-vertical-inverted",
        "horseshoe-closed",
        "horseshoe-closed-inverted",
        "horseshoe-vertical-closed",
        "horseshoe-vertical-closed-inverted",
        "undercut",
        "notch",
        "notch-inverted",
    ],
)
def test_every_liftout_handle_sits_on_an_edge(pattern):
    found = h.handles(pattern)
    assert found
    for handle in found:
        assert math.hypot(handle.ux, handle.uy) == pytest.approx(1.0)
        assert _on_an_edge(pattern, handle), handle.part
        assert h.shared_sizes(pattern, handle.part), handle.part


@pytest.mark.parametrize("inverted", [False, True])
def test_a_horseshoe_side_trench_widens_outward(inverted):
    p = HorseshoePattern(side_width=2 * UM, inverted=inverted)
    side = h.handle(p, "side")
    assert side.ux == (-1.0 if inverted else 1.0)
    assert h.resize(p, "side", 1 * UM)
    assert p.side_width == pytest.approx(3 * UM)
    spacing = p.spacing
    assert h.resize(p, "spacing_top", 0.5 * UM)  # the trenches as a trench's
    assert p.spacing == pytest.approx(spacing + 1 * UM)


def test_a_vertical_horseshoe_inner_edge_keeps_the_outer_edges():
    p = HorseshoePatternVertical(width=6 * UM, side_trench_width=2 * UM)
    outer = h.handle(p, "right").x
    assert h.resize(p, "spacing_right", 0.5 * UM)
    assert (p.width, p.side_trench_width) == pytest.approx((7 * UM, 1.5 * UM))
    assert h.handle(p, "right").x == pytest.approx(outer)
    assert h.resize(p, "spacing_right", 10 * UM)  # never past the trench
    assert p.side_trench_width == pytest.approx(h.MIN_SIZE)
    assert h.handle(p, "right").x == pytest.approx(outer)


def test_a_vertical_horseshoe_cross_trench_follows_inverted():
    p = HorseshoePatternVertical(top_trench_height=1 * UM, inverted=True)
    top = h.handle(p, "top")
    assert top.uy == -1.0 and top.y < p.point.y
    assert h.resize(p, "top", 1 * UM)
    assert p.top_trench_height == pytest.approx(2 * UM)


def test_an_undercut_side_cut_grows_down_and_its_top_stays():
    p = UndercutPattern(rhs_height=8 * UM, trench_width=1 * UM)
    assert h.resize(p, "bottom", 2 * UM)
    assert p.rhs_height == pytest.approx(10 * UM)
    assert h.resize(p, "top", 0.5 * UM)
    assert p.trench_width == pytest.approx(2 * UM)
    assert h.resize(p, "left", 1 * UM)
    assert p.width == pytest.approx(UndercutPattern().width + 2 * UM)


def test_a_notch_handles_set_its_sizes():
    p = WaffleNotchPattern(vheight=2 * UM, hheight=0.5 * UM, distance=2 * UM)
    assert h.resize(p, "top", 1 * UM)
    assert p.vheight == pytest.approx(3 * UM)
    assert h.resize(p, "bottom", -10 * UM)  # never shorter than the cross bars
    assert p.vheight == pytest.approx(0.5 * UM + h.MIN_SIZE)
    assert h.resize(p, "distance", 1 * UM)
    assert p.distance == pytest.approx(4 * UM)
    hwidth = p.hwidth
    assert h.resize(p, "reach", 1 * UM)
    assert p.hwidth == pytest.approx(hwidth + 1 * UM)
    p = WaffleNotchPattern(vwidth=0.5 * UM, hheight=0.5 * UM, vheight=2 * UM)
    assert h.resize(p, "vwidth", 0.25 * UM)
    assert p.vwidth == pytest.approx(1 * UM)
    assert h.resize(p, "hheight", 0.25 * UM)
    assert p.hheight == pytest.approx(1 * UM)
    assert h.resize(p, "hheight", 10 * UM)  # never taller than the outer bars
    assert p.hheight == pytest.approx(p.vheight - h.MIN_SIZE)
    assert h.size_name(p, "vheight") == "Vertical Height"


@pytest.mark.parametrize("inverted", [False, True])
def test_a_serial_section_handles_sit_on_its_lines(inverted):
    p = SerialSectionPattern(inverted=inverted, use_side_patterns=True)
    lines = p.define()
    for handle in h.handles(p):
        assert any(shape_contains(s, handle.x, handle.y, 1e-12) for s in lines), (
            handle.part
        )
    assert {x.part for x in h.handles(p)} == {
        "right",
        "left",
        "thickness",
        "side_width",
        "side_height",
    }
    p.use_side_patterns = False
    assert {x.part for x in h.handles(p)} == {"right", "left", "thickness"}


def test_a_serial_section_handles_set_its_sizes():
    p = SerialSectionPattern(
        section_thickness=4 * UM, section_width=10 * UM, use_side_patterns=True
    )
    assert h.resize(p, "right", 1 * UM)
    assert p.section_width == pytest.approx(12 * UM)
    assert h.resize(p, "thickness", 1 * UM)
    assert p.section_thickness == pytest.approx(5 * UM)
    side_width, side_height = p.side_width, p.side_height
    assert h.resize(p, "side_width", 1 * UM)
    assert h.resize(p, "side_height", 1 * UM)
    assert (p.side_width, p.side_height) == pytest.approx(
        (side_width + 2 * UM, side_height + 1 * UM)
    )


def test_a_dotted_fiducial_handle_is_its_last_dot():
    p = DottedFiducialPattern(size=10 * UM, rotation=45.0, point=Point(1 * UM, 0))
    (handle,) = h.handles(p)
    dots = [(s.centre_x, s.centre_y) for s in p.define()]
    assert any((x, y) == pytest.approx((handle.x, handle.y)) for x, y in dots)
    assert h.resize(p, "size", 1 * UM)
    assert p.size == pytest.approx(12 * UM)
    assert h.shared_sizes(p, "size") == ("size",)


@pytest.mark.parametrize("inverted", [False, True])
def test_a_closing_trench_sits_flush_across_the_open_end(inverted):
    p = HorseshoePattern(closing_trench_width=4 * UM, inverted=inverted)
    upper, _, side, closing = p.define()
    open_end = upper.centre_x + (upper.width / 2 if inverted else -upper.width / 2)
    inner = closing.centre_x + (-closing.width / 2 if inverted else closing.width / 2)
    assert inner == pytest.approx(open_end)
    assert closing.height == pytest.approx(30 * UM)
    assert h.resize(p, "closing", 1 * UM)
    assert p.closing_trench_width == pytest.approx(5 * UM)
    v = HorseshoePatternVertical(closing_trench_height=4 * UM, inverted=inverted)
    top, left, _, closing = v.define()
    end = left.centre_y + (left.height / 2 if inverted else -left.height / 2)
    inner = closing.centre_y + (-closing.height / 2 if inverted else closing.height / 2)
    assert inner == pytest.approx(end)
    assert (top.centre_y > 0) != inverted and (closing.centre_y < 0) != inverted
    assert h.resize(v, "closing_width", 1 * UM)
    assert v.closing_trench_width == pytest.approx(32 * UM)


def test_a_horseshoe_end_is_open_by_default():
    assert len(HorseshoePattern().define()) == 3
    assert len(HorseshoePatternVertical().define()) == 3
    assert h.handle(HorseshoePatternVertical(), "closing") is None
