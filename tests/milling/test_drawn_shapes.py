"""Drawn shapes: the plain geometry, and the pattern that mills them to one depth."""

import pytest

from fibsem.geometry import drawn
from fibsem.geometry.drawn import DrawnCircle, DrawnLine, DrawnRectangle
from fibsem.milling.patterning import get_patterns
from fibsem.milling.patterning.base import BasePattern
from fibsem.milling.patterning.patterns import DrawnShapesPattern
from fibsem.structures.settings import (
    FibsemCircleSettings,
    FibsemLineSettings,
    FibsemRectangleSettings,
    Point,
)

UM = 1e-6


def test_a_drag_draws_each_kind():
    rect = drawn.from_drag("rectangle", 4 * UM, 1 * UM, 0.0, 3 * UM)
    assert (rect.x, rect.y, rect.width, rect.height) == pytest.approx(
        (2 * UM, 2 * UM, 4 * UM, 2 * UM)
    )
    circle = drawn.from_drag("circle", 1 * UM, 1 * UM, 4 * UM, 5 * UM)
    assert circle == DrawnCircle(1 * UM, 1 * UM, pytest.approx(5 * UM))
    line = drawn.from_drag("line", 0.0, 0.0, 3 * UM, 4 * UM)
    assert line == DrawnLine(0.0, 0.0, 3 * UM, 4 * UM)


def test_a_click_draws_nothing():
    for kind in drawn.KINDS:
        assert drawn.from_drag(kind, 1 * UM, 1 * UM, 1 * UM, 1 * UM) is None
    with pytest.raises(ValueError):
        drawn.from_drag("polygon", 0, 0, 1, 1)


def test_pick_finds_the_top_shape_and_lines_need_a_tolerance():
    shapes = [
        DrawnRectangle(0.0, 0.0, 4 * UM, 4 * UM),
        DrawnCircle(1 * UM, 0.0, 1 * UM),
        DrawnLine(-10 * UM, 10 * UM, 10 * UM, 10 * UM),
    ]
    assert drawn.pick(shapes, 1 * UM, 0.0) == 1
    assert drawn.pick(shapes, -1.5 * UM, 0.0) == 0
    assert drawn.pick(shapes, 0.0, 10.2 * UM) is None
    assert drawn.pick(shapes, 0.0, 10.2 * UM, tolerance=0.5 * UM) == 2
    assert drawn.pick(shapes, 20 * UM, 20 * UM) is None


def test_a_rectangle_edge_moves_alone():
    rect = DrawnRectangle(0.0, 0.0, 4 * UM, 2 * UM)
    assert [h[0] for h in drawn.handles(rect)] == ["right", "left", "top", "bottom"]
    wider = drawn.drag_handle(rect, "right", 4 * UM, 0.0)
    assert wider == DrawnRectangle(1 * UM, 0.0, 6 * UM, 2 * UM)
    # an edge never passes the one opposite
    flat = drawn.drag_handle(rect, "top", 0.0, -5 * UM)
    assert flat.height == pytest.approx(drawn.MIN_SIZE)
    assert flat.y - flat.height / 2 == pytest.approx(-1 * UM)


def test_a_circle_keeps_its_centre_and_a_line_its_other_end():
    circle = drawn.drag_handle(
        DrawnCircle(1 * UM, 1 * UM, 1 * UM), "radius", 1 * UM, 4 * UM
    )
    assert (circle.x, circle.y, circle.radius) == (
        1 * UM,
        1 * UM,
        pytest.approx(3 * UM),
    )
    line = DrawnLine(0.0, 0.0, 1 * UM, 0.0)
    assert drawn.drag_handle(line, "end", 2 * UM, 2 * UM) == DrawnLine(
        0.0, 0.0, 2 * UM, 2 * UM
    )
    assert drawn.drag_handle(line, "start", -1 * UM, 0.0) == DrawnLine(
        -1 * UM, 0.0, 1 * UM, 0.0
    )
    assert drawn.drag_handle(line, "radius", 5 * UM, 5 * UM) == line


def test_moved_and_size_text():
    line = drawn.moved(DrawnLine(0.0, 0.0, 3 * UM, 4 * UM), 1 * UM, 1 * UM)
    assert line == DrawnLine(1 * UM, 1 * UM, 4 * UM, 5 * UM)
    assert drawn.size_text(line) == "5.00 µm"
    assert (
        drawn.size_text(DrawnRectangle(width=4 * UM, height=2 * UM))
        == "4.00 µm × 2.00 µm"
    )
    assert drawn.size_text(DrawnCircle(radius=1.5 * UM)) == "r 1.50 µm"


def test_the_pattern_mills_each_shape_at_the_point_plus_its_offset():
    pattern = DrawnShapesPattern(
        drawn=[
            DrawnRectangle(1 * UM, 0.0, 4 * UM, 2 * UM),
            DrawnCircle(0.0, 2 * UM, 1 * UM),
            DrawnLine(0.0, 0.0, 3 * UM, 0.0),
        ],
        depth=2 * UM,
        point=Point(10 * UM, -5 * UM),
    )
    rect, circle, line = pattern.define()
    assert isinstance(rect, FibsemRectangleSettings)
    assert (rect.centre_x, rect.centre_y, rect.width, rect.height) == pytest.approx(
        (11 * UM, -5 * UM, 4 * UM, 2 * UM)
    )
    assert isinstance(circle, FibsemCircleSettings)
    assert (circle.centre_x, circle.centre_y, circle.radius) == pytest.approx(
        (10 * UM, -3 * UM, 1 * UM)
    )
    assert isinstance(line, FibsemLineSettings)
    assert (line.start_x, line.start_y, line.end_x, line.end_y) == pytest.approx(
        (10 * UM, -5 * UM, 13 * UM, -5 * UM)
    )
    assert all(s.depth == 2 * UM for s in (rect, circle, line))


def test_it_is_offered_and_round_trips_through_a_protocol():
    assert get_patterns()["Drawn Shapes"] is DrawnShapesPattern
    pattern = DrawnShapesPattern(
        drawn=[
            DrawnCircle(1 * UM, 2 * UM, 3 * UM),
            DrawnLine(0.0, 0.0, 1 * UM, 1 * UM),
        ],
        depth=0.5 * UM,
    )
    saved = pattern.to_dict()
    assert [s["type"] for s in saved["drawn"]] == ["circle", "line"]
    again = BasePattern.from_dict(saved)
    assert again == pattern
