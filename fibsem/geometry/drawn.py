"""Shapes a person draws on an image: rectangles, circles and lines.

Plain geometry, in metres with y up, and nothing about what a shape is for. A
milling pattern turns them into milled shapes; a region of interest or a site box
could use them the same way. The canvas tools that draw, select, move and resize
them work only through the functions here:

- :func:`from_drag` builds a shape from a press and a release, :func:`placed`
  one of a given size at a point.
- :func:`contains` says whether a point picks a shape.
- :func:`handles` and :func:`drag_handle` resize a shape from one of its parts.
- :func:`moved` shifts a shape, and :func:`size_text` describes its size.
"""

from __future__ import annotations

import dataclasses
import math
from abc import ABC
from dataclasses import dataclass
from typing import ClassVar, List, Optional, Tuple, TypeVar

from fibsem.codec import Tagged

# The smallest a drawn size may become, metres.
MIN_SIZE = 50e-9


class DrawnShape(Tagged, ABC):
    """A drawn shape, saved with a ``type`` key naming its kind."""

    KIND: ClassVar[str] = ""

    @classmethod
    def type_name(cls) -> str:
        return cls.KIND


@dataclass
class DrawnRectangle(DrawnShape):
    """An upright rectangle by its centre and size."""

    KIND: ClassVar[str] = "rectangle"

    x: float = 0.0
    y: float = 0.0
    width: float = 1.0e-6
    height: float = 1.0e-6


@dataclass
class DrawnCircle(DrawnShape):
    """A circle by its centre and radius."""

    KIND: ClassVar[str] = "circle"

    x: float = 0.0
    y: float = 0.0
    radius: float = 0.5e-6


@dataclass
class DrawnLine(DrawnShape):
    """A line from its start to its end."""

    KIND: ClassVar[str] = "line"

    x0: float = 0.0
    y0: float = 0.0
    x1: float = 1.0e-6
    y1: float = 0.0


KINDS = {cls.KIND: cls for cls in (DrawnRectangle, DrawnCircle, DrawnLine)}

S = TypeVar("S", DrawnRectangle, DrawnCircle, DrawnLine)


def kind_of(shape: DrawnShape) -> str:
    """The shape's kind, as :data:`KINDS` names it."""
    return shape.KIND


def from_drag(
    kind: str, x0: float, y0: float, x1: float, y1: float
) -> Optional[DrawnShape]:
    """The shape a drag from (x0, y0) to (x1, y1) draws: a rectangle corner to
    corner, a circle from its centre out, a line from start to end. None for a
    drag too short to draw anything."""
    if kind == "rectangle":
        w, h = abs(x1 - x0), abs(y1 - y0)
        if w < MIN_SIZE or h < MIN_SIZE:
            return None
        return DrawnRectangle((x0 + x1) / 2, (y0 + y1) / 2, w, h)
    if kind == "circle":
        r = math.hypot(x1 - x0, y1 - y0)
        return DrawnCircle(x0, y0, r) if r >= MIN_SIZE else None
    if kind == "line":
        if math.hypot(x1 - x0, y1 - y0) < MIN_SIZE:
            return None
        return DrawnLine(x0, y0, x1, y1)
    raise ValueError(f"no drawn shape kind {kind!r}")


def placed(kind: str, x: float, y: float, size: float) -> DrawnShape:
    """A *kind* shape centred on (x, y), *size* metres across: a rectangle
    *size* by half that, a circle *size* wide, a level line *size* long."""
    if kind == "rectangle":
        return DrawnRectangle(x, y, size, size / 2)
    if kind == "circle":
        return DrawnCircle(x, y, size / 2)
    if kind == "line":
        return DrawnLine(x - size / 2, y, x + size / 2, y)
    raise ValueError(f"no drawn shape kind {kind!r}")


def moved(shape: S, dx: float, dy: float) -> S:
    """A copy of *shape* shifted by (dx, dy)."""
    if isinstance(shape, DrawnLine):
        return dataclasses.replace(
            shape,
            x0=shape.x0 + dx,
            y0=shape.y0 + dy,
            x1=shape.x1 + dx,
            y1=shape.y1 + dy,
        )
    return dataclasses.replace(shape, x=shape.x + dx, y=shape.y + dy)


def _segment_distance(px: float, py: float, line: DrawnLine) -> float:
    dx, dy = line.x1 - line.x0, line.y1 - line.y0
    n = dx * dx + dy * dy
    t = 0.0 if n == 0 else ((px - line.x0) * dx + (py - line.y0) * dy) / n
    t = min(max(t, 0.0), 1.0)
    return math.hypot(px - (line.x0 + t * dx), py - (line.y0 + t * dy))


def contains(shape: DrawnShape, x: float, y: float, tolerance: float = 0.0) -> bool:
    """Whether (x, y) picks *shape*: inside a rectangle or circle, or within
    *tolerance* metres of a line (or of the edge of the others)."""
    if isinstance(shape, DrawnRectangle):
        return (
            abs(x - shape.x) <= shape.width / 2 + tolerance
            and abs(y - shape.y) <= shape.height / 2 + tolerance
        )
    if isinstance(shape, DrawnCircle):
        return math.hypot(x - shape.x, y - shape.y) <= shape.radius + tolerance
    if isinstance(shape, DrawnLine):
        return _segment_distance(x, y, shape) <= tolerance
    return False


def pick(
    shapes: List[DrawnShape], x: float, y: float, tolerance: float = 0.0
) -> Optional[int]:
    """The index of the top shape (the last drawn) that (x, y) picks, or None."""
    for i in range(len(shapes) - 1, -1, -1):
        if contains(shapes[i], x, y, tolerance):
            return i
    return None


def handles(shape: DrawnShape) -> List[Tuple[str, float, float]]:
    """The parts a drag resizes *shape* from, as (part, x, y): a rectangle's
    four edges, a circle's radius, a line's two ends."""
    if isinstance(shape, DrawnRectangle):
        hw, hh = shape.width / 2, shape.height / 2
        return [
            ("right", shape.x + hw, shape.y),
            ("left", shape.x - hw, shape.y),
            ("top", shape.x, shape.y + hh),
            ("bottom", shape.x, shape.y - hh),
        ]
    if isinstance(shape, DrawnCircle):
        return [("radius", shape.x + shape.radius, shape.y)]
    if isinstance(shape, DrawnLine):
        return [("start", shape.x0, shape.y0), ("end", shape.x1, shape.y1)]
    return []


def drag_handle(shape: S, part: str, x: float, y: float) -> S:
    """A copy of *shape* with its *part* dragged to (x, y). A rectangle's edge
    moves alone, its opposite edge staying put; a circle keeps its centre; a
    line's other end stays put. An unknown part changes nothing."""
    if isinstance(shape, DrawnRectangle):
        left, right = shape.x - shape.width / 2, shape.x + shape.width / 2
        bottom, top = shape.y - shape.height / 2, shape.y + shape.height / 2
        if part == "right":
            right = max(x, left + MIN_SIZE)
        elif part == "left":
            left = min(x, right - MIN_SIZE)
        elif part == "top":
            top = max(y, bottom + MIN_SIZE)
        elif part == "bottom":
            bottom = min(y, top - MIN_SIZE)
        else:
            return shape
        return DrawnRectangle(
            (left + right) / 2, (bottom + top) / 2, right - left, top - bottom
        )
    if isinstance(shape, DrawnCircle):
        if part != "radius":
            return shape
        r = max(math.hypot(x - shape.x, y - shape.y), MIN_SIZE)
        return dataclasses.replace(shape, radius=r)
    if isinstance(shape, DrawnLine):
        if part == "start":
            return dataclasses.replace(shape, x0=x, y0=y)
        if part == "end":
            return dataclasses.replace(shape, x1=x, y1=y)
    return shape


def _um(metres: float) -> str:
    return f"{metres * 1e6:.2f} µm"


def size_text(shape: DrawnShape) -> str:
    """The shape's size for a label: width × height, the radius, the length,
    in µm."""
    if isinstance(shape, DrawnRectangle):
        return f"{shape.width * 1e6:.2f} × {_um(shape.height)}"
    if isinstance(shape, DrawnCircle):
        return f"r {_um(shape.radius)}"
    if isinstance(shape, DrawnLine):
        return _um(math.hypot(shape.x1 - shape.x0, shape.y1 - shape.y0))
    return ""
