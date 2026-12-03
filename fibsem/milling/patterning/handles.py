"""Edge handles: the places on a pattern a drag resizes it from.

A handle is a point on one of the pattern's edges and the direction that edge
moves outward, in metres (y up). Dragging a handle a distance along that
direction changes the pattern's size through :func:`resize`. Patterns without
handles here are only moved, never resized, by a drag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Type

from fibsem.milling.patterning.base import BasePattern
from fibsem.milling.patterning.patterns import (
    CirclePattern,
    FiducialPattern,
    RectanglePattern,
    TrenchPattern,
)
from fibsem.structures.settings import Point

# The smallest a dragged size may become, metres.
MIN_SIZE = 50e-9


@dataclass(frozen=True)
class Handle:
    part: str  # which edge: "right", "top", "spacing_top", ...
    x: float
    y: float
    ux: float  # the edge's outward direction, a unit vector
    uy: float


def _rotated(theta: float, lx: float, ly: float) -> Tuple[float, float]:
    """A local (x, y) offset turned by *theta* radians, counter-clockwise."""
    c, s = math.cos(theta), math.sin(theta)
    return lx * c - ly * s, lx * s + ly * c


def _rectangle_handles(p: RectanglePattern) -> List[Handle]:
    theta = math.radians(p.rotation)
    handles = []
    for part, lx, ly in (
        ("right", p.width / 2, 0.0),
        ("left", -p.width / 2, 0.0),
        ("top", 0.0, p.height / 2),
        ("bottom", 0.0, -p.height / 2),
    ):
        ox, oy = _rotated(theta, lx, ly)
        n = math.hypot(lx, ly) or 1.0
        handles.append(
            Handle(part, p.point.x + ox, p.point.y + oy, ox / n or 0.0, oy / n or 0.0)
        )
    return handles


def _shift_point(p: BasePattern, handle: Handle, distance: float) -> None:
    p.point = Point(p.point.x + handle.ux * distance, p.point.y + handle.uy * distance)


def _rectangle_resize(
    p: RectanglePattern, handle: Handle, distance: float, symmetric: bool
) -> None:
    attr = "width" if handle.part in ("right", "left") else "height"
    old = getattr(p, attr)
    grow = 2 * distance if symmetric else distance
    new = max(old + grow, MIN_SIZE)
    setattr(p, attr, new)
    if not symmetric:
        _shift_point(p, handle, (new - old) / 2)


def _trench_handles(p: TrenchPattern) -> List[Handle]:
    x, y, half = p.point.x, p.point.y, p.spacing / 2
    side = y + half + p.upper_trench_height / 2  # on the upper trench's sides
    return [
        Handle("right", x + p.width / 2, side, 1.0, 0.0),
        Handle("left", x - p.width / 2, side, -1.0, 0.0),
        Handle("top", x, y + half + p.upper_trench_height, 0.0, 1.0),
        Handle("bottom", x, y - half - p.lower_trench_height, 0.0, -1.0),
        Handle("spacing_top", x, y + half, 0.0, 1.0),
        Handle("spacing_bottom", x, y - half, 0.0, -1.0),
    ]


def _trench_resize(
    p: TrenchPattern, handle: Handle, distance: float, symmetric: bool
) -> None:
    part = handle.part
    if part in ("right", "left"):
        old = p.width
        p.width = max(old + (2 * distance if symmetric else distance), MIN_SIZE)
        if not symmetric:
            _shift_point(p, handle, (p.width - old) / 2)
        return
    if part == "top":
        p.upper_trench_height = max(p.upper_trench_height + distance, MIN_SIZE)
        return
    if part == "bottom":
        p.lower_trench_height = max(p.lower_trench_height + distance, MIN_SIZE)
        return
    # An inner edge: the lamella between the trenches grows into the trench,
    # whose outer edge stays where it is; both inner edges unless one-sided.
    upper = part == "spacing_top"
    near = "upper_trench_height" if upper else "lower_trench_height"
    far = "lower_trench_height" if upper else "upper_trench_height"
    step = min(distance, getattr(p, near) - MIN_SIZE)
    if symmetric:
        step = min(step, getattr(p, far) - MIN_SIZE)
    step = max(step, -p.spacing / (2 if symmetric else 1))
    setattr(p, near, getattr(p, near) - step)
    if symmetric:
        setattr(p, far, getattr(p, far) - step)
        p.spacing += 2 * step
    else:
        p.spacing += step
        _shift_point(p, handle, step / 2)


def _circle_handles(p: CirclePattern) -> List[Handle]:
    return [Handle("radius", p.point.x + p.radius, p.point.y, 1.0, 0.0)]


def _circle_resize(
    p: CirclePattern, handle: Handle, distance: float, symmetric: bool
) -> None:
    p.radius = max(p.radius + distance, MIN_SIZE)


def _fiducial_handles(p: FiducialPattern) -> List[Handle]:
    # the end of one arm: an arm's length is the rectangle's height, along its
    # local y
    ox, oy = _rotated(math.radians(p.rotation), 0.0, p.height / 2)
    n = math.hypot(ox, oy) or 1.0
    return [Handle("size", p.point.x + ox, p.point.y + oy, ox / n, oy / n)]


def _fiducial_resize(
    p: FiducialPattern, handle: Handle, distance: float, symmetric: bool
) -> None:
    p.height = max(p.height + 2 * distance, MIN_SIZE)


_HANDLES: Dict[
    Type[BasePattern],
    Tuple[Callable[..., List[Handle]], Callable[..., None], Dict[str, Tuple[str, ...]]],
] = {
    RectanglePattern: (
        _rectangle_handles,
        _rectangle_resize,
        {"right": ("width",), "left": ("width",)},
    ),
    TrenchPattern: (
        _trench_handles,
        _trench_resize,
        {
            "right": ("width",),
            "left": ("width",),
            "top": ("upper_trench_height",),
            "bottom": ("lower_trench_height",),
            "spacing_top": ("spacing",),
            "spacing_bottom": ("spacing",),
        },
    ),
    CirclePattern: (_circle_handles, _circle_resize, {"radius": ("radius",)}),
    FiducialPattern: (_fiducial_handles, _fiducial_resize, {"size": ("height",)}),
}


def handles(pattern: BasePattern) -> List[Handle]:
    """The pattern's edge handles; none for a pattern that is only moved."""
    entry = _HANDLES.get(type(pattern))
    return entry[0](pattern) if entry is not None else []


def handle(pattern: BasePattern, part: str) -> Handle | None:
    """The pattern's handle on *part*, or None."""
    return next((h for h in handles(pattern) if h.part == part), None)


def resize(
    pattern: BasePattern, part: str, distance: float, symmetric: bool = True
) -> bool:
    """Drag *pattern*'s *part* edge *distance* metres outward (negative is
    inward), changing its size: both opposite edges move unless not
    *symmetric*. False, and nothing changed, for a part it has no handle on."""
    entry = _HANDLES.get(type(pattern))
    found = handle(pattern, part)
    if entry is None or found is None:
        return False
    entry[1](pattern, found, distance, symmetric)
    return True


def shared_sizes(pattern: BasePattern, part: str) -> Tuple[str, ...]:
    """The sizes a drag on *part* sets that patterns of the same type follow,
    when the drag is applied to all of them: a trench's width and the lamella
    between, a rectangle's width, a radius, a fiducial's size."""
    entry = _HANDLES.get(type(pattern))
    return entry[2].get(part, ()) if entry is not None else ()
