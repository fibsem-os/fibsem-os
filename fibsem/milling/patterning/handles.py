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
    MicroExpansionPattern,
    RectanglePattern,
    TrenchPattern,
)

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


def _grow(p: BasePattern, attr: str, by: float) -> None:
    setattr(p, attr, max(getattr(p, attr) + by, MIN_SIZE))


def _rectangle_resize(p: RectanglePattern, handle: Handle, distance: float) -> None:
    # both opposite edges move: the centre stays
    _grow(p, "width" if handle.part in ("right", "left") else "height", 2 * distance)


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


def _trench_resize(p: TrenchPattern, handle: Handle, distance: float) -> None:
    part = handle.part
    if part in ("right", "left"):
        _grow(p, "width", 2 * distance)
    elif part == "top":
        _grow(p, "upper_trench_height", distance)
    elif part == "bottom":
        _grow(p, "lower_trench_height", distance)
    else:
        # an inner edge: both inner edges move, the lamella between the trenches
        # growing into them, whose outer edges stay where they are
        step = min(distance, p.upper_trench_height - MIN_SIZE)
        step = min(step, p.lower_trench_height - MIN_SIZE)
        step = max(step, -p.spacing / 2)
        p.upper_trench_height -= step
        p.lower_trench_height -= step
        p.spacing += 2 * step


def _microexpansion_handles(p: MicroExpansionPattern) -> List[Handle]:
    x, y = p.point.x, p.point.y
    outer = p.distance + p.width / 2
    inner = p.distance - p.width / 2
    return [
        Handle("right", x + outer, y, 1.0, 0.0),  # the joints' distance apart
        Handle("left", x - outer, y, -1.0, 0.0),
        Handle("top", x + p.distance, y + p.height / 2, 0.0, 1.0),
        Handle("bottom", x + p.distance, y - p.height / 2, 0.0, -1.0),
        # a joint's own width: its inner side, a quarter of the way up, clear
        # of the distance handle beside it
        Handle("joint_width", x + inner, y + p.height / 4, -1.0, 0.0),
    ]


def _microexpansion_resize(
    p: MicroExpansionPattern, handle: Handle, distance: float
) -> None:
    part = handle.part
    if part in ("right", "left"):
        p.distance = max(p.distance + distance, p.width / 2 + MIN_SIZE)
    elif part in ("top", "bottom"):
        _grow(p, "height", 2 * distance)
    else:
        # each joint widens about its own centre, never into the other
        p.width = min(max(p.width + 2 * distance, MIN_SIZE), 2 * p.distance - MIN_SIZE)


def _circle_handles(p: CirclePattern) -> List[Handle]:
    return [Handle("radius", p.point.x + p.radius, p.point.y, 1.0, 0.0)]


def _circle_resize(p: CirclePattern, handle: Handle, distance: float) -> None:
    _grow(p, "radius", distance)


def _fiducial_handles(p: FiducialPattern) -> List[Handle]:
    # the end of one arm: an arm's length is the rectangle's height, along its
    # local y
    ox, oy = _rotated(math.radians(p.rotation), 0.0, p.height / 2)
    n = math.hypot(ox, oy) or 1.0
    return [Handle("size", p.point.x + ox, p.point.y + oy, ox / n, oy / n)]


def _fiducial_resize(p: FiducialPattern, handle: Handle, distance: float) -> None:
    _grow(p, "height", 2 * distance)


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
    MicroExpansionPattern: (
        _microexpansion_handles,
        _microexpansion_resize,
        {
            "right": ("distance",),
            "left": ("distance",),
            "top": ("height",),
            "bottom": ("height",),
            "joint_width": ("width",),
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


def resize(pattern: BasePattern, part: str, distance: float) -> bool:
    """Drag *pattern*'s *part* edge *distance* metres outward (negative is
    inward), changing its size evenly about its centre; a trench's top or
    bottom changes only that trench. False, and nothing changed, for a part it
    has no handle on."""
    entry = _HANDLES.get(type(pattern))
    found = handle(pattern, part)
    if entry is None or found is None:
        return False
    entry[1](pattern, found, distance)
    return True


def shared_sizes(pattern: BasePattern, part: str) -> Tuple[str, ...]:
    """The sizes a drag on *part* sets that patterns of the same type follow,
    when the drag is applied to all of them: a trench's width and the lamella
    between, a rectangle's width, microexpansion joints' distance, width and
    height, a radius, a fiducial's size."""
    entry = _HANDLES.get(type(pattern))
    return entry[2].get(part, ()) if entry is not None else ()
