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
    DottedFiducialPattern,
    FiducialPattern,
    HorseshoePattern,
    HorseshoePatternVertical,
    MicroExpansionPattern,
    RectanglePattern,
    SerialSectionPattern,
    TrenchPattern,
    UndercutPattern,
    WaffleNotchPattern,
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


def _dotted_fiducial_handles(p: DottedFiducialPattern) -> List[Handle]:
    # the last dot of the first arm, along the rotation
    theta = math.radians(p.rotation)
    ux, uy = math.cos(theta), math.sin(theta)
    return [
        Handle("size", p.point.x + ux * p.size / 2, p.point.y + uy * p.size / 2, ux, uy)
    ]


def _dotted_fiducial_resize(
    p: DottedFiducialPattern, handle: Handle, distance: float
) -> None:
    _grow(p, "size", 2 * distance)


def _horseshoe_handles(p: HorseshoePattern) -> List[Handle]:
    # the trenches as a trench's, except on a side a trench closes, where
    # that trench's outer edge is the edge
    s = -1.0 if p.inverted else 1.0
    x = p.point.x
    side_y = p.point.y + (p.upper_trench_height - p.lower_trench_height) / 2
    closed = {"left" if p.inverted else "right"}
    found = [Handle("side", x + s * (p.width / 2 + p.side_width), side_y, s, 0.0)]
    if _closed(p):
        closed.add("right" if p.inverted else "left")
        cw, ch = p.closing_trench_width, p.closing_trench_height
        found += [
            Handle("closing", x - s * (p.width / 2 + cw), side_y, -s, 0.0),
            Handle(
                "closing_height",
                x - s * (p.width / 2 + cw / 2),
                side_y + ch / 2,
                0.0,
                1.0,
            ),
        ]
    return [h for h in _trench_handles(p) if h.part not in closed] + found


def _closed(p) -> bool:
    """Whether a horseshoe mills a trench across its open end."""
    return p.closing_trench_width > 0 and p.closing_trench_height > 0


def _horseshoe_resize(p: HorseshoePattern, handle: Handle, distance: float) -> None:
    if handle.part == "side":
        _grow(p, "side_width", distance)  # its inner edge stays on the trenches
    elif handle.part == "closing":
        _grow(p, "closing_trench_width", distance)  # flush with the trenches
    elif handle.part == "closing_height":
        _grow(p, "closing_trench_height", 2 * distance)
    else:
        _trench_resize(p, handle, distance)


def _horseshoe_vertical_handles(p: HorseshoePatternVertical) -> List[Handle]:
    x, y = p.point.x, p.point.y
    s = -1.0 if p.inverted else 1.0  # which way the cross trench lies
    half, trench = p.width / 2, p.side_trench_width
    found = [
        Handle("right", x + half + trench, y, 1.0, 0.0),
        Handle("left", x - half - trench, y, -1.0, 0.0),
        Handle("spacing_right", x + half, y, 1.0, 0.0),
        Handle("spacing_left", x - half, y, -1.0, 0.0),
        Handle("top", x, y + s * (p.height / 2 + p.top_trench_height), 0.0, s),
    ]
    if not _closed(p):
        # the side trenches' open ends, on the right one
        return found + [
            Handle("bottom", x + half + trench / 2, y - s * p.height / 2, 0.0, -s)
        ]
    cw, ch = p.closing_trench_width, p.closing_trench_height
    return found + [
        Handle("closing", x, y - s * (p.height / 2 + ch), 0.0, -s),
        Handle("closing_width", x + cw / 2, y - s * (p.height / 2 + ch / 2), 1.0, 0.0),
    ]


def _horseshoe_vertical_resize(
    p: HorseshoePatternVertical, handle: Handle, distance: float
) -> None:
    part = handle.part
    if part in ("right", "left"):
        _grow(p, "width", 2 * distance)
    elif part == "top":
        _grow(p, "top_trench_height", distance)
    elif part == "bottom":
        _grow(p, "height", 2 * distance)
    elif part == "closing":
        _grow(p, "closing_trench_height", distance)  # flush with the side trenches
    elif part == "closing_width":
        _grow(p, "closing_trench_width", 2 * distance)
    else:
        # an inner edge: the gap between the side trenches grows into them,
        # their outer edges staying where they are
        step = min(distance, p.side_trench_width - MIN_SIZE)
        step = max(step, -p.width / 2 + MIN_SIZE / 2)
        p.side_trench_width -= step
        p.width += 2 * step


def _undercut_handles(p: UndercutPattern) -> List[Handle]:
    x, y, t = p.point.x, p.point.y, p.trench_width
    rhs_x = x + p.width / 2 - t / 2
    return [
        Handle("left", x - p.width / 2, y, -1.0, 0.0),
        Handle("right", x + p.width / 2, y + t / 2 - p.rhs_height / 2, 1.0, 0.0),
        Handle("top", x, y + t / 2, 0.0, 1.0),
        Handle("bottom", rhs_x, y + t / 2 - p.rhs_height, 0.0, -1.0),
    ]


def _undercut_resize(p: UndercutPattern, handle: Handle, distance: float) -> None:
    part = handle.part
    if part in ("right", "left"):
        _grow(p, "width", 2 * distance)
    elif part == "top":
        # the cut's thickness, evenly about the top cut's centre
        p.trench_width = min(
            max(p.trench_width + 2 * distance, MIN_SIZE),
            p.width - MIN_SIZE,
            p.rhs_height - MIN_SIZE,
        )
    else:
        _grow(p, "rhs_height", distance)  # its top stays on the top cut


def _waffle_notch_handles(p: WaffleNotchPattern) -> List[Handle]:
    x, y = p.point.x, p.point.y
    s = -1.0 if p.inverted else 1.0  # which way the notch reaches
    reach = x + s * (p.hwidth + p.vwidth)  # the centre bar's middle
    tip = p.distance / 2 + p.vheight - p.hheight / 2
    return [
        Handle("top", x, y + tip, 0.0, 1.0),  # the outer bars' ends
        Handle("bottom", x, y - tip, 0.0, -1.0),
        Handle("distance", reach, y + p.distance / 2 + p.hheight / 2, 0.0, 1.0),
        Handle("reach", reach + s * p.vwidth / 2, y, s, 0.0),  # hwidth
        # an outer bar's width, on its back, halfway along the upper one
        Handle(
            "vwidth",
            x - s * p.vwidth / 2,
            y + p.distance / 2 + p.vheight / 2 - p.hheight / 2,
            -s,
            0.0,
        ),
        # a cross bar's height, on top of the upper one, halfway along it
        Handle(
            "hheight",
            x + s * (p.vwidth + p.hwidth) / 2,
            y + p.distance / 2 + p.hheight / 2,
            0.0,
            1.0,
        ),
    ]


def _waffle_notch_resize(
    p: WaffleNotchPattern, handle: Handle, distance: float
) -> None:
    part = handle.part
    if part in ("top", "bottom"):
        # both outer bars, so the notch stays even; at least as long as the
        # cross bars they meet are tall
        p.vheight = max(p.vheight + distance, p.hheight + MIN_SIZE)
    elif part == "distance":
        _grow(p, "distance", 2 * distance)
    elif part == "vwidth":
        _grow(p, "vwidth", 2 * distance)
    elif part == "hheight":
        # evenly about the cross bar's middle, never taller than the outer bars
        p.hheight = min(max(p.hheight + 2 * distance, MIN_SIZE), p.vheight - MIN_SIZE)
    else:
        _grow(p, "hwidth", distance)


def _serial_section_handles(p: SerialSectionPattern) -> List[Handle]:
    x, y = p.point.x, p.point.y
    s = -1.0 if p.inverted else 1.0  # which side of the point the section is
    half = p.section_width / 2
    line_y = y + s * p.section_thickness
    found = [
        Handle("right", x + half, line_y, 1.0, 0.0),
        Handle("left", x - half, line_y, -1.0, 0.0),
        Handle("thickness", x, line_y, 0.0, s),
    ]
    if p.use_side_patterns:
        found += [
            Handle("side_width", x + half + p.side_width / 2, line_y, 1.0, 0.0),
            Handle("side_height", x - half, line_y + s * p.side_height, 0.0, s),
        ]
    return found


def _serial_section_resize(
    p: SerialSectionPattern, handle: Handle, distance: float
) -> None:
    part = handle.part
    if part in ("right", "left"):
        _grow(p, "section_width", 2 * distance)
    elif part == "thickness":
        _grow(p, "section_thickness", distance)
    elif part == "side_width":
        _grow(p, "side_width", 2 * distance)
    else:
        _grow(p, "side_height", distance)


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
    DottedFiducialPattern: (
        _dotted_fiducial_handles,
        _dotted_fiducial_resize,
        {"size": ("size",)},
    ),
    HorseshoePattern: (
        _horseshoe_handles,
        _horseshoe_resize,
        {
            "right": ("width",),
            "left": ("width",),
            "top": ("upper_trench_height",),
            "bottom": ("lower_trench_height",),
            "spacing_top": ("spacing",),
            "spacing_bottom": ("spacing",),
            "side": ("side_width",),
            "closing": ("closing_trench_width",),
            "closing_height": ("closing_trench_height",),
        },
    ),
    HorseshoePatternVertical: (
        _horseshoe_vertical_handles,
        _horseshoe_vertical_resize,
        {
            "right": ("width",),
            "left": ("width",),
            "spacing_right": ("width", "side_trench_width"),
            "spacing_left": ("width", "side_trench_width"),
            "top": ("top_trench_height",),
            "bottom": ("height",),
            "closing": ("closing_trench_height",),
            "closing_width": ("closing_trench_width",),
        },
    ),
    UndercutPattern: (
        _undercut_handles,
        _undercut_resize,
        {
            "right": ("width",),
            "left": ("width",),
            "top": ("trench_width",),
            "bottom": ("rhs_height",),
        },
    ),
    WaffleNotchPattern: (
        _waffle_notch_handles,
        _waffle_notch_resize,
        {
            "top": ("vheight",),
            "bottom": ("vheight",),
            "distance": ("distance",),
            "reach": ("hwidth",),
            "vwidth": ("vwidth",),
            "hheight": ("hheight",),
        },
    ),
    SerialSectionPattern: (
        _serial_section_handles,
        _serial_section_resize,
        {
            "right": ("section_width",),
            "left": ("section_width",),
            "thickness": ("section_thickness",),
            "side_width": ("side_width",),
            "side_height": ("side_height",),
        },
    ),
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
    when the drag is applied to all of them, and that the size label names: a
    trench's width and the lamella between, a rectangle's width, microexpansion
    joints' distance, width and height, a radius, a fiducial's size, and every
    size a liftout pattern's handles set."""
    entry = _HANDLES.get(type(pattern))
    return entry[2].get(part, ()) if entry is not None else ()


def size_name(pattern: BasePattern, name: str) -> str:
    """The name the pattern's settings give the size *name*: "Vertical
    Height" for a notch's ``vheight``."""
    spec = pattern.params.get(name)
    label = getattr(spec, "label", None)
    return label or name.replace("_", " ").capitalize()
