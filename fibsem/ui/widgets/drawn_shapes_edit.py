"""Canvas edits to a pattern made of drawn shapes: draw, select, move and resize.

The milling viewer hands each :class:`PatternDrag` on such a pattern here. The
shapes are offsets from the pattern's point, so a press is turned into an offset
before :mod:`fibsem.geometry.drawn` works on it. A drag on a shape moves that
shape; with Shift, or on no shape, the viewer moves the whole pattern as usual.
"""

from __future__ import annotations

import copy
from typing import List, Optional

from fibsem.geometry import drawn


class DrawnShapesEdit:
    """One pattern's drawn-shape edits, a drag at a time."""

    def __init__(self) -> None:
        self.selected: Optional[int] = None  # the selected shape, by index
        self._owner = None  # what the selection belongs to, e.g. the stage
        self._origin: Optional[List[drawn.DrawnShape]] = None
        self._drawing: Optional[int] = None  # the shape a draw is making

    def follow(self, owner) -> None:
        """Forget the selection when what is being edited (the stage whose
        pattern this is) changes."""
        if owner is not self._owner:
            self._owner = owner
            self.selected = None
            self._origin = None
            self._drawing = None

    @staticmethod
    def handles(drag) -> bool:
        """Whether *drag* is one this edits rather than a whole-pattern move."""
        if drag.part == "draw" or drag.part.startswith("shape:"):
            return True
        return (
            drag.part == "body"
            and drag.item is not None
            and "Shift" not in drag.modifiers
        )

    def apply(self, pattern, drag, kind: Optional[str]) -> Optional[str]:
        """Apply one step of *drag* to *pattern*'s shapes, in place. Returns the
        changed shape's size for a label, or None when nothing changed size."""
        shapes = pattern.drawn
        px, py = pattern.point.x, pattern.point.y
        if drag.phase == "press":
            self._origin = copy.deepcopy(shapes)
            self._drawing = None
            if drag.part == "body":
                self.selected = drag.item
            return None
        origin = self._origin
        if origin is None:
            return None
        x0, y0 = drag.x - px, drag.y - py
        x1, y1 = x0 + drag.dx, y0 + drag.dy
        if drag.phase == "release":
            self._origin = None
            if drag.part == "draw" and self._drawing is not None:
                self.selected = self._drawing
            self._drawing = None
            return None
        if drag.part == "draw":
            shape = drawn.from_drag(kind or "rectangle", x0, y0, x1, y1)
            shapes[:] = copy.deepcopy(origin)
            if shape is None:
                self._drawing = None
                return None
            shapes.append(shape)
            self._drawing = len(shapes) - 1
            return drawn.size_text(shape)
        index = drag.item
        if index is None or not 0 <= index < len(origin):
            return None
        if drag.part.startswith("shape:"):
            part = drag.part.split(":", 1)[1]
            shapes[index] = drawn.drag_handle(origin[index], part, x1, y1)
            return drawn.size_text(shapes[index])
        shapes[index] = drawn.moved(origin[index], drag.dx, drag.dy)
        return None

    def remove_selected(self, pattern) -> bool:
        """Remove the selected shape. False when none is selected."""
        index = self.selected
        if index is None or not 0 <= index < len(pattern.drawn):
            return False
        del pattern.drawn[index]
        self.selected = None
        return True
