from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, List, Union

from fibsem.geometry.drawn import DrawnCircle, DrawnLine, DrawnRectangle, DrawnShape
from fibsem.milling.patterning.base import BasePattern
from fibsem.milling.properties import distance_param
from fibsem.structures.params import Display, param
from fibsem.structures.settings import (
    FibsemCircleSettings,
    FibsemLineSettings,
    FibsemRectangleSettings,
)

Milled = Union[FibsemRectangleSettings, FibsemCircleSettings, FibsemLineSettings]


def _one_rectangle() -> List[DrawnShape]:
    return [DrawnRectangle(width=4.0e-6, height=2.0e-6)]


@dataclass
class DrawnShapesPattern(BasePattern[Milled]):
    """Rectangles, circles and lines drawn on the image, all milled to one depth.

    Each shape is saved as an offset from the pattern's point, so the shapes move
    with the point as one, and a protocol that holds them places them the same way
    at every lamella.
    """

    drawn: List[DrawnShape] = param(
        display=Display(hidden=True), default_factory=_one_rectangle
    )
    depth: float = param(1.0e-6, distance_param("Depth", "Depth of every shape."))

    name: ClassVar[str] = "Drawn Shapes"

    def define(self) -> List[Milled]:
        """One milled shape per drawn shape, placed at the point plus its offset."""
        px, py = self.point.x, self.point.y
        milled: List[Milled] = []
        for s in self.drawn:
            if isinstance(s, DrawnRectangle):
                milled.append(
                    FibsemRectangleSettings(
                        width=s.width,
                        height=s.height,
                        depth=self.depth,
                        centre_x=px + s.x,
                        centre_y=py + s.y,
                    )
                )
            elif isinstance(s, DrawnCircle):
                milled.append(
                    FibsemCircleSettings(
                        radius=s.radius,
                        depth=self.depth,
                        centre_x=px + s.x,
                        centre_y=py + s.y,
                    )
                )
            elif isinstance(s, DrawnLine):
                milled.append(
                    FibsemLineSettings(
                        start_x=px + s.x0,
                        start_y=py + s.y0,
                        end_x=px + s.x1,
                        end_y=py + s.y1,
                        depth=self.depth,
                    )
                )
        self.shapes = milled
        return self.shapes
