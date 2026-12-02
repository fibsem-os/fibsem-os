from __future__ import annotations

import math
from dataclasses import dataclass
from typing import ClassVar, List

from fibsem.milling.patterning.base import BasePattern
from fibsem.milling.properties import angle_param, distance_param
from fibsem.structures.params import Display, RangeLimit, param
from fibsem.structures.settings import FibsemCircleSettings


@dataclass
class DottedFiducialPattern(BasePattern[FibsemCircleSettings]):
    """A fiducial X drawn in dots: two crossed lines of milled dots."""

    size: float = param(
        10.0e-6, distance_param("Size", "Length of each line of the X, end to end.")
    )
    dots: int = param(
        3,
        limits=RangeLimit(2, 50),
        doc="Dots along each line of the X. An odd number puts one in the middle, shared by both lines.",
        display=Display("Dots per Line", step=1, decimals=0),
    )
    dot_radius: float = param(
        0.5e-6, distance_param("Dot Radius", "Radius of each dot.")
    )
    depth: float = param(1.0e-6, distance_param("Depth", "Depth of the dots."))
    rotation: float = param(
        45.0, angle_param("Rotation", "Rotation of the X; 45 degrees is an upright X.")
    )

    name: ClassVar[str] = "Dotted Fiducial"

    def define(self) -> List[FibsemCircleSettings]:
        """One circle per dot, the middle one once."""
        n = max(int(self.dots), 2)
        centres: List[tuple] = []
        for angle in (self.rotation, self.rotation + 90.0):
            theta = math.radians(angle)
            for i in range(n):
                t = self.size * (i / (n - 1) - 0.5)
                x = self.point.x + t * math.cos(theta)
                y = self.point.y + t * math.sin(theta)
                if not any(
                    math.isclose(x, cx, abs_tol=1e-12)
                    and math.isclose(y, cy, abs_tol=1e-12)
                    for cx, cy in centres
                ):
                    centres.append((x, y))
        self.shapes = [
            FibsemCircleSettings(
                radius=self.dot_radius, depth=self.depth, centre_x=x, centre_y=y
            )
            for x, y in centres
        ]
        return self.shapes
