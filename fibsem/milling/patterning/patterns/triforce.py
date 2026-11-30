from __future__ import annotations

import math
from dataclasses import dataclass
from typing import (
    ClassVar,
    List,
    Optional,
)

from fibsem.milling.patterning.base import BasePattern
from fibsem.milling.properties import (
    distance_param,
)
from fibsem.structures.params import param
from fibsem.structures.settings import FibsemRectangleSettings, Point


@dataclass
class TriForcePattern(BasePattern[FibsemRectangleSettings]):
    width: float = param(1.0e-6, distance_param("Width", "Width of the triangles."))
    height: float = param(10.0e-6, distance_param("Height", "Height of the triangles."))
    depth: float = param(5.0e-6, distance_param("Depth", "Depth of the triangles."))

    name: ClassVar[str] = "TriForce"

    def define(self) -> List[FibsemRectangleSettings]:
        point = self.point
        height = self.height
        width = self.width
        depth = self.depth
        angle = 30

        self.shapes = []

        # centre of each triangle
        points = [
            Point(point.x, point.y + height),
            Point(point.x - height / 2, point.y),
            Point(point.x + height / 2, point.y),
        ]

        for point in points:
            triangle_shapes = create_triangle_patterns(
                width=width, height=height, depth=depth, point=point, angle=angle
            )
            self.shapes.extend(triangle_shapes)

        return self.shapes


def create_triangle_patterns(
    width: float,
    height: float,
    depth: float,
    angle: float = 30,
    point: Optional[Point] = None,
) -> List[FibsemRectangleSettings]:
    point = point if point is not None else Point()
    h_offset = height / 2 * math.sin(math.radians(angle))

    left_pattern = FibsemRectangleSettings(
        width=width,
        height=height,
        depth=depth,
        rotation=math.radians(-angle),
        centre_x=point.x - h_offset,
        centre_y=point.y,
        scan_direction="LeftToRight",
    )

    right_pattern = FibsemRectangleSettings(
        width=width,
        height=height,
        depth=depth,
        rotation=math.radians(angle),
        centre_x=point.x + h_offset,
        centre_y=point.y,
        scan_direction="RightToLeft",
    )

    bottom_pattern = FibsemRectangleSettings(
        width=width,
        height=height,
        depth=depth,
        rotation=math.radians(90),
        centre_x=point.x,
        centre_y=point.y - height / 2,
        scan_direction="BottomToTop",
    )

    return [left_pattern, right_pattern, bottom_pattern]
