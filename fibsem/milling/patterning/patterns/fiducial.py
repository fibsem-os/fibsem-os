from __future__ import annotations

import math
from dataclasses import dataclass
from typing import (
    ClassVar,
    List,
)

from fibsem import constants
from fibsem.milling.patterning.base import BasePattern
from fibsem.milling.properties import (
    angle_param,
    cross_section_param,
    distance_param,
)
from fibsem.structures.params import Display, param
from fibsem.structures.settings import CrossSectionPattern, FibsemRectangleSettings


@dataclass
class FiducialPattern(BasePattern[FibsemRectangleSettings]):
    width: float = param(1.0e-6, distance_param("Width", "Width of the fiducial mark."))
    height: float = param(
        10.0e-6, distance_param("Height", "Height of the fiducial mark.")
    )
    depth: float = param(1.0e-6, distance_param("Depth", "Depth of the fiducial mark."))
    rotation: float = param(
        45.0, angle_param("Rotation", "Rotation angle of the fiducial mark.")
    )
    cross_section: CrossSectionPattern = param(
        CrossSectionPattern.Rectangle, cross_section_param()
    )
    asymmetric: bool = param(
        False,
        doc="If true, make the fiducial mark y-shaped.",
        display=Display("Asymmetric", advanced=True),
    )
    name: ClassVar[str] = "Fiducial"

    def define(self) -> List[FibsemRectangleSettings]:
        """Draw a fiducial milling pattern (cross shape)"""

        width = self.width
        height = self.height
        depth = self.depth
        rotation = self.rotation * constants.DEGREES_TO_RADIANS
        cross_section = self.cross_section

        left_pattern = FibsemRectangleSettings(
            width=width,
            height=height,
            depth=depth,
            centre_x=self.point.x,
            centre_y=self.point.y,
            scan_direction="TopToBottom",
            cross_section=cross_section,
            rotation=rotation,
        )
        right_pattern = FibsemRectangleSettings(
            width=width,
            height=height,
            depth=depth,
            centre_x=self.point.x,
            centre_y=self.point.y,
            scan_direction="TopToBottom",
            cross_section=cross_section,
            rotation=rotation + math.radians(90),
        )
        if self.asymmetric:
            left_pattern.height *= 0.5
            left_pattern.centre_x -= left_pattern.height * 0.5 * math.cos(rotation)
            left_pattern.centre_y += left_pattern.height * 0.5 * math.sin(rotation)

        # a right-angle turn is the same rectangle with its dimensions swapped.
        # Saying it that way keeps the cross correct on backends whose scripting
        # API cannot rotate a shape at all.
        if math.isclose(rotation % math.pi, 0, abs_tol=1e-8):
            right_pattern.width, right_pattern.height = height, width
            right_pattern.rotation = rotation

        self.shapes = [left_pattern, right_pattern]
        return self.shapes
