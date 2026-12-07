"""How cells look in a configured simulator, as real grid overviews show them
(the scene's `cell_shading`, 0..1): a cell under its ice a little darker than
the open film rather than brighter, little SEM charging glow from its height,
and every slope lit from the detector's side. Beams are indexed 0 SEM, 1 FIB.
"""

from __future__ import annotations

import numpy as np

# how much a cell under thin ice adds to its grey, with shading on
CELL_UNDER = (-0.08, 0.0)
# the share of the SEM charging a cell's own height takes up: a hydrated cell
# leaks charge better than ice standing up on its own, so it does not glow
CELL_CHARGE = 0.15
# a slope facing the detector is brighter and one facing away darker, by this
# much at 45 degrees, lit from this side (degrees from the x axis, y down)
SIDE_LIGHT = (1.4, 1.2)
SIDE_FROM = (-90.0, 90.0)
# the radius of an adherent RPE cell in a configured simulator (m), as big as
# they spread on real grids: a scene built in code keeps the smaller default
# its tests are laid out with
RPE_RADIUS = (14e-6, 26e-6)


def side_light(shading: float, which: int, gx, gy) -> np.ndarray:
    """A factor on each top's grey from its slope (gx, gy, um per um)."""
    a = np.radians(SIDE_FROM[which])
    side = -(gx * np.cos(a) + gy * np.sin(a)) / np.sqrt(1 + gx * gx + gy * gy)
    return np.clip(1 + shading * SIDE_LIGHT[which] * side / np.sqrt(0.5), 0.4, 1.8)


def cell_under(shading: float, which: int, plain: float) -> float:
    """What a cell under thin ice adds, from the `plain` (unshaded) amount."""
    return plain + shading * (CELL_UNDER[which] - plain)


def calm(shading: float, charge, under) -> np.ndarray:
    """The SEM `charge` with less of it over a cell (`under`, 0..1)."""
    return charge * (1 - shading * (1 - CELL_CHARGE) * np.clip(2.5 * under, 0, 1))
