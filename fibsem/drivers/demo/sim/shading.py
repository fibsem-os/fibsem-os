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
# how much less ice over a bar charges in the SEM than ice over open film
BAR_CALM = 1.0
# um: ice this much higher over a bar than usual still lets it calm the charge
SLACK = 1.0
# a slope facing the detector is brighter and one facing away darker, by this
# much at 45 degrees, lit from this side (degrees from the x axis, y down)
SIDE_LIGHT = (1.0, 1.2)
SIDE_FROM = (-125.0, 90.0)
# an uncoated grid in the SEM: the film over an open square charges and shows
# brighter than the bars by about this much; a coat carries the charge away
SQUARE_GLOW = 0.9
# um: the ice over the usual sheet across which the squares' glow fades
BURIED = 1.5
# the coat thicknesses (m) that take away about two-thirds of the charging
SPUTTER_DISCHARGE = 5e-9
GIS_DISCHARGE = 1e-6
# the radius of an adherent RPE cell in a configured simulator (m), as big as
# they spread on real grids: a scene built in code keeps the smaller default
# its tests are laid out with
RPE_RADIUS = (14e-6, 26e-6)


def bare(sputter_thickness: float, gis_thickness: float) -> float:
    """How much of the charging an uncoated grid has that is left under its
    coats, 1 bare to 0 well coated."""
    sputter = np.exp(-sputter_thickness / SPUTTER_DISCHARGE)
    return float(sputter / (1.0 + gis_thickness / GIS_DISCHARGE))


def under_ice(scene, which: int, plain, over_bar, hit: dict) -> np.ndarray:
    """A factor on the ice's grey from what lies under it: the bars
    (`over_bar`, 0..1), the cells, and on an uncoated grid in the SEM the
    film over the open squares, glowing where no cell is. `plain` is
    what a bar and a cell under thin ice add with shading off."""
    shading = float(scene.cell_shading)
    s = 0.0 if which else shading * bare(scene.sputter_thickness, scene.gis_thickness)
    cell = np.clip(2.5 * hit["cell_under"], 0, 1)
    thick = np.clip(hit["z"], 0, None)
    # thick ice hides the film under it as it hides a bar
    open_film = (1 - hit["bar"]) * (1 - cell) * np.exp(-thick / BURIED)
    cell_under = plain[1] + shading * (CELL_UNDER[which] - plain[1])
    return (
        (1 + plain[0] * over_bar)
        * (1 + cell_under * hit["cell_under"])
        * (1 + s * SQUARE_GLOW * open_film)
    )


def side_light(shading: float, which: int, gx, gy) -> np.ndarray:
    """A factor on each top's grey from its slope (gx, gy, um per um)."""
    a = np.radians(SIDE_FROM[which])
    side = -(gx * np.cos(a) + gy * np.sin(a)) / np.sqrt(1 + gx * gx + gy * gy)
    return np.clip(1 + shading * SIDE_LIGHT[which] * side / np.sqrt(0.5), 0.4, 1.8)


def calm(shading: float, which: int, charge, hit: dict, rise: float) -> np.ndarray:
    """The `charge` with less of it over a cell, and in the SEM over a bar:
    the metal under thin ice carries the charge away (by BAR_CALM). `rise`
    is how far (um) the ice stands over a bar on a usual grid."""
    cell = np.clip(2.5 * hit["cell_under"], 0, 1)
    # a bar buried in thick ice charges like the rest of the ice
    buried = np.clip(1 - (hit["z"] - rise - SLACK) / BURIED, 0, 1)
    bar = 0.0 if which else BAR_CALM * hit["bar"] * buried
    return charge * (1 - shading * (1 - CELL_CHARGE) * cell) * (1 - shading * bar)
