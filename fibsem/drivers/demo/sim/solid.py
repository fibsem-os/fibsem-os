"""Render a SampleScene as solid objects.

The sample is a set of objects -
grid bars, the film, cells with a nucleus, one sheet of ice over them,
particles resting on top - and at each point of the sample plane they stack up
as solid pieces, each with a bottom, a top and a material. A beam shows the
first piece it meets; a milled pattern removes what projects into it along
the milling beam, so the face it leaves shows what the sample is made of
there (ice, cell, nucleus), a particle has an underside and a lamella has
whatever was under it.

Positions come from the view's projection (see sim_view.ViewFrame): a point
at height 0 lands where the stage's projection puts it.

Internally in micrometres. z = 0 is the top of the ice on the open film, the
plane the stage brings to the beams; the film lies ICE_THICKNESS under it. A
waffle (high-pressure frozen) is the other way up: its ice is a slab as thick
as the scene says, its top still at z = 0, the bars standing in it from the
film at its bottom.
"""

from __future__ import annotations

from collections import OrderedDict
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage as ndi

from fibsem.drivers.demo.sim import view as sim_view
from fibsem.drivers.demo.sim.view import (
    UM,
    ViewFrame,
    _gauss,
    fbm,
    polygon_span,
)

if TYPE_CHECKING:
    from fibsem.drivers.demo.sim.scene import SampleScene, SceneFeature

FLOOR_SMOOTH = 3.0  # um; a milled floor is flat over this scale
VOID, ICE, CELL, NUCLEUS, FILM, BAR, PARTICLE, COAT = 0, 1, 2, 3, 4, 5, 6, 7
DROPLET, VESICLE = 8, 9  # what lies in a cell's cytoplasm
GUT, LUMEN = 10, 11  # a worm's pharynx and intestine, and the channel down them
YOLK = 12  # the middle of an embryo
# the preparations whose ice is a slab with what it holds afloat in it
SLABS = ("waffle", "carrier")
# the pieces of a stack, in the order a point is tested: the first that holds
# it is what the point is made of
# cells suspended in a waffle's slab lie over one another: a column holds one
# cell (with its nucleus and what is in it) in each of this many layers
LAYERS = 4
_LAYER = ("",) + tuple(str(n) for n in range(2, LAYERS + 1))
NUCLEI = tuple("nucleus" + n for n in _LAYER)
ORGANELLES = tuple("organelle" + n for n in _LAYER)
CELLS = tuple("cell" + n for n in _LAYER)
SLOTS = ("coat", "particle") + NUCLEI + ORGANELLES + CELLS + ("ice", "film", "bar")
MATERIAL = {
    "coat": COAT,
    "particle": PARTICLE,
    **{k: NUCLEUS for k in NUCLEI},
    # or a vesicle: see the stack's "organelle_is"
    **{k: DROPLET for k in ORGANELLES},
    **{k: CELL for k in CELLS},
    "ice": ICE,
    "film": FILM,
    "bar": BAR,
}
NONE = -1e3  # the top of a piece that is not there

FILM_THICKNESS = 0.05
BAR_THICKNESS = 18.0
ICE_THICKNESS = 2.0  # on the open film
FILM_TOP = -ICE_THICKNESS
BAR_RISE = 1.9  # how far the ice stands up over a bar
ICE_OVER_CELL = 0.8  # the ice left over the top of a cell
THICK_ICE_RELIEF = 0.2  # how much of a bar or a cell shows in thick ice's surface
ICE_BLANKET = 3.0  # the ice lies over a cell as a dome this smooth
ICE_CLOSE = 0.35  # and follows each cell's own shape this closely
PLATE = (1.0, 3.0)  # um; an ice plate's thickness, each its own
PLATE_EDGE = 0.25  # um; over which a plate's side comes down
PLATE_TOP = (0.22, 0.1)  # how much brighter a plate's flat top is
CELL_MAX = 5.5  # the tallest a cell stands
ROUND_EDGE = 1.5  # where a standing cell's rounded top meets the film, in its own r^2
MOUND = (2.0, 4.0)  # um; how high an adherent cell stands at its middle
CELL_SPREAD = 1.2  # a cell spread thin on the film, with no height of its own
NUCLEUS_BULGE = 2.0  # how far such a cell stands up over its nucleus
CLUMP_REACH = 12.0  # how far a clump of grains can reach from its speck
RPE_RADIUS = 1.1  # an epithelial cell's radius, in its feature's size
NUCLEUS_RADIUS = 1.4  # and a nucleus's
Z_MIN, Z_MAX = -5.0, 12.0  # the slab a view looks through (see `z_min`)
WAFFLE_BAR = 25.0  # um; how thick a waffle grid's bars are
WAFFLE_SKIN = 0.6  # the least ice over a bar of a waffle
WAFFLE_SAG = 0.25  # how far a waffle's ice dips in a square, off its bars
# the lines a planchette hat's polish leaves in a waffle's top: (um across,
# um deep) of each size, and how many times longer than wide they run
SCRATCH = ((0.5, 0.05), (1.2, 0.09), (3.0, 0.14), (8.0, 0.2))
SCRATCH_RUN = 80.0
LEVEL = 0.25  # the tallest a level of that slab may be
NEAR = 1e-3  # um: closer than any two heights that matter are told apart

# secondary-electron yield, (SEM, FIB): the top of a thing, and its inside
# where a cut or a wall shows it
YIELD = {
    ICE: (1.0, 1.0),
    CELL: (1.0, 1.0),
    NUCLEUS: (1.0, 1.0),
    FILM: (1.05, 1.0),
    BAR: (1.45, 1.4),
    PARTICLE: (0.5, 0.2),
    COAT: (1.08, 1.3),
    DROPLET: (1.0, 1.0),
    VESICLE: (1.0, 1.0),
    GUT: (1.0, 1.0),
    LUMEN: (1.0, 1.0),
    YOLK: (1.0, 1.0),
}
INSIDE = {
    ICE: (0.62, 0.6),
    CELL: (0.86, 0.8),
    # what is in a cell is only a little off the cell's own grey: a cryo
    # lamella's face shows a nucleus or an organelle faintly, if at all
    NUCLEUS: (0.74, 0.7),
    FILM: (1.0, 0.9),
    BAR: (1.3, 1.2),
    PARTICLE: (0.4, 0.2),
    COAT: (1.9, 2.0),  # edge-on, the metal in it is the brightest band on a face
    DROPLET: (0.62, 0.6),  # lipid: the darkest thing in a cell
    VESICLE: (0.95, 0.86),
    GUT: (0.79, 0.74),
    LUMEN: (0.66, 0.63),  # what a worm has eaten, in buffer: close to the ice
    YOLK: (0.84, 0.78),  # the ground between its granules (see `_yolk`)
}
NOTHING = (0.1, 0.04)
FLOOR = 1.3  # how much brighter a milled floor is than a cut face
FRESH = 0.05  # um; a floor this far down has lost the look of the top
TILT = (0.5, 0.42)  # how strongly a slope changes the yield
BAR_UNDER = (0.22, 0.12)  # how much a bar under thin ice adds
BAR_DEPTH = 5.0  # the ice over which a bar fades
BEAD = (2.6, 1.9)  # the yield of a fiducial's beads: the brightest thing in view
CELL_UNDER = (0.3, 0.22)  # how much a cell under thin ice adds
# with `cell_shading` on, as real grids look in an overview: a cell under its
# ice is a little darker than the open film, not brighter...
CELL_UNDER_SHADED = (-0.08, 0.0)
# ...its height takes up this share of the SEM charging (a hydrated cell
# leaks charge better than ice standing up on its own), so it does not glow...
CELL_CHARGE = 0.15
# ...and every top is lit from the detector's side: a slope facing it is
# brighter and one facing away darker, by this much at 45 degrees (SEM, FIB),
# from this side of the image (degrees from its x axis, y down)
SIDE_LIGHT = (1.4, 1.2)
SIDE_FROM = (-90.0, 90.0)
CELL_DEPTH = 1.5  # the ice over which a cell fades
HOLE_UNDER = (0.12, 0.06)  # how much darker thin ice is with no film under it
CRACK = 0.9  # um; how deep a crack in the film grooves the ice over it
ORGANELLE_STEP = 0.5  # um; a view coarser than this shows no organelles
BRIGHTNESS = (118.0, 168.0)  # grey of plain flat ice
# patches of ice the FIB leaves charged: their sizes (um) and how strongly
ICE_PATCH = (25.0, 9.0)
ICE_CHARGE = 0.35
# a top's fine texture: (um, share) of each size of roughness, how strongly it
# shows (SEM, FIB), and the dark specks in it
ROUGH = ((0.12, 0.35), (0.3, 0.3), (0.8, 0.2), (2.0, 0.15))
GRAIN = (0.4, 0.65)
SPECK_CELL = 0.7  # um; at most one speck in each square this wide
SPECK_SHARE = 0.5  # of those squares that have one
SPECK = (0.5, 0.5)  # how much darker a speck is
RIM = (1.5, 1.2)  # how bright the rim round a milled edge is
RIM_WIDTH = 1.1  # um
CURTAIN = 0.28  # how strongly curtaining streaks a cut face
BRIDGE = 0.6  # how far a coat reaches out over nothing, in its own thickness
SAG = 0.25  # um it drops per um out
CRACK_AT = 0.3  # um; the lamella thickness the damage shapes are sized for
GROOVE = 0.08  # um; how deep curtaining grooves a cut
VESICLE_CELL = 12.0  # um; the radius of a cell that holds its full count of vesicles
# a worm (C. elegans larva) is a chain of balls `WORM_STEP` um apart down its
# middle line, head first. Along it, as shares of its length: the pharynx and
# its two bulbs, then the intestine; across it, as shares of its radius there
WORM_STEP = 1.5
WORM_PHARYNX = (0.015, 0.2)
WORM_BULBS = ((0.105, 0.02, 0.3), (0.18, 0.015, 0.34))  # (where, how long, how wide)
WORM_INTESTINE = (0.2, 0.9)
WORM_GUT = 0.62  # the intestine's outside
WORM_LUMEN = 0.2  # and its channel
# an embryo's yolk is granules packed in cytoplasm. Each size of granule: (um
# the side of the cell that holds one, its least and greatest radius um, its
# grey against the yolk's ground) - the big ones protein, the small ones lipid
YOLK_GRAINS = ((3.4, 0.8, 1.55, 1.12), (1.5, 0.22, 0.6, 0.72))
BALLS_AT_ONCE = 3_000_000  # points worked on at once to place a cell's balls
CARRIER_UNDER = 6.0  # um; how far under the deepest cut a view of a carrier looks
WALL = 1.5  # a top is met through its side this many samples down its slope, at most
CACHE_SIZE = 2  # views kept (one per beam)


# ------------------------------------------------------------------- sample
def film_top(scene: "SampleScene") -> float:
    """The height of the top of the film: just under the ice of a plunge
    frozen grid, at the bottom of a waffle's slab."""
    if scene.preparation in SLABS:
        return -scene.slab_thickness * UM
    return FILM_TOP


def z_min(scene: "SampleScene") -> float:
    """The lowest height a view looks down to: under the film, or in a
    carrier (whose block is far deeper than anything is milled, and has no
    way through it) under the deepest cut."""
    low = min(Z_MIN, film_top(scene) - 3.0)
    if scene.preparation == "carrier":
        deepest = max((float(r.depth) for r in scene.milled), default=0.0) * UM
        low = max(low, min(Z_MIN, -deepest - CARRIER_UNDER))
    return low


def _yolk(x, y, z, seed: int) -> np.ndarray:
    """How much lighter or darker each point (um) of an embryo's yolk is
    than its ground: inside a granule or not. Each size of granule has two
    lattices of cells, half a cell apart, with one ball somewhere in each."""
    out = np.ones(np.shape(x), dtype=np.float32)
    n = 0
    for cell, r_lo, r_hi, grey in YOLK_GRAINS:
        for off in (0.0, 0.5 * cell):
            n += 1
            at = [(v + off * (1 + 0.3 * a)) / cell for a, v in enumerate((x, y, z))]
            i, j, k = (np.floor(v).astype(np.int64) for v in at)
            h = [
                sim_view._hash(i + 7919 * k, j + 104729 * k, seed + 37 * n + m)
                for m in range(4)
            ]
            r = (r_lo + (r_hi - r_lo) * h[3]) / cell
            d2 = sum(
                (v - w - r - (1 - 2 * r) * h[m]) ** 2
                for m, (v, w) in enumerate(zip(at, (i, j, k)))
            )
            out[d2 < r * r] = grey
    return out


def _scratches(scene: "SampleScene", X, Y, finest: float) -> np.ndarray:
    """How deep the hat's polishing lines groove a waffle's top (um): straight
    parallel lines one way, a fainter set across them, each its own depth and
    coming and going along its length; none finer than the sampling shows."""
    strength = float(scene.hat_scratches)
    out = np.zeros(X.shape, dtype=np.float32)
    if strength <= 0:
        return out
    seed = int(scene.seed) + 7001
    rng = np.random.default_rng(seed)
    for n, share in enumerate((1.0, 0.4)):
        a = rng.uniform(0, np.pi)
        c, s = np.cos(a), np.sin(a)
        across, along = X * c + Y * s, Y * c - X * s
        for k, (scale, deep) in enumerate(SCRATCH):
            if scale < 3 * finest:
                continue
            # one line to each strip `scale` wide, somewhere in it
            i = np.floor(across / scale).astype(np.int64)
            # a strip's draws are the same all along it: drawn once per strip
            first = int(i.min())
            strips = np.arange(first, int(i.max()) + 1)
            h = [
                sim_view._hash(strips, strips * 0 + m, seed + 31 * k + 7 * n)[i - first]
                for m in range(3)
            ]
            half = scale * (0.08 + 0.14 * h[1])
            d = np.abs(across - (i + 0.25 + 0.5 * h[0]) * scale)
            line = np.clip(1 - d / half, 0, 1)
            # value noise along the strip: sim_view.value_noise on a whole
            # number of a row, which leaves only the two draws of that row
            u = along / (SCRATCH_RUN * scale) + 17.0 * h[0]
            j = np.floor(u)
            f = u - j
            f = f * f * (3 - 2 * f)
            j = j.astype(np.int64)
            lo = sim_view._hash(j, i, seed + 53 * k)
            hi = sim_view._hash(j + 1, i, seed + 53 * k)
            run = (2 * (lo * (1 - f) + hi * f) - 1).astype(np.float32)
            here = np.clip(0.35 + 1.3 * run, 0, 1) * (0.4 + 0.6 * h[2])
            out += (strength * share * deep) * line * here
    return out


class _Axis:
    """One axis of a grid of points, to find the run of them within a reach
    of a point: by its spacing where the axis is evenly spaced, so each of
    the thousands of things in a view looks at a few points and not all."""

    def __init__(self, v: np.ndarray):
        self.v = v
        n = len(v)
        self.step = float(v[-1] - v[0]) / (n - 1) if n > 1 else 0.0
        self.even = bool(
            self.step != 0.0
            and np.allclose(np.diff(v), self.step, rtol=0, atol=1e-6 * abs(self.step))
        )

    def within(self, centre: float, reach: float):
        """The slice of the axis from its first point nearer than `reach`
        to its last, None if there is none."""
        v, first, last = self.v, 0, len(self.v) - 1
        if self.even:
            a = (centre - reach - float(v[0])) / self.step
            b = (centre + reach - float(v[0])) / self.step
            first = max(int(np.floor(min(a, b))) - 2, 0)
            last = min(int(np.ceil(max(a, b))) + 2, last)
            if first > last:
                return None
        near = np.nonzero(np.abs(v[first : last + 1] - centre) < reach)[0]
        if not len(near):
            return None
        return slice(first + int(near[0]), first + int(near[-1]) + 1)


def _box(ax: _Axis, ay: _Axis, fx: float, fy: float, reach: float):
    """The rows and columns of the grid within `reach` um of a point."""
    cols = ax.within(fx, reach)
    rows = ay.within(fy, reach) if cols is not None else None
    if rows is None:
        return None
    return rows, cols


def _radius2(f: "SceneFeature", dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    """Squared distance from a feature's centre in units of its size, along
    its own axes, with its outline's wobble."""
    sigma = f.sigma * UM
    if f.angle:
        c, s = np.cos(f.angle), np.sin(f.angle)
        dx, dy = dx * c + dy * s, -dx * s + dy * c
    rx, ry = dx / max(sigma, 0.05), dy / max(sigma * f.eccentricity, 0.05)
    if f.kind == "ice":
        # a plate is a hexagon: its distance is the largest of the three
        # face normals'
        return (
            np.maximum(
                np.abs(rx),
                np.maximum(
                    np.abs(0.5 * rx + 0.866 * ry), np.abs(0.5 * rx - 0.866 * ry)
                ),
            )
            ** 2
        )
    r2 = rx * rx + ry * ry
    if f.wobble:
        t = np.arctan2(ry, rx)
        mod = 1.0 + f.wobble * (
            0.6 * np.sin(3 * t + f.wobble_phase)
            + 0.4 * np.sin(5 * t + 2 * f.wobble_phase)
        )
        r2 = r2 / mod**2
    return r2


def _clump(f: "SceneFeature", seed: int) -> list:
    """A speck of contamination as a ragged clump of grains resting on the
    ice: (x, y, radius, how far it is lifted) each, um. Most are a few small
    grains; one in ten is a big heap. Seeded by where the speck is."""
    fx, fy = f.x * UM, f.y * UM
    rng = np.random.default_rng(
        [seed & 0x7FFFFFFF, int(abs(fx) * 100) % 2**31, int(abs(fy) * 100) % 2**31]
    )
    big = rng.random() < 0.1
    n = int(rng.integers(18, 60)) if big else int(rng.integers(2, 7))
    size = rng.uniform(0.7, 1.5) if big else rng.uniform(0.2, 0.65)
    spread = size * (1.7 if big else 0.7)
    # longer one way than the other
    axis, squash = rng.uniform(0, np.pi), rng.uniform(0.35, 1.0)
    grains = []
    for k in range(n):
        a, b = rng.normal(0, spread), rng.normal(0, spread * squash)
        r = size * rng.uniform(0.2, 0.8) ** 1.5 + 0.12
        lifted = rng.uniform(0.3, 1.2) * size if big and k > n // 2 else 0.0
        grains.append(
            (
                fx + a * np.cos(axis) - b * np.sin(axis),
                fy + a * np.sin(axis) + b * np.cos(axis),
                r,
                lifted,
            )
        )
    return grains


def _lobes(f: "SceneFeature", seed: int) -> list:
    """A nucleus as one to three overlapping ellipsoids, each (x offset, y
    offset um, size, height of its underside above the film um): seeded by
    the cell, so no two nuclei are alike and each stays the same."""
    rng = np.random.default_rng([seed & 0x7FFFFFFF, 131, int(f.cell_id) & 0x7FFFFFFF])
    sigma = f.sigma * UM
    size, rise = rng.uniform(0.8, 1.1), rng.uniform(0.2, 0.9)
    lobes = [(0.0, 0.0, size, rise)]
    if rng.random() < 0.35:
        for _ in range(int(rng.integers(1, 3))):
            t, d = rng.uniform(0, 2 * np.pi), rng.uniform(0.6, 0.9) * sigma
            lobes.append(
                (
                    d * np.cos(t),
                    d * np.sin(t),
                    size * rng.uniform(0.5, 0.75),
                    rise + rng.uniform(0.0, 0.5),
                )
            )
    return lobes


def _inclusions(scene: "SampleScene", f: "SceneFeature") -> np.ndarray:
    """What lies in a cell's cytoplasm, as balls, a row each (x, y, z of the
    centre, radius um, material, layer): its lipid droplets, the ones the FM
    labels, and a scatter of vesicles. Seeded by the cell: some have many,
    some almost none."""
    film = film_top(scene)
    drops = [
        (px * UM, py * UM, film + h * UM, r * UM, DROPLET, f.layer)
        for px, py, h, r in scene._fm_cell_points(f, "droplets")
    ]
    rng = np.random.default_rng(
        [int(scene.seed) & 0x7FFFFFFF, 137, int(f.cell_id) & 0x7FFFFFFF]
    )
    n = int(rng.integers(300, 5000) * rng.random() ** 1.5)
    tall = max(float(f.height or 0.0) * UM, 1.5)
    reach = 0.9 * f.sigma * UM
    if scene.preparation in SLABS:
        # a small round cell holds fewer than a spread one
        n = int(n * min(1.0, (f.sigma * UM / VESICLE_CELL) ** 2))
    r = reach * np.sqrt(rng.uniform(0, 1, n))
    t = rng.uniform(0, 2 * np.pi, n)
    z = film + f.base * UM + rng.uniform(0.1 * tall, 0.9 * tall, n)
    size = rng.uniform(0.12, 0.4, n)

    def all_of(v):
        return np.full(n, float(v))

    vesicles = np.stack(
        [
            f.x * UM + r * np.cos(t),
            f.y * UM + r * np.sin(t),
            z,
            size,
            all_of(VESICLE),
            all_of(f.layer),
        ],
        axis=1,
    )
    return np.concatenate([np.array(drops, dtype=float).reshape(-1, 6), vesicles])


def worm_organs(along: float, radius: float, cell_id: int = 0) -> tuple:
    """The radius (um) of a worm's gut and of the channel down it, at a share
    `along` its length where its body is `radius` um: the pharynx with its
    bulbs, the intestine behind it, (0, 0) past either end of them."""
    if WORM_PHARYNX[0] <= along < WORM_PHARYNX[1]:
        wide = 0.28 + sum(
            w * np.exp(-0.5 * ((along - at) / run) ** 2) for at, run, w in WORM_BULBS
        )
        return wide * radius, 0.25
    if WORM_INTESTINE[0] <= along <= WORM_INTESTINE[1]:
        swell = 0.3 * np.sin(40.0 * along + cell_id)
        return WORM_GUT * radius, WORM_LUMEN * (1 + swell) * radius
    return 0.0, 0.0


def along_intestine(along: float) -> bool:
    """Whether a share `along` a worm is where its intestine is."""
    return WORM_INTESTINE[0] <= along <= WORM_INTESTINE[1]


def _worm_inclusions(scene: "SampleScene", f: "SceneFeature") -> tuple:
    """What lies in one ball of a worm's body: its gut and the channel down
    it as balls along its heading (x, y, z, radius um, material, which of a
    column's organelle pieces), and the granules in the gut's wall and the
    vesicles outside it, as `_inclusions` gives them."""
    r = f.sigma * UM
    gut, lumen = worm_organs(f.along, r, f.cell_id)
    fx, fy = f.x * UM, f.y * UM
    z = film_top(scene) + f.base * UM + 0.5 * f.height * UM
    c, s = np.cos(f.angle), np.sin(f.angle)
    tubes = []
    for d in (-WORM_STEP / 3, 0.0, WORM_STEP / 3):
        if gut > 0:
            tubes.append((fx + d * c, fy + d * s, z, gut, GUT, 2))
            tubes.append((fx + d * c, fy + d * s, z, lumen, LUMEN, 1))
    rng = np.random.default_rng(
        [
            int(scene.seed) & 0x7FFFFFFF,
            139,
            int(f.cell_id) & 0x7FFFFFFF,
            int(round(f.along * 1e5)),
        ]
    )
    small = []
    # (how many, from and to how far off the middle line, what)
    rings = [(4, gut + 0.3, r - 0.6, VESICLE)]
    if along_intestine(f.along):
        rings.append((6, lumen + 0.3, gut - 0.3, DROPLET))
    for mean, lo, hi, what in rings:
        if hi <= lo:
            continue
        for _ in range(int(rng.poisson(mean))):
            off, turn = rng.uniform(lo, hi), rng.uniform(0, 2 * np.pi)
            d = rng.uniform(-0.5, 0.5) * WORM_STEP
            side = off * np.cos(turn)
            small.append(
                (
                    fx + d * c - side * s,
                    fy + d * s + side * c,
                    z + off * np.sin(turn),
                    rng.uniform(0.12, 0.35),
                    what,
                    0,
                )
            )
    return tubes, small


def _place(balls: np.ndarray, ax: _Axis, ay: _Axis, pieces, room) -> None:
    """Put the balls in a cell's cytoplasm into the columns' organelle
    pieces (`pieces`: bottoms, tops and materials, each (layers, rows,
    columns)), many at a time. Each ball is kept inside its cell: over
    `room[0]` and under `room[1]`, which are heights or the cells' own
    (layers, rows, columns), `room[2]` giving the cell layer of a ball's
    layer. Where two balls share a column of a layer the first has it."""
    o_lo, o_hi, o_is = pieces
    floor, roof, own = room
    _, height, width = o_lo.shape
    x, y, zc, r = balls[:, 0], balls[:, 1], balls[:, 2], balls[:, 3]

    def first(axis, at):
        # the grid point before the first that can lie in each ball
        a = (at - r - float(axis.v[0])) / axis.step
        b = (at + r - float(axis.v[0])) / axis.step
        return np.floor(np.minimum(a, b)).astype(np.int64) - 1

    span = 2 * r / np.array([[abs(ax.step)], [abs(ay.step)]])
    reach = np.ceil(span).astype(np.int64) + 4  # grid points a ball can span
    near = (first(ax, x) < width) & (first(ax, x) + reach[0] >= 0)
    near &= (first(ay, y) < height) & (first(ay, y) + reach[1] >= 0)
    balls, reach = balls[near], reach[:, near]
    if not len(balls):
        return
    # as many balls at once as keeps the work in a few million points
    wide, tall = int(reach[0].max()), int(reach[1].max())
    many = int(np.clip(BALLS_AT_ONCE // (wide * tall), 1, 50_000))
    for start in range(0, len(balls), many):
        x, y, zc, r, what, layer = balls[start : start + many].T
        layer = layer.astype(np.int64)
        cols = first(ax, x)[:, None] + np.arange(wide)
        rows = first(ay, y)[:, None] + np.arange(tall)
        in_c, in_r = (cols >= 0) & (cols < width), (rows >= 0) & (rows < height)
        cols, rows = np.clip(cols, 0, width - 1), np.clip(rows, 0, height - 1)
        d2 = (r * r)[:, None, None] - ((ax.v[cols] - x[:, None]) ** 2)[:, None, :]
        d2 = d2 - ((ay.v[rows] - y[:, None]) ** 2)[:, :, None]
        inside = (d2 > 0) & in_r[:, :, None] & in_c[:, None, :]
        b, kr, kc = np.nonzero(inside)
        i, j, n = rows[b, kr], cols[b, kc], layer[b]
        t = np.sqrt(d2[b, kr, kc]).astype(np.float32)
        top, bottom = zc[b] + t, zc[b] - t
        if own is None:
            keep = top < roof[i, j] - 0.1
            under = floor
        else:
            cell = own(n)
            under = floor[cell, i, j] + 0.1
            keep = (top < roof[cell, i, j] - 0.1) & (bottom > under)
            under = under[keep]
        keep_at = np.flatnonzero(keep)
        at = (n[keep_at] * height + i[keep_at]) * width + j[keep_at]
        free = o_hi.reshape(-1)[at] < NONE / 2
        keep_at, at = keep_at[free], at[free]
        if own is not None:
            under = under[free]
        # the first ball to reach a column of a layer has it
        at, k = np.unique(at, return_index=True)
        keep_at = keep_at[k]
        if own is not None:
            under = under[k]
        o_lo.reshape(-1)[at] = np.maximum(bottom[keep_at], under)
        o_hi.reshape(-1)[at] = top[keep_at]
        o_is.reshape(-1)[at] = what[b[keep_at]]


def columns(scene: "SampleScene", x: np.ndarray, y: np.ndarray, step) -> dict:
    """The stack of pieces at every point of a grid of world points, x (W,)
    and y (P,) in um; `step` is the sampling along (columns, rows). Each
    piece's top is an array (P, W), NONE where there is none."""
    X, Y = np.meshgrid(x, y)
    sx, sy = step
    f32 = np.float32
    seed = int(scene.seed)
    waffle = scene.preparation in SLABS
    # a worm or an embryo is one body, in the first layer, with nuclei at
    # every height
    worm = waffle and scene.cell_type == "celegans"
    embryo = waffle and scene.cell_type == "drosophila"
    one = worm or embryo
    film = film_top(scene)

    def support(xs, ys):
        """The film's masks, its broken holes and its cracks."""
        xs, ys = xs / UM, ys / UM
        return (
            *scene.film_masks(xs, ys),
            scene.broken_hole_mask(xs, ys),
            scene.crack_depth(xs, ys),
        )

    bars, holes, rips, rim, beyond, broken, crack = sim_view.by_rows(support, X, Y)
    metal = bars | rim
    # a broken hole has no ice across it; a whole one does
    gone = rips | beyond | (broken & ~metal)
    holes = holes & ~gone
    crack = crack * ~metal
    waves = fbm(X, Y, (210.0, 120.0, 65.0), (0.4, 0.28, 0.1), seed + 11)
    if waffle:
        # the ice is a slab pressed flat by the hat: it dips a little in each
        # square, and carries the hat's polishing lines
        # (a carrier has no bars: its metal is the wall of its cavity)
        stand = -film if scene.preparation == "carrier" else WAFFLE_BAR
        bar_top = min(film + stand, -WAFFLE_SKIN)
        weight = _gauss(metal.astype(f32), (4.0 / sy, 4.0 / sx))
        ice = 0.5 * waves - WAFFLE_SAG * (1 - weight)
        finest = max(sx, sy)
        ice = ice - sim_view.by_rows(lambda a, b: _scratches(scene, a, b, finest), X, Y)
    else:
        # the ice is one sheet: slow waves, and a broad uneven ridge over each bar
        weight = _gauss(metal.astype(f32), (2.5 / sy, 2.5 / sx))
        swell = np.clip(1 + fbm(X, Y, (90.0, 37.0), (0.35, 0.2), seed + 23), 0.3, 1.8)
        ridge = BAR_RISE * swell * weight
        # a grid with thick ice: the bars and the cells are under it, and
        # show in its surface only faintly
        more = scene.ice_over(X / UM, Y / UM)
        if more is not None:
            ridge = np.where(more > 0, THICK_ICE_RELIEF * ridge, ridge) + more
        ice = ridge + waves

    shape = X.shape
    dome = np.zeros(shape, dtype=f32)  # how far the cells stand, by outline
    cell_id = np.full(shape, -1, dtype=np.int32)
    n_lo = np.zeros(shape, dtype=f32)
    n_hi = np.full(shape, NONE, dtype=f32)
    plate = np.zeros(shape, dtype=f32)
    bulge = np.zeros(shape, dtype=f32)  # where a nucleus lies
    lift = np.zeros(shape, dtype=f32)  # the ice over the smooth-domed cells
    skirt = np.zeros(shape, dtype=bool)  # where an adherent cell is spread
    grains = []
    inclusions = []  # arrays of balls, a row each
    tubes = []  # a worm's gut: balls that run together
    cores = []  # an embryo's yolk
    # the cells suspended in a waffle's slab, a layer at a time
    layers = range(LAYERS if waffle else 0)
    s_lo = list(np.full((len(layers), *shape), -NONE, dtype=f32))
    s_hi = list(np.full((len(layers), *shape), NONE, dtype=f32))
    s_id = [np.full(shape, -1, dtype=np.int32) for _ in layers]
    sn_lo = [np.full(shape, -NONE, dtype=f32) for _ in layers]
    sn_hi = [np.full(shape, NONE, dtype=f32) for _ in layers]
    fine = max(sx, sy) <= ORGANELLE_STEP
    x_lo, x_hi, y_lo, y_hi = x.min(), x.max(), y.min(), y.max()
    ax, ay = _Axis(x), _Axis(y)
    for f in scene.features:
        sigma = f.sigma * UM
        reach = (4.0 if f.sharpness < 2 else 2.2) * sigma * (1 + f.wobble) + 1.0
        if f.kind == "contamination":
            reach = max(reach, CLUMP_REACH)
        if waffle and f.kind == "cell":
            reach = 1.1 * sigma * (1 + f.wobble) + 0.2  # a ball: all inside its outline
        fx, fy = f.x * UM, f.y * UM
        if fx + reach < x_lo or fx - reach > x_hi:
            continue
        if fy + reach < y_lo or fy - reach > y_hi:
            continue
        box = _box(ax, ay, fx, fy, reach)
        if box is None:
            continue
        if waffle and f.kind == "cell":
            # a ball of a cell, or of its nucleus, afloat in the ice
            r2 = _radius2(f, X[box] - fx, Y[box] - fy)
            inside = r2 < 1
            half = 0.5 * f.height * UM
            mid = film + f.base * UM + half
            t = (half * np.sqrt(np.clip(1 - r2, 0, None))).astype(f32)
            if f.part == "yolk":
                cores.append((box, inside, mid - t, mid + t))
                continue
            if f.part == "nucleus":
                lo, hi = sn_lo[f.layer], sn_hi[f.layer]
            else:
                lo, hi = s_lo[f.layer], s_hi[f.layer]
                s_id[f.layer][box] = np.where(inside, f.cell_id, s_id[f.layer][box])
                if fine and worm:
                    gut, small = _worm_inclusions(scene, f)
                    tubes.extend(gut)
                    inclusions.append(np.array(small, dtype=float).reshape(-1, 6))
                    if f.part == "body":  # the droplets the FM labels
                        n = len(scene._fm_cell_points(f, "droplets"))
                        inclusions.append(_inclusions(scene, f)[:n])
                elif fine and not embryo:
                    inclusions.append(_inclusions(scene, f))
            lo[box] = np.where(inside, np.minimum(lo[box], mid - t), lo[box])
            hi[box] = np.where(inside, np.maximum(hi[box], mid + t), hi[box])
            continue
        if f.kind == "fiducial" or f.part in ("sphere", "frost"):
            r = sigma * (1.0 if f.part == "sphere" else 1.2)
            # a fiducial's beads are bright; everything else on the ice is dark
            grains.append((fx, fy, r, 0.0 if f.kind != "fiducial" else -1.0))
            continue
        if f.kind == "contamination":
            grains.extend(_clump(f, seed))
            continue
        if f.part in ("body", "bud") and f.kind == "cell" and fine:
            inclusions.append(_inclusions(scene, f))
        r2 = _radius2(f, X[box] - fx, Y[box] - fy)
        if f.kind == "ice":
            # a slab with a hard edge, standing on the ice
            tall = PLATE[0] + (PLATE[1] - PLATE[0]) * f.wobble_phase / (2 * np.pi)
            side = np.clip((1 - np.sqrt(r2)) * sigma / PLATE_EDGE, 0, 1)
            plate[box] = np.maximum(plate[box], (tall * side).astype(f32))
        elif f.part == "body" and scene.cell_type == "rpe":
            # an epithelial cell: a smooth dome, the ice over it a little wider
            rr = np.sqrt(r2) / RPE_RADIUS
            tall = f.height * UM
            top = (tall * np.cos(0.5 * np.pi * np.minimum(rr, 1)) ** 2).astype(f32)
            higher = top > dome[box]
            cell_id[box] = np.where(higher & (top > 0.05), f.cell_id, cell_id[box])
            dome[box] = np.maximum(dome[box], top)
            over = tall * np.cos(0.5 * np.pi * np.minimum(rr / 1.2, 1)) ** 2
            lift[box] = np.maximum(lift[box], over)
        elif f.part in ("body", "bud", "neurite"):
            # a cell stands as tall as the scene says, else about as tall as
            # it is wide, up to what a spread cell reaches
            tall = min(2.4 * sigma * min(f.eccentricity, 1.0), CELL_SPREAD)
            if f.height > 0:
                tall = min(f.height * UM, CELL_MAX)
            if f.height > 0 or scene.cell_type != "mammalian":
                # a cell that stands up is round over the top, not a plateau
                top = tall * np.sqrt(np.clip(1 - r2 / ROUND_EDGE, 0, None))
            else:
                # an adherent cell: a broad low mound, each its own height,
                # running out into a thin skirt
                mound = MOUND[0] + (MOUND[1] - MOUND[0]) * f.wobble_phase / (2 * np.pi)
                top = tall * np.exp(-0.5 * r2**1.5) + mound * np.exp(-r2 / 0.5)
                skirt[box] |= top > 0.05
            top = top.astype(f32)
            higher = top > dome[box]
            cell_id[box] = np.where(higher & (top > 0.05), f.cell_id, cell_id[box])
            dome[box] = np.maximum(dome[box], top)
        elif f.part == "nucleus":
            # an ellipsoid inside the cell, a little off the film
            bulge[box] = np.maximum(bulge[box], np.exp(-0.5 * r2).astype(f32))
            # no two alike: its size, how high it sits, and sometimes lobes
            for ox, oy, size, rise in _lobes(f, seed):
                r2 = _radius2(f, X[box] - fx - ox, Y[box] - fy - oy)
                r2 = r2 / (NUCLEUS_RADIUS * size) ** 2
                half = min(0.8 * sigma * min(f.eccentricity, 1.0), 2.0) * size
                t = half * np.sqrt(np.clip(1 - r2, 0, None))
                inside = r2 < 1
                mid = film + rise + half
                first = inside & (n_hi[box] < NONE / 2)
                n_lo[box] = np.where(
                    inside,
                    np.where(first, mid - t, np.minimum(n_lo[box], mid - t)),
                    n_lo[box],
                )
                n_hi[box] = np.where(inside, np.maximum(n_hi[box], mid + t), n_hi[box])
    in_cell = dome > 0.05
    # a spread cell is thin, and stands up over its nucleus
    spread = in_cell & (skirt | (dome <= CELL_SPREAD + 0.01)) & (lift <= 0)
    dome = dome + NUCLEUS_BULGE * bulge * spread * np.clip(dome / CELL_SPREAD, 0, 1)
    blanket, close, over = sim_view.together(
        lambda: _gauss(dome, (ICE_BLANKET / sy, ICE_BLANKET / sx)),
        lambda: _gauss(dome, (ICE_CLOSE / sy, ICE_CLOSE / sx)),
        lambda: _gauss(in_cell.astype(f32), (2 * ICE_CLOSE / sy, 2 * ICE_CLOSE / sx)),
    )
    # the ice lies close over each cell, and in a broad swell over a group
    close = close + ICE_OVER_CELL * over
    rise = np.where(lift > 0, lift, np.maximum(blanket, close)).astype(f32)
    if not waffle and more is not None:
        buried = np.maximum(rise - more, THICK_ICE_RELIEF * rise)
        rise = np.where(more > 0, buried, rise).astype(f32)
    ice = ice + rise + plate
    # a crack in the film is a groove in thin ice, open along its middle
    thin = np.exp(-np.clip(ice, 0, None) / 1.5)
    ice = ice - CRACK * crack * thin
    gone = gone | ((crack * thin > 0.8) & ~in_cell)
    ice = np.minimum(ice, Z_MAX - 3.0).astype(f32)
    cell = np.where(in_cell, np.minimum(dome - ICE_OVER_CELL, ice - 0.3), NONE).astype(
        f32
    )
    n_hi = np.minimum(n_hi, cell - 0.15)

    # droplets and vesicles in the cytoplasm: each a ball, kept inside its cell
    kinds = max(len(layers), 1)
    o_lo = list(np.full((kinds, *shape), -NONE, dtype=f32))
    o_hi = list(np.full((kinds, *shape), NONE, dtype=f32))
    o_is = list(np.full((kinds, *shape), DROPLET, dtype=np.uint8))
    for box, inside, lo, hi in cores:
        # under everything else in the embryo
        o_lo[-1][box] = np.where(inside, lo, o_lo[-1][box])
        o_hi[-1][box] = np.where(inside, hi, o_hi[-1][box])
        o_is[-1][box] = np.where(inside, YOLK, o_is[-1][box])
    balls = np.concatenate(inclusions) if inclusions else np.zeros((0, 6))
    if waffle:
        own = (lambda layer: np.zeros_like(layer)) if one else (lambda layer: layer)
        room = (s_lo[0].base, s_hi[0].base, own)
    else:
        room = (film + 0.02, cell, None)
    if ax.even and ay.even and len(balls):
        _place(balls, ax, ay, (o_lo[0].base, o_hi[0].base, o_is[0].base), room)
        balls = balls[:0]
    balls = [(*b[:4], int(b[4]), int(b[5])) for b in balls]
    for n, (fx, fy, zc, r, what, layer) in enumerate(tubes + balls):
        if fx + r < x_lo or fx - r > x_hi or fy + r < y_lo or fy - r > y_hi:
            continue
        box = _box(ax, ay, fx, fy, r)
        if box is None:
            continue
        d2 = r * r - (X[box] - fx) ** 2 - (Y[box] - fy) ** 2
        t = np.sqrt(np.clip(d2, 0, None)).astype(f32)
        lo, hi, kind = o_lo[layer], o_hi[layer], o_is[layer]
        if waffle:
            own = 0 if one else layer
            floor, roof = s_lo[own][box] + 0.1, s_hi[own][box] - 0.1
        else:
            floor, roof = film + 0.02, cell[box] - 0.1
        inside = (d2 > 0) & (zc + t < roof)
        if waffle:
            inside &= zc - t > floor
        if n < len(tubes):
            # the balls of a gut run into one another: one piece
            lo[box] = np.where(inside, np.minimum(lo[box], zc - t), lo[box])
            hi[box] = np.where(inside, np.maximum(hi[box], zc + t), hi[box])
        else:
            inside &= hi[box] < NONE / 2
            lo[box] = np.where(inside, np.maximum(zc - t, floor), lo[box])
            hi[box] = np.where(inside, zc + t, hi[box])
        kind[box] = np.where(inside, what, kind[box])
    for layer in layers:
        # a nucleus lies inside its cell
        own = 0 if one else layer
        sn_lo[layer] = np.maximum(sn_lo[layer], s_lo[own] + 0.15)
        sn_hi[layer] = np.minimum(sn_hi[layer], s_hi[own] - 0.15)

    # particles rest on the ice: each grain a ball
    p_lo = np.full(shape, -NONE, dtype=f32)
    p_hi = np.full(shape, NONE, dtype=f32)
    p_id = np.full(shape, -1, dtype=np.int32)
    bead = np.zeros(shape, dtype=bool)
    for n, (fx, fy, r, lifted) in enumerate(grains):
        bright, lifted = lifted < 0, max(lifted, 0.0)
        box = _box(ax, ay, fx, fy, r)
        if box is None:
            continue
        rows, cols = (range(b.start, b.stop) for b in box)
        zc = float(ice[rows[len(rows) // 2], cols[len(cols) // 2]]) + 0.75 * r + lifted
        d2 = r * r - (X[box] - fx) ** 2 - (Y[box] - fy) ** 2
        inside = d2 > 0
        t = np.sqrt(np.clip(d2, 0, None)).astype(f32)
        p_lo[box] = np.where(inside, np.minimum(p_lo[box], zc - t), p_lo[box])
        p_hi[box] = np.where(inside, np.maximum(p_hi[box], zc + t), p_hi[box])
        p_id[box] = np.where(inside, n, p_id[box])
        if bright:
            bead[box] |= inside
    p_hi = np.minimum(p_hi, Z_MAX - 0.5)

    # where the film is torn, or past the grid, there is nothing
    for a in (ice, cell, n_hi, p_hi, *o_hi, *s_hi, *sn_hi):
        a[gone] = NONE
    surface = np.maximum(ice, p_hi)
    level = sim_view._smooth_top(
        np.where(gone, sim_view.VOID, ice),
        (FLOOR_SMOOTH / sy, FLOOR_SMOOTH / sx),
    )
    gis = scene.gis_thickness * UM
    coat = np.full(shape, NONE, dtype=f32)
    under = surface  # what the coat lies on
    if gis > 0:
        # the GIS lays a coat over everything, filling the fine detail in
        soft = max(gis, 0.3)
        smooth = sim_view._smooth_top(
            np.where(gone, sim_view.VOID, surface), (soft / sy, soft / sx)
        )
        coat = np.where(gone, NONE, np.maximum(surface, smooth) + gis).astype(f32)
        level = level + gis
        # it grows in from the edge of a hole or a rip, and closes a small one
        open_ = gone & ~beyond
        if open_.any():
            far, (iy, ix) = ndi.distance_transform_edt(
                gone, sampling=(sy, sx), return_indices=True
            )
            bridged = open_ & (far < BRIDGE * gis)
            # thinner and lower the further out it hangs
            reach = np.clip(far / (BRIDGE * gis), 0, 1)
            over = coat[iy, ix] - SAG * far
            under = np.where(bridged, over - gis * (1 - 0.6 * reach), under)
            coat = np.where(bridged, over, coat).astype(f32)
    if waffle:
        # the bars stand on the film, in the slab; the ice starts on top of them
        standing = metal & ~gone
        # no line in the ice goes down to the metal
        bar_top = np.minimum(bar_top, ice - 0.5 * WAFFLE_SKIN)
        bar = (film, np.where(standing, bar_top, NONE).astype(f32))
        ice_from = np.where(standing, bar_top, film).astype(f32)
        # how much of a bar shows through the ice over it
        weight = weight * np.exp(min(film + stand, 0.0) / BAR_DEPTH)
    else:
        # the bars hang under the film
        bar = (
            film - FILM_THICKNESS - BAR_THICKNESS,
            np.where(metal & ~gone, film - FILM_THICKNESS, NONE).astype(f32),
        )
        ice_from = film
    # a layer with nothing in it: no piece, anywhere
    empty = np.full(shape, NONE, dtype=f32)
    pieces = {}
    for n in range(LAYERS):
        there = n < len(layers)
        pieces[NUCLEI[n]] = (sn_lo[n], sn_hi[n]) if there else (0.0, empty)
        pieces[CELLS[n]] = (s_lo[n], s_hi[n]) if there else (0.0, empty)
        pieces[ORGANELLES[n]] = (o_lo[n], o_hi[n]) if n < kinds else (0.0, empty)
        pieces[ORGANELLES[n] + "_is"] = o_is[min(n, kinds - 1)]
    if waffle:
        # the cell nearest the top of each column says whose it is
        for n in layers:
            cell_id = np.where(s_id[n] >= 0, s_id[n], cell_id)
            cell = np.where(s_hi[n] > NONE / 2, s_hi[n], cell)
        in_cell = cell > NONE / 2
    else:
        pieces["nucleus"] = (n_lo, n_hi)
        pieces["cell"] = (film, cell)
    return {
        "coat": (under, coat),
        "particle": (p_lo, p_hi),
        **pieces,
        "ice": (ice_from, ice),
        "film": (
            film - FILM_THICKNESS,
            np.where(gone | holes, NONE, film).astype(f32),
        ),
        "bar": bar,
        "surface": np.maximum(surface, coat),
        # what a pattern's depth is measured from: the top without its bumps
        "level": level.astype(f32),
        "cell_id": cell_id,
        "cell_top": cell,
        "cell_ids": s_id if waffle else [cell_id],
        "particle_id": p_id,
        "bead": bead,
        "rise": rise,  # how far the ice stands up over the cells
        # a cell under its ice, by how thin that ice is: soft at its edge
        "cell_under": _gauss(
            np.where(in_cell, np.exp(-np.clip(ice - cell, 0, None) / CELL_DEPTH), 0.0),
            (0.6 / sy, 0.6 / sx),
        ).astype(f32),
        "bar_weight": weight,
        # thin ice across a hole in the film, with no cell on it
        "plate": np.clip(plate / PLATE[0], 0, 1),
        "hole": (holes & ~in_cell) * np.exp(-np.clip(ice, 0, None) / 2.0).astype(f32),
    }


def _removed(scene: "SampleScene", X, Y, col: dict) -> list:
    """What each milled pattern removes: per pattern, the rows and columns it
    reaches and, there, the heights (from, to) it takes out of each column,
    with how its face shades. Kept with the columns, so only patterns milled
    since the last call are worked out."""
    done = col.get("removed")
    regions = list(scene.milled)
    if (
        done is None
        or len(done[0]) > len(regions)
        or any(a is not b for a, b in zip(done[0], regions))
    ):
        done = ([], [])
    out = list(done[1])
    surface, level = col["surface"], col["level"]
    amp = _curtaining(scene)
    x = X[0]
    grain = col["particle"][1] > NONE / 2
    for region in regions[len(done[0]) :]:
        cut = region.beam_cut
        pieces = getattr(region, "face", None)
        floor = None
        if pieces is not None:
            # damage: shapes on the lamella's face, through its thickness
            a, b = sim_view._cut_range(scene, region, X, Y)
            inside = np.zeros(X.shape, dtype=bool)
            for piece in pieces:
                inside |= scene._polygon_mask(piece, X, Y)
            b = np.where(inside, b, a - 1.0)
        else:
            a, b = sim_view._cut_range(scene, region, X, Y, surface)
            # a pattern cuts only as deep as it was set to
            stop = np.minimum(surface, level - region.depth * UM)
            floor = stop > a
            a = np.maximum(a, stop)
            if amp > 0 and cut is not None and abs(cut.k) > 0.05:
                # curtaining grooves the cut: its edges wander, more further down
                grow = GROOVE * amp / abs(cut.k)
                a = a + curtain(scene, x) * grow * np.clip((surface - a) / 2.5, 0, 1)
                b = b - curtain(scene, x, 37.3) * grow * np.clip(
                    (surface - b) / 2.5, 0, 1
                )
        hit = b > a
        if not hit.any():
            continue
        rows = np.nonzero(hit.any(axis=1))[0]
        cols = np.nonzero(hit.any(axis=0))[0]
        box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        # a particle the milling beam passed through leaves a stronger streak
        hard = (grain[box] & hit[box]).any(axis=0)
        a = np.where(hit, a, 1.0)[box].astype(np.float32)
        b = np.where(hit, b, 0.0)[box].astype(np.float32)
        inside = hit[box]
        floor = None if floor is None else (floor & hit)[box]
        outline = cut.polygon if cut is not None else region.points * UM
        edges = np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1)
        out.append(
            {
                "box": box,
                "from": a,
                "to": b,
                # the heights each of its rows is cut between, and the tops
                # of the columns it reaches: what a walk can skip by
                "row_from": np.where(inside, a, np.inf).min(axis=1),
                "row_to": np.where(inside, b, -np.inf).max(axis=1),
                "tops": (float(surface[box].min()), float(surface[box].max())),
                # a narrow cut lets few electrons back out
                "opening": 0.3
                if pieces is not None
                else float(np.clip(edges.min() / 9.0, 0.15, 1.0)),
                "outline": outline,
                # where it stopped at its depth: a floor, this wide
                "floor": floor,
                "span": float(edges.min()),
                "view": None if cut is None else (cut.turn, cut.fs, cut.k),
                "halo": region.halo * UM,
                "rim": pieces is None and not getattr(region, "scan", False),
                "hard": hard,
            }
        )
    col["removed"] = (regions, out)
    return out


def _curtaining(scene) -> float:
    """How strong curtaining is now: a GIS coat takes most of it away."""
    return float(scene.curtaining * np.exp(-scene.gis_thickness * UM / 0.5))


def curtain(scene, x, shift: float = 0.0) -> np.ndarray:
    """Curtaining across a cut, -1..1 at each world x (um): streaks of
    uneven milling, fixed to the sample."""
    seed = int(scene.seed) % 1000

    def noise(u, scale, k):
        i = np.floor(u / scale)
        f = u / scale - i
        f = f * f * (3 - 2 * f)
        h0 = np.modf(np.sin((i + k) * 12.9898 + seed) * 43758.5453)[0]
        h1 = np.modf(np.sin((i + 1 + k) * 12.9898 + seed) * 43758.5453)[0]
        return np.abs(h0) * (1 - f) + np.abs(h1) * f

    u = np.asarray(x, dtype=np.float64) + shift
    n = 0.55 * noise(u, 0.22, 3) + 0.3 * noise(u, 0.6, 17) + 0.15 * noise(u, 1.7, 41)
    return np.clip((n - 0.5) * 3.2, -1.0, 1.0)


def _either_side(z: float):
    """The float32 numbers nearest `z` at or under it and at or over it: a
    float32 `a` has a <= z just when a <= the first, and a >= z just when
    a >= the second, and comparing like with like is quicker."""
    near = np.float32(z)
    under = near if near <= z else np.nextafter(near, np.float32(-np.inf))
    over = near if near >= z else np.nextafter(near, np.float32(np.inf))
    return under, over


def _walk(col: dict, removed: list, z, shift, rows: slice, cols: slice):
    """What each pixel's beam meets first: the level and the material, over
    image rows `rows` and columns `cols`. Row r of the image at level q shows
    sample row r + shift[q]; the highest level with something solid there is
    the first the beam meets. The levels are walked from the top down, and
    only over the part of the image whose beams have met nothing yet."""
    height, width = rows.stop - rows.start, cols.stop - cols.start
    hit_q = np.full((height, width), -1, dtype=np.int16)
    hit_m = np.zeros((height, width), dtype=np.uint8)
    dz = z[1] - z[0]
    surface = col["surface"]
    pieces = []
    for k in SLOTS[::-1]:
        lo, hi = col[k]
        lo = lo if np.ndim(lo) == 0 else lo[:, cols]
        hi = hi[:, cols]
        what = col[k + "_is"][:, cols] if k in ORGANELLES else MATERIAL[k]
        pieces.append((float(np.min(lo)), float(np.max(hi)), lo, hi, what))
    level = np.zeros((height, width), dtype=np.uint8)
    done = np.zeros((height, width), dtype=bool)
    # the rows and columns still open, within the window
    r_lo, r_hi, c_lo, c_hi = 0, height, 0, width
    walked = 0
    for q in range(len(z) - 1, -1, -1):
        zq = z[q]
        here = [p for p in pieces if not (zq < p[0] or zq >= p[1])]
        if not here:
            continue
        sl = slice(shift[q] + rows.start + r_lo, shift[q] + rows.start + r_hi)
        cs = slice(c_lo, c_hi)
        part = (slice(r_lo, r_hi), cs)
        lev = level[part]
        lev[:] = VOID
        # the level's height as the columns' own kind of number: the nearest
        # at or under it and at or over it tell the same as the height does
        z_lo, z_hi = _either_side(zq)
        for _, _, lo, hi, what in here:
            if hi.dtype != np.float32:
                m = ((lo if np.ndim(lo) == 0 else lo[sl, cs]) <= zq) & (zq < hi[sl, cs])
            elif np.ndim(lo) == 0:
                m = hi[sl, cs] > z_lo if lo <= zq else np.zeros(lev.shape, dtype=bool)
            elif lo.dtype == np.float32:
                m = (lo[sl, cs] <= z_lo) & (hi[sl, cs] > z_lo)
            else:
                m = (lo[sl, cs] <= zq) & (hi[sl, cs] > z_lo)
            np.copyto(lev, what if np.ndim(what) == 0 else what[sl, cs], where=m)
        left = cols.start + c_lo
        for cut in removed:
            r, c = cut["box"]
            r0, r1 = max(r.start, sl.start), min(r.stop, sl.stop)
            c0, c1 = max(c.start, left), min(c.stop, cols.start + c_hi)
            if r1 <= r0 or c1 <= c0:
                continue
            # only the rows this cut takes this level out of
            span = slice(r0 - r.start, r1 - r.start)
            reach = np.flatnonzero(
                (cut["row_from"][span] <= zq + dz) & (zq <= cut["row_to"][span])
            )
            if not len(reach):
                continue
            r0, r1 = r0 + int(reach[0]), r0 + int(reach[-1]) + 1
            mine = (slice(r0 - sl.start, r1 - sl.start), slice(c0 - left, c1 - left))
            theirs = (
                slice(r0 - r.start, r1 - r.start),
                slice(c0 - c.start, c1 - c.start),
            )
            # the top of a column is tested at its true height, so a cut
            # meets the surface along a smooth line
            zz = zq
            if cut["tops"][0] - dz < zq < cut["tops"][1]:
                top = surface[r0:r1, c0:c1]
                zz = np.where((top > zq) & (top - zq < dz), top, zq)
            if np.ndim(zz) == 0 and cut["from"].dtype == np.float32:
                gone = (cut["from"][theirs] <= z_lo) & (cut["to"][theirs] >= z_hi)
            else:
                gone = (cut["from"][theirs] <= zz) & (zz <= cut["to"][theirs])
            lev[mine][gone] = VOID
        solid = (lev > 0) & ~done[part]
        np.putmask(hit_q[part], solid, q)
        np.copyto(hit_m[part], lev, where=solid)
        done[part] |= solid
        walked += 1
        if walked % 8 == 0:
            # close in on what is still open
            still = ~done[part]
            open_rows = np.flatnonzero(still.any(axis=1))
            if not len(open_rows):
                break
            open_cols = np.flatnonzero(still.any(axis=0))
            r_lo, r_hi = r_lo + int(open_rows[0]), r_lo + int(open_rows[-1]) + 1
            c_lo, c_hi = c_lo + int(open_cols[0]), c_lo + int(open_cols[-1]) + 1
    return hit_q, hit_m


def _walk_wide(col: dict, removed: list, z, shift, rows: slice, cols: slice):
    """`_walk`, with a wide window walked a band of columns at a time on
    several threads: a column's beams meet what they meet whatever its
    neighbours do."""
    size = (rows.stop - rows.start) * (cols.stop - cols.start)
    bands = min(sim_view.WORKERS, cols.stop - cols.start, size // sim_view.BAND_LEAST)
    if bands < 2:
        return _walk(col, removed, z, shift, rows, cols)
    edges = np.linspace(cols.start, cols.stop, bands + 1).astype(int)
    parts = sim_view.together(
        *(
            partial(_walk, col, removed, z, shift, rows, slice(a, b))
            for a, b in zip(edges[:-1], edges[1:])
        )
    )
    return tuple(np.concatenate(p, axis=1) for p in zip(*parts))


def _seen(col: dict, removed: list, z, shift, height: int):
    """The walk over a whole view. The sample as it was before any milling is
    walked once and kept with its columns; a milled frame walks again only
    the part of the image where a cut took away what the beam met."""
    width = col["surface"].shape[1]
    kept = col.get("walk")
    if kept is None or kept[0] != (height, len(z)):
        whole = _walk_wide(col, [], z, shift, slice(0, height), slice(0, width))
        kept = col["walk"] = ((height, len(z)), whole)
    hit_q, hit_m = kept[1]
    if not removed:
        return hit_q, hit_m
    dz = z[1] - z[0]
    todo = []
    for cut in removed:
        r, c = cut["box"]
        # sample row s shows in image row s - shift[q], for every level q
        rows = slice(
            max(0, r.start - int(shift.max())), min(height, r.stop - int(shift.min()))
        )
        if rows.stop <= rows.start:
            continue
        # a beam that met something the cut left alone still meets it: only
        # the pixels whose piece may be gone are walked again
        q = hit_q[rows, c]
        at = np.arange(rows.start, rows.stop)[:, None] + shift[np.maximum(q, 0)]
        met = np.nonzero((q >= 0) & (at >= r.start) & (at < r.stop))
        zq = z[q[met]]
        there = (at[met] - r.start, met[1])
        gone = (cut["from"][there] <= zq + dz + NEAR) & (zq - NEAR <= cut["to"][there])
        if not gone.any():
            continue
        i, j = met[0][gone], met[1][gone]
        todo.append(
            (
                slice(rows.start + int(i.min()), rows.start + int(i.max()) + 1),
                slice(c.start + int(j.min()), c.start + int(j.max()) + 1),
            )
        )
    if not todo:
        return hit_q, hit_m
    hit_q, hit_m = hit_q.copy(), hit_m.copy()
    # cuts that share columns are walked together, as one window
    todo.sort(key=lambda w: w[1].start)
    merged = []
    for rows, c in todo:
        if merged and c.start <= merged[-1][1].stop:
            last = merged[-1]
            merged[-1] = (
                slice(min(last[0].start, rows.start), max(last[0].stop, rows.stop)),
                slice(last[1].start, max(last[1].stop, c.stop)),
            )
        else:
            merged.append((rows, c))
    for rows, c in merged:
        q, m = _walk_wide(col, removed, z, shift, rows, c)
        hit_q[rows, c], hit_m[rows, c] = q, m
    return hit_q, hit_m


# ------------------------------------------------------------------- render
def trace(scene: "SampleScene", frame: ViewFrame, u, w, pix) -> dict:
    """What each pixel's beam meets, over content columns `u` and rows `w`
    (um): `material`, `kind` (0 nothing, 1 a top, 2 a cut face, 3 a wall) and
    height `z`, with what the shading needs. Rows run down the beam's view
    (see `flip`)."""
    fs, turn = max(frame.fs, 1e-3), frame.turn
    side = -1.0 if frame.k < 0 else 1.0
    kabs = abs(frame.k)
    height, width = len(w), len(u)
    # s = Y fs + kabs z runs down the beam's view; Y is the sampling axis on
    # the plane, the beam travelling toward +Y and down. One sample row per
    # image row, and the slab in levels no taller than a pixel row: a level
    # up is then a whole number of rows nearer the beam.
    s_lo = (side * w).min()
    dz = min(pix / kabs, LEVEL) if kabs > 1e-6 else LEVEL
    low = z_min(scene)
    z = low + (np.arange(int(np.ceil((Z_MAX - low) / dz))) + 0.5) * dz
    shift = np.round((Z_MAX - z) * kabs / pix).astype(np.int64)
    dy = pix / fs
    Y = (s_lo - Z_MAX * kabs) / fs + np.arange(height + shift.max() + 1) * dy
    xw = turn * u
    yw = side * turn * Y

    key = (
        scene.seed,
        round(float(xw[0]), 4),
        round(float(yw[0]), 4),
        width,
        len(Y),
        round(float(pix), 6),
        round(float(dy), 6),
        len(scene.features),
        id(scene.features),
        round(scene.gis_thickness * UM, 4),
        round(_curtaining(scene), 4),
    )
    cache = _cache(scene)
    col = cache.get(key)
    if col is None:
        col = cache[key] = columns(scene, xw, yw, (pix, dy))
        while len(cache) > CACHE_SIZE:
            cache.popitem(last=False)
    else:
        cache.move_to_end(key)
    removed = []
    if scene.milled:
        removed = _removed(scene, *np.meshgrid(xw, yw), col)
    hit_q, hit_m = _seen(col, removed, z, shift, height)

    seen = hit_q >= 0
    q = np.clip(hit_q, 0, len(z) - 1).astype(np.int64)
    i = np.arange(height)[:, None] + shift[q]
    cols = np.broadcast_to(np.arange(width), (height, width))
    zq = z[q]

    flat = i * width + cols

    def at(a):
        if np.ndim(a) == 0:
            return a
        return sim_view.by_rows(partial(np.take, a), flat)

    surface = at(col["surface"])
    # what stood over the piece met, before milling: nothing (its top shows),
    # something milled away (a cut face), or something still there (a wall)
    z_up = zq + dz
    above = np.zeros((height, width), dtype=bool)
    for k in SLOTS:
        lo, hi = col[k]
        above |= (at(lo) <= z_up) & (z_up < at(hi))
    top_of = np.zeros((height, width), dtype=np.float32)
    gx = np.zeros((height, width), dtype=np.float32)
    gy = np.zeros((height, width), dtype=np.float32)
    for k in ("ice", "particle", "coat"):
        m = hit_m == MATERIAL[k]
        if not m.any():
            continue
        hi = col[k][1]
        slope = hi if k == "ice" else np.where(hi > NONE / 2, hi, np.nan)
        d_y, d_x = np.gradient(slope, dy, pix)
        gx[m] = np.nan_to_num(d_x[i[m], cols[m]])
        gy[m] = np.nan_to_num(d_y[i[m], cols[m]])
        top_of[m] = hi[i[m], cols[m]]
    cut_above = np.zeros((height, width), dtype=bool)
    opening = np.ones((height, width), dtype=np.float32)
    lean = np.ones((height, width), dtype=np.float32)
    z_face = np.full((height, width), np.nan, dtype=np.float32)
    z_up = np.where((surface > z_up) & (surface - z_up < dz), surface, z_up)
    open_to = np.full((height, width), np.nan, dtype=np.float32)
    across = np.zeros((height, width), dtype=np.float32)
    span = np.zeros((height, width), dtype=np.float32)

    def over(cut):
        """The pixels a cut reaches, and what it removes above each."""
        rows, cs = cut["box"]
        m = seen & (i >= rows.start) & (i < rows.stop)
        m &= (cols >= cs.start) & (cols < cs.stop)
        a = cut["from"][i[m] - rows.start, cols[m] - cs.start]
        b = cut["to"][i[m] - rows.start, cols[m] - cs.start]
        return m, a, b

    for cut in removed:
        m, a, b = over(cut)
        if not m.any():
            continue
        # a level's rows are rounded, so the piece met may lie a level lower
        here = (a <= z_up[m] + dz) & (z_up[m] <= b)
        where = np.zeros((height, width), dtype=bool)
        where[m] = here
        cut_above |= where
        # the face under a cut lies where the cut ends: its exact height
        z_face[where] = a[here]
        open_to[where] = b[here]
        span[where] = 0.0
        if cut["floor"] is not None:
            floor = cut["floor"][
                i[m] - cut["box"][0].start, cols[m] - cut["box"][1].start
            ]
            span[where] = np.where(floor[here], cut["span"], 0.0)
        opening[where] = cut["opening"]
        # a face shades by how squarely this beam looks at it
        mill = np.pi / 2
        if cut["view"] is not None and cut["rim"]:
            mill = np.arcsin(np.clip(cut["view"][1], -1, 1))
            across[where] = abs(cut["view"][2])
        lean[where] = abs(np.sin(np.arcsin(min(fs, 1.0)) - mill))
    # patterns milled side by side make one trench: how open a face is to
    # the detector goes by all that was removed over it. A lamella polished in
    # many passes has a chain of them, followed to its end.
    reach = [over(cut) for cut in removed[::-1] if cut["rim"]]
    reach = [r for r in reach if r[0].any()]
    for _ in range(len(reach)):
        grew = False
        for m, a, b in reach:
            more = (a <= open_to[m] + dz) & (b > open_to[m])
            if more.any():
                where = np.zeros((height, width), dtype=bool)
                where[m] = more
                open_to[where] = b[more]
                grew = True
        if not grew:
            break
    wide = across > 0
    opening[wide] = np.clip(((open_to - z_face) * across)[wide] / 9.0, 0.15, 1.0)
    span[~cut_above] = 0.0
    kind = np.zeros((height, width), dtype=np.uint8)
    kind[seen & ~above] = 1
    kind[seen & above & cut_above] = 2
    kind[seen & above & ~cut_above] = 3
    # a sloping top is met through its side one level down: still a top,
    # unless it is met further under its own top than its slope takes it -
    # the side of a slab
    slope = (kind == 3) & np.isin(hit_m, (ICE, PARTICLE, COAT))
    drop = 2 * dz + WALL * np.hypot(gx, gy) * max(pix, dy)
    slope &= (hit_m == PARTICLE) | (top_of - zq < drop)
    kind[slope] = 1
    z_hit = np.where(kind == 1, np.minimum(top_of, zq + dz), zq)
    # what a cut face is made of, read at its exact height
    on_face = (kind == 2) & np.isfinite(z_face)
    if on_face.any():
        zf = np.where(on_face, z_face, zq)
        exact = np.zeros((height, width), dtype=np.uint8)
        for k in SLOTS[::-1]:
            lo, hi = col[k]
            m = (at(lo) <= zf) & (zf < at(hi))
            exact[m] = at(col[k + "_is"])[m] if k in ORGANELLES else MATERIAL[k]
        swap = on_face & (exact > 0)
        hit_m = np.where(swap, exact, hit_m)
        z_hit = np.where(swap, zf, z_hit)

    # whose cell each pixel's point lies in: where cells lie over one
    # another, the one the beam met
    cell_id = at(col["cell_id"])
    if len(col["cell_ids"]) > 1:
        for n, ids in enumerate(col["cell_ids"]):
            lo, hi = col[CELLS[n]]
            met = (at(lo) - dz <= z_hit) & (z_hit <= at(hi) + dz)
            cell_id = np.where(met, at(ids), cell_id)
    return {
        "material": hit_m,
        "kind": kind,
        "z": z_hit,
        "slope": (gx, gy),
        "surface": surface,
        "bar": at(col["bar_weight"]),
        "hole": at(col["hole"]),
        "plate": at(col["plate"]),
        # which cell lies under each pixel's point (-1 none), and its top
        "cell_id": cell_id,
        "cell_top": at(col["cell_top"]),
        "bead": at(col["bead"]),
        "cell_under": at(col["cell_under"]),
        "opening": opening,
        "floor": span,
        "lean": lean,
        "view": (fs, kabs),
        "x": xw,
        "y": yw[i],
        "removed": removed,
        "flip": side < 0,  # the image's rows run the other way
    }


def canvas(scene: "SampleScene", beam: str, frame: ViewFrame, u, w, pix, charged=True):
    """The view over content columns `u` and rows `w` (um, rows increasing
    down the image), shaded, and how much each pixel charges (None unless
    `charged`) - what sim_view.render lays out and finishes."""
    which = 0 if beam == "SEM" else 1
    hit = trace(scene, frame, u, w, pix)
    hit_m, kind, z_hit = hit["material"], hit["kind"], hit["z"]
    (gx, gy), (fs, kabs) = hit["slope"], hit["view"]
    shade = np.full(kind.shape, NOTHING[which], dtype=np.float32)
    mat_top = np.zeros(kind.shape, dtype=np.float32)
    mat_in = np.zeros(kind.shape, dtype=np.float32)
    for m, v in YIELD.items():
        mat_top[hit_m == m] = v[which]
        mat_in[hit_m == m] = INSIDE[m][which]
    yolk = hit_m == YOLK
    if yolk.any():
        x, y = np.broadcast_arrays(hit["x"][None, :], hit["y"])
        mat_in[yolk] *= _yolk(x[yolk], y[yolk], z_hit[yolk], int(scene.seed) + 613)
    # a top: the more the beam grazes it, the more electrons get out
    cosi = (fs + gy * kabs) / np.sqrt(1 + gx * gx + gy * gy)
    tilt = np.clip(fs / np.clip(cosi, 0.03, None), 0.0, 6.0) ** TILT[which]
    particle = hit_m == PARTICLE
    tilt = np.where(particle, np.clip(tilt, 0.8, 1.6), np.clip(tilt, 0.72, 1.4))
    top = kind == 1
    if which == 0 and scene.sputter_thickness > 0:
        # a sputtered metal coat gives a little more signal
        mat_top = mat_top * (1 + 0.12 * (1 - np.exp(-scene.sputter_thickness / 5e-9)))
    mat_top = np.where(particle & hit["bead"], BEAD[which], mat_top)
    shade[top] = (mat_top * tilt)[top]
    shading = float(scene.cell_shading)
    if shading > 0:
        a = np.radians(SIDE_FROM[which])
        side = -(gx * np.cos(a) + gy * np.sin(a)) / np.sqrt(1 + gx * gx + gy * gy)
        side = 1 + shading * SIDE_LIGHT[which] * side / np.sqrt(0.5)
        shade[top] *= np.clip(side, 0.4, 1.8)[top]
    if scene.surface_grain > 0:
        grain = sim_view.by_rows(
            lambda y: _grain(scene, {"x": hit["x"], "y": y}, pix, which), hit["y"]
        )
        shade[top] *= grain[top]
    # a bar under thin ice shows through
    bar = hit["bar"]
    under = top & np.isin(hit_m, (ICE, COAT))
    over_bar = bar * np.exp(-np.clip(z_hit, 0, None) / BAR_DEPTH)
    shade[under] *= (1 + BAR_UNDER[which] * over_bar)[under]
    shade[under] *= (1 - HOLE_UNDER[which] * hit["hole"])[under]
    # so does a cell: the ice over it is thin, and it charges a little
    cell_under = CELL_UNDER[which] + shading * (
        CELL_UNDER_SHADED[which] - CELL_UNDER[which]
    )
    shade[under] *= (1 + cell_under * hit["cell_under"])[under]
    # an ice plate's top is clean crystal: brighter than the sheet it lies on
    shade[under] *= (1 + PLATE_TOP[which] * hit["plate"])[under]
    # a cut face or a wall shows what it was cut from, darker further down
    depth = np.clip(hit["surface"] - z_hit, 0, None)
    inside = mat_in * (0.75 + 0.35 * hit["lean"]) * np.exp(-depth / 7.0)
    # a pattern's floor is a surface like any other, darker the more sunk
    span = hit["floor"]
    floor = span > 0
    sunk = 1 / (1 + (depth / np.where(floor, 0.5 * span, 1.0)) ** 2)
    # the first of it off the top still looks like the top
    fresh = np.exp(-depth / FRESH)
    level = fresh * mat_top + (1 - fresh) * FLOOR * mat_in
    level = level * np.clip(sunk, 0.2, 1.0)
    inside = np.where(floor, level, inside)
    opening = np.where(floor, 1.0, hit["opening"])
    removed, x = hit["removed"], hit["x"]
    amp = _curtaining(scene)
    if amp > 0 and removed:
        # curtaining: streaks down a cut face, each its own length
        hard = np.zeros(len(x), dtype=np.float32)
        for cut in removed:
            cs = cut["box"][1]
            hard[cs] = np.maximum(hard[cs], cut["hard"])
        weight = 1 + 1.5 * ndi.gaussian_filter1d(hard, max(1.0, 0.15 / pix))
        run = np.exp(-depth / (2.5 + 7.0 * np.abs(curtain(scene, x, 91.7))))
        streak = CURTAIN * amp * curtain(scene, x) * weight
        # fainter on a floor, which the beam did not graze
        run = np.where(floor, 0.3, run)
        inside = inside * np.clip(1 + streak * run, 0.25, 2.2)
    shade[kind >= 2] = (inside * opening)[kind >= 2]
    if removed:
        shade[top] *= (1 + RIM[which] * _rim(hit, pix))[top]
    # hollows are darker: fewer electrons reach the detector from a pit
    zs = np.maximum(np.where(kind > 0, z_hit, z_min(scene)), film_top(scene) - 1.0)
    pit = ndi.uniform_filter(zs, max(3, int(4.0 / pix))) - zs
    shade *= np.clip(1 - 0.09 * np.clip(pit, 0, 4), 0.6, 1.0)
    shade *= BRIGHTNESS[which] / sim_view.BRIGHTNESS
    if hit["flip"]:
        shade = shade[::-1]
    if not charged:
        return shade, None
    # what charges in the SEM: what stands up off the film, less over a bar
    charge = np.clip((z_hit - 0.6) / 3.0, 0, 1) * top
    calm = shading * (1 - CELL_CHARGE) * np.clip(2.5 * hit["cell_under"], 0, 1)
    charge = charge * (1 - calm)
    charge = (charge + 0.7 * (particle & top)) * (1 - 0.5 * bar)
    if which == 1:
        # the FIB also leaves patches of the ice charged, fixed to the sample
        x, y = np.broadcast_arrays(hit["x"][None, :], hit["y"])
        patch = sim_view.fbm(x, y, ICE_PATCH, (0.6, 0.4), int(scene.seed) + 977)
        charge = charge + ICE_CHARGE * np.clip(3.0 * patch - 0.6, 0, 1) * top * (
            1 - bar
        )
    charge = sim_view.gauss(np.clip(charge, 0, 1).astype(np.float32), 1.0 / pix)
    charge[~top] = 0
    return shade, charge[::-1] if hit["flip"] else charge


def _grain(scene, hit: dict, pix: float, which: int) -> np.ndarray:
    """The fine texture of a top, as a factor on its grey: a frosted surface
    is rough all over at well under a micron, with small dark specks sitting
    in it. It is what a focus score has to go on where nothing else is in
    view. Fixed to the sample, and only as fine as the view's pixels show."""
    x, y = np.broadcast_arrays(hit["x"][None, :], hit["y"])
    seed = int(scene.seed) + 4001
    rough = np.zeros(x.shape, dtype=np.float32)
    for k, (scale, amp) in enumerate(ROUGH):
        if scale < 2 * pix:  # below the sampling: it would only alias
            continue
        # each size on its own axes, so no lattice shows
        c, s = np.cos(0.7 + 1.9 * k), np.sin(0.7 + 1.9 * k)
        rough += amp * sim_view.value_noise(
            x * c - y * s, x * s + y * c, scale, seed + 101 * k
        )
    grain = float(scene.surface_grain)
    out = 1 + grain * GRAIN[which] * rough
    if SPECK_CELL >= 3 * pix:
        # one speck at most to a cell of the surface, anywhere in it
        i = np.floor(x / SPECK_CELL).astype(np.int64)
        j = np.floor(y / SPECK_CELL).astype(np.int64)
        h = [sim_view._hash(i, j, seed + 11 + n) for n in range(6)]
        r = SPECK_CELL * (0.07 + 0.28 * h[0] ** 2)
        room = SPECK_CELL - 2 * r
        dx = x - (i * SPECK_CELL + r + room * h[1])
        dy = y - (j * SPECK_CELL + r + room * h[2])
        # no two the same shape: each a little longer one way than the other
        c, s = np.cos(np.pi * h[3]), np.sin(np.pi * h[3])
        d = np.hypot(dx * c + dy * s, (dy * c - dx * s) * (1 + 0.5 * h[4]))
        inside = np.clip((r - d) / pix + 0.5, 0, 1) * (h[5] < SPECK_SHARE)
        dark = min(grain * SPECK[which], 0.9) * (0.5 + 0.5 * h[4])
        out = out * (1 - dark * inside)
    return np.clip(out, 0.1, None).astype(np.float32)


def _rim(hit: dict, pix: float) -> np.ndarray:
    """The glow round milled edges, 0..1.9 per pixel: electrons escape from
    an edge too. Measured on the surface, from each pattern's outline as its
    milling beam saw it; a spot burn's ring is narrower and brighter."""
    x, y, z = hit["x"], hit["y"], hit["z"]
    rim = np.zeros(z.shape, dtype=np.float32)
    idx = np.arange(len(x))
    for cut in hit["removed"]:
        if not cut["rim"]:
            continue
        width = 2 * cut["halo"] if cut["halo"] > 0 else RIM_WIDTH
        if cut["view"] is None:
            u, scale = x, 1.0
        else:
            turn, fs, k = cut["view"]
            u, scale = turn * x, 1.0 / max(abs(fs), 0.05)
        lo, hi = polygon_span(cut["outline"], u)
        ok = lo <= hi
        if not ok.any():
            continue
        first, last = idx[ok][0], idx[ok][-1]
        n = max(1, int(round(3 * width / pix)))
        sl = slice(max(0, first - n), min(len(x), last + n + 1))
        w = y[:, sl] if cut["view"] is None else turn * y[:, sl] * fs + k * z[:, sl]
        edge = np.clip(idx[sl], first, last)
        dw = np.maximum(lo[edge][None, :] - w, w - hi[edge][None, :])
        du = np.maximum(first - idx[sl], idx[sl] - last) * pix
        # a step in the milling view is 1 / sin longer on the surface
        d = np.hypot(np.clip(dw, 0, None) * scale, np.clip(du, 0, None)[None, :])
        glow = np.clip(1.8 * np.exp(-d / (0.5 * width)), 0, 1.25)
        glow = np.where(d < 3 * width, glow * (1.5 if cut["halo"] > 0 else 1.0), 0)
        rim[:, sl] = np.maximum(rim[:, sl], glow)
    return rim


def top(scene: "SampleScene", x: np.ndarray, y: np.ndarray, step) -> np.ndarray:
    """The height of the sample's top at a grid of world points (um), far
    below where there is nothing."""
    surface = columns(scene, x, y, step)["surface"]
    return np.where(surface > NONE / 2, surface, sim_view.VOID)


def surface(scene: "SampleScene", x: np.ndarray, y: np.ndarray, step=None):
    """The sample from straight above on a grid of world points, x (W,) and
    y (H,) in um, after milling: the height of its top (far below where there
    is nothing) and what is there (VOID, ICE, CELL, ...). Ice that lies over
    a cell is given as CELL: it says where the cells are."""
    view = Plan(scene, np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    z, mat = view.top()
    cell = view.col["cell"][1]
    mat = np.where((mat == ICE) & (cell > NONE / 2) & (cell < z), CELL, mat)
    return np.where(mat == VOID, sim_view.VOID, z).astype(np.float32), mat


def damage(
    scene, kind: str, severity: int, ends, slope: float, rng, thickness: float = 0.3
) -> list:
    """Damage to a thin lamella as shapes on its face, seen from above (world
    um): jagged bites out of its free edges, wandering cracks, or a torn hole
    with cracks running from it. `ends` are the world points of the two ends
    of the lamella's middle line on the plane z = 0; the lamella rises by
    `slope` per um of y from there. A thicker lamella (`thickness`, um)
    breaks more coarsely: its cracks gape wider."""
    gape = float(np.clip(thickness / CRACK_AT, 1.0, 3.0))
    (xa, ya), (xb, yb) = ends
    ts = np.arange(-60.0, 60.0, 0.05)

    def line(x):
        return ya + (yb - ya) * (x - xa) / (xb - xa) if xb != xa else ya

    def edges(x):
        # where the lamella meets the top (its front) and the film (its back)
        ys = line(x) + ts
        height = slope * ts
        surface = columns(scene, np.array([x]), ys, (0.05, 0.05))["surface"][:, 0]
        on = np.nonzero((height <= surface) & (height >= film_top(scene)))[0]
        if not len(on):
            return 0.0, 0.0
        front = on[np.argmax(height[on])]
        back = on[np.argmin(height[on])]
        return ts[front], ts[back]

    x0, x1 = min(xa, xb), max(xa, xb)
    width = x1 - x0
    front, back = edges(0.5 * (x0 + x1))
    inward = 1.0 if back >= front else -1.0

    def span(x):
        f, b = edges(x)
        return inward * f, inward * b

    pieces = []
    if kind == "ragged":
        for _ in range(9 * severity):
            x = rng.uniform(x0, x1)
            f, b = span(x)
            base, into = (f, 1) if rng.uniform() < 0.7 else (b, -1)
            half = rng.uniform(0.15, 0.9)
            deep = rng.uniform(0.4, 1.6) * severity * (rng.uniform() ** 1.5 + 0.25)
            skew = rng.uniform(-1, 1) * half
            pieces.append(
                np.array(
                    [
                        (x - half, base - into * 0.6),
                        (x + half, base - into * 0.6),
                        (x + skew + 0.25 * half, base + into * 0.8 * deep),
                        (x + skew, base + into * deep),
                    ]
                )
            )
            if rng.uniform() < 0.35:
                heading = (0 if into > 0 else np.pi) + rng.normal(0, 0.5)
                length = rng.uniform(1.0, 3.0) * severity
                pieces += _crack(
                    rng, x + skew, base + into * deep, heading, length, 0.08 * gape
                )
    elif kind == "crack":
        for _ in range(severity):
            x = rng.uniform(x0 + 0.15 * width, x1 - 0.15 * width)
            f, b = span(x)
            length = rng.uniform(0.5, 0.95) * (b - f)
            pieces += _crack(rng, x, f - 0.5, rng.normal(0, 0.25), length, 0.22 * gape)
    else:
        x = rng.uniform(x0 + 0.3 * width, x1 - 0.3 * width)
        f, b = span(x)
        d = f + rng.uniform(0.3, 0.6) * (b - f)
        size = min(1.3 * severity, 0.3 * width)
        for _ in range(5 + 2 * severity):
            a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0, 1.0) * size
            pieces.append(
                _blob(
                    rng,
                    x + r * np.cos(a),
                    d + 1.6 * r * np.sin(a),
                    rng.uniform(0.35, 0.8) * size,
                )
            )
        for _ in range(1 + severity):
            a = rng.uniform(0, 2 * np.pi)
            pieces += _crack(
                rng,
                x + 0.6 * size * np.sin(a),
                d + size * np.cos(a),
                a,
                rng.uniform(2.0, 6.0),
                0.12 * gape,
            )
    # from along-the-lamella back to world y
    return [
        np.stack([p[:, 0], line(p[:, 0]) + inward * p[:, 1]], axis=1) for p in pieces
    ]


def _blob(rng, x, d, radius, n=7):
    """An irregular convex piece round a point."""
    a = np.sort(rng.uniform(0, 2 * np.pi, n))
    r = radius * rng.uniform(0.55, 1.0, n)
    return np.stack([x + r * np.cos(a), d + r * np.sin(a)], axis=1)


def _crack(rng, x, d, heading, length, width=0.22):
    """A crack as thin pieces: it wanders, narrows to a tip, and may fork."""
    pieces = []
    steps = max(3, int(length / 0.9))
    for i in range(steps):
        step = rng.uniform(0.5, 1.3) * length / steps
        heading += rng.normal(0, 0.45)
        x1, d1 = x + step * np.sin(heading), d + step * np.cos(heading)
        w0 = width * (1 - i / steps) + 0.03
        w1 = width * (1 - (i + 1) / steps) + 0.03
        nx, nd = np.cos(heading), -np.sin(heading)
        pieces.append(
            np.array(
                [
                    (x - nx * w0, d - nd * w0),
                    (x + nx * w0, d + nd * w0),
                    (x1 + nx * w1, d1 + nd * w1),
                    (x1 - nx * w1, d1 - nd * w1),
                ]
            )
        )
        if i == steps // 3 and length > 4 and rng.uniform() < 0.7:
            turn = rng.choice([-1, 1]) * rng.uniform(0.6, 1.1)
            pieces += _crack(rng, x1, d1, heading + turn, 0.45 * length, 0.6 * width)
        x, d = x1, d1
    return pieces


# ------------------------------------------------------------------ from above
class Plan:
    """The sample from straight above, on a grid of world points x (W,) and
    y (H,) in um: its stacks and what milling removed. What the fluorescence
    view asks of the sample."""

    def __init__(self, scene: "SampleScene", x: np.ndarray, y: np.ndarray) -> None:
        self.x, self.y = x, y
        self.step = (
            abs(float(x[1] - x[0])) if len(x) > 1 else 1.0,
            abs(float(y[1] - y[0])) if len(y) > 1 else 1.0,
        )
        self.col = columns(scene, x, y, self.step)
        self.removed: list = []
        self.update(scene)

    def update(self, scene: "SampleScene") -> None:
        """Take in what was milled since."""
        self.removed = []
        if scene.milled:
            self.removed = _removed(scene, *np.meshgrid(self.x, self.y), self.col)

    def gone(self, z) -> np.ndarray:
        """Where the point at height z (um; one height, or one per sample)
        was milled away."""
        out = np.zeros(self.col["surface"].shape, dtype=bool)
        for cut in self.removed:
            zz = z if np.ndim(z) == 0 else z[cut["box"]]
            out[cut["box"]] |= (cut["from"] <= zz) & (zz <= cut["to"])
        return out

    def fraction(
        self, lo: float, hi: float, n: int = 24, lean: float = 0.0
    ) -> np.ndarray:
        """How much of each column between two heights was milled away. A
        view that looks along a tilted line (`lean`, rows it crosses per um
        of height) sees through each height where that line meets it."""
        heights = np.linspace(lo, hi, n)
        gone = [_rows(self.gone(z), lean * z) for z in heights]
        return np.mean(gone, axis=0).astype(np.float32)

    def gone_at(self, x, y, z) -> np.ndarray:
        """Whether loose points (um) were milled away, by the sample nearest
        each; a point off the grid was not."""
        x, y, z = (np.atleast_1d(np.asarray(v, dtype=float)) for v in (x, y, z))
        dx = self.x[1] - self.x[0] if len(self.x) > 1 else 1.0
        dy = self.y[1] - self.y[0] if len(self.y) > 1 else 1.0
        col = np.round((x - self.x[0]) / dx).astype(np.int64)
        row = np.round((y - self.y[0]) / dy).astype(np.int64)
        out = np.zeros(len(x), dtype=bool)
        for cut in self.removed:
            rows, cols = cut["box"]
            m = (row >= rows.start) & (row < rows.stop)
            m &= (col >= cols.start) & (col < cols.stop)
            if not m.any():
                continue
            a = cut["from"][row[m] - rows.start, col[m] - cols.start]
            b = cut["to"][row[m] - rows.start, col[m] - cols.start]
            out[m] |= (a <= z[m]) & (z[m] <= b)
        return out

    def top(self):
        """What is on top after milling: its height and material per sample."""
        z = self.col["surface"].copy()
        for _ in range(3):  # a cut may open onto another below it
            for cut in self.removed:
                t = z[cut["box"]]
                hit = (cut["from"] <= t) & (t <= cut["to"])
                z[cut["box"]] = np.where(hit, cut["from"] - 1e-3, t)

        def material(z):
            mat = np.zeros(z.shape, dtype=np.uint8)
            for k in SLOTS[::-1]:
                lo, hi = self.col[k]
                mat[(lo <= z) & (z <= hi) & (hi > NONE / 2)] = MATERIAL[k]
            return mat

        mat = material(z)
        # a cut that ends in a gap shows the next piece down
        below = np.full(z.shape, NONE, dtype=np.float32)
        for k in SLOTS:
            hi = self.col[k][1]
            below = np.maximum(below, np.where(hi < z, hi, NONE))
        z = np.where(mat == VOID, below, z)
        return z, np.where(mat == VOID, material(z), mat)


def plan(scene: "SampleScene", x: np.ndarray, y: np.ndarray) -> Plan:
    """The sample from above on a grid, kept between frames of one view."""
    key = (
        scene.seed,
        len(x),
        len(y),
        round(float(x[0]), 4),
        round(float(x[-1]), 4),
        round(float(y[0]), 4),
        round(float(y[-1]), 4),
        len(scene.features),
        id(scene.features),
        round(scene.gis_thickness * UM, 4),
        round(_curtaining(scene), 4),
    )
    kept = getattr(scene, "_solid_plan", None)
    if kept is None or kept[0] != key:
        kept = (key, Plan(scene, x, y))
        object.__setattr__(scene, "_solid_plan", kept)
    else:
        kept[1].update(scene)
    return kept[1]


# reflected light, relative to a grid bar
REFLECTANCE = {PARTICLE: 1.15, COAT: 0.8, BAR: 1.0, FILM: 0.5}
FRINGE = 0.42  # um; the height of ice between two fringes seen (550 nm light)


def reflectance(scene: "SampleScene", view: Plan, lean: float = 0.0) -> np.ndarray:
    """What the FM sees in reflected light, relative to a grid bar. The film
    is an uneven grey, with a bright dot where ice spans a hole. A cell's
    dome has a bright ring round its foot and fine broken fringes up its
    flank, each a step in the ice's height, fading to a soft grey middle.
    Bars are bright through the ice over them, particles brighter. A milled
    face is rough and dim with a bright ragged edge, and where the sample
    was milled through there is nothing. A view along a tilted line (`lean`,
    rows it crosses per um of height) sees each of these where that line
    first meets the sample, as the fluorescence does."""
    z, mat = view.top()
    col = view.col
    sx, sy = view.step
    X, Y = np.meshgrid(view.x, view.y)
    seed = int(scene.seed)
    solid = mat != VOID
    whole = solid & (z >= col["surface"] - 0.05)

    def noise(scale, k):
        return sim_view.value_noise(X, Y, scale, seed + k)

    # the open film: uneven, in slow patches and finer mottle
    out = 0.3 * np.clip(1 + 0.45 * noise(22.0, 301) + 0.2 * noise(5.0, 302), 0.3, 2.0)
    # a hole with ice across it is a small bright dot
    spot = _gauss(col["hole"], (0.45 / sy, 0.45 / sx)) ** 3
    out = out + 0.45 * spot

    # a cell's dome, by how far its ice stands up
    h = col["rise"] + 0.06 * noise(3.0, 303)
    dome = np.clip(h / 0.25, 0, 1)
    inner = 0.26 + 0.16 * np.clip(h / 4.0, 0, 1)
    # fringes too fine for this sampling wash out to their mean
    gy, gx = np.gradient(h, sy, sx)
    per_sample = np.hypot(gx * sx, gy * sy) / FRINGE
    seen = np.clip(1.5 - 3.0 * per_sample, 0, 1)
    fringe = np.cos(2 * np.pi * h / FRINGE)
    broken = np.clip(0.7 + 1.5 * noise(1.3, 304), 0, 1) * np.clip(
        0.85 + 1.0 * noise(6.0, 307), 0, 1
    )
    flank = np.exp(-((np.clip(h, 0, None) / 2.4) ** 2))
    inner = inner + 0.5 * fringe * broken * flank * seen
    # the ring round its foot, uneven along its length
    ring = np.exp(-(((h - 0.3) / 0.25) ** 2)) * np.clip(
        0.8 + 0.6 * noise(4.0, 305), 0.3, 1.4
    )
    inner = inner + 0.95 * ring
    out = out * (1 - dome) + inner * dome

    for m, v in REFLECTANCE.items():
        out[mat == m] = v
    # a bar shows through the ice over it
    bar = col["bar_weight"] * np.isin(mat, (ICE, COAT))
    out = out + bar * np.exp(-np.clip(z, 0, None) / BAR_DEPTH) * (1.0 - out)
    # a milled face is rough and dim; the edge it leaves is bright and ragged
    cut = (~whole).astype(np.float32)
    out = np.where(whole, out, 0.12 * out)
    near = _gauss(cut, (0.8 / sy, 0.8 / sx))
    edge = np.clip(near * 2.5, 0, 1) * whole
    out = out + 1.1 * edge * np.clip(0.6 + 0.9 * noise(1.2, 306), 0, 1.5)
    out[~solid] = 0.0
    out = out.astype(np.float32)
    return _along(out, z, solid, lean, film_top(scene)) if lean else out


SIDE = 0.6  # um; a line of sight that comes in this far under a top hit its side


def _along(
    values: np.ndarray, z: np.ndarray, solid: np.ndarray, lean: float, floor: float
):
    """`values` on a surface of height `z` (um), seen along a line that
    crosses `lean` rows per um of height: at each place in the view, the
    first of the surface the line meets coming down to `floor`, the
    sample's underside. Where it comes in under
    a top it meets a wall, which is dim; where it meets nothing there is
    nothing."""
    if not solid.any():
        return values
    step = min(0.25, 0.5 / abs(lean))
    top, bottom = float(z[solid].max()), min(float(z[solid].min()), floor)
    out = np.zeros_like(values)
    done = np.zeros(values.shape, dtype=bool)
    for level in np.arange(top, bottom - step, -step):
        rows = lean * level
        zs = _rows(z, rows)
        hit = _rows(solid, rows) & (zs >= level) & ~done
        if not hit.any():
            continue
        seen = _rows(values, rows)
        out[hit] = np.where(zs > level + SIDE, 0.12 * seen, seen)[hit]
        done |= hit
    return out


def _rows(a: np.ndarray, rows: float) -> np.ndarray:
    """`a` moved down by a whole number of rows, nothing coming in."""
    n = int(round(rows))
    if n == 0:
        return a
    out = np.zeros_like(a)
    if abs(n) < len(a):
        if n > 0:
            out[n:] = a[:-n]
        else:
            out[:n] = a[-n:]
    return out


def layer_heights(view: Plan) -> list:
    """The middle height (um) of the cells in each layer of a column's
    cells, None for a layer with none in view."""
    out = []
    for n in range(len(view.col["cell_ids"])):
        lo, top = view.col[CELLS[n]]
        there = top > NONE / 2
        lo = np.broadcast_to(np.asarray(lo, dtype=np.float32), top.shape)
        out.append(
            float(0.5 * (lo[there] + top[there]).mean()) if there.any() else None
        )
    return out


def cell_depth(
    view: Plan, levels: int = 12, lean: float = 0.0, dye=None, layer=None
) -> tuple:
    """How much cell is left in each column after milling (um), and which
    cell it is: what a dye through the whole cell shows from above. The
    nucleus keeps the dye out of part of it. Cells that lie over one another
    add up. With `dye` (how strongly each cell is dyed, given an array of
    cell ids) the depth is weighted by it, and with `lean` (rows a tilted
    line of sight crosses per um of height) it is what lies along each such
    line. With `layer`, only the cells of that layer of a waffle's slab."""
    col = view.col
    shape = col["surface"].shape
    depth = np.zeros(shape, dtype=np.float32)
    for n, ids in enumerate(col["cell_ids"]):
        if layer is not None and n != layer:
            continue
        lo, top = col[CELLS[n]]
        there = top > NONE / 2
        if not there.any():
            continue
        lo = np.broadcast_to(np.asarray(lo, dtype=np.float32), shape)
        tall = np.where(there, top - lo, 0.0).astype(np.float32)
        n_lo, n_hi = col[NUCLEI[n]]
        nucleus = np.where(n_hi > NONE / 2, np.clip(n_hi - n_lo, 0, None), 0.0)
        weight = 1.0 if dye is None else dye(ids)
        if lean:
            share = np.clip(1 - 0.45 * nucleus / np.maximum(tall, 1e-6), 0, 1)
            share = share * weight
            base, roof = float(lo[there].min()), float(top[there].max())
            m = max(2 * levels, int(np.ceil((roof - base) / 0.5)))
            dz = (roof - base) / m
            for z in base + (np.arange(m) + 0.5) * dz:
                here = there & (lo <= z) & (z < top)
                if view.removed:
                    here &= ~view.gone(float(z))
                depth += _rows(here * share, lean * z) * dz
            continue
        kept = np.ones(shape, dtype=np.float32)
        if view.removed:
            gone = np.zeros(shape, dtype=np.float32)
            for t in (np.arange(levels) + 0.5) / levels:
                gone += view.gone(lo + t * tall)
            kept = 1 - gone / levels
        depth += np.clip(tall - 0.45 * nucleus, 0, None) * kept * weight
    return depth.astype(np.float32), col["cell_id"]


def _cache(scene) -> "OrderedDict":
    cache = getattr(scene, "_solid_cache", None)
    if cache is None:
        cache = OrderedDict()
        object.__setattr__(scene, "_solid_cache", cache)
    return cache
