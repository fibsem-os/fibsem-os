"""Eval cases from the simulator: the grid tasks, keyed from the scene.

The Demo microscope's sample scene is grown from a seed, so it knows every
square, rip, ice plate, frost patch, crack and cell. One overview is rendered
per seed (the SEM face on, or the FIB at the milling angle), and the key is
read from the scene, not marked by hand:

- grid-squares: every square's centre and its grade (`GRADE_OF`), from its
  label by the rules in ``RULES``, with the pitch and the bar angle
- grid-selection: the good squares; damaged and thick squares are bad picks

Sim cases carry ``tier: sim`` and are scored apart from the real cases.
A square whose label sits close to a rule's threshold is doubtful in the
grid-squares key, so a good call on it is never a coin toss.
"""

import json
import logging
import math
import os
import shutil
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from fibsem import config as cfg
from fibsem import utils
from fibsem.ai.evals.core.cases import FORMAT
from fibsem.ai.evals.tasks.grid_selection import task as selection_task
from fibsem.drivers.demo.sim import shading as sim_shading
from fibsem.drivers.demo.sim import solid as sim_solid
from fibsem.drivers.demo.sim.scene import (
    GIS_RATE,
    SPUTTER_RATE,
    SampleScene,
    surface_foreshortening,
)
from fibsem.drivers.demo.stage_error import StageMoveError
from fibsem.geometry.projection import BeamStageProjection
from fibsem.imaging.tiled import acquire_tiled_overview
from fibsem.imaging.tiling.geometry import compute_tile_grid, order_tiles
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import (
    AutoContrastMode,
    AutoFocusMode,
    BeamType,
    ImageSettings,
    OverviewAcquisitionSettings,
)
from fibsem.theme.tokens import ERROR_COLOR, OK_COLOR, TEXT_MUTED_COLOR, WARN_COLOR

logger = logging.getLogger(__name__)

TIER = "sim"

# The overview: about the real overviews' pixel size and a few hundred squares'
# worth of grid.
RESOLUTION = (4096, 2560)
HFW = 1.4e-3  # m
DWELL = 1e-6  # s, as an overview tile; the SEM charges more the longer it dwells
# The FIB overview's pose: the milling angle, in degrees
MILLING_ANGLE = 38.0
BEAMS = {"SEM": BeamType.ELECTRON, "FIB": BeamType.ION}

# What makes each label, per square, on the film inside the bars.
RULES: Dict[str, Any] = {
    # damaged: the film torn away over at least this fraction of the square
    "rip_fraction": 0.005,
    # hairline cracks are under a micron wide, so an overview doesn't show
    # them: they are measured but don't make a square damaged
    # thick: ice plates and frost over at least this fraction of the square
    "ice_fraction": 0.03,
    # good: a cell whose body is at least this far from every bar (m)
    "clearance": 3e-6,
    # a cell counts in a square when this much of its body is on the film (m2)
    "cell_area": 60e-12,
}
# A square is labelled in a grid-squares key only when its label holds with
# outlines 0.9x and 1.1x their drawn size and the thresholds at these factors.
MARGIN = (0.67, 1.5)

# Squares a lamella must not go on: calling one good is a miss.
BAD_SITE = ("damaged", "thick")
# Each label's grade in a grid-squares key (`cases.GRADES`), with its reason.
GRADE_OF = {
    "good": ("good", ""),
    "cell_near_bar": ("doubtful", "cell_near_bar"),
    "damaged": ("unusable", "broken"),
    "thick": ("unusable", "thick"),
    "no_cells": ("unusable", "no_target"),
}


def square_grade(label: Optional[str], certain: bool) -> Dict[str, str]:
    """A square's grade in a grid-squares key: its label's, or doubtful when
    the label is too close to call (the overview can't settle it)."""
    if not certain:
        return {"grade": "doubtful", "reason": "too_close_to_call"}
    grade, reason = GRADE_OF[label]
    return {"grade": grade, **({"reason": reason} if reason else {})}


# The scene options a seed draws, when the caller doesn't set them.
VARIED = {
    "cell_type": ["mammalian", "rpe", "neuron"],
    "mammalian_density": (1.5, 4.0),
    "rip_fraction": (0.03, 0.1),
    # hexagonal ice plates are rare on a good grid
    "ice_density": (0.02, 0.1),
    "frost_density": (0.1, 0.6),
    "crack_density": (0.2, 1.0),
    "rpe_density": (2.0, 4.0),
}
# Set for every seed.
# Cells as real grid overviews show them, at the size they spread on real
# grids: the look a configured simulator has
FIXED: Dict[str, Any] = {"cell_shading": 1.0, "rpe_radius": sim_shading.RPE_RADIUS}
# A coated grid, as it is before milling: sputtered, then GIS coated (s)
COATED = {"sputter_s": 30.0, "gis_s": 120.0}
COATED_NOTE = (
    " The grid has been sputtered and GIS coated, so fine detail is hidden "
    "and small holes and tears are covered over."
)

BRIEFS = {
    "grid-squares-static": (
        "Find every grid square on this {view} of a cryo grid: torn, "
        "empty and ice-covered squares too, and squares cut by an edge. Grade "
        "each one for a lamella: good is intact film with a cell clear of the "
        "grid bars; doubtful is potentially usable but needs a closer look at "
        "a possible defect, such as a crack or the cell's position; unusable is torn or missing film (broken), ice crystals or "
        "contamination over the square (thick), or no cell (no_target). "
        "Answer each square's centre as x, y px on the full-size overview "
        "({w} x {h} px) with its grade and reason, the "
        "grid pitch in px, and the angle of the grid bars from the image x "
        "axis in degrees (y points down)."
    ),
}
# The "-example" twin of a site case: the same overview and key, and one good
# site the operator picked, as a run would start when they show the agent one.
# The example is not scored: a pick on it neither counts nor counts against.
EXAMPLE_BRIEF = (
    " The operator has picked one good site as an example of what they want: "
    "the cell at x {x:.0f}, y {y:.0f} px. Find others like it; the example "
    "itself is not one of your picks. A crop of the overview around it is "
    "example.tif (x {x0}-{x1}, y {y0}-{y1} px of the overview)."
)
EXAMPLE_IMAGE = "example.tif"


def crop_example(
    image: FibsemImage, centre: Tuple[float, float], side: int
) -> Tuple[FibsemImage, Tuple[int, int, int, int]]:
    """A square crop of *image* about *centre* (px), *side* px across and
    kept inside the image, with its metadata at the crop's size, and the
    crop's x0, y0, x1, y1 on the image."""
    h, w = image.data.shape[:2]
    side = int(min(side, w, h))
    x0 = int(np.clip(round(centre[0] - side / 2), 0, w - side))
    y0 = int(np.clip(round(centre[1] - side / 2), 0, h - side))
    data = np.array(image.data[y0 : y0 + side, x0 : x0 + side])
    metadata = deepcopy(image.metadata)
    if metadata is not None:
        metadata.image_settings.resolution = (side, side)
        metadata.image_settings.hfw = side * metadata.pixel_size.x
    return FibsemImage(data=data, metadata=metadata), (x0, y0, x0 + side, y0 + side)


@dataclass
class Square:
    number: int
    index: Tuple[int, int]  # the square's place in the grid's lattice
    x_px: float
    y_px: float
    in_view: bool  # the whole square is on the overview
    label: Optional[str] = None
    # the label at the low and high ends of the margins; a square whose two
    # differ is too close to call
    certain: bool = True
    measures: Dict[str, float] = field(default_factory=dict)
    # on a tiled overview: inside the stitch but cut where two tiles meet
    seam: bool = False

    def point(self) -> Dict[str, Any]:
        return {"square": self.number, "x_px": self.x_px, "y_px": self.y_px}

    def grade(self) -> Dict[str, str]:
        """Its grade in a grid-squares key: its label's when the overview
        shows it whole; doubtful when a seam cuts it, as a person would grade
        it; none when the overview's edge cuts it (optional)."""
        if self.seam:
            return {"grade": "doubtful", "reason": "seam_cut"}
        if self.in_view and self.label:
            return square_grade(self.label, self.certain)
        return {}


# --- the scene ---------------------------------------------------------------


def scene_options(
    seed: int, overrides: Optional[Dict[str, Any]] = None, hfw: float = HFW
) -> Dict:
    """The scene's options for a seed: drawn from ``VARIED``, then the
    caller's. The content covers the whole overview."""
    rng = np.random.default_rng([int(seed), 1729])
    options: Dict[str, Any] = {}
    for name, values in VARIED.items():
        if isinstance(values, list):
            options[name] = str(rng.choice(values))
        else:
            options[name] = round(float(rng.uniform(*values)), 3)
    options.update(FIXED)
    options["extent"] = 2 * math.hypot(hfw / 2, hfw / 2) + 200e-6
    options.update(overrides or {})
    options["seed"] = int(seed)
    return options


def _demo_microscope():
    # the images and the milling, without the simulator's waits
    os.environ.setdefault("FIBSEM_SIM_NO_DELAY", "1")
    microscope, _ = utils.setup_session(
        manufacturer="Demo",
        config_path=os.path.join(
            cfg.SHIPPED_CONFIG_PATH, "microscope-configuration.yaml"
        ),
    )
    return microscope


def _face_on(microscope) -> None:
    """Tilt the stage so the SEM looks straight down on the grid."""
    best = (-1.0, 0.0)
    position = microscope.stage.position.get_value()
    position.r = 0.0
    for degrees in range(0, 61):
        position.t = math.radians(degrees)
        projection = BeamStageProjection.from_microscope(
            microscope, beam_type=BeamType.ELECTRON
        )
        best = max(best, (surface_foreshortening(projection, position), degrees))
    position.t = math.radians(best[1])
    microscope.stage.move_absolute(position)


@dataclass
class Overview:
    image: Any  # FibsemImage
    scene: Any  # SampleScene
    to_px: np.ndarray  # 2 x 3: world (m) to overview px, as planned
    pixel_size: float  # m
    resolution: Tuple[int, int]
    # a tiled overview's tiles: where each sits on the stitched image (px),
    # its size, and the world-to-tile map from where the stage really was
    tiles: List[Tuple[int, int, int, int, np.ndarray]] = field(default_factory=list)

    def px(self, x: float, y: float) -> Tuple[float, float]:
        u = self.to_px @ np.array([x, y, 1.0])
        return float(u[0]), float(u[1])

    def seen_at(self, x: float, y: float) -> List[Tuple[float, float]]:
        """Where the stitched overview shows world (x, y): once on a single
        image; on a tiled one, in each tile that took it (twice where the
        stage stepped short, nowhere where it stepped long), a later tile
        over an earlier one as the stitch pastes them."""
        return [(X, Y) for _n, X, Y in self.seen_in(x, y)]

    def seen_in(self, x: float, y: float) -> List[Tuple[int, float, float]]:
        """`seen_at`, each with the tile that shows it (-1 on a single
        image)."""
        w, h = self.resolution
        if not self.tiles:
            at = self.px(x, y)
            return [(-1, *at)] if 0 <= at[0] < w and 0 <= at[1] < h else []
        seen = []
        for n, (cx, cy, tw, th, to_px) in enumerate(self.tiles):
            u, v = to_px @ np.array([x, y, 1.0])
            if not (0 <= u < tw and 0 <= v < th):
                continue
            X, Y = cx + float(u), cy + float(v)
            # pasted over by a later tile
            if any(
                ox <= X < ox + ow and oy <= Y < oy + oh
                for ox, oy, ow, oh, _ in self.tiles[n + 1 :]
            ):
                continue
            seen.append((n, X, Y))
        return seen

    def in_tile(self, n: int, x: float, y: float) -> Tuple[float, float]:
        """World (x, y) on the stitched overview by tile *n*'s map, whether
        or not the tile took it (the planned map when *n* is -1)."""
        if n < 0:
            return self.px(x, y)
        cx, cy, _tw, _th, to_px = self.tiles[n]
        u, v = to_px @ np.array([x, y, 1.0])
        return cx + float(u), cy + float(v)


def _view_map(
    microscope, scene, beam_type, position, hfw: float, resolution
) -> np.ndarray:
    """World (m) to image px for an image taken with the stage at
    ``position`` (where it really was): the map the render drew with,
    inverted; view_to_world is affine in the view offset."""
    projection = BeamStageProjection.from_microscope(microscope, beam_type=beam_type)
    shift = microscope.beams[beam_type].shift.value
    try:
        current = float(microscope.beams[beam_type].current.value)
    except Exception:
        current = None

    def world(dx, dy):
        return scene.view_to_world(
            beam_type,
            position,
            projection,
            dx,
            dy,
            (float(shift.x), float(shift.y)),
            current,
        )

    pixel_size = hfw / resolution[0]
    o, ex, ey = world(0, 0), world(1e-4, 0), world(0, 1e-4)
    forward = np.array(
        [
            [(ex[0] - o[0]) / 1e-4, (ey[0] - o[0]) / 1e-4],
            [(ex[1] - o[1]) / 1e-4, (ey[1] - o[1]) / 1e-4],
        ]
    )
    inverse = np.linalg.inv(forward) / pixel_size  # world offset -> px
    centre = np.array([resolution[0] / 2, resolution[1] / 2])
    return np.hstack([inverse, (centre - inverse @ np.array(o))[:, None]])


def render_overview(
    seed: int,
    overrides: Optional[Dict[str, Any]] = None,
    resolution: Tuple[int, int] = RESOLUTION,
    hfw: float = HFW,
    beam: str = "SEM",
    milling_angle: float = MILLING_ANGLE,
    tiles: Optional[Tuple[int, int]] = None,
    stage_error: Optional[Dict[str, Any]] = None,
    folder: Optional[Path] = None,
):
    """An overview of a seed's scene on the Demo microscope, and the map from
    the scene's world to the overview's pixels: the SEM looking straight down,
    or the FIB at the milling angle (foreshortened).

    ``tiles`` (rows, columns): taken as the app takes one, tile by tile with
    the tiled overview and stitched where the tiles were meant to be, saved
    under ``folder`` (the stitched image as overview.tif, its tiles in
    overview/). ``stage_error``: the simulator's ``sim.stage_error`` block
    (`fibsem.drivers.demo.stage_error`), so the stage steps further or less
    far than it reports, as a real one does."""
    beam_type = BEAMS[beam]
    microscope = _demo_microscope()
    try:
        if stage_error:
            error = StageMoveError.from_config({"enabled": True, **stage_error})
            error.start_at(microscope.stage.position.get_value())
            microscope.stage.sim_error = error
        if beam == "SEM":
            _face_on(microscope)
        else:
            microscope.stage_movement.move_to_milling_angle(milling_angle)
        scene = SampleScene(**scene_options(seed, overrides, hfw))
        position = microscope.stage.position.get_value()
        scene.anchor(position)
        microscope._connection.sample_scene = scene
        if tiles:
            return _tiled(
                microscope, scene, beam_type, resolution, hfw, tiles, Path(folder)
            )
        settings = ImageSettings(
            resolution=resolution,
            hfw=hfw,
            dwell_time=DWELL,
            save=False,
            beam_type=beam_type,
        )
        image = microscope.imaging.acquire(image_settings=settings)
        position = microscope._connection.scene_stage_position()
        to_px = _view_map(microscope, scene, beam_type, position, hfw, resolution)
        return Overview(image, scene, to_px, hfw / resolution[0], tuple(resolution))
    finally:
        microscope.disconnect()


def _tiled(
    microscope, scene, beam_type, resolution, hfw: float, tiles, folder: Path
) -> Overview:
    """The overview as the app takes it: the single overview's field cut into
    tiles at its pixel size, stepped by the stage, stitched where they were
    meant to be."""

    rows, cols = tiles
    tile_res = (resolution[0] // cols, resolution[1] // rows)
    pixel_size = hfw / resolution[0]
    tile_hfw = tile_res[0] * pixel_size
    settings = OverviewAcquisitionSettings(
        image_settings=ImageSettings(
            resolution=tile_res, hfw=tile_hfw, dwell_time=DWELL, beam_type=beam_type
        ),
        nrows=rows,
        ncols=cols,
        overlap=0.0,
        autofocus_mode=AutoFocusMode.NONE,
        autocontrast_mode=AutoContrastMode.NONE,
    )
    # where the stage really was (and where it said it was) for each tile
    taken: List[Tuple[Any, Any]] = []
    render = scene.render

    def recording(*args, **kwargs):
        if kwargs.get("beam_type") == beam_type:
            taken.append(
                (
                    deepcopy(kwargs["stage_position"]),
                    microscope.stage.position.get_value(),
                )
            )
        return render(*args, **kwargs)

    scene.render = recording
    folder.mkdir(parents=True, exist_ok=True)
    try:
        result = acquire_tiled_overview(microscope, settings, str(folder), "overview")
    finally:
        scene.render = render
    grid = order_tiles(compute_tile_grid(settings), settings.tile_order)
    if len(grid) != len(taken):
        raise RuntimeError(f"{len(taken)} images for {len(grid)} tiles")
    placed = [
        (
            t.canvas_x,
            t.canvas_y,
            tile_res[0],
            tile_res[1],
            _view_map(microscope, scene, beam_type, actual, tile_hfw, tile_res),
        )
        for t, (actual, _) in zip(grid, taken)
    ]
    # the overview as planned: the first tile's map from where the stage
    # said it was, moved to its place
    first, (_, reported) = grid[0], taken[0]
    to_px = _view_map(microscope, scene, beam_type, reported, tile_hfw, tile_res)
    to_px[:, 2] += (first.canvas_x, first.canvas_y)
    image = result.image
    h, w = image.data.shape[:2]
    return Overview(image, scene, to_px, pixel_size, (w, h), placed)


# --- the key -----------------------------------------------------------------


def _to_world(grid, u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Grid-frame (u, v) to world, the inverse of the scene's grid rotation."""
    c, s = math.cos(grid.rotation), math.sin(grid.rotation)
    return grid.x + u * c - v * s, grid.y + u * s + v * c


def _outline(feature, xs, ys, scale: float) -> np.ndarray:
    """Inside a feature's drawn outline (where its profile is over half), as
    the scene stamps it: a turned ellipse with a wobbled radius."""
    dx, dy = xs - feature.x, ys - feature.y
    c, s = math.cos(feature.angle), math.sin(feature.angle)
    rx = (dx * c + dy * s) / (feature.sigma * scale)
    ry = (-dx * s + dy * c) / (feature.sigma * max(feature.eccentricity, 1e-3) * scale)
    r2 = rx**2 + ry**2
    if feature.wobble:
        theta = np.arctan2(ry, rx)
        r2 = (
            r2
            / (
                1.0
                + feature.wobble
                * (
                    0.6 * np.sin(3 * theta + feature.wobble_phase)
                    + 0.4 * np.sin(5 * theta + 2 * feature.wobble_phase)
                )
            )
            ** 2
        )
    return r2 ** max(feature.sharpness, 0.5) < 2 * math.log(2)


def _crack_length(scene, grid, centre, half: float) -> float:
    """How much hairline crack lies on the film inside a square (m)."""
    total = 0.0
    for arm in getattr(scene, "cracks", None) or []:
        mid = (arm[1:, :2] + arm[:-1, :2]) / 2
        u = mid - np.array(_to_world(grid, np.array(centre[0]), np.array(centre[1])))
        c, s = math.cos(grid.rotation), math.sin(grid.rotation)
        lu = u[:, 0] * c + u[:, 1] * s
        lv = -u[:, 0] * s + u[:, 1] * c
        inside = (np.abs(lu) < half) & (np.abs(lv) < half)
        total += float(np.hypot(*(arm[1:, :2] - arm[:-1, :2]).T)[inside].sum())
    return total


def measure_square(scene, grid, index: Tuple[int, int], step: float = 1e-6) -> Dict:
    """What lies on the film inside one square, at each end of the margins."""
    pitch, bar = scene.grid_pitch, scene.grid_bar_width
    half = (pitch - bar) / 2
    centre = (index[0] * pitch, index[1] * pitch)
    n = int(round(2 * half / step))
    offsets = (np.arange(n) + 0.5) * step - half
    lu, lv = np.meshgrid(offsets, offsets)
    xs, ys = _to_world(grid, centre[0] + lu, centre[1] + lv)
    bars, _, rips, _, beyond = scene.film_masks(xs, ys)
    if scene.gis_thickness > 0 and rips.any():
        # the coat grows in from a tear's edge and closes what is narrow
        from scipy import ndimage as ndi

        inside = ndi.distance_transform_edt(rips) * step
        rips = inside >= sim_solid.BRIDGE * scene.gis_thickness
    film = ~(bars | beyond)
    area = float(film.sum()) or 1.0
    broken = np.zeros_like(film)
    if getattr(scene, "film", "continuous") == "holey":
        broken = scene.broken_hole_mask(xs, ys)
    out: Dict[str, Any] = {
        "rip_fraction": float((rips & film).sum()) / area,
        # a few broken holes in a holey film: measured, not counted, as an
        # overview doesn't show them
        "broken_hole_fraction": float((broken & film).sum()) / area,
        "crack_length": _crack_length(scene, grid, centre, half),
        "beyond": bool(beyond.any()),
    }
    # the film's edge, for each cell's clearance
    clear = np.abs(lu) < half - RULES["clearance"]
    clear &= np.abs(lv) < half - RULES["clearance"]
    reach = pitch
    near = [
        f
        for f in scene.features
        if abs(f.x - xs.mean()) < reach and abs(f.y - ys.mean()) < reach
    ]
    for name, scale in (("low", 0.9), ("mid", 1.0), ("high", 1.1)):
        ice = np.zeros_like(film)
        for f in near:
            if f.kind == "ice" or getattr(f, "part", "") == "frost":
                ice |= _outline(f, xs, ys, scale)
        cells, clear_cells, clear_at = 0, 0, []
        for f in near:
            if f.kind != "cell" or f.part != "body":
                continue
            body = _outline(f, xs, ys, scale)
            on_film = float((body & film).sum()) * step * step
            if on_film < RULES["cell_area"]:
                continue
            cells += 1
            # wholly on the film and clear of every bar
            if not (body & ~clear).any() and body.any():
                clear_cells += 1
                clear_at.append((float(f.x), float(f.y)))
        out[name] = {
            "ice_fraction": float((ice & film).sum()) / area,
            "cells": cells,
            "clear_cells": clear_cells,
            # where each clear cell is (world, m): an example points at one
            "clear_cells_at": clear_at,
        }
    return out


def label_of(measures: Dict, end: str, factor: float = 1.0) -> str:
    m = measures[end]
    if measures["rip_fraction"] >= RULES["rip_fraction"] * factor:
        return "damaged"
    if m["ice_fraction"] >= RULES["ice_fraction"] * factor:
        return "thick"
    if not m["cells"]:
        return "no_cells"
    if not m["clear_cells"]:
        return "cell_near_bar"
    return "good"


def label_square(measures: Dict) -> Tuple[str, bool]:
    """The square's label, and whether it holds with outlines smaller and
    larger and the thresholds halved and doubled."""
    label = label_of(measures, "mid")
    ends = {
        label_of(measures, end, factor)
        for end in ("low", "mid", "high")
        for factor in (MARGIN[0], 1.0, MARGIN[1])
    }
    return label, ends == {label}


def find_squares(overview: Overview) -> List[Square]:
    """Every square whose centre is on the overview, numbered in rows from
    the top left, measured and labelled."""
    scene = overview.scene
    grid = scene.grids[0]
    pitch = scene.grid_pitch
    w, h = overview.resolution
    inverse = np.linalg.inv(overview.to_px[:, :2])
    reach = int(math.hypot(w, h) * overview.pixel_size / pitch) + 2
    centre_px = np.array([w / 2, h / 2])
    centre_world = inverse @ (centre_px - overview.to_px[:, 2])
    c, s = math.cos(grid.rotation), math.sin(grid.rotation)
    du = centre_world - np.array([grid.x, grid.y])
    i0 = int(round((du[0] * c + du[1] * s) / pitch))
    j0 = int(round((-du[0] * s + du[1] * c) / pitch))
    half_px = (pitch - scene.grid_bar_width) / 2 / overview.pixel_size
    squares = []
    for i in range(i0 - reach, i0 + reach + 1):
        for j in range(j0 - reach, j0 + reach + 1):
            x, y = _to_world(grid, np.array(i * pitch), np.array(j * pitch))
            if math.hypot(float(x) - grid.x, float(y) - grid.y) > grid.radius:
                continue
            corners = [
                tuple(
                    map(
                        float,
                        _to_world(
                            grid,
                            np.array(i * pitch + a * half_px * overview.pixel_size),
                            np.array(j * pitch + b * half_px * overview.pixel_size),
                        ),
                    )
                )
                for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1))
            ]
            # each place the overview shows the square's centre: whole when
            # the same tile shows every corner, cut by the seam when a corner
            # falls in another tile, by the edge when one is off the overview
            placed = overview.seen_in(float(x), float(y))
            if not placed and overview.tiles:
                # the centre fell where the stage stepped long, between two
                # tiles: the square is still there, cut, in the tile that
                # shows the most of it
                shown = [m for c in corners for m, _, _ in overview.seen_in(*c)]
                if shown:
                    n = max(set(shown), key=shown.count)
                    cx, cy, tw, th, _ = overview.tiles[n]
                    px, py = overview.in_tile(n, float(x), float(y))
                    px = min(max(px, cx), cx + tw - 1)
                    py = min(max(py, cy), cy + th - 1)
                    placed = [(n, px, py)]
            for n, px, py in placed:
                whole = all(
                    any(m == n for m, _, _ in overview.seen_in(*c)) for c in corners
                )
                on_overview = all(
                    0 <= u < w and 0 <= v < h
                    for u, v in (overview.in_tile(n, *c) for c in corners)
                )
                squares.append(
                    Square(
                        0,
                        (i, j),
                        round(px, 1),
                        round(py, 1),
                        whole,
                        seam=not whole and on_overview,
                    )
                )
    row = pitch / overview.pixel_size / 2
    squares.sort(key=lambda q: (round(q.y_px / row), q.x_px))
    for n, square in enumerate(squares, start=1):
        square.number = n
        if square.in_view or square.seam:
            measures = measure_square(scene, grid, square.index)
            square.label, square.certain = label_square(measures)
            square.measures = measures
    return squares


def lattice(overview: Overview) -> List[Tuple[float, float]]:
    """Each lattice axis as (pitch in px, angle from the image x axis in
    degrees, y down, in [0, 90)), the longer first. Face on, the two pitches
    are the same; a tilted view foreshortens one."""
    grid = overview.scene.grids[0]
    pitch = overview.scene.grid_pitch
    zero = np.array(0.0)
    a = np.array(overview.px(*map(float, _to_world(grid, zero, zero))))
    axes = []
    for u, v in ((pitch, 0.0), (0.0, pitch)):
        b = np.array(
            overview.px(*map(float, _to_world(grid, np.array(u), np.array(v))))
        )
        d = b - a
        axes.append(
            (float(np.hypot(*d)), float(math.degrees(math.atan2(d[1], d[0])) % 90))
        )
    return sorted(axes, reverse=True)


# --- the cases ---------------------------------------------------------------


def _good_cells(overview: Overview, of: List[Square]) -> List[Dict[str, Any]]:
    """Each clear cell in the good squares, where the overview shows it:
    the grid-selection key marks good cells only."""
    cells = []
    for q in of:
        for at in q.measures["mid"]["clear_cells_at"]:
            for x, y in overview.seen_at(*at):
                cells.append(
                    {
                        "square": q.number,
                        "x_px": round(float(x), 1),
                        "y_px": round(float(y), 1),
                    }
                )
    return cells


def _example_twin(
    overview: Overview,
    good: List[Square],
    selection_case: Dict[str, Any],
    out: Path,
    name: str,
    pitch_px: float,
    tiles: Optional[Tuple[int, int]],
) -> Dict[Path, Dict[str, Any]]:
    """The grid-selection case's twin with an example: the good square
    nearest the overview's centre, pointed at by its clear cell and shown in
    a crop, and dropped from the key."""
    w, h = overview.resolution
    image_dir = out / "grid-selection-static" / name / "experiment"
    # the example: the good square nearest the overview's centre
    example = min(
        good,
        key=lambda q: math.hypot(q.point()["x_px"] - w / 2, q.point()["y_px"] - h / 2),
    )
    twin = dict(selection_case)
    point = example.point()
    # the example points at its clear cell, as a pick does: the square's
    # centre is often bare film, and "the cell at" bare film taught agents
    # to pick empty squares
    cell = min(
        example.measures["mid"]["clear_cells_at"],
        key=lambda at: math.hypot(
            *np.subtract(overview.px(*at), (point["x_px"], point["y_px"]))
        ),
    )
    cx, cy = overview.px(*cell)
    # and a picture of it: a crop about the square, a square and a half
    # across, so the agent sees what "like it" means
    crop, (x0, y0, x1, y1) = crop_example(
        overview.image,
        (point["x_px"], point["y_px"]),
        round(1.5 * pitch_px),
    )
    example_dir = out / "grid-selection-static" / f"{name}-example" / "experiment"
    example_dir.mkdir(parents=True, exist_ok=True)
    crop.save(str(example_dir / EXAMPLE_IMAGE))
    point = {
        **point,
        "cell_x_px": round(float(cx), 1),
        "cell_y_px": round(float(cy), 1),
        "crop_px": [x0, y0, x1, y1],
    }
    twin.update(
        id=f"{name}-example-grid-selection-static",
        inputs={"overview": f"../{name}/experiment/overview.tif"},
        brief=twin.get("brief", selection_task.BRIEF)
        + EXAMPLE_BRIEF.format(
            x=point["cell_x_px"],
            y=point["cell_y_px"],
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
        ),
        key={
            **twin["key"],
            "good": _good_cells(overview, [q for q in good if q is not example]),
            "example": point,
        },
    )
    if tiles:
        # the twin shares the overview; its tiles are copied beside it
        shutil.copytree(
            image_dir / "overview",
            example_dir / "overview",
            dirs_exist_ok=True,
        )
    return {example_dir.parent: twin}


def write_cases(
    seed: int,
    out: Path,
    overrides: Optional[Dict[str, Any]] = None,
    resolution: Tuple[int, int] = RESOLUTION,
    hfw: float = HFW,
    beam: str = "SEM",
    milling_angle: float = MILLING_ANGLE,
    coated: bool = False,
    tiles: Optional[Tuple[int, int]] = None,
    stage_error: Optional[Dict[str, Any]] = None,
) -> List[Path]:
    """The grid cases for one seed and beam, under ``out/<task>/sim-<seed>``
    (``sim-<seed>-fib`` for the FIB). The grid-squares case's
    ``reference/`` holds every square's measures and a preview of the key,
    for checking by eye; the agent sees neither. On the
    FIB the grid is foreshortened, so the key holds both sides' pitch and angle.
    ``coated``: sputtered and GIS coated first (``COATED``), ``-gis`` cases.
    ``tiles`` (rows, columns): the overview taken tile by tile as the app
    takes one, its tiles beside it in overview/ (`render_overview`), with the
    simulator's ``stage_error`` if given. A stage that doesn't step where it
    says leaves the stitch off: each key follows a square or cell onto the
    tile that shows it, and a square a seam cuts is doubtful."""
    out = Path(out)
    name = f"sim-{int(seed):04d}" + ("-fib" if beam == "FIB" else "")
    note = ""
    if coated:
        overrides = {
            **(overrides or {}),
            "sputter_thickness": SPUTTER_RATE * COATED["sputter_s"],
            "gis_thickness": GIS_RATE * COATED["gis_s"],
        }
        name, note = name + "-gis", COATED_NOTE
    site = out / "grid-selection-static" / name
    image_dir = site / "experiment"
    image_dir.mkdir(parents=True, exist_ok=True)
    overview = render_overview(
        seed,
        overrides,
        resolution,
        hfw,
        beam,
        milling_angle,
        tiles=tiles,
        # the case's seed repeats the same jitter, unless the block names its own
        stage_error={"seed": seed, **stage_error} if stage_error else None,
        folder=image_dir,
    )
    squares = find_squares(overview)
    (pitch_px, angle_deg), (short_px, short_deg) = lattice(overview)
    view = (
        "SEM overview"
        if beam == "SEM"
        else f"FIB overview, taken at a {milling_angle:g} degree milling angle,"
    )
    w, h = overview.resolution
    options = scene_options(seed, overrides, hfw)

    image_path = image_dir / "overview.tif"
    if not tiles:
        overview.image.save(str(image_path))
    shared = f"../../grid-selection-static/{name}/experiment/overview.tif"

    common = {
        "format": FORMAT,
        "tier": TIER,
        "sample": f"simulated {options['cell_type']} cells",
        "instrument": "Demo (simulator)",
        "beam": beam,
        "source": {
            "simulator": {
                "seed": int(seed),
                "scene": {
                    k: (list(v) if isinstance(v, tuple) else v)
                    for k, v in options.items()
                },
                "resolution": [w, h],
                "hfw_m": hfw,
                "dwell_s": DWELL,
                **({"milling_angle_deg": milling_angle} if beam == "FIB" else {}),
                **({"tiles": list(tiles)} if tiles else {}),
                **({"stage_error": dict(stage_error)} if stage_error else {}),
            }
        },
        "size_px": [w, h],
        "pixel_size_um": round(overview.pixel_size * 1e6, 4),
    }
    keyed = {"status": "keyed", "keyed_by": "simulator", "rules": dict(RULES)}
    # a square whole on the overview, once (a short step can show it twice)
    good = list(
        {
            q.index: q for q in squares if q.in_view and q.label == "good" and q.certain
        }.values()
    )

    # on a FIB overview the film is seen at a slant: how much shorter a
    # length on it looks up the image than across
    slant = {"foreshortening": round(short_px / pitch_px, 3)} if beam == "FIB" else {}

    cases = {
        site: {
            "id": f"{name}-grid-selection-static",
            "task": "grid-selection-static",
            "inputs": {"overview": "experiment/overview.tif"},
            # the task's brief, or the task's with the scene's note
            **({"brief": selection_task.BRIEF + note} if note else {}),
            **slant,
            "key": {**keyed, "good": _good_cells(overview, good)},
        },
        out / "grid-squares-static" / name: {
            "id": f"{name}-grid-squares-static",
            "task": "grid-squares-static",
            "inputs": {"overview": shared},
            "brief": BRIEFS["grid-squares-static"].format(w=w, h=h, view=view)
            + note
            + (
                " The view is tilted, so the grid is foreshortened: give the pitch "
                "and angle of the longer side of the squares, and the shorter "
                "side's as short_axis: {pitch_px, angle_deg}."
                if beam == "FIB"
                else ""
            ),
            "key": {
                **keyed,
                "pitch_px": round(pitch_px, 1),
                "angle_deg": round(angle_deg, 2),
                **(
                    {
                        "short_axis": {
                            "pitch_px": round(short_px, 1),
                            "angle_deg": round(short_deg, 2),
                        }
                    }
                    if beam == "FIB"
                    else {}
                ),
                "squares": [
                    {
                        **q.point(),
                        **({} if q.in_view or q.seam else {"optional": "edge"}),
                        **q.grade(),
                    }
                    for q in squares
                ],
            },
            "scoring": {
                "min_recall": 0.8,
                "min_precision": 0.9,
                "never_good": ["broken", "thick"],
            },
        },
    }
    if good:
        cases.update(
            _example_twin(overview, good, cases[site], out, name, pitch_px, tiles)
        )
    squares_case = out / "grid-squares-static" / name

    written = []
    for folder, data in cases.items():
        folder.mkdir(parents=True, exist_ok=True)
        case = {**data, **{k: v for k, v in common.items() if k not in data}}
        order = ["id", "task", "tier", "format"]
        case = {k: case[k] for k in order} | {
            k: v for k, v in case.items() if k not in order
        }
        with open(folder / "case.yaml", "w") as f:
            yaml.safe_dump(case, f, sort_keys=False, width=100)
        written.append(folder)
    reference = squares_case / "reference"
    reference.mkdir(exist_ok=True)
    write_preview(
        np.asarray(overview.image.data), squares, reference / "preview-key.jpg"
    )
    (reference / "measures.json").write_text(
        json.dumps([q.__dict__ for q in squares], indent=1, default=str)
    )
    logger.info("sim cases for seed %s: %d squares", seed, len(squares))
    return written


# Each grade's colour on the preview: green, amber, red; grey when cut by
# the edge. Marks are outlined in white to stand out on a grey image.
GRADE_COLOURS = {
    "good": OK_COLOR,
    "doubtful": WARN_COLOR,
    "unusable": ERROR_COLOR,
    None: TEXT_MUTED_COLOR,
}


def write_preview(image: np.ndarray, squares: List[Square], path: Path) -> Path:
    """The overview with a crosshair on every keyed square, coloured by its
    grade, for checking by eye."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects

    outline = [
        patheffects.withStroke(linewidth=4, foreground="white"),
        patheffects.Normal(),
    ]
    h, w = image.shape[:2]
    fig, ax = plt.subplots(figsize=(16, 16 * h / w))
    ax.imshow(image[::2, ::2], cmap="gray", extent=(0, w, h, 0))
    for q in squares:
        grade = q.grade()
        colour = GRADE_COLOURS[grade.get("grade")]
        ax.plot(q.x_px, q.y_px, "+", ms=16, color=colour, mew=2.5, path_effects=outline)
    handles = [
        plt.Line2D(
            [],
            [],
            marker="+",
            ls="",
            color=c,
            mew=2,
            label=str(k or "cut by the edge"),
        )
        for k, c in GRADE_COLOURS.items()
    ]
    ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.8)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path
