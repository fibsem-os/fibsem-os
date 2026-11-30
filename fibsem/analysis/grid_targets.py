"""Lamella sites from a segmentation mask of a grid overview tile.

The mask's grid-bar class is fitted with a rendered grid (rotated, then put
in the perspective of the milling angle) to find the grid squares. Each
blob of the target class is a candidate site; a candidate is rejected when
its lamella box is too near the image edge or touches a fitted bar, or when
more than ``max_pattern_on_bar`` of its milling patterns (when given) lands on
a bar or off the image; it is scored
on its size, how central it is in its square and how much of its lamella
box is free of contamination and cracks, and the best ones per square are kept.
``alignment_point`` picks a place on a fitted bar near a site to align on.

Classes are named by role (target, grid_bar, contamination, crack) through
``ClassIds``, so the model's class ids can change without code changes.
Nothing here needs a microscope or a model; the mask can come from any
segmentation model or from labels drawn by hand.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from skimage.measure import label, regionprops

from fibsem.conversions import image_to_microscope_image_coordinates2
from fibsem.structures.settings import Point

TOO_SMALL = "too_small"
TOO_LARGE = "too_large"
NEAR_EDGE = "near_edge"
ON_GRID_BAR = "on_grid_bar"
PATTERN_ON_BAR = "pattern_on_bar"
SUPERSEDED = "superseded"
OVER_TOTAL = "over_total"

# The rendered grid is 5 x 5 squares; the image must fit inside it.
GRID_SQUARES = 5
# Bar outline thickness, in template pixels, when the grid is rendered.
BAR_OUTLINE_PX = 30
# Template matching runs on every DOWNSAMPLE-th pixel of mask and grid.
DOWNSAMPLE = 10
ROTATION_MAX_DEG = 90
ROTATION_STEP_DEG = 1
# Pixels trimmed from each rendered grid before matching, beyond the
# perspective's own compression (rows) and distortion (columns).
CROP_ROWS_PX = 50
CROP_COLS_PX = 400
# Libraries kept in memory, one per pixel size, geometry and milling angle.
LIBRARY_CACHE_SIZE = 2


@dataclass(frozen=True)
class ClassIds:
    """The mask's class id for each role; None when the model has no such class."""

    target: int
    grid_bar: int
    contamination: Optional[int] = None
    crack: Optional[int] = None

    @classmethod
    def from_card(cls, card: Any) -> "ClassIds":
        """Ids from a model card (anything with ``class_id(role_or_name)``)."""

        def find(key: str) -> Optional[int]:
            try:
                return int(card.class_id(key))
            except KeyError:
                return None

        target, bar = find("target"), find("grid_bar")
        if target is None or bar is None:
            raise KeyError(
                "the model needs classes with roles 'target' and 'grid_bar' "
                "to find lamella sites"
            )
        return cls(target, bar, find("contamination"), find("crack"))


@dataclass(frozen=True)
class GridGeometry:
    hole_width_m: float = 90e-6
    pitch_m: float = 125e-6
    bar_width_m: float = 35e-6
    # Sets how strongly the front of the grid widens in the perspective.
    working_distance_m: float = 16.13e-3


@dataclass
class TargetingConfig:
    geometry: GridGeometry = field(default_factory=GridGeometry)
    lamella_width_m: float = 11e-6
    lamella_height_m: float = 8e-6
    # Extra space around the lamella box that must also be clear of bars.
    clearance_m: float = 0.0
    min_cell_diameter_m: float = 5e-6
    max_cell_diameter_m: float = 30e-6
    # The lamella box must stay this far inside the image (50 pixels on a
    # 100 um, 1024 pixel tile).
    edge_margin_m: float = 5e-6
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "cell_size": 1.0,
            "centrality": 1.0,
            "contamination_free": 2.0,
            "crack_free": 2.0,
        }
    )
    # Sites kept per grid square, and in all; 0 keeps every accepted site.
    max_per_square: int = 1
    max_total: int = 0
    # The milling patterns around a site, as (x, y) offsets in metres from it
    # (x right, y down, one row per pattern pixel; `pattern_offsets`); None
    # checks the lamella box only. A site is rejected when more than
    # ``max_pattern_on_bar`` of them land on a fitted bar or off the image.
    pattern_offsets_m: Optional[np.ndarray] = None
    max_pattern_on_bar: float = 0.2


@dataclass
class Candidate:
    pixel: Point  # x = column, y = row in the tile
    point: Point  # metres from the tile's centre, y up
    area_px: int
    square: Optional[int] = None
    score: float = 0.0
    sub_scores: Dict[str, float] = field(default_factory=dict)
    rejection: Optional[str] = None

    @property
    def accepted(self) -> bool:
        return self.rejection is None


@dataclass
class TargetingResult:
    candidates: List[Candidate]
    grid_mask: np.ndarray  # fitted bars, 1 on a bar
    squares: np.ndarray  # label per pixel of the fitted squares, 0 on a bar
    fit_dice: float  # overlap of the fitted bars with the mask's bars
    fit_rotation_deg: float

    @property
    def accepted(self) -> List[Candidate]:
        return sorted(
            (c for c in self.candidates if c.accepted), key=lambda c: -c.score
        )


# -- the rendered grid ----------------------------------------------------------


def render_grid(pixel_size_m: float, geometry: GridGeometry) -> np.ndarray:
    """A flat grid of GRID_SQUARES x GRID_SQUARES squares, 1 on a bar."""
    hole = geometry.hole_width_m / pixel_size_m
    pitch = geometry.pitch_m / pixel_size_m
    bar = geometry.bar_width_m / pixel_size_m
    h = w = int(GRID_SQUARES * pitch + bar)
    grid = np.zeros((h, w), np.uint8)
    y, x = int(h - bar), int(w - bar)
    iy, ix = int(y - hole), int(x - hole)
    for row in range(GRID_SQUARES):
        for col in range(GRID_SQUARES):
            top_left = (int(ix - col * pitch), int(iy - row * pitch))
            bottom_right = (int(x - col * pitch), int(y - row * pitch))
            cv2.rectangle(grid, top_left, bottom_right, 1, BAR_OUTLINE_PX)
    cv2.floodFill(grid, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    return grid


def _perspective(
    shape: Tuple[int, int], milling_angle_deg: float, working_distance_px: float
) -> Tuple[np.ndarray, float, float]:
    """The warp that puts a flat grid in the view at the milling angle, and
    how far it pulls the rows in (compression) and widens the front (distortion)."""
    h, w = shape
    tilt = math.radians(90 - int(round(milling_angle_deg)))
    compression = (h / 2) * (1 - math.cos(tilt))
    shift = math.sin(tilt) * (w / 2)
    wd = working_distance_px
    distortion = ((w * wd) / (wd - shift) - w) / 2
    src = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    dst = np.float32(
        [
            [distortion, compression],
            [w - distortion, compression],
            [-distortion, h - compression],
            [w + distortion, h - compression],
        ]
    )
    return cv2.getPerspectiveTransform(src, dst), compression, distortion


class GridTemplateLibrary:
    """The grid rendered at every rotation, in the view at one milling angle.

    Built once for a pixel size, a grid geometry and a milling angle, and
    kept at DOWNSAMPLE-th resolution only; the winning rotation is rendered
    again at full resolution when a tile is fitted.
    """

    def __init__(
        self, pixel_size_m: float, geometry: GridGeometry, milling_angle_deg: float
    ):
        self.pixel_size_m = pixel_size_m
        self.geometry = geometry
        self.milling_angle_deg = milling_angle_deg
        self.angles = list(np.arange(0, ROTATION_MAX_DEG, ROTATION_STEP_DEG))
        flat = render_grid(pixel_size_m, geometry)
        self.shape = flat.shape
        wd_px = geometry.working_distance_m / pixel_size_m
        self._warp, compression, distortion = _perspective(
            self.shape, milling_angle_deg, wd_px
        )
        h, w = self.shape
        self._rows = slice(
            int(compression + CROP_ROWS_PX), int(h - compression - CROP_ROWS_PX)
        )
        self._cols = slice(
            int(distortion + CROP_COLS_PX), int(w - distortion - CROP_COLS_PX)
        )
        self.small = [
            np.ascontiguousarray(self.render(a, flat)[::DOWNSAMPLE, ::DOWNSAMPLE])
            for a in self.angles
        ]

    def render(self, angle_deg: float, flat: Optional[np.ndarray] = None) -> np.ndarray:
        """The grid at one rotation, in perspective and cropped, at full resolution."""
        if flat is None:
            flat = render_grid(self.pixel_size_m, self.geometry)
        h, w = self.shape
        rot = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), angle_deg, 1)
        rotated = cv2.warpAffine(flat, rot, (w, h))
        return cv2.warpPerspective(rotated, self._warp, (w, h))[self._rows, self._cols]

    def fit(self, bars: np.ndarray) -> Tuple[np.ndarray, float]:
        """The rendered grid that best matches ``bars`` (1 on a bar), at the
        image's size, and its rotation."""
        mask = np.ascontiguousarray(bars[::DOWNSAMPLE, ::DOWNSAMPLE].astype(np.uint8))
        th, tw = self.small[0].shape
        if mask.shape[0] > th or mask.shape[1] > tw:
            raise ValueError(
                f"the tile ({bars.shape[1]} x {bars.shape[0]} px) is larger than the "
                f"rendered grid ({tw * DOWNSAMPLE} x {th * DOWNSAMPLE} px); "
                "use smaller tiles or check the pixel size"
            )
        best = (-np.inf, 0, (0, 0))
        for i, small in enumerate(self.small):
            res = cv2.matchTemplate(small, mask, cv2.TM_CCOEFF)
            _, score, _, loc = cv2.minMaxLoc(res)
            if score > best[0]:
                best = (score, i, loc)
        _, i, (x, y) = best
        x, y = x * DOWNSAMPLE, y * DOWNSAMPLE
        h, w = bars.shape
        fitted = self.render(self.angles[i])[y : y + h, x : x + w]
        out = np.zeros((h, w), np.uint8)
        out[: fitted.shape[0], : fitted.shape[1]] = fitted
        return out, float(self.angles[i])


_LIBRARIES: Dict[Tuple, GridTemplateLibrary] = {}
_LIBRARIES_LOCK = threading.Lock()


def template_library(
    pixel_size_m: float, geometry: GridGeometry, milling_angle_deg: float
) -> GridTemplateLibrary:
    """The library for these settings, built on first use and then reused."""
    key = (round(pixel_size_m, 12), geometry, int(round(milling_angle_deg)))
    with _LIBRARIES_LOCK:
        lib = _LIBRARIES.pop(key, None)
        if lib is None:
            lib = GridTemplateLibrary(pixel_size_m, geometry, milling_angle_deg)
        _LIBRARIES[key] = lib
        while len(_LIBRARIES) > LIBRARY_CACHE_SIZE:
            _LIBRARIES.pop(next(iter(_LIBRARIES)))
        return lib


# -- sites ----------------------------------------------------------------------


def _dice(a: np.ndarray, b: np.ndarray) -> float:
    denom = int(a.sum()) + int(b.sum())
    return 1.0 if denom == 0 else float(2 * np.logical_and(a, b).sum() / denom)


def _square_of(
    squares: np.ndarray, centres: Dict[int, Tuple[float, float]], r: int, c: int
) -> Optional[int]:
    """The fitted square holding the pixel, else the one whose centre is nearest."""
    s = int(squares[r, c])
    if s or not centres:
        return s or None
    return min(centres, key=lambda k: math.hypot(r - centres[k][0], c - centres[k][1]))


def _clear_of(box: np.ndarray, class_id: Optional[int]) -> float:
    """The fraction of the lamella box that is not ``class_id``."""
    if class_id is None or box.size == 0:
        return 1.0
    return float(1.0 - (box == class_id).mean())


def _on_bar_fraction(
    grid: np.ndarray, row: float, col: float, offsets_px: np.ndarray
) -> float:
    """The share of the pattern pixels around (row, col) on a bar or off the image."""
    h, w = grid.shape
    xs = np.rint(col + offsets_px[:, 0]).astype(int)
    ys = np.rint(row + offsets_px[:, 1]).astype(int)
    inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    bad = int((~inside).sum()) + int(grid[ys[inside], xs[inside]].astype(bool).sum())
    return bad / len(offsets_px)


def pattern_offsets(mask: np.ndarray, pixel_size_m: float) -> np.ndarray:
    """(x, y) offsets in metres, from the image centre, of a pattern mask's
    pixels: the patterns drawn around a site at the centre of an image."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return np.stack([(xs - w / 2) * pixel_size_m, (ys - h / 2) * pixel_size_m], axis=1)


def alignment_point(
    grid_mask: np.ndarray,
    site: Point,
    box_px: Tuple[float, float],
    window_px: Tuple[float, float],
    exclude_px: Tuple[float, float] = (0.0, 0.0),
    min_on_bar: float = 0.5,
    row_weight: float = 4.0,
) -> Optional[Point]:
    """The centre of a ``box_px`` (width, height) box at least ``min_on_bar``
    on a fitted bar, nearest the site: inside a ``window_px`` view centred on
    the site and clear of an ``exclude_px`` box around it (the lamella). A box
    over a bar's edge aligns better than one wholly on the bar, which is flat.
    Nearest counts rows ``row_weight`` times as much as columns: in a tilted
    view the focus changes from row to row, so the area keeps close to the
    site's row (its focus line). None when no such place exists."""
    bw, bh = max(1, int(math.ceil(box_px[0]))), max(1, int(math.ceil(box_px[1])))
    bars = (grid_mask > 0).astype(np.float32)
    cover = cv2.boxFilter(
        bars, -1, (bw, bh), normalize=True, borderType=cv2.BORDER_CONSTANT
    )
    h, w = bars.shape
    ys, xs = np.mgrid[0:h, 0:w]
    dx, dy = np.abs(xs - site.x), np.abs(ys - site.y)
    ok = cover >= min_on_bar
    ok &= (xs >= bw / 2) & (xs <= w - bw / 2) & (ys >= bh / 2) & (ys <= h - bh / 2)
    ok &= (dx <= window_px[0] / 2 - bw / 2) & (dy <= window_px[1] / 2 - bh / 2)
    ok &= (dx >= (exclude_px[0] + bw) / 2) | (dy >= (exclude_px[1] + bh) / 2)
    if not ok.any():
        return None
    d2 = np.where(ok, dx**2 + (row_weight * dy) ** 2, np.inf)
    r, c = np.unravel_index(int(np.argmin(d2)), d2.shape)
    return Point(x=float(c), y=float(r))


def _select(candidates: List[Candidate], per_square: int, total: int) -> None:
    ranked = sorted((c for c in candidates if c.accepted), key=lambda c: -c.score)
    kept: Dict[Optional[int], int] = {}
    n = 0
    for c in ranked:
        if per_square and kept.get(c.square, 0) >= per_square:
            c.rejection = SUPERSEDED
        elif total and n >= total:
            c.rejection = OVER_TOTAL
        else:
            kept[c.square] = kept.get(c.square, 0) + 1
            n += 1


def find_targets(
    mask: np.ndarray,
    pixel_size_m: float,
    milling_angle_deg: float,
    classes: ClassIds,
    config: Optional[TargetingConfig] = None,
    library: Optional[GridTemplateLibrary] = None,
) -> TargetingResult:
    """Lamella sites in one tile's class mask, best first in ``.accepted``."""
    config = config or TargetingConfig()
    if mask.ndim != 2:
        raise ValueError(f"expected a 2D class mask, got shape {mask.shape}")
    if library is None:
        library = template_library(pixel_size_m, config.geometry, milling_angle_deg)
    h, w = mask.shape

    bars = mask == classes.grid_bar
    grid, rotation = library.fit(bars)
    squares = label(grid == 0, connectivity=1)
    centres = {int(r.label): r.centroid for r in regionprops(squares)}
    hole_radius_px = config.geometry.hole_width_m / pixel_size_m / 2

    def area(d_m: float) -> float:
        return math.pi * (d_m / pixel_size_m / 2) ** 2

    min_area, max_area = (
        area(config.min_cell_diameter_m),
        area(config.max_cell_diameter_m),
    )
    box_w = (config.lamella_width_m + 2 * config.clearance_m) / pixel_size_m
    box_h = (config.lamella_height_m + 2 * config.clearance_m) / pixel_size_m
    margin = config.edge_margin_m / pixel_size_m
    weights = {k: v for k, v in config.weights.items() if v > 0}
    offsets = (
        None
        if config.pattern_offsets_m is None or not len(config.pattern_offsets_m)
        else np.asarray(config.pattern_offsets_m, dtype=float) / pixel_size_m
    )

    blobs = label(mask == classes.target)
    candidates: List[Candidate] = []
    for region in regionprops(blobs):
        r, c = region.centroid
        pixel = Point(x=float(c), y=float(r))
        cand = Candidate(
            pixel=pixel,
            point=image_to_microscope_image_coordinates2(pixel, (h, w), pixel_size_m),
            area_px=int(region.area),
            square=_square_of(squares, centres, min(int(r), h - 1), min(int(c), w - 1)),
        )
        candidates.append(cand)
        y0, x0 = int(r - box_h / 2), int(c - box_w / 2)
        y1, x1 = int(y0 + box_h), int(x0 + box_w)
        if region.area < min_area:
            cand.rejection = TOO_SMALL
        elif region.area > max_area:
            cand.rejection = TOO_LARGE
        elif y0 - margin < 0 or x0 - margin < 0 or y1 + margin > h or x1 + margin > w:
            cand.rejection = NEAR_EDGE
        elif grid[y0:y1, x0:x1].any():
            cand.rejection = ON_GRID_BAR
        elif offsets is not None:
            on_bar = _on_bar_fraction(grid, r, c, offsets)
            cand.sub_scores["pattern_on_bar"] = on_bar
            if on_bar > config.max_pattern_on_bar:
                cand.rejection = PATTERN_ON_BAR
        if not cand.accepted:
            continue

        box = mask[y0:y1, x0:x1]
        mid, half = (min_area + max_area) / 2, (max_area - min_area) / 2
        centre = centres.get(cand.square) if cand.square else None
        subs = {
            "cell_size": max(0.0, 1 - abs(region.area - mid) / half)
            if half > 0
            else 1.0,
            "centrality": (
                max(0.0, 1 - math.hypot(r - centre[0], c - centre[1]) / hole_radius_px)
                if centre is not None
                else 1.0
            ),
            "contamination_free": _clear_of(box, classes.contamination),
            "crack_free": _clear_of(box, classes.crack),
        }
        cand.sub_scores.update({k: float(v) for k, v in subs.items()})
        total_w = sum(weights.get(k, 0.0) for k in subs)
        cand.score = (
            float(sum(weights.get(k, 0.0) * v for k, v in subs.items()) / total_w)
            if total_w
            else 1.0
        )

    _select(candidates, config.max_per_square, config.max_total)
    return TargetingResult(
        candidates=candidates,
        grid_mask=grid,
        squares=squares,
        fit_dice=_dice(grid.astype(bool), bars),
        fit_rotation_deg=rotation,
    )
