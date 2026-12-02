"""Fitting a grid to a bar mask: a rendered grid of known geometry, rotated
and put in the perspective of the view angle, matched against the mask.

`GridTemplateLibrary` renders the grid at every rotation once per pixel size,
geometry and view angle (`template_library` keeps the last two), and `fit`
returns the rendered grid that best matches a bar mask, at the mask's size, and
its rotation. Nothing here needs a microscope or a model; the mask can come
from any segmentation model or from labels drawn by hand.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# The rendered grid is 5 x 5 squares; the image must fit inside it.
GRID_SQUARES = 5
# Bar outline thickness, in template pixels, when the grid is rendered.
BAR_OUTLINE_PX = 30
# Template matching runs on every DOWNSAMPLE-th pixel of mask and grid.
DOWNSAMPLE = 10
ROTATION_MAX_DEG = 90
ROTATION_STEP_DEG = 1
# With the grid's rotation known, a tile tries only rotations this close to it.
ROTATION_WINDOW_DEG = 1
# Pixels trimmed from each rendered grid before matching, beyond the
# perspective's own compression (rows) and distortion (columns).
CROP_ROWS_PX = 50
CROP_COLS_PX = 400
# Libraries kept in memory, one per pixel size, geometry and milling angle.
LIBRARY_CACHE_SIZE = 2


@dataclass(frozen=True)
class GridGeometry:
    hole_width_m: float = 90e-6
    pitch_m: float = 125e-6
    bar_width_m: float = 35e-6
    # Sets how strongly the front of the grid widens in the perspective.
    working_distance_m: float = 16.13e-3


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


def rotation_difference(a: float, b: float) -> float:
    """Degrees between two grid rotations; a square grid repeats every 90."""
    d = (a - b) % ROTATION_MAX_DEG
    return min(d, ROTATION_MAX_DEG - d)


def grid_rotation(
    rotations: Sequence[float], weights: Sequence[float], outlier_deg: float = 3.0
) -> Optional[float]:
    """One rotation for a grid from its tiles' own fits: the rotation most of
    the weight agrees on (within ``outlier_deg``), averaged over the tiles
    that agree, on the 90 degree circle. None with no tiles."""
    pairs = [(float(r), max(float(w), 0.0)) for r, w in zip(rotations, weights)]
    if not pairs:
        return None

    def near(centre: float) -> List[Tuple[float, float]]:
        return [p for p in pairs if rotation_difference(p[0], centre) <= outlier_deg]

    centre = max((r for r, _ in pairs), key=lambda r: sum(w for _, w in near(r)))
    agree = near(centre)
    total = sum(w for _, w in agree)
    if total == 0:
        return centre
    # Each rotation as its nearest turn to the centre, so 89 and 1 average to 0.
    offset = (
        sum(w * (((r - centre + 45) % ROTATION_MAX_DEG) - 45) for r, w in agree) / total
    )
    return round(centre + offset, 6) % ROTATION_MAX_DEG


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

    def fit(
        self,
        bars: np.ndarray,
        rotation_deg: Optional[float] = None,
        window_deg: float = ROTATION_WINDOW_DEG,
    ) -> Tuple[np.ndarray, float]:
        """The rendered grid that best matches ``bars`` (1 on a bar), at the
        image's size, and its rotation. With ``rotation_deg`` only rotations
        within ``window_deg`` of it are tried, so only the offset is fitted."""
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
            if (
                rotation_deg is not None
                and rotation_difference(self.angles[i], rotation_deg) > window_deg
            ):
                continue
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
