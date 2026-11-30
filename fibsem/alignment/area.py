"""Choosing where an alignment area goes on an image, with or without a model.

An alignment area is a reduced area of a FIB image that later alignments match
against. A good one has structure to match, stays clear of what will be milled
(milling changes how it looks), and sits near the site's row: in a tilted view
the focus changes from row to row, so an area on the site's row (its focus line)
is in focus when the site is.

`suggest_area` is the picker. It takes any feature mask: the grid bars a
model found (Find Lamella Sites), or `texture_mask` of the image itself, which
needs no model at all (Setup's ``suggest_alignment_area``).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np

from fibsem.structures.settings import FibsemRectangle, Point


def texture_mask(
    image: np.ndarray,
    window_px: int = 31,
    blur_px: float = 3.0,
    percentile: float = 50.0,
) -> np.ndarray:
    """Where *image* has structure to align on: its local contrast (standard
    deviation over a ``window_px`` square, after a ``blur_px`` Gaussian blur
    that takes out pixel noise) above the image's own ``percentile``. Bars,
    cell edges and debris rise above it; flat film, holes and empty
    background fall below it. The defaults suit a 1536 px wide view."""
    data = np.asarray(image, dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"expected a 2D image, got shape {data.shape}")
    if blur_px > 0:
        data = cv2.GaussianBlur(data, (0, 0), blur_px)
    k = (max(1, int(window_px)), max(1, int(window_px)))
    mean = cv2.boxFilter(data, -1, k, borderType=cv2.BORDER_REFLECT)
    mean_sq = cv2.boxFilter(data * data, -1, k, borderType=cv2.BORDER_REFLECT)
    contrast = np.sqrt(np.clip(mean_sq - mean * mean, 0, None))
    return contrast > np.percentile(contrast, percentile)


def suggest_area(
    feature: np.ndarray,
    point: Point,
    box_px: Tuple[float, float],
    window_px: Optional[Tuple[float, float]] = None,
    avoid: Optional[np.ndarray] = None,
    min_coverage: float = 0.5,
    row_weight: float = 4.0,
) -> Optional[Point]:
    """The centre of a ``box_px`` (width, height) box at least ``min_coverage``
    on *feature*, nearest *point*, in pixels of the mask.

    The box lies inside the image, inside a ``window_px`` view centred on
    *point* when one is given, and touches no pixel of *avoid* (the milling
    footprint, grown by its clearance). A box over a feature's edge aligns
    better than one wholly on a flat feature, so coverage is a minimum, not a
    maximum. Nearest counts rows ``row_weight`` times as much as columns, to
    keep the box near *point*'s row. None when no such place exists."""
    bw, bh = max(1, int(math.ceil(box_px[0]))), max(1, int(math.ceil(box_px[1])))
    on = (np.asarray(feature) > 0).astype(np.float32)
    cover = cv2.boxFilter(
        on, -1, (bw, bh), normalize=True, borderType=cv2.BORDER_CONSTANT
    )
    h, w = on.shape
    ys, xs = np.mgrid[0:h, 0:w]
    dx, dy = np.abs(xs - point.x), np.abs(ys - point.y)
    ok = cover >= min_coverage
    ok &= (xs >= bw / 2) & (xs <= w - bw / 2) & (ys >= bh / 2) & (ys <= h - bh / 2)
    if window_px is not None:
        ok &= (dx <= window_px[0] / 2 - bw / 2) & (dy <= window_px[1] / 2 - bh / 2)
    if avoid is not None:
        hit = cv2.boxFilter(
            (np.asarray(avoid) > 0).astype(np.float32),
            -1,
            (bw, bh),
            normalize=False,
            borderType=cv2.BORDER_CONSTANT,
        )
        ok &= hit < 0.5
    if not ok.any():
        return None
    d2 = np.where(ok, dx**2 + (row_weight * dy) ** 2, np.inf)
    r, c = np.unravel_index(int(np.argmin(d2)), d2.shape)
    return Point(x=float(c), y=float(r))


def box_avoid_mask(
    shape: Tuple[int, int], point: Point, size_px: Tuple[float, float]
) -> np.ndarray:
    """A mask of a ``size_px`` (width, height) box centred on *point*: the
    lamella itself, where no milling footprint says more."""
    mask = np.zeros(shape[:2], dtype=bool)
    x0 = int(math.floor(point.x - size_px[0] / 2))
    y0 = int(math.floor(point.y - size_px[1] / 2))
    x1 = int(math.ceil(point.x + size_px[0] / 2))
    y1 = int(math.ceil(point.y + size_px[1] / 2))
    mask[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)] = True
    return mask


def grown(mask: np.ndarray, by_px: float) -> np.ndarray:
    """*mask* grown by ``by_px`` on every side: a footprint with its clearance."""
    r = int(math.ceil(by_px))
    if r <= 0:
        return np.asarray(mask, dtype=bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(np.asarray(mask, dtype=np.uint8), kernel).astype(bool)


def area_at(
    centre: Point, box_px: Tuple[float, float], shape: Tuple[int, int]
) -> Optional[FibsemRectangle]:
    """The reduced area of an image of *shape* that a ``box_px`` box centred on
    *centre* covers; None when it is not a valid reduced area."""
    h, w = shape[:2]
    area = FibsemRectangle(
        left=(centre.x - box_px[0] / 2) / w,
        top=(centre.y - box_px[1] / 2) / h,
        width=box_px[0] / w,
        height=box_px[1] / h,
    )
    return area if area.is_valid_reduced_area else None
