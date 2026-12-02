"""Lamella sites from a segmentation mask of a grid overview tile.

The mask's grid-bar class is fitted with a rendered grid
(`fibsem.analysis.grid.fit`) to find the grid squares. Each
blob of the target class is a candidate site; a candidate is rejected when
its lamella box is too near the image edge or touches a fitted bar, or when
more than ``max_pattern_on_bar`` of its milling patterns (when given) lands on
a bar or off the image; it is scored
on its size, how central it is in its square and how much of its lamella
box is free of contamination and cracks, and the best ones per square are kept.
`fibsem.alignment.area.suggest_area` picks a place on the fitted bars
(``grid_mask``) near a site to align on.

Classes are named by role (target, grid_bar, contamination, crack) through
``ClassIds``, so the model's class ids can change without code changes.
Nothing here needs a microscope or a model; the mask can come from any
segmentation model or from labels drawn by hand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from skimage.measure import label, regionprops

from fibsem.analysis.grid.fit import (
    GridGeometry,
    GridTemplateLibrary,
    template_library,
)
from fibsem.conversions import image_to_microscope_image_coordinates2
from fibsem.structures.settings import Point

TOO_SMALL = "too_small"
TOO_LARGE = "too_large"
NEAR_EDGE = "near_edge"
ON_GRID_BAR = "on_grid_bar"
PATTERN_ON_BAR = "pattern_on_bar"
SUPERSEDED = "superseded"
OVER_TOTAL = "over_total"
# The fitted grid overlaps the model's bars too little to trust (no bars in the
# tile, or another mesh): the tile's sites are dropped.
POOR_GRID_FIT = "poor_grid_fit"

# The sites picture: its longer side at most this, and its colours (BGR).
OVERLAY_SIDE = 1024
BAR_TINT = (40, 160, 230)
KEPT = (3, 255, 118)
REFUSED = (40, 40, 220)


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
    # The least fit for the tile's sites to count; under it every site is
    # POOR_GRID_FIT. A grid fitted freely is judged by its Dice overlap with
    # the mask's bars. One fitted at the grid's rotation (from all its tiles)
    # is judged by how much of the mask's bars lie on it, as a tile showing
    # few bars still places them well; it needs at least ``min_bar_fraction``
    # of the tile to be bar.
    min_fit_dice: float = 0.6
    min_bar_fraction: float = 0.01


@dataclass
class Candidate:
    pixel: Point  # x = column, y = row in the tile
    point: Point  # metres from the tile's centre, y up
    area_px: int
    square: Optional[int] = None
    # The centre of the candidate's square in the tile (x = column, y = row).
    square_pixel: Optional[Point] = None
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
    # What the fit is judged by (see TargetingConfig.min_fit_dice): the Dice,
    # or, for a grid fitted at a known rotation, the mask's bars on the grid.
    fit_quality: float = 0.0

    @property
    def accepted(self) -> List[Candidate]:
        return sorted(
            (c for c in self.candidates if c.accepted), key=lambda c: -c.score
        )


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


def _centre_point(
    centres: Dict[int, Tuple[float, float]], square: Optional[int]
) -> Optional[Point]:
    """The centre of *square* as a point (x = column, y = row); None without one."""
    if square not in centres:
        return None
    r, c = centres[square]
    return Point(x=float(c), y=float(r))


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


def _result(
    candidates: List[Candidate],
    grid: np.ndarray,
    bars: np.ndarray,
    squares: np.ndarray,
    rotation: float,
    config: TargetingConfig,
    held: bool = False,
) -> TargetingResult:
    """The tile's result: every site dropped when the grid fits its bars too
    poorly, and the best kept per square and in all. ``held``: the grid was
    fitted at a rotation it was given."""
    fit_dice = _dice(grid.astype(bool), bars)
    quality = fit_dice
    if held:
        on = float(np.logical_and(grid, bars).sum() / max(int(bars.sum()), 1))
        quality = on if bars.mean() >= config.min_bar_fraction else 0.0
    if quality < config.min_fit_dice:
        for c in candidates:
            if c.rejection is None:
                c.rejection = POOR_GRID_FIT
    _select(candidates, config.max_per_square, config.max_total)
    return TargetingResult(
        candidates=candidates,
        grid_mask=grid,
        squares=squares,
        fit_dice=fit_dice,
        fit_rotation_deg=rotation,
        fit_quality=quality,
    )


def find_targets(
    mask: np.ndarray,
    pixel_size_m: float,
    milling_angle_deg: float,
    classes: ClassIds,
    config: Optional[TargetingConfig] = None,
    library: Optional[GridTemplateLibrary] = None,
    rotation_deg: Optional[float] = None,
) -> TargetingResult:
    """Lamella sites in one tile's class mask, best first in ``.accepted``.
    With ``rotation_deg`` (the grid's rotation, from all its tiles) the tile's
    grid is fitted at that rotation, its offset only."""
    config = config or TargetingConfig()
    if mask.ndim != 2:
        raise ValueError(f"expected a 2D class mask, got shape {mask.shape}")
    if library is None:
        library = template_library(pixel_size_m, config.geometry, milling_angle_deg)
    h, w = mask.shape

    bars = mask == classes.grid_bar
    grid, rotation = library.fit(bars, rotation_deg=rotation_deg)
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
        cand.square_pixel = _centre_point(centres, cand.square)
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

    return _result(
        candidates, grid, bars, squares, rotation, config, rotation_deg is not None
    )


def sites_overlay(
    image: np.ndarray,
    result: TargetingResult,
    config: TargetingConfig,
    px: float,
    labels: Optional[Sequence[Optional[str]]] = None,
) -> np.ndarray:
    """The tile (BGR, for cv2) in grey with the fitted bars tinted, kept sites boxed in green
    and refused ones (other than fragments too small to be cells)
    crossed in red. A kept site is labelled with its score, or with its entry
    in *labels* (one per candidate, such as the lamella made from it)."""
    grey = image.astype(np.float32)
    lo, hi = np.percentile(grey, (1, 99))
    grey = np.clip((grey - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    bars = result.grid_mask > 0
    rgb[bars] = (0.6 * rgb[bars] + 0.4 * np.array(BAR_TINT)).astype(np.uint8)
    bw, bh = config.lamella_width_m / px, config.lamella_height_m / px
    scale = max(1, int(round(max(image.shape) / OVERLAY_SIDE)))
    for i, c in enumerate(result.candidates):
        x, y = int(c.pixel.x), int(c.pixel.y)
        label = labels[i] if labels is not None and i < len(labels) else None
        if c.accepted:
            p0 = (int(x - bw / 2), int(y - bh / 2))
            p1 = (int(x + bw / 2), int(y + bh / 2))
            cv2.rectangle(rgb, p0, p1, KEPT, 2 * scale)
            cv2.putText(
                rgb,
                label or f"{c.score:.2f}",
                (p1[0] + 4, p0[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * scale,
                KEPT,
                scale,
                cv2.LINE_AA,
            )
        elif c.rejection != TOO_SMALL:  # fragments would bury the picture
            cv2.drawMarker(
                rgb, (x, y), REFUSED, cv2.MARKER_TILTED_CROSS, 12 * scale, scale
            )
    if scale > 1:
        rgb = cv2.resize(
            rgb,
            (image.shape[1] // scale, image.shape[0] // scale),
            interpolation=cv2.INTER_AREA,
        )
    return rgb


def bar_fit(
    mask: np.ndarray,
    pixel_size_m: float,
    milling_angle_deg: float,
    classes: ClassIds,
    config: Optional[TargetingConfig] = None,
) -> Tuple[float, float]:
    """The rotation of the grid fitted freely to one tile's bars, and how well
    it fits (Dice). A grid's tiles' fits give it one rotation (`grid_rotation`)."""
    config = config or TargetingConfig()
    library = template_library(pixel_size_m, config.geometry, milling_angle_deg)
    bars = mask == classes.grid_bar
    grid, rotation = library.fit(bars)
    return rotation, _dice(grid.astype(bool), bars)


def number_squares(
    centres_m: Sequence[Optional[Tuple[float, float]]], pitch_m: float
) -> List[Optional[int]]:
    """One number per grid square across a grid's tiles: square centres (stage
    x, y in metres) closer than half a pitch are one square, wherever they were
    seen. Numbered from 1 in rows, top first, then left to right; None stays
    None."""
    clusters: List[List[Tuple[float, float]]] = []
    member: List[Optional[int]] = []
    for centre in centres_m:
        if centre is None:
            member.append(None)
            continue
        for i, points in enumerate(clusters):
            cx, cy = np.mean(points, axis=0)
            if math.hypot(centre[0] - cx, centre[1] - cy) < pitch_m / 2:
                points.append(centre)
                member.append(i)
                break
        else:
            clusters.append([centre])
            member.append(len(clusters) - 1)
    means = [np.mean(points, axis=0) for points in clusters]
    order = sorted(
        range(len(clusters)),
        key=lambda i: (round(-means[i][1] / pitch_m), means[i][0]),
    )
    number = {i: n + 1 for n, i in enumerate(order)}
    return [None if m is None else number[m] for m in member]
