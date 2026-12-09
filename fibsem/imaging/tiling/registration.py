"""Place overview tiles where their pictures say they are.

Uses the pair offsets `layout_check` measures. All tile positions are solved together
by weighted least squares from the confident pairs, with a weak pull back to the plan,
so a tile with no confident neighbours stays where it was planned. Pairs the consensus
disagrees with are dropped, worst first, so one false match on a repeating grid-bar
lattice cannot drag its neighbours.

The solved positions are in the pictures' own pixels. Most of how they differ from the
plan is one stretch and rotation for the whole run -- the pixel size or the stage
scale being a few percent out for that view -- and the rest is each tile's own error,
a few µm of stage repeatability. So a stretch and rotation is fitted to the tile
centres first, and each tile is resampled through it into the plan's pixels: one
mosaic pixel is one pixel size of stage travel, wherever it is. That keeps the mosaic
an ordinary image -- its centre, size and pixel size are the plan's -- so a point
picked on it goes back through the usual conversion to the right stage position.

What is left after the fit is each tile's own move. `measure_registration` applies
the result only while the largest of those is within `MAX_SHIFT`, and the fitted
stretch within `MAX_STRETCH`, and records them either way, so a run says how far its
tiles were off whether or not it was asked to align them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import (
    Annotated,
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import cv2
import numpy as np

from fibsem.codec import NotSaved, encode
from fibsem.imaging.tiling.layout_check import (
    DEFAULT_MIN_SCORE,
    PairMeasurement,
    TileKey,
    TileLayoutCheck,
)

logger = logging.getLogger(__name__)

PixelPosition = Tuple[float, float]  # (y, x): top-left corner on the canvas

# Fewer confident pairs than this and the tiles are left as planned: on a 2x2 one
# false match would be half the evidence, and nothing could outvote it.
MIN_PAIRS = 3

# How strongly each tile is held to its planned position, relative to a pair offset
# of score 1. Small, so a confident measurement wins; non-zero, so a tile whose every
# neighbour was rejected still has a position: the plan.
PRIOR_WEIGHT = 0.01

# A pair that disagrees with the solved layout by more than this fraction of the
# tile's longer side is dropped. Generous, because real tiles do not quite fit a
# translation: on a tilted stage each row is at a different height, and pairs around
# a loop disagree by a few pixels.
MAX_RESIDUAL = 0.02

# The largest move, in metres, a tile may get from its planned place, once the run's
# stretch and rotation are taken out, for the aligned mosaic to be used. What is left
# is the stage's own repeatability: on a real 3 x 5 of 500 um tiles, 11 % stretched in
# y, the largest was about 10 um. More than this is more likely a false match.
MAX_SHIFT = 15e-6

# The largest stretch (as a fraction, either axis) and rotation the fit may find for
# the aligned mosaic to be used. Beyond these the view's calibration is too far out
# to correct quietly; the plan is kept and the run warns. The layout check searches
# up to 35 % of a tile, so a fit past this is still measured and recorded.
MAX_STRETCH = 0.2
MAX_ROTATION_DEG = 5.0

# How strongly the fitted stretch and rotation are held to none, per tile, relative
# to a tile's own size squared. Only matters along an axis the grid does not span (a
# single row says nothing about the y scale), where it keeps the fit at no stretch.
FIT_PRIOR_WEIGHT = 1e-3

# The share of an axis's neighbour pairs that must match for the fit to say anything
# about that axis. Below it the tiles along that axis may not overlap at all (a stage
# that steps much further than planned leaves gaps), and the few pairs left can match
# the grid bars a period off, which fits a wrong stretch and turn without complaint.
MIN_AXIS_MATCHED = 0.5

Placement = np.ndarray  # 2 x 3: canvas (y, x) = M @ (y, x, 1) of the tile's pixel


def registered_positions(
    planned: Mapping[TileKey, PixelPosition],
    pairs: Sequence[PairMeasurement],
    tile_size: int,
    min_score: float = DEFAULT_MIN_SCORE,
) -> Tuple[Optional[Dict[TileKey, PixelPosition]], int, str]:
    """Each tile's registered top-left on the canvas, or None when too few pairs
    matched to say.

    Returns the positions (or None), how many pairs they were solved from, and a
    sentence saying why when None.

    Args:
        planned: Each acquired tile's planned top-left, (y, x) in pixels.
        pairs: The layout check's pair measurements.
        tile_size: The tile's longer side in pixels, which scales `MAX_RESIDUAL`.
        min_score: Pairs below this are not used.
    """
    used = [p for p in pairs if p.is_confident(min_score)]
    if len(used) < MIN_PAIRS:
        return (
            None,
            len(used),
            (
                f"{len(used)} tile pairs could be matched, and aligning them "
                f"needs {MIN_PAIRS}."
            ),
        )

    keys = list(planned)
    positions = _solve(keys, planned, used)
    limit = MAX_RESIDUAL * tile_size
    while used:
        worst = max(used, key=lambda p: _residual(p, positions))
        if _residual(worst, positions) <= limit:
            break
        logger.debug(
            f"Dropping tile pair {worst.a}-{worst.b}: disagrees with its neighbours "
            f"by {_residual(worst, positions):.1f} px"
        )
        used.remove(worst)
        positions = _solve(keys, planned, used)
    return positions, len(used), ""


@dataclass
class Registration:
    """Where a run's tiles were measured to be, and whether the mosaic used it.

    ``stretch`` is how much longer than planned the pictures' steps were, ``[y, x]``
    as fractions (1.0 is as planned), and ``rotation_deg`` how far they turned: the
    run's calibration error for this view, fitted over every tile. ``shifts`` is each
    tile's own move from its planned place once that is taken out, ``"row,col":
    [dy, dx]`` in metres (y down, as on the canvas). All are recorded whether or not
    the tiles were moved. ``placements`` is what the mosaic is composed from when
    ``applied``: each tile's pixels mapped onto the canvas; not part of the record.
    """

    requested: bool
    applied: bool = False
    note: str = ""
    pairs_used: int = 0
    stretch: Optional[List[float]] = None
    rotation_deg: Optional[float] = None
    shifts: Dict[str, List[float]] = field(default_factory=dict)
    largest_shift: Optional[float] = None
    limit: float = MAX_SHIFT
    placements: Annotated[Optional[Dict[TileKey, Placement]], NotSaved] = field(
        default=None, repr=False, compare=False
    )

    def to_dict(self) -> Dict[str, Any]:
        return encode(self)

    def summary(self) -> Dict[str, Any]:
        """The record without the per-tile shifts."""
        out = self.to_dict()
        del out["shifts"]
        return out


@dataclass
class TileFit:
    """The stretch and rotation from the plan's pixels to the pictures', and where
    that puts each tile back on the plan's canvas."""

    matrix: np.ndarray  # 2 x 2, (y, x): picture = matrix @ planned + offset
    offset: np.ndarray  # (y, x)
    placements: Dict[TileKey, Placement]
    moves: Dict[TileKey, PixelPosition]  # each tile's own move, canvas pixels

    @property
    def stretch(self) -> Tuple[float, float]:
        """Along y and x: the length of each of the matrix's columns."""
        sy, sx = np.hypot(self.matrix[0], self.matrix[1])
        return float(sy), float(sx)

    @property
    def rotation_deg(self) -> float:
        """The mean turn of the two axes; positive is clockwise in image coordinates
        (y down), as the layout check's angles are."""
        x_turn = np.arctan2(self.matrix[0, 1], self.matrix[1, 1])
        y_turn = np.arctan2(-self.matrix[1, 0], self.matrix[0, 0])
        return float(np.degrees((x_turn + y_turn) / 2))


def fit_tiles(
    planned: Mapping[TileKey, PixelPosition],
    positions: Mapping[TileKey, PixelPosition],
    tile_shape: Tuple[int, int],
) -> TileFit:
    """Fit one stretch and rotation from the planned tile centres to the solved ones,
    and place each tile back on the plan's canvas through it.

    A tile's centre is where the stage was told to go, so the fit is made at the
    centres: the stage's own errors there are each tile's move, and everything else in
    the tile is placed relative to it. The solved positions' offset is arbitrary
    (`_solve` removes the mean), and the fit's offset takes it up.

    Args:
        planned: Each tile's planned top-left, (y, x) canvas pixels.
        positions: Each tile's solved top-left, (y, x) in the pictures' pixels.
        tile_shape: (height, width) of a tile.
    """
    keys = [k for k in planned if k in positions]
    centre = np.array(tile_shape, dtype=float) / 2
    src = np.array([planned[k] for k in keys], dtype=float) + centre
    dst = np.array([positions[k] for k in keys], dtype=float) + centre
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    s, d = src - src_mean, dst - dst_mean
    # Least squares for d = s @ M.T, held weakly to no stretch (M = I).
    prior = FIT_PRIOR_WEIGHT * len(keys) * float(max(tile_shape)) ** 2
    matrix = np.linalg.solve(s.T @ s + prior * np.eye(2), s.T @ d + prior * np.eye(2)).T
    offset = dst_mean - matrix @ src_mean

    inverse = np.linalg.inv(matrix)
    placements, moves = {}, {}
    for k in keys:
        # Tile pixel u is picture pixel positions[k] + u, which is canvas pixel
        # inverse @ (positions[k] + u - offset).
        shift = inverse @ (np.asarray(positions[k], dtype=float) - offset)
        placements[k] = np.hstack([inverse, shift[:, None]])
        landed = inverse @ centre + shift
        moves[k] = tuple(landed - (np.asarray(planned[k], dtype=float) + centre))
    return TileFit(matrix=matrix, offset=offset, placements=placements, moves=moves)


def measure_registration(
    check: Optional[TileLayoutCheck],
    planned: Mapping[TileKey, PixelPosition],
    tile_shape: Tuple[int, int],
    pixel_size: Optional[float],
    requested: bool,
    limit: float = MAX_SHIFT,
) -> Registration:
    """Solve where a run's tiles are from its layout check, fit the run's stretch and
    rotation, and decide whether the mosaic uses it: only when ``requested``
    (``register_tiles``), each axis has `MIN_AXIS_MATCHED` of its pairs matched, the
    stretch is within `MAX_STRETCH` and `MAX_ROTATION_DEG`,
    and the largest tile's own move is within ``limit`` metres. The one step both tiled
    runners take.

    Never raises: a run's tiles are worth more than its registration, so a failure is
    a note in the record, and the plan is kept.
    """
    registration = Registration(requested=requested, limit=limit)
    if check is None:
        registration.note = "Tiles were left as planned: the layout check did not run."
        return _logged(registration)
    try:
        positions, registration.pairs_used, why = registered_positions(
            planned, check.pairs, tile_size=max(tile_shape)
        )
        if positions is None:
            registration.note = f"Tiles were left as planned: {why}"
            return _logged(registration)
        sparse = _sparse_axes(check.pairs)
        if sparse:
            registration.note = f"Tiles were left as planned: {sparse}"
            return _logged(registration)
        fit = fit_tiles(planned, positions, tile_shape)
        stretch_y, stretch_x = fit.stretch
        registration.stretch = [stretch_y, stretch_x]
        registration.rotation_deg = fit.rotation_deg
        scale = pixel_size or 0.0
        registration.shifts = {
            f"{r},{c}": [float(dy * scale), float(dx * scale)]
            for (r, c), (dy, dx) in fit.moves.items()
        }
        largest = max(float(np.hypot(dy, dx)) for dy, dx in fit.moves.values())
        if not pixel_size:
            registration.note = (
                "Tiles were left as planned: the pixel size is unknown, so how far "
                "they would move cannot be checked."
            )
            return _logged(registration)
        registration.largest_shift = largest * pixel_size
        found = (
            f"steps were {stretch_x - 1:+.1%} in x and {stretch_y - 1:+.1%} in y, "
            f"turned {fit.rotation_deg:+.1f}°, and the largest tile's own move is "
            f"{registration.largest_shift * 1e6:.1f} µm ({len(fit.moves)} tiles, "
            f"{registration.pairs_used} matched pairs)"
        )
        worst_stretch = max(abs(stretch_y - 1), abs(stretch_x - 1))
        if not requested:
            registration.note = f"Tiles were left as planned, as asked; {found}."
        elif worst_stretch > MAX_STRETCH or abs(fit.rotation_deg) > MAX_ROTATION_DEG:
            registration.note = (
                f"Tiles were left as planned: {found}. That is more stretch or turn "
                f"than {MAX_STRETCH:.0%} or {MAX_ROTATION_DEG:.0f}° allow; the "
                "calibration for this view needs a check."
            )
        elif registration.largest_shift > limit:
            registration.note = (
                f"Tiles were left as planned: {found}, more than the "
                f"{limit * 1e6:.0f} µm limit. A tile may have been matched wrongly."
            )
        else:
            registration.applied = True
            registration.placements = fit.placements
            registration.note = f"Tiles aligned: {found}."
    except Exception as e:  # noqa: BLE001 - the tiles are worth more than this
        registration.note = f"Tiles were left as planned: aligning them failed ({e})."
        logger.warning(registration.note)
        return registration
    return _logged(registration)


def _sparse_axes(pairs: Sequence[PairMeasurement]) -> str:
    """Why an axis has too few matched pairs to trust, or "" when both have enough."""
    for axis, between in (("x", "columns"), ("y", "rows")):
        along = [p for p in pairs if p.axis == axis]
        matched = sum(p.is_confident() for p in along)
        if along and matched < MIN_AXIS_MATCHED * len(along):
            return (
                f"only {matched} of {len(along)} pairs between {between} matched, so "
                f"the {between} may not overlap. The stage may step further than "
                "planned in this view: check its calibration, or take more overlap."
            )
    return ""


def _logged(registration: Registration) -> Registration:
    refused = registration.requested and not registration.applied
    logger.log(logging.WARNING if refused else logging.INFO, registration.note)
    return registration


def _residual(
    pair: PairMeasurement, positions: Mapping[TileKey, PixelPosition]
) -> float:
    a, b = positions[pair.a], positions[pair.b]
    dy, dx = pair.measured  # type: ignore[misc]
    return float(np.hypot(b[0] - a[0] - dy, b[1] - a[1] - dx))


def _solve(
    keys: List[TileKey],
    planned: Mapping[TileKey, PixelPosition],
    pairs: Iterable[PairMeasurement],
) -> Dict[TileKey, PixelPosition]:
    """Weighted least squares for the corrections to the plan, mean removed.

    Solved as corrections rather than positions, which keeps the numbers small and
    makes the prior a pull towards zero. The axes are independent, so both are solved
    at once against one design matrix.
    """
    index = {k: i for i, k in enumerate(keys)}
    rows, rhs = [], []
    for p in pairs:
        if p.a not in index or p.b not in index:
            continue
        row = np.zeros(len(keys))
        row[index[p.b]], row[index[p.a]] = 1.0, -1.0
        weight = np.sqrt(max(p.score or 0.0, 0.0))
        rows.append(row * weight)
        correction = np.subtract(p.measured, p.planned)
        rhs.append(correction * weight)
    prior = np.sqrt(PRIOR_WEIGHT) * np.eye(len(keys))
    design = np.vstack([*rows, prior]) if rows else prior
    target = (
        np.vstack([*rhs, np.zeros((len(keys), 2))]) if rhs else np.zeros((len(keys), 2))
    )
    correction, *_ = np.linalg.lstsq(design, target, rcond=None)
    # The mosaic is placed by its centre; corrections must not move it as a whole.
    correction -= correction.mean(axis=0)
    return {
        k: (planned[k][0] + correction[i, 0], planned[k][1] + correction[i, 1])
        for k, i in index.items()
    }


def translation(position: PixelPosition) -> Placement:
    """A tile placed at `position` (its top-left, (y, x)) without resampling."""
    return np.array([[1.0, 0.0, position[0]], [0.0, 1.0, position[1]]])


def compose_mosaic(
    tiles: Mapping[TileKey, np.ndarray],
    placements: Mapping[TileKey, Placement],
    shape: Tuple[int, int],
    dtype=None,
) -> np.ndarray:
    """Resample each tile onto a canvas of `shape` through its placement, blending
    where tiles overlap.

    Across an overlap each tile's weight falls off towards its own edges, so a seam
    is a gradual hand-over rather than the scan edge of whichever tile came last, and
    a tile's edge pixels (the worst of a scan) count least. Where no tile lands the
    canvas keeps its zeros. A tile placed by a whole-pixel translation is copied
    exactly.
    """
    if not tiles:
        raise ValueError("No tiles to compose")
    first = next(iter(tiles.values()))
    dtype = np.dtype(dtype or first.dtype)
    total = np.zeros(shape, dtype=np.float32)
    weights = np.zeros(shape, dtype=np.float32)
    for key in sorted(k for k in tiles if k in placements):
        _add_tile(total, weights, tiles[key], np.asarray(placements[key], float))
    covered = weights > 0
    total[covered] /= weights[covered]
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        np.clip(np.rint(total, out=total), info.min, info.max, out=total)
    return total.astype(dtype)


def _edge_weight(h: int, w: int) -> np.ndarray:
    """Falls off linearly to each edge: 1 at the edge pixel, highest in the middle."""
    wy = np.minimum(np.arange(1, h + 1), np.arange(h, 0, -1)).astype(np.float32)
    wx = np.minimum(np.arange(1, w + 1), np.arange(w, 0, -1)).astype(np.float32)
    return wy[:, None] * wx[None, :]


def _add_tile(
    total: np.ndarray, weights: np.ndarray, tile: np.ndarray, placement: Placement
) -> None:
    """Resample `tile` into the part of the canvas it covers and add it, weighted."""
    h, w = tile.shape[:2]
    corners = np.array([[0, 0, 1], [0, w, 1], [h, 0, 1], [h, w, 1]], dtype=float)
    landed = corners @ placement.T
    y0, x0 = np.floor(landed.min(axis=0)).astype(int)
    y1, x1 = np.ceil(landed.max(axis=0)).astype(int)
    y0, x0 = max(y0, 0), max(x0, 0)
    y1, x1 = min(y1, total.shape[0]), min(x1, total.shape[1])
    if y1 <= y0 or x1 <= x0:
        return
    # cv2 works in (x, y): swap the axes, and shift to the box's corner.
    m = placement
    xy = np.array(
        [[m[1, 1], m[1, 0], m[1, 2] - x0], [m[0, 1], m[0, 0], m[0, 2] - y0]],
        dtype=np.float64,
    )
    size = (x1 - x0, y1 - y0)
    if _is_whole_translation(placement):
        dy, dx = int(round(m[0, 2])) - y0, int(round(m[1, 2])) - x0
        src = tile[max(0, -dy) : size[1] - dy, max(0, -dx) : size[0] - dx]
        part = np.zeros((size[1], size[0]), dtype=np.float32)
        weight = np.zeros_like(part)
        ty, tx = max(0, dy), max(0, dx)
        part[ty : ty + src.shape[0], tx : tx + src.shape[1]] = src
        edge = _edge_weight(h, w)[
            max(0, -dy) : size[1] - dy, max(0, -dx) : size[0] - dx
        ]
        weight[ty : ty + src.shape[0], tx : tx + src.shape[1]] = edge
    else:
        part = cv2.warpAffine(
            tile.astype(np.float32), xy, size, flags=cv2.INTER_LINEAR, borderValue=0
        )
        weight = cv2.warpAffine(
            _edge_weight(h, w), xy, size, flags=cv2.INTER_LINEAR, borderValue=0
        )
    total[y0:y1, x0:x1] += part * weight
    weights[y0:y1, x0:x1] += weight


def _is_whole_translation(placement: Placement) -> bool:
    return bool(
        np.allclose(placement[:, :2], np.eye(2))
        and np.allclose(placement[:, 2], np.round(placement[:, 2]))
    )
