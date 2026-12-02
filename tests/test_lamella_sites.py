import numpy as np
import pytest
from skimage.measure import label, regionprops

from fibsem.alignment.area import suggest_area
from fibsem.analysis.sites.lamella import (
    NEAR_EDGE,
    ON_GRID_BAR,
    OVER_TOTAL,
    PATTERN_ON_BAR,
    POOR_GRID_FIT,
    SUPERSEDED,
    TOO_SMALL,
    ClassIds,
    GridGeometry,
    TargetingConfig,
    find_targets,
    pattern_offsets,
    template_library,
)
from fibsem.structures.settings import Point

PX = 0.5e-6
ANGLE = 15
CLASSES = ClassIds(target=1, grid_bar=2, contamination=3)


@pytest.fixture(scope="module")
def lib():
    return template_library(PX, GridGeometry(), ANGLE)


def _tile(lib, rotation=23, h=200, w=400):
    """A class mask of the rendered grid, and the centres of its whole squares.
    At a 15 degree milling angle the grid is foreshortened about four times
    top to bottom, so the tile is wide and short."""
    full = lib.render(rotation)
    y, x = (full.shape[0] - h) // 2, (full.shape[1] - w) // 2
    grid = full[y : y + h, x : x + w]
    mask = np.where(grid > 0, 2, 0).astype(np.uint8)
    squares = [
        r
        for r in regionprops(label(grid == 0, connectivity=1))
        if r.bbox[0] > 50
        and r.bbox[1] > 60
        and r.bbox[2] < h - 50
        and r.bbox[3] < w - 60
    ]
    assert squares, "the test tile should hold a whole grid square"
    return mask, [tuple(int(v) for v in r.centroid) for r in squares]


def _disc(mask, centre, radius, value=1):
    yy, xx = np.ogrid[: mask.shape[0], : mask.shape[1]]
    mask[(yy - centre[0]) ** 2 + (xx - centre[1]) ** 2 <= radius**2] = value


def test_the_fit_finds_the_grids_rotation(lib):
    mask, _ = _tile(lib, rotation=23)
    result = find_targets(mask, PX, ANGLE, CLASSES, library=lib)
    assert result.fit_rotation_deg == 23
    assert result.fit_dice > 0.97


def test_a_tile_the_grid_fits_poorly_keeps_no_site(lib):
    mask, centres = _tile(lib)
    for centre in centres:
        _disc(mask, centre, 10)
    good = find_targets(mask, PX, ANGLE, CLASSES, library=lib)
    assert good.accepted
    strict = TargetingConfig(min_fit_dice=good.fit_dice + 0.01)
    poor = find_targets(mask, PX, ANGLE, CLASSES, strict, library=lib)
    assert not poor.accepted
    assert {c.rejection for c in poor.candidates if c.rejection} >= {POOR_GRID_FIT}


def test_one_site_per_square_the_best_one(lib):
    mask, centres = _tile(lib)
    cy, cx = centres[0]
    _disc(mask, (cy, cx), 8)  # central
    _disc(mask, (cy + 6, cx + 30), 8)  # same square, off centre
    result = find_targets(mask, PX, ANGLE, CLASSES, library=lib)
    kept = result.accepted
    assert len(kept) == 1
    assert abs(kept[0].pixel.y - cy) < 1 and abs(kept[0].pixel.x - cx) < 1
    assert [c.rejection for c in result.candidates].count(SUPERSEDED) == 1

    everything = find_targets(
        mask, PX, ANGLE, CLASSES, TargetingConfig(max_per_square=0), library=lib
    )
    assert len(everything.accepted) == 2
    capped = find_targets(
        mask,
        PX,
        ANGLE,
        CLASSES,
        TargetingConfig(max_per_square=0, max_total=1),
        library=lib,
    )
    assert [c.rejection for c in capped.candidates].count(OVER_TOTAL) == 1


def test_sites_on_a_bar_at_the_edge_or_too_small_are_refused(lib):
    mask, centres = _tile(lib)
    bar = tuple(int(v) for v in np.argwhere(mask[80:120, 100:300] == 2)[0] + (80, 100))
    _disc(mask, bar, 12)
    _disc(mask, (10, 200), 8)
    _disc(mask, centres[0], 2)
    reasons = {
        c.rejection
        for c in find_targets(mask, PX, ANGLE, CLASSES, library=lib).candidates
    }
    assert {ON_GRID_BAR, NEAR_EDGE, TOO_SMALL} <= reasons


def test_contamination_in_the_lamella_box_lowers_the_score(lib):
    mask, centres = _tile(lib)
    _disc(mask, centres[0], 8)
    clean = find_targets(mask, PX, ANGLE, CLASSES, library=lib).accepted[0]
    mask[
        centres[0][0] - 8 : centres[0][0] - 2, centres[0][1] - 11 : centres[0][1] + 11
    ] = 3
    dirty = find_targets(mask, PX, ANGLE, CLASSES, library=lib).accepted[0]
    assert (
        dirty.sub_scores["contamination_free"]
        < 1.0
        == clean.sub_scores["contamination_free"]
    )
    assert dirty.score < clean.score


def test_the_library_is_built_once_and_a_large_tile_is_refused(lib):
    assert template_library(PX, GridGeometry(), ANGLE) is lib
    with pytest.raises(ValueError, match="larger than the rendered grid"):
        lib.fit(np.zeros((2000, 2000), bool))


def test_class_ids_come_from_the_cards_roles():
    class Card:
        roles = {"target": 5, "grid_bar": 2, "crack": 7}

        def class_id(self, key):
            if key not in self.roles:
                raise KeyError(key)
            return self.roles[key]

    assert ClassIds.from_card(Card()) == ClassIds(5, 2, None, 7)
    Card.roles = {"target": 5}
    with pytest.raises(KeyError, match="grid_bar"):
        ClassIds.from_card(Card())


def _trenches(width_px, gap_px, height_px, shape=(400, 600)):
    """Two trenches above and below a site at the centre of an image, as a
    pattern mask."""
    mask = np.zeros(shape, bool)
    cy, cx = shape[0] // 2, shape[1] // 2
    x0, x1 = cx - width_px // 2, cx + width_px // 2
    mask[cy - gap_px - height_px : cy - gap_px, x0:x1] = True
    mask[cy + gap_px : cy + gap_px + height_px, x0:x1] = True
    return mask


def test_a_site_whose_trenches_land_on_a_bar_is_rejected(lib):
    mask, centres = _tile(lib)
    cy, cx = centres[0]
    _disc(mask, (cy, cx), 8)
    small = TargetingConfig(pattern_offsets_m=pattern_offsets(_trenches(30, 10, 8), PX))
    kept = find_targets(mask, PX, ANGLE, CLASSES, small, library=lib).accepted
    assert len(kept) == 1 and kept[0].sub_scores["pattern_on_bar"] == 0.0

    # Trenches far wider than the square reach the bars on either side.
    wide = TargetingConfig(pattern_offsets_m=pattern_offsets(_trenches(400, 10, 8), PX))
    result = find_targets(mask, PX, ANGLE, CLASSES, wide, library=lib)
    assert not result.accepted
    assert result.candidates[0].rejection == PATTERN_ON_BAR
    assert result.candidates[0].sub_scores["pattern_on_bar"] > 0.2


def test_the_alignment_point_is_on_a_bar_near_the_site(lib):
    mask, centres = _tile(lib)
    cy, cx = centres[0]
    grid = find_targets(mask, PX, ANGLE, CLASSES, library=lib).grid_mask
    box = (20, 10)
    point = suggest_area(grid, Point(x=cx, y=cy), box, window_px=(400, 200))
    assert point is not None
    r, c = int(point.y), int(point.x)
    patch = grid[r - box[1] // 2 : r + box[1] // 2, c - box[0] // 2 : c + box[0] // 2]
    assert (patch > 0).mean() >= 0.5
    # Nothing on a bar fits in a view smaller than the square.
    assert suggest_area(grid, Point(x=cx, y=cy), box, window_px=(40, 20)) is None


def test_the_grid_s_rotation_is_the_one_most_tiles_agree_on():
    from fibsem.analysis.grid.fit import grid_rotation

    assert grid_rotation([12, 13, 12, 40], [1, 1, 1, 1]) == pytest.approx(12.333, 1e-3)
    # 89 and 1 are both 1 degree from 0: a square grid repeats every 90
    assert grid_rotation([89, 0, 1], [1, 1, 1]) == pytest.approx(0)
    assert grid_rotation([], []) is None


def test_a_tile_fitted_at_the_grid_s_rotation_fits_its_offset_only(lib):
    mask, _ = _tile(lib, rotation=23)
    free = find_targets(mask, PX, ANGLE, CLASSES, library=lib)
    held = find_targets(mask, PX, ANGLE, CLASSES, library=lib, rotation_deg=40)
    assert free.fit_rotation_deg == pytest.approx(23)
    assert held.fit_rotation_deg == pytest.approx(40, abs=1)
    assert held.fit_dice < free.fit_dice


def test_a_square_seen_in_two_tiles_has_one_number():
    from fibsem.analysis.sites.lamella import number_squares

    pitch = 125e-6
    centres = [(0.0, 0.0), (pitch, 0.0), (2e-6, -1e-6), None, (0.0, -pitch)]
    # top row first (stage y up), then left to right
    assert number_squares(centres, pitch) == [1, 2, 1, None, 3]


def test_a_tile_showing_few_bars_keeps_its_sites_at_the_grid_s_rotation(lib):
    mask, centres = _tile(lib, rotation=23)
    for c in centres:
        _disc(mask, c, 8)
    bars = mask == 2
    few = mask.copy()
    few[bars & (np.arange(mask.shape[1]) > mask.shape[1] // 4)[None, :]] = 0
    free = find_targets(few, PX, ANGLE, CLASSES, library=lib)
    held = find_targets(few, PX, ANGLE, CLASSES, library=lib, rotation_deg=23)
    assert free.fit_quality < 0.6 and not free.accepted
    assert held.fit_quality > 0.9 and held.accepted
