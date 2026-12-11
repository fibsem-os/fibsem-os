"""Experimental tile registration (`fibsem.imaging.tiling.registration`).

Tiles are cut from one synthetic scene at known, deliberately jittered positions, so
the truth is exact: registration must recover where each tile came from, using only
the layout check's measurements of the pixels.
"""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from fibsem.imaging.tiling.layout_check import PairMeasurement, TileLayoutCheck
from fibsem.imaging.tiling.registration import (
    MAX_SHIFT,
    MAX_STRETCH,
    compose_mosaic,
    measure_registration,
    translation,
)
from fibsem.structures.settings import OverviewAcquisitionSettings

H, W = 200, 300
OVERLAP = 0.15
STEP_Y, STEP_X = int(round(H * (1 - OVERLAP))), int(round(W * (1 - OVERLAP)))


def _scene(shape=(1100, 1400), seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scene = sum(
        gaussian_filter(rng.standard_normal(shape), sigma) * sigma
        for sigma in (2, 6, 15)
    )
    scene = (scene - scene.min()) / np.ptp(scene)
    return (scene * 255).astype(np.uint8)


def _cut(nrows, ncols, errors, scale=(1.0, 1.0), origin=(100, 100)):
    """Tiles cut at the planned grid (times `scale`) plus `errors[(r, c)]`."""
    scene = _scene()
    tiles, planned, truth = {}, {}, {}
    for r in range(nrows):
        for c in range(ncols):
            ey, ex = errors.get((r, c), (0, 0))
            y = int(round(r * STEP_Y * scale[0])) + ey
            x = int(round(c * STEP_X * scale[1])) + ex
            tiles[(r, c)] = scene[
                origin[0] + y : origin[0] + y + H, origin[1] + x : origin[1] + x + W
            ]
            planned[(r, c)] = (float(r * STEP_Y), float(c * STEP_X))
            truth[(r, c)] = (float(y), float(x))
    return tiles, planned, truth


# Small enough that the test's shifts are well inside `MAX_SHIFT`.
PIXEL_SIZE = 50e-9


def _register(tiles, planned, pixel_size=PIXEL_SIZE, requested=True):
    check = TileLayoutCheck(planned)
    for key in sorted(tiles):
        check.add(key, tiles[key])
    return measure_registration(
        check, planned, tile_shape=(H, W), pixel_size=pixel_size, requested=requested
    )


def _centres(placements):
    """Where each tile's centre lands on the canvas."""
    return {
        k: tuple(np.asarray(m) @ (H / 2, W / 2, 1.0)) for k, m in placements.items()
    }


ERRORS = {(0, 1): (5, -9), (1, 0): (-6, 4), (1, 1): (8, 11), (0, 2): (-3, 7)}


def test_registration_recovers_where_each_tile_was_cut():
    """Jitter alone: the same scene point, seen in two tiles, lands on the same
    canvas pixel from both -- no seams. (Six tiles' jitter also reads as a slight
    stretch and turn, which the fit takes out, so this is checked tile against tile
    rather than against the plan.)"""
    tiles, planned, truth = _cut(2, 3, ERRORS)

    registration = _register(tiles, planned)

    assert registration.applied, registration.note
    placements = registration.placements
    point = np.array([H / 2, W / 2])
    for a in tiles:
        for b in tiles:
            # Tile b's centre, as a pixel of tile a.
            in_a = point + np.subtract(truth[b], truth[a])
            from_a = placements[a] @ (*in_a, 1.0)
            from_b = placements[b] @ (*point, 1.0)
            assert from_a == pytest.approx(from_b, abs=1.0), (a, b)


def test_registration_keeps_the_mosaic_centred():
    """The tiles' own moves average zero, so the mosaic's centre -- the grid centre
    its metadata records -- does not move."""
    tiles, planned, _ = _cut(2, 3, ERRORS)

    registration = _register(tiles, planned)

    moves = np.array(list(registration.shifts.values()))
    np.testing.assert_allclose(moves.mean(axis=0), 0.0, atol=1e-12)


@pytest.mark.parametrize(
    "scale",
    [
        (1.0, 1.06),  # a 6 % step error in x, as the Arctis's 104/107 %
        (1.11, 1.055),  # a real SEM overview: 11 % in y, 5.5 % in x
        (0.92, 1.0),  # a FIB view at the SEM orientation, foreshortened in y
    ],
)
def test_a_stretch_is_fitted_and_taken_out_of_every_tile(scale):
    """Stretched steps are one fit for the whole run, not each tile's move: the fit
    finds the stretch, every tile's own move is about nothing, and each tile's centre
    lands back on its planned one, so the mosaic stays in the plan's pixels."""
    tiles, planned, _ = _cut(2, 3, {}, scale=scale)

    registration = _register(tiles, planned, pixel_size=3e-6)

    assert registration.applied, registration.note
    assert registration.stretch == pytest.approx(list(scale), abs=0.01)
    assert registration.largest_shift < 1.5 * 3e-6
    for key, (y, x) in _centres(registration.placements).items():
        assert (y, x) == pytest.approx(
            (planned[key][0] + H / 2, planned[key][1] + W / 2), abs=1.5
        )


def test_a_tile_moved_past_the_limit_keeps_the_plan_and_says_why():
    """After the fit, one tile 12 px out on its own: at a pixel size where that is
    tens of µm, the plan is kept, the note names the limit, the moves are recorded."""
    tiles, planned, _ = _cut(3, 3, {(1, 2): (12, -12)})

    registration = _register(tiles, planned, pixel_size=3e-6)

    assert not registration.applied and registration.placements is None
    assert registration.largest_shift > MAX_SHIFT
    assert "left as planned" in registration.note and "15 µm" in registration.note
    assert registration.shifts


class _Measured:
    """A layout check's pairs, as measured on a grid stretched by `scale`."""

    def __init__(self, planned, scale):
        self.pairs = []
        for a in planned:
            for b in ((a[0], a[1] + 1), (a[0] + 1, a[1])):
                if b not in planned:
                    continue
                plan = tuple(np.subtract(planned[b], planned[a]))
                measured = (plan[0] * scale[0], plan[1] * scale[1])
                self.pairs.append(
                    PairMeasurement(a, b, plan, measured=measured, score=0.9)
                )


def test_a_stretch_past_its_limit_keeps_the_plan():
    """Too far out to correct quietly: measured and recorded, not applied."""
    _, planned, _ = _cut(3, 3, {})
    scale = (1.0, 1.0 + MAX_STRETCH + 0.05)

    registration = measure_registration(
        _Measured(planned, scale), planned, (H, W), PIXEL_SIZE, requested=True
    )

    assert not registration.applied
    assert registration.stretch == pytest.approx(list(scale), abs=0.01)
    assert "calibration" in registration.note


def test_rows_that_mostly_did_not_match_keep_the_plan():
    """A stage that steps far past the plan in y leaves the rows apart. The few pairs
    left across them can match a grid bar a period off, so the run is not aligned on
    them, and the note points at the calibration and the overlap."""
    _, planned, _ = _cut(3, 4, {})
    check = _Measured(planned, (1.03, 1.05))
    across = [p for p in check.pairs if p.axis == "y"]
    for pair in across[: len(across) // 2 + 1]:
        pair.measured, pair.score = None, None

    registration = measure_registration(
        check, planned, (H, W), PIXEL_SIZE, requested=True
    )

    assert not registration.applied and registration.placements is None
    assert "between rows" in registration.note and "overlap" in registration.note


def test_a_single_row_fits_no_stretch_in_y():
    """One row says nothing about y: the fit stays at none there."""
    tiles, planned, _ = _cut(1, 4, {}, scale=(1.0, 1.05))

    registration = _register(tiles, planned)

    assert registration.applied, registration.note
    assert registration.stretch == pytest.approx([1.0, 1.05], abs=0.01)


def test_tiles_not_asked_to_align_are_measured_and_left():
    tiles, planned, _ = _cut(2, 3, ERRORS)

    registration = _register(tiles, planned, requested=False)

    assert not registration.applied and registration.largest_shift > 0
    record = registration.to_dict()
    assert record["requested"] is False and "placements" not in record
    assert "as asked" in registration.note


def test_registration_needs_enough_matched_pairs():
    """A 1x2 has one pair: nothing could outvote a false match."""
    tiles, planned, _ = _cut(1, 2, {(0, 1): (4, -6)})

    registration = _register(tiles, planned)

    assert not registration.applied
    assert "needs 3" in registration.note


def test_featureless_tiles_are_left_as_planned():
    tiles, planned, _ = _cut(2, 2, {})
    tiles = {k: np.full((H, W), 90, dtype=np.uint8) for k in tiles}

    registration = _register(tiles, planned)

    assert not registration.applied and registration.placements is None


def test_compose_at_the_true_positions_rebuilds_the_scene():
    """Whole-pixel placements copy the tiles exactly, blended or not: where two
    tiles overlap they hold the same pixels."""
    scene = _scene()
    tiles, _, truth = _cut(2, 2, {(0, 1): (5, -9), (1, 0): (-6, 4), (1, 1): (8, 11)})
    shape = (STEP_Y + H, STEP_X + W)

    mosaic = compose_mosaic(tiles, {k: translation(p) for k, p in truth.items()}, shape)

    assert mosaic.shape == shape and mosaic.dtype == np.uint8
    inner = (slice(20, STEP_Y + H - 20), slice(30, STEP_X + W - 30))
    expected = scene[100 : 100 + shape[0], 100 : 100 + shape[1]]
    np.testing.assert_array_equal(mosaic[inner], expected[inner])


def test_compose_resamples_a_stretched_run_back_onto_the_scene():
    """Tiles cut 6 % stretched, aligned: the mosaic is the scene shrunk by the same
    6 %, with no seams worth the name."""
    scene = _scene().astype(float)
    scale = (1.0, 1.06)
    tiles, planned, _ = _cut(2, 3, {}, scale=scale)
    shape = (STEP_Y + H, 2 * STEP_X + W)

    registration = _register(tiles, planned, pixel_size=3e-6)
    mosaic = compose_mosaic(tiles, registration.placements, shape).astype(float)

    # Canvas pixel (y, x) shows the scene at (y, x * 1.06), from the first tile's
    # corner; compare away from the edges, where every pixel is covered.
    ys, xs = np.mgrid[20 : shape[0] - 20, 40 : shape[1] - 60]
    centre_y = H / 2
    expected = scene[
        np.rint(100 + centre_y + (ys - centre_y) * scale[0]).astype(int),
        np.rint(100 + W / 2 + (xs - W / 2) * scale[1]).astype(int),
    ]
    got = mosaic[20 : shape[0] - 20, 40 : shape[1] - 60]
    assert np.corrcoef(got.ravel(), expected.ravel())[0, 1] > 0.95


def test_compose_blends_across_a_seam():
    """Two tiles of different brightness: the overlap hands over gradually."""
    a, b = np.full((H, W), 100, np.uint8), np.full((H, W), 200, np.uint8)
    placements = {(0, 0): translation((0, 0)), (0, 1): translation((0, STEP_X))}

    mosaic = compose_mosaic({(0, 0): a, (0, 1): b}, placements, (H, STEP_X + W))

    row = mosaic[H // 2, STEP_X:W].astype(int)
    assert row[0] < 150 < row[-1]
    assert np.all(np.diff(row) >= 0)


def test_compose_clips_a_tile_moved_off_the_canvas():
    tiles, planned, _ = _cut(2, 2, {})
    placements = {k: translation(p) for k, p in planned.items()}
    placements[(0, 0)] = translation((-10.0, -20.0))

    mosaic = compose_mosaic(tiles, placements, (STEP_Y + H, STEP_X + W))

    assert mosaic.shape == (STEP_Y + H, STEP_X + W)


def test_the_setting_is_on_by_default_and_round_trips():
    assert OverviewAcquisitionSettings().register_tiles is True
    assert OverviewAcquisitionSettings.from_dict({}).register_tiles is True
    off = OverviewAcquisitionSettings(register_tiles=False)
    assert OverviewAcquisitionSettings.from_dict(off.to_dict()).register_tiles is False
