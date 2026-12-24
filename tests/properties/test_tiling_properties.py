"""The tile grid of an overview and the orders it can be walked in, over random
grids rather than a few fixed ones."""

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fibsem.imaging.tiled import _spiral_order, compute_tile_grid, order_tiles
from fibsem.structures.settings import (
    ImageSettings,
    OverviewAcquisitionSettings,
    TileOrderStrategy,
)

EXAMPLES = settings(max_examples=150, deadline=None)

GRIDS = st.builds(
    lambda nrows, ncols, hfw, resolution, overlap: OverviewAcquisitionSettings(
        image_settings=ImageSettings(resolution=resolution, hfw=hfw),
        nrows=nrows,
        ncols=ncols,
        overlap=overlap,
    ),
    nrows=st.integers(1, 7),
    ncols=st.integers(1, 7),
    hfw=st.floats(10e-6, 2e-3),
    resolution=st.sampled_from([(512, 512), (1024, 1024), (1536, 1024), (768, 512)]),
    overlap=st.sampled_from([0.0, 0.1, 0.2, 0.25]),
)


@EXAMPLES
@given(GRIDS)
def test_the_grid_steps_one_field_of_view_less_the_overlap(grid):
    tiles = compute_tile_grid(grid)
    width, height = grid.image_settings.resolution
    fov_x = grid.image_settings.hfw
    fov_y = fov_x * height / width
    step = 1 - grid.overlap

    # Row by row from the top left, which is where the grid starts.
    assert [(t.row, t.col) for t in tiles] == [
        (i, j) for i in range(grid.nrows) for j in range(grid.ncols)
    ]
    for t in tiles:
        assert t.dx == pytest.approx(t.col * fov_x * step)
        assert t.dy == pytest.approx(-t.row * fov_y * step), "rows go down"
        assert t.canvas_x == t.col * round(width * step)
        assert t.canvas_y == t.row * round(height * step)


@EXAMPLES
@given(GRIDS, st.sampled_from(list(TileOrderStrategy)))
def test_an_order_visits_every_tile_once(grid, strategy):
    tiles = compute_tile_grid(grid)

    ordered = order_tiles(tiles, strategy)

    assert sorted((t.row, t.col) for t in ordered) == sorted(
        (t.row, t.col) for t in tiles
    )


@EXAMPLES
@given(GRIDS)
def test_typewriter_and_serpentine_go_row_by_row(grid):
    tiles = compute_tile_grid(grid)

    for strategy in (TileOrderStrategy.TYPEWRITER, TileOrderStrategy.SERPENTINE):
        ordered = order_tiles(tiles, strategy)
        assert [t.row for t in ordered] == sorted(t.row for t in ordered)
        for row in range(grid.nrows):
            cols = [t.col for t in ordered if t.row == row]
            backwards = strategy is TileOrderStrategy.SERPENTINE and row % 2 == 1
            assert cols == sorted(cols, reverse=backwards), (strategy, row)


@EXAMPLES
@given(st.integers(1, 9), st.integers(1, 9))
def test_a_spiral_starts_at_the_centre_and_each_step_is_a_neighbour(nrows, ncols):
    order = _spiral_order(nrows, ncols)

    assert order[0] == (nrows // 2, ncols // 2)
    assert sorted(order) == [(i, j) for i in range(nrows) for j in range(ncols)]
    # On an odd square nothing cuts the spiral: each tile touches the last.
    if nrows == ncols and nrows % 2 == 1:
        for (a, b), (c, d) in zip(order, order[1:]):
            assert abs(a - c) + abs(b - d) == 1


def test_a_three_by_three_spiral_turns_clockwise():
    tiles = compute_tile_grid(
        OverviewAcquisitionSettings(
            image_settings=ImageSettings(resolution=(1024, 1024), hfw=100e-6),
            nrows=3,
            ncols=3,
        )
    )

    ordered = order_tiles(tiles, TileOrderStrategy.SPIRAL)

    assert [(t.row, t.col) for t in ordered] == [
        (1, 1),
        (1, 2),
        (2, 2),
        (2, 1),
        (2, 0),
        (1, 0),
        (0, 0),
        (0, 1),
        (0, 2),
    ]
