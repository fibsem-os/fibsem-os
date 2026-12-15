import pytest
from matplotlib.figure import Figure

from fibsem.imaging.tiled import (
    TilePosition,
    compute_tile_grid,
    order_tiles,
    plot_tile_positions,
    validate_tile_stage_positions,
)
from fibsem.imaging.tiling import grid_centre_offset, unreachable_tiles
from fibsem.imaging.tiling.progress import MODALITY_BEAM, TiledStatus
from fibsem.imaging.tiling.result import OverviewResult
from fibsem.structures.params import RangeLimit
from fibsem.structures.settings import (
    FibsemStagePosition,
    ImageSettings,
    OverviewAcquisitionSettings,
    TileOrderStrategy,
)


def _make_settings(nrows, ncols, hfw=100e-6, resolution=(1024, 1024), overlap=0.0):
    return OverviewAcquisitionSettings(
        image_settings=ImageSettings(resolution=resolution, hfw=hfw),
        nrows=nrows,
        ncols=ncols,
        overlap=overlap,
    )


# The grid's geometry and the tile orders are properties:
# tests/properties/test_tiling_properties.py.


# ---------------------------------------------------------------------------
# plot_tile_positions
# ---------------------------------------------------------------------------


def test_plot_tile_positions_returns_figure():
    import matplotlib

    matplotlib.use("Agg")
    s = OverviewAcquisitionSettings(
        image_settings=ImageSettings(resolution=(1536, 1024), hfw=150e-6),
        nrows=3,
        ncols=4,
        overlap=0.1,
        tile_order=TileOrderStrategy.SERPENTINE,
    )
    tiles = order_tiles(compute_tile_grid(s), s.tile_order)
    fig = plot_tile_positions(tiles, s)
    assert isinstance(fig, Figure)


# ---------------------------------------------------------------------------
# validate_tile_stage_positions
# ---------------------------------------------------------------------------


def _make_limits(x_max=100e-3, y_max=100e-3):
    return {
        "x": RangeLimit(min=-x_max, max=x_max),
        "y": RangeLimit(min=-y_max, max=y_max),
    }


def _make_pairs(positions_xy):
    """Build (TilePosition list, FibsemStagePosition list) from (x, y) tuples."""
    tiles = [
        TilePosition(row=i, col=0, dx=0, dy=0, canvas_x=0, canvas_y=0)
        for i in range(len(positions_xy))
    ]
    stage_positions = [FibsemStagePosition(x=x, y=y) for x, y in positions_xy]
    return tiles, stage_positions


def test_validate_positions_all_within_limits():
    tiles, sps = _make_pairs([(0.0, 0.0), (10e-3, 5e-3)])
    assert validate_tile_stage_positions(tiles, sps, _make_limits()) == []


def test_validate_positions_one_out_of_bounds():
    tiles, sps = _make_pairs([(0.0, 0.0), (200e-3, 0.0)])
    result = validate_tile_stage_positions(tiles, sps, _make_limits())
    assert result == [(1, 0)]


def test_validate_positions_all_out_of_bounds():
    tiles, sps = _make_pairs([(200e-3, 200e-3), (-200e-3, -200e-3)])
    result = validate_tile_stage_positions(tiles, sps, _make_limits())
    assert len(result) == 2


def test_validate_positions_empty():
    assert validate_tile_stage_positions([], [], _make_limits()) == []


# ---------------------------------------------------------------------------
# Terminal progress state
#
# The only terminal emission used to come from _stitch, so run() on its own -- and any
# cancelled or failed run -- left consumers with a progress bar that just stopped moving.
# Every path emits one now, and `TiledStatus.is_terminal` is what a consumer branches on.
# ---------------------------------------------------------------------------

from unittest.mock import MagicMock

from fibsem.cancellation import OperationCancelledError
from fibsem.imaging.tiled import TiledAcquisitionRunner


def _runner_with_recorded_signal(monkeypatch, settings=None):
    """A runner whose phases are stubbed, recording what it emits.

    Real `OverviewAcquisitionSettings`, not a mock of one: the terminal payload's
    `total` is now `n_enabled_tiles`, which a `MagicMock(nrows=2, ncols=3)` answers
    with another mock. The assertion `total == 6` then compares a mock to an int and
    the test says the payload is wrong when the payload is fine.
    """
    emitted = []
    microscope = MagicMock()
    microscope.imaging.tiled_progress.emit = emitted.append

    runner = TiledAcquisitionRunner.__new__(TiledAcquisitionRunner)
    runner.result = OverviewResult(MODALITY_BEAM)
    runner._layout_check = None
    runner._intervals, runner._autofocus_seconds = [], 0.0
    runner.microscope = microscope
    microscope.beams = {}
    runner.settings = settings if settings is not None else _make_settings(2, 3)
    runner.stop_event = None
    runner._setup = lambda: None
    runner._compute_grid = lambda: None
    runner._autofocus_if_mode = lambda mode: None
    runner._start_state = MagicMock()
    runner._image_settings = MagicMock()
    runner._prev_path = "/tmp"
    return runner, emitted


def test_run_emits_a_terminal_state_on_success(monkeypatch):
    runner, emitted = _runner_with_recorded_signal(monkeypatch)
    runner._run_tile_loop = lambda: setattr(runner, "_n_tiles_acquired", 6)

    runner.run()

    assert emitted[-1].status is TiledStatus.FINISHED
    assert emitted[-1].status.is_terminal
    assert emitted[-1].completed == 6
    assert emitted[-1].total == 6


def test_run_emits_a_terminal_state_when_cancelled(monkeypatch):
    runner, emitted = _runner_with_recorded_signal(monkeypatch)

    def cancel():
        runner._n_tiles_acquired = 2
        raise OperationCancelledError("stopped")

    runner._run_tile_loop = cancel

    with pytest.raises(OperationCancelledError):
        runner.run()

    assert emitted[-1].status is TiledStatus.CANCELLED
    assert emitted[-1].completed == 2, "partial progress is reported, not reset"


def test_run_emits_a_terminal_state_when_it_fails(monkeypatch):
    """A failure must be distinguishable from a cancel, not just 'stopped'."""
    runner, emitted = _runner_with_recorded_signal(monkeypatch)

    def explode():
        raise RuntimeError("stage fell over")

    runner._run_tile_loop = explode

    with pytest.raises(RuntimeError):
        runner.run()

    assert emitted[-1].status is TiledStatus.FAILED
    assert emitted[-1].error and "stage fell over" in emitted[-1].error, (
        "the reason was logged and thrown away, leaving the UI to say only that it failed"
    )


def test_the_terminal_report_carries_what_consumers_draw(monkeypatch):
    """A terminal that could not say how far the run got would leave the bar showing
    whatever it last had, which for a cancel is a lie about how much was acquired."""
    runner, emitted = _runner_with_recorded_signal(monkeypatch)
    runner._run_tile_loop = lambda: setattr(runner, "_n_tiles_acquired", 6)

    runner.run()

    terminal = emitted[-1]
    assert terminal.status.is_terminal
    assert terminal.completed is not None and terminal.total


# ---------------------------------------------------------------------------
# sparse tilesets
#
# The layout half of the mask is covered in `tests/test_sparse_tiles.py`, against
# the geometry core both tilers share. What is left, and what these cover, is the
# beam side actually *using* it: the settings carrying a mask, the runner passing
# it on, and every count that a progress bar reads coming from the enabled tiles
# rather than from the grid's shape.
# ---------------------------------------------------------------------------


def _mask(nrows, ncols, disabled=()):
    disabled = set(disabled)
    return [[(i, j) not in disabled for j in range(ncols)] for i in range(nrows)]


def test_no_mask_counts_the_whole_grid():
    assert _make_settings(3, 4).n_enabled_tiles == 12


def test_a_mask_counts_only_what_would_be_acquired():
    s = _make_settings(3, 3)
    s.tile_mask = _mask(3, 3, disabled=[(0, 0), (2, 2), (1, 1)])
    assert s.n_enabled_tiles == 6


def test_the_mask_survives_a_round_trip():
    s = _make_settings(2, 2)
    s.tile_mask = _mask(2, 2, disabled=[(0, 1)])
    restored = OverviewAcquisitionSettings.from_dict(s.to_dict())
    assert restored.tile_mask == s.tile_mask


def test_a_numpy_mask_is_stored_as_plain_bools():
    """`np.bool_` does not survive `yaml.safe_dump`, and a mask drawn on a canvas or
    built from an array is exactly how one arrives."""
    np = pytest.importorskip("numpy")
    s = _make_settings(2, 2)
    s.tile_mask = np.array([[True, False], [False, True]])
    stored = s.to_dict()["tile_mask"]
    assert all(type(v) is bool for row in stored for v in row)


def test_settings_with_no_mask_round_trip_to_none():
    """The default has to stay None rather than becoming an all-True grid: None is
    what tells `compute_tile_grid` there is nothing to validate against the shape."""
    restored = OverviewAcquisitionSettings.from_dict(_make_settings(2, 2).to_dict())
    assert restored.tile_mask is None


def _demo_runner(settings, tmp_path):
    """A runner planned against the simulator, stopping before any acquisition."""
    from fibsem import utils

    microscope, _ = utils.setup_session(manufacturer="Demo")
    emitted = []
    microscope.imaging.tiled_progress.connect(emitted.append)
    settings.image_settings.path = str(tmp_path)
    settings.image_settings.filename = "overview-image"
    runner = TiledAcquisitionRunner(microscope, settings)
    runner._setup()
    runner._compute_grid()
    return runner, emitted


def test_the_runner_plans_only_the_enabled_tiles(tmp_path):
    """The mask has to reach `compute_tile_grid`. Without it the runner drives the
    stage to every tile in the rectangle and the mask is decoration."""
    settings = _make_settings(3, 3)
    settings.tile_mask = _mask(3, 3, disabled=[(0, 0), (0, 1)])
    runner, _ = _demo_runner(settings, tmp_path)

    assert len(runner._ordered) == 7
    assert (0, 0) not in [(t.row, t.col) for t in runner._ordered]
    # The grid keeps its shape, so the mosaic and the canvas coordinates do not move.
    assert len(runner._tiles) == 9


def test_a_masked_run_does_not_report_a_short_count(tmp_path):
    """The failure this is really about. Every progress payload's `total` used to be
    `nrows * ncols`, so a 3x3 with two tiles masked off finished reading "7 / 9" --
    which is what a cancelled or failed run looks like."""
    settings = _make_settings(3, 3)
    settings.tile_mask = _mask(3, 3, disabled=[(0, 0), (0, 1)])
    runner, emitted = _demo_runner(settings, tmp_path)

    assert emitted, "the runner said nothing while planning"
    assert emitted[0].total == 7

    runner._n_tiles_acquired = 7
    runner._emit_terminal("finished", "Acquisition Complete")
    assert emitted[-1].completed == emitted[-1].total == 7


def test_an_unmasked_run_still_reports_the_whole_grid(tmp_path):
    """The other half: no mask must not quietly change what a dense run reports."""
    runner, emitted = _demo_runner(_make_settings(2, 3), tmp_path)
    assert emitted[0].total == 6
    assert len(runner._ordered) == 6


def test_the_grid_is_measured_from_the_centre_it_is_given(tmp_path):
    """A grid dragged off the stage has to acquire where it was dragged to.

    Asserted on the projected tile positions rather than on `_centre_position`: what
    matters is where the stage is sent, and a runner that stored the centre and then
    measured from somewhere else would pass the weaker check.
    """
    from fibsem import utils
    from fibsem.structures.settings import FibsemStagePosition

    microscope, _ = utils.setup_session(manufacturer="Demo")
    here = microscope.stage.position.get_value()
    elsewhere = FibsemStagePosition(
        x=here.x + 250e-6, y=here.y - 100e-6, z=here.z, r=here.r, t=here.t
    )

    settings = _make_settings(1, 1)
    settings.image_settings.path = str(tmp_path)
    settings.image_settings.filename = "overview-image"
    runner = TiledAcquisitionRunner(microscope, settings, centre_position=elsewhere)
    runner._setup()
    runner._compute_grid()

    # A 1x1 grid is centred on the centre, so its one tile lands there.
    only_tile = runner._tile_stage_positions[0]
    assert only_tile.x == pytest.approx(elsewhere.x, abs=1e-9)
    assert only_tile.x != pytest.approx(here.x, abs=1e-9)


def test_no_centre_means_wherever_the_stage_is(tmp_path):
    """None is not "the stage position at the time the runner was built" -- it is
    resolved when the run starts, so a stage that moved in between is honoured."""
    from fibsem import utils

    microscope, _ = utils.setup_session(manufacturer="Demo")
    settings = _make_settings(1, 1)
    settings.image_settings.path = str(tmp_path)
    settings.image_settings.filename = "overview-image"
    runner = TiledAcquisitionRunner(microscope, settings)
    runner._setup()
    runner._compute_grid()

    here = microscope.stage.position.get_value()
    assert runner._tile_stage_positions[0].x == pytest.approx(here.x, abs=1e-9)


def _contrast_calls(tmp_path, mode, centre=None):
    """Run a 2 x 2 on the simulator and record every autocontrast: beam, area,
    where the stage was, and how many tiles had been acquired by then."""
    from fibsem import utils
    from fibsem.structures.settings import BeamType

    microscope, _ = utils.setup_session(manufacturer="Demo")
    calls, acquired = [], []
    original_acquire = microscope.imaging.acquire

    def record(beam_type, reduced_area=None):
        calls.append(
            (
                beam_type,
                reduced_area,
                microscope.stage.position.get_value(),
                len(acquired),
            )
        )

    def acquire(*args, **kwargs):
        image = original_acquire(*args, **kwargs)
        acquired.append(image)
        return image

    # Tiles go through the imaging service, so it is the seam.
    microscope.imaging.autocontrast = record
    microscope.imaging.acquire = acquire
    settings = _make_settings(2, 2, resolution=(128, 128))
    settings.autocontrast_mode = mode
    settings.image_settings.autocontrast = True  # the flag is not the switch
    settings.image_settings.beam_type = BeamType.ION
    settings.image_settings.path = str(tmp_path)
    settings.image_settings.filename = "overview-image"
    TiledAcquisitionRunner(microscope, settings, centre_position=centre).run()
    return calls, settings


def test_auto_contrast_once_is_set_at_the_grid_centre_before_the_tiles(tmp_path):
    """ONCE: one detector setting for the whole mosaic, at the centre (a
    typewriter order starts in a corner), on the centred half-frame, before any
    tile. The per-image flag is driven by the mode, not the other way round."""
    from fibsem.structures.settings import AutoContrastMode, BeamType

    centre = FibsemStagePosition(x=1e-3, y=-2e-3, z=4e-3, r=0.0, t=0.0)
    calls, settings = _contrast_calls(tmp_path, AutoContrastMode.ONCE, centre)
    assert len(calls) == 1
    beam, area, where, acquired_before = calls[0]
    assert beam is BeamType.ION and acquired_before == 0
    assert (area.left, area.top, area.width, area.height) == (0.25, 0.25, 0.5, 0.5)
    assert where.x == pytest.approx(centre.x, abs=1e-6)
    assert where.y == pytest.approx(centre.y, abs=1e-6)
    assert settings.image_settings.autocontrast is False


def test_auto_contrast_each_tile_is_what_the_flag_means_for_any_image(tmp_path):
    from fibsem.structures.settings import AutoContrastMode, BeamType

    calls, settings = _contrast_calls(tmp_path, AutoContrastMode.EACH_TILE)
    assert [c[0] for c in calls] == [BeamType.ION] * 4
    assert [c[3] for c in calls] == [0, 1, 2, 3]  # one before each tile
    assert settings.image_settings.autocontrast is True


def test_auto_contrast_none_sets_nothing_whatever_the_flag_says(tmp_path):
    from fibsem.structures.settings import AutoContrastMode

    calls, settings = _contrast_calls(tmp_path, AutoContrastMode.NONE)
    assert calls == [] and settings.image_settings.autocontrast is False


def test_an_old_file_that_ticked_auto_contrast_reads_as_once():
    """Before the mode, the overview settings carried only the per-image flag,
    and the runner ignored it. A ticked box meant the mosaic: ONCE."""
    from fibsem.structures.settings import AutoContrastMode

    old = _make_settings(2, 2).to_dict()
    old.pop("autocontrast_mode")
    old["image_settings"]["autocontrast"] = True
    assert (
        OverviewAcquisitionSettings.from_dict(old).autocontrast_mode
        is AutoContrastMode.ONCE
    )
    old["image_settings"]["autocontrast"] = False
    assert (
        OverviewAcquisitionSettings.from_dict(old).autocontrast_mode
        is AutoContrastMode.NONE
    )
    s = _make_settings(2, 2)
    s.autocontrast_mode = AutoContrastMode.EACH_TILE
    restored = OverviewAcquisitionSettings.from_dict(s.to_dict())
    assert restored.autocontrast_mode is AutoContrastMode.EACH_TILE


def test_a_run_with_no_tiles_is_refused_before_it_starts(tmp_path):
    """Left to run it walked zero tiles, emitted a *successful* terminal payload,
    restored the stage, and only then died in `_stitch` with "No tiles were acquired"
    -- so a consumer saw the run finish and then saw it fail.

    Refused before `_setup`, so nothing is emitted and no directory is made: a run with
    nothing selected is a configuration error, not an acquisition that failed.
    """
    from fibsem import utils

    microscope, _ = utils.setup_session(manufacturer="Demo")
    emitted = []
    microscope.imaging.tiled_progress.connect(emitted.append)

    settings = _make_settings(2, 2)
    settings.tile_mask = [[False, False], [False, False]]
    settings.image_settings.path = str(tmp_path)
    settings.image_settings.filename = "overview-image"

    with pytest.raises(ValueError, match="No tiles are selected"):
        TiledAcquisitionRunner(microscope, settings).run_and_stitch()

    assert not emitted, "a refused run told consumers it had started"
    assert not list(tmp_path.iterdir()), "a refused run left a directory behind"


# ---------------------------------------------------------------------------
# unreachable_tiles -- the same question the runner asks, early enough to act on
# ---------------------------------------------------------------------------


def _identity_projection(x: float, y: float) -> FibsemStagePosition:
    """A stage whose coordinates *are* the displayed-plane offsets.

    Not a real projection -- the point of these tests is which tiles get asked about
    and where, not the geometry that answers, which `test_beam_stage_projection.py`
    covers. An identity keeps the limits box readable in the offsets themselves.
    """
    return FibsemStagePosition(x=x, y=y)


def test_the_helper_asks_about_the_offsets_the_runner_projects(tmp_path, monkeypatch):
    """The whole design rests on this: the dialog refuses the grids the runner would.

    Compared as *offsets* rather than as positions, because that is where the two could
    disagree -- the projection is shared already. The negation is the convention
    crossing over: the layout measures y upward, as `project_stable_move` takes it, and
    a displayed plane measures it down, which is what `from_plane` takes.

    A tile is masked off so the comparison covers the dropping as well as the arithmetic.
    """
    from fibsem import utils

    microscope, _ = utils.setup_session(manufacturer="Demo")

    settings = _make_settings(3, 4, overlap=0.1)
    settings.tile_mask = [[True] * 4 for _ in range(3)]
    settings.tile_mask[0][0] = False
    settings.image_settings.path = str(tmp_path)
    settings.image_settings.filename = "overview-image"

    runner_offsets = []
    real = microscope.stage_movement.project_stable_move

    def recording(dx, dy, beam_type, base_position):
        runner_offsets.append((dx, dy))
        return real(dx=dx, dy=dy, beam_type=beam_type, base_position=base_position)

    monkeypatch.setattr(microscope.stage_movement, "project_stable_move", recording)
    runner = TiledAcquisitionRunner(microscope, settings)
    runner._setup()
    runner._compute_grid()
    assert runner_offsets, "the runner projected nothing, so this compares nothing"

    helper_offsets = []

    def project(x, y):
        helper_offsets.append((x, y))
        return _identity_projection(x, y)

    unreachable_tiles(
        compute_tile_grid(settings, mask=settings.tile_mask),
        settings.tile_order,
        project,
        _make_limits(),
    )

    assert helper_offsets == [(dx, -dy) for dx, dy in runner_offsets]


def test_a_grid_within_the_travel_is_not_flagged():
    settings = _make_settings(3, 3, hfw=100e-6, resolution=(1024, 1024))
    tiles = compute_tile_grid(settings)
    assert (
        unreachable_tiles(
            tiles,
            settings.tile_order,
            _identity_projection,
            _make_limits(150e-6, 150e-6),
        )
        == []
    )


def test_masking_off_what_cannot_be_reached_makes_a_grid_acquirable():
    """The docstring's promise, and the reason the check goes through `order_tiles`.

    A 3x3 of 100 um tiles centres on offsets of -100, 0, +100 um, so travel that stops
    at +50 um in x puts the whole right-hand column out of range. Turning that column
    off is a legitimate fix, and the runner treats it as one -- this is the dialog
    agreeing.
    """
    settings = _make_settings(3, 3, hfw=100e-6, resolution=(1024, 1024))
    limits = {
        "x": RangeLimit(min=-150e-6, max=50e-6),
        "y": RangeLimit(min=-150e-6, max=150e-6),
    }

    flagged = unreachable_tiles(
        compute_tile_grid(settings), settings.tile_order, _identity_projection, limits
    )
    assert sorted(flagged) == [(0, 2), (1, 2), (2, 2)]

    mask = [[True, True, False] for _ in range(3)]
    assert (
        unreachable_tiles(
            compute_tile_grid(settings, mask=mask),
            settings.tile_order,
            _identity_projection,
            limits,
        )
        == []
    )


@pytest.mark.parametrize(
    "strategy",
    [
        TileOrderStrategy.TYPEWRITER,
        TileOrderStrategy.SERPENTINE,
        TileOrderStrategy.SPIRAL,
    ],
)
def test_the_traversal_does_not_change_which_tiles_are_out_of_range(strategy):
    """Order decides the sequence, not the reach. Pinned because the check goes through
    `order_tiles` for the dropping, and it would be easy to read that as the strategy
    mattering to the answer."""
    settings = _make_settings(3, 3, hfw=100e-6, resolution=(1024, 1024))
    limits = {
        "x": RangeLimit(min=-150e-6, max=50e-6),
        "y": RangeLimit(min=-150e-6, max=150e-6),
    }
    flagged = unreachable_tiles(
        compute_tile_grid(settings), strategy, _identity_projection, limits
    )
    assert sorted(flagged) == [(0, 2), (1, 2), (2, 2)]


def test_unknown_limits_are_not_projected_against():
    """A microscope that does not report its travel is not one that can reach anywhere,
    so nothing is flagged -- the runner still refuses the grid if it is unreachable.

    Asserted on the projection never being asked, not on the empty result: an empty
    `limits` dict makes `is_within_limits` answer True for every axis it is not given,
    so the result is empty whether the guard is there or not. The observable difference
    is that a caller with no limits does no work.
    """
    settings = _make_settings(3, 3)
    tiles = compute_tile_grid(settings)

    for limits in ({}, None):
        projected = []

        def project(x, y):
            projected.append((x, y))
            return _identity_projection(x, y)

        assert unreachable_tiles(tiles, settings.tile_order, project, limits) == []
        assert not projected, f"projected against {limits!r} limits"


def test_a_grid_with_nothing_enabled_is_not_asked_about():
    """`n_enabled_tiles == 0` is already refused, with its own message. Answering
    "nothing is out of range" for it would be true and useless."""
    settings = _make_settings(2, 2)
    mask = [[False, False], [False, False]]
    assert (
        unreachable_tiles(
            compute_tile_grid(settings, mask=mask),
            settings.tile_order,
            _identity_projection,
            _make_limits(1e-9, 1e-9),
        )
        == []
    )


def test_the_centring_comes_from_the_grid_it_is_given():
    """`(n - 1) * step / 2`, taken from the tiles rather than recomputed -- so a caller
    cannot centre a grid on a step size the layout did not use."""
    settings = _make_settings(3, 4, hfw=100e-6, resolution=(1024, 1024), overlap=0.1)
    step = 100e-6 * 0.9
    dx, dy = grid_centre_offset(compute_tile_grid(settings))
    assert dx == pytest.approx(3 * step / 2)
    assert dy == pytest.approx(-2 * step / 2)


def test_the_centring_counts_disabled_tiles_too():
    """They hold the grid's shape. Centring on only the enabled ones would move the
    whole grid when a corner was switched off, and the run would not follow."""
    settings = _make_settings(3, 3, hfw=100e-6, resolution=(1024, 1024))
    dense = grid_centre_offset(compute_tile_grid(settings))
    mask = [[True, True, False], [True, True, False], [True, True, False]]
    assert grid_centre_offset(compute_tile_grid(settings, mask=mask)) == dense


# ---------------------------------------------------------------------------
# the focus sweep the runner drives, from real overview runs on the Demo
# ---------------------------------------------------------------------------


def _focusing_run(tmp_path, mode, passes=1, **sweep):
    """A 2 x 2 ion overview on the Demo with a small sweep; the microscope, the
    settings, and the ``autofocus`` lines it puts on the record."""
    from fibsem import utils
    from fibsem.autofunctions.autofocus import AutoFocusSettings, FocusSweepPass
    from fibsem.structures.settings import BeamType

    microscope, _ = utils.setup_session(manufacturer="Demo", setup_logging=False)
    settings = _make_settings(2, 2, hfw=500e-6, resolution=(64, 64))
    settings.image_settings.beam_type = BeamType.ION
    settings.image_settings.dwell_time = 1e-9
    settings.autofocus_mode = mode
    settings.autofocus_settings = AutoFocusSettings(
        passes=[FocusSweepPass(search_range=200e-6, step_size=100e-6)] * passes,
        probe_resolution=(64, 64),
        **sweep,
    )
    lines = []
    microscope.session.record_signal.connect(
        lambda kind, payload: lines.append(payload) if kind == "autofocus" else None
    )
    return microscope, settings, lines


def _overview(microscope, settings, tmp_path, stop_event=None):
    from fibsem.imaging.tiled import acquire_tiled_overview

    return acquire_tiled_overview(
        microscope, settings, str(tmp_path), "ov", stop_event=stop_event
    )


@pytest.mark.parametrize(
    "mode, sweeps", [("EACH_TILE", 4), ("ONCE", 1), ("NONE", 0)], ids=str
)
def test_the_mode_says_how_often_the_tiles_are_focused(tmp_path, mode, sweeps):
    """At the tiles' own field of view: run_auto_focus defaults to 150 um, and an
    overview tile is often 500 um or wider, so the default would score a different
    picture from the one being focused."""
    from fibsem.structures.settings import AutoFocusMode

    microscope, settings, lines = _focusing_run(tmp_path, AutoFocusMode[mode])

    result = _overview(microscope, settings, tmp_path)

    assert len(lines) == sweeps == len(result.autofocus)
    assert all(
        (line["status"], line["beam_type"], line["hfw"])
        == ("completed", "ION", pytest.approx(500e-6))
        for line in lines
    )


def test_a_stop_during_a_sweep_stops_the_run_and_puts_the_focus_back(tmp_path):
    """The vendor call could not take a stop, so a cancel could only land between
    tiles and the column was left wherever the last focus put it."""
    import threading

    from fibsem.structures.settings import AutoFocusMode, BeamType

    microscope, settings, lines = _focusing_run(tmp_path, AutoFocusMode.ONCE)
    wd = microscope.beams[BeamType.ION].working_distance
    start = wd.value
    stop = threading.Event()
    acquire = microscope.imaging.acquire

    def stop_on_the_second_probe(*args, **kwargs):
        image = acquire(*args, **kwargs)
        if len(images) == 1:
            stop.set()
        images.append(image)
        return image

    images = []
    microscope.imaging.acquire = stop_on_the_second_probe
    with pytest.raises(OperationCancelledError):
        _overview(microscope, settings, tmp_path, stop_event=stop)

    assert len(images) == 2  # no tile was taken
    assert wd.value == pytest.approx(start)
    assert [line["status"] for line in lines] == ["cancelled"]


def test_an_unavailable_focus_warns_once_and_the_tiles_are_still_taken(
    tmp_path, monkeypatch, caplog
):
    """A column whose working distance cannot be set declines the sweep rather than
    faking one. Unfocused is not wrong, so the run goes on; and it warns once, not
    once per tile through the middle of the log."""
    import logging as _logging

    from fibsem.structures.settings import AutoFocusMode

    microscope, settings, lines = _focusing_run(tmp_path, AutoFocusMode.EACH_TILE)
    # As the column reports it: no working-distance control.
    monkeypatch.setattr(microscope, "is_working_distance_settable", lambda beam: False)

    with caplog.at_level(_logging.WARNING):
        result = _overview(microscope, settings, tmp_path)

    assert [line["status"] for line in lines] == ["skipped"] * 4
    warnings = [r for r in caplog.records if "is unavailable" in r.getMessage()]
    assert len(warnings) == 1
    assert result.image is not None


@pytest.mark.parametrize("mode", ["EACH_TILE", "NONE"])
def test_a_sweep_with_no_enabled_pass_is_refused_only_if_it_would_run(tmp_path, mode):
    """Refused before the first tile -- before the stage moves or a folder exists --
    not at tile 1 of 25. With autofocus off, a disabled sweep is no contradiction."""
    from fibsem.structures.settings import AutoFocusMode

    microscope, settings, _ = _focusing_run(tmp_path, AutoFocusMode[mode])
    for sweep_pass in settings.autofocus_settings.passes:
        sweep_pass.enabled = False
    start = microscope.stage.position.get_value()

    if mode == "NONE":
        assert _overview(microscope, settings, tmp_path).image is not None
        return
    with pytest.raises(ValueError, match="every sweep pass is disabled"):
        _overview(microscope, settings, tmp_path)
    assert not (tmp_path / "ov").exists()
    assert microscope.stage.position.get_value().is_close(start, tol=1e-9)


def test_the_sweep_scores_the_centred_half_frame_unless_told_otherwise(tmp_path):
    """The Image tab's Auto Focus scores the middle half of the frame; the overview's
    sweep scored the whole tile, seams and all, and read as soft tiles. The default
    is filled on the runner's copy: the caller's settings stay as they were, and an
    area the settings do name is kept."""
    from fibsem.autofunctions.autofocus import AutoFocusSettings
    from fibsem.structures.settings import AutoFocusMode, FibsemRectangle

    settings = _make_settings(1, 1)
    settings.autofocus_mode = AutoFocusMode.ONCE
    runner, _ = _demo_runner(settings, tmp_path)
    area = runner._af_settings.reduced_area
    assert (area.left, area.top, area.width, area.height) == (0.25, 0.25, 0.5, 0.5)
    assert settings.autofocus_settings.reduced_area is None
    assert runner._af_settings.passes == settings.autofocus_settings.passes

    named = FibsemRectangle(left=0.1, top=0.1, width=0.3, height=0.3)
    settings = _make_settings(1, 1)
    settings.autofocus_settings = AutoFocusSettings(reduced_area=named)
    runner, _ = _demo_runner(settings, tmp_path)
    assert runner._af_settings.reduced_area is named


def test_a_stitched_overview_records_when_its_first_tile_was_acquired(tmp_path):
    """The mosaic is built, not acquired through `Beam.acquire`, so it takes its
    acquisition time from its first tile, and keeps it through a save."""
    from fibsem import utils
    from fibsem.imaging.tiled import acquire_tiled_overview
    from fibsem.structures.image import FibsemImage
    from fibsem.util.timestamps import zone_known

    microscope, _ = utils.setup_session(manufacturer="Demo")
    settings = _make_settings(2, 2, resolution=(64, 64))
    settings.image_settings.dwell_time = 1e-9
    tiles = []
    original = microscope.imaging.acquire

    def recording(*args, **kwargs):
        image = original(*args, **kwargs)
        tiles.append(image.metadata.acquisition_datetime)
        return image

    microscope.imaging.acquire = recording
    stitched = acquire_tiled_overview(microscope, settings, str(tmp_path), "ov").image

    assert zone_known(stitched.metadata.acquisition_datetime)
    assert stitched.metadata.acquisition_datetime == tiles[0]
    saved = sorted(tmp_path.glob("ov*.tif"))
    assert saved, "the stitched overview was not saved"
    loaded = FibsemImage.load(str(saved[-1]))
    assert loaded.metadata.acquisition_datetime == tiles[0]


def test_an_overview_is_laid_out_at_the_size_the_beam_scans(tmp_path, monkeypatch):
    """A driver that snaps a size it doesn't list (AutoScript) scans every tile at
    the snapped size: the grid, the stitch and the record use that one, and the
    record keeps the size asked for. A 2048 x 2048 that came back 2048 x 1768
    crashed the stitch on an Arctis."""
    from fibsem import utils
    from fibsem.imaging.tiled import acquire_tiled_overview
    from fibsem.structures.image import FibsemImage
    from fibsem.structures.settings import BeamType

    microscope, _ = utils.setup_session(manufacturer="Demo")
    beam = microscope.beams[BeamType.ELECTRON]
    monkeypatch.setattr(beam, "scan_resolution", lambda resolution: (64, 48))
    settings = _make_settings(2, 2, resolution=(64, 64), overlap=0.1)
    settings.image_settings.dwell_time = 1e-9

    result = acquire_tiled_overview(microscope, settings, str(tmp_path), "ov")

    assert result.requested_resolution == (64, 64)
    assert result.settings["image_settings"]["resolution"] == [64, 48]
    assert all(
        FibsemImage.load(path).data.shape == (48, 64) for path in result.tile_paths
    )
    rows = 48 - int(round(48 * 0.1)) + 48
    assert result.image.data.shape[0] == rows


def test_an_overview_writes_its_record_beside_the_tiles(tmp_path):
    """One record of the run: every tile's planned and read-back position, the
    layout check with its pairs, the registration (measured even when not asked
    for), the timing and the files."""
    import json
    import os

    from fibsem import utils
    from fibsem.imaging.tiled import acquire_tiled_overview
    from fibsem.imaging.tiling.result import METADATA_FILE

    microscope, _ = utils.setup_session(manufacturer="Demo")
    settings = _make_settings(2, 2, resolution=(64, 64), overlap=0.1)
    settings.image_settings.dwell_time = 1e-9
    settings.tile_mask = [[True, True], [True, False]]

    result = acquire_tiled_overview(microscope, settings, str(tmp_path), "ov")

    assert result.status == "completed" and result.duration >= 0
    assert result.record_path == os.path.join(result.tiles_directory, METADATA_FILE)
    with open(result.record_path) as f:
        record = json.load(f)
    assert record["status"] == "completed"
    assert record["modality"] == "beam" and record["beam_type"] == "ELECTRON"
    assert record["tiles_acquired"] == 3 and record["tiles_total"] == 4
    tiles = {(t["row"], t["col"]): t for t in record["tiles"]}
    assert tiles[(1, 1)]["acquired"] is False and tiles[(1, 1)]["planned"] is None
    for key in ((0, 0), (0, 1), (1, 0)):
        assert tiles[key]["acquired"] and tiles[key]["path"]
        assert tiles[key]["planned"] and tiles[key]["position"]
    assert len(record["layout"]["pairs"]) == 2
    assert record["registration"]["requested"] is True
    assert record["paths"]["mosaic"] == result.mosaic_path
    assert record["estimate"] == pytest.approx(settings.scan_time)
    summary = result.summary()
    assert summary["tiles_skipped"] == [[1, 1]]
    assert "tiles" not in summary and "pairs" not in (summary["layout"] or {})
