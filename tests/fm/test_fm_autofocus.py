"""FM autofocus, from real sweeps on the Demo FM.

The sim's FM image blurs with distance from the objective's focus position, so a
sweep across it has a real peak and a sweep far from it is flat. A sweep lands on
the peak; a flat one finds nothing and puts the objective back; a Stop puts it back
too. Two passes: the fine one is centred on the coarse best, a flat coarse pass
skips it, and a Stop during it keeps what the coarse pass found. The coarse/fine run
puts one ``fm_autofocus`` line on the record however it ends.
"""

from __future__ import annotations

import os
import threading

import numpy as np
import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.autofunctions.autofocus import AutoFocusIteration, FocusSweepPass
from fibsem.fm.calibration import run_autofocus, run_coarse_fine_autofocus
from fibsem.fm.structures import (
    REFLECTION,
    AutoFocusSettings,
    ChannelSettings,
    FocusMethod,
    ZParameters,
)
from fibsem.structures.settings import FibsemRectangle

ARCTIS = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")
OFFSET_FM = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
# A sweep 500 um away sees no change in blur: its scores are flat.
FAR = 500e-6
SWEEP = ZParameters(zmin=-10e-6, zmax=10e-6, zstep=2e-6)


@pytest.fixture
def microscope():
    microscope, _ = utils.setup_session(config_path=ARCTIS)
    yield microscope
    microscope.disconnect()


@pytest.fixture
def fm(microscope):
    return microscope.fm


def _focus(fm) -> float:
    return fm.objective.focus_position


def _start(fm, offset: float) -> float:
    fm.objective.move_absolute(_focus(fm) + offset)
    return fm.objective.position


def _stop_at(fm, when) -> threading.Event:
    """A Stop pressed when a progress report matches ``when``."""
    stop = threading.Event()

    def on_progress(progress):
        if when(progress):
            stop.set()

    fm.acquisition_progress_signal.connect(on_progress)
    return stop


def _recorded(microscope) -> list:
    lines: list = []
    microscope.session.record_signal.connect(
        lambda kind, payload: lines.append(payload) if kind == "fm_autofocus" else None
    )
    return lines


def _two_passes() -> AutoFocusSettings:
    return AutoFocusSettings(
        passes=[
            FocusSweepPass(search_range=20e-6, step_size=5e-6),
            FocusSweepPass(search_range=4e-6, step_size=1e-6),
        ],
        method=FocusMethod.LAPLACIAN,
    )


def test_a_focus_pass_is_a_sweep_centred_on_where_the_objective_is():
    zp = ZParameters.from_focus_pass(FocusSweepPass(search_range=8e-6, step_size=2e-6))
    assert (zp.zmin, zp.zmax, zp.zstep) == pytest.approx((-4e-6, 4e-6, 2e-6))
    positions = zp.generate_positions(z_init=3e-6)
    assert (min(positions), max(positions)) == pytest.approx((-1e-6, 7e-6))


# ── one pass ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("method", ["laplacian", "sobel", "variance", "tenengrad"])
def test_a_sweep_across_focus_lands_on_it(fm, method):
    _start(fm, 6e-6)

    result = run_autofocus(fm, z_parameters=SWEEP, method=method)

    assert result.found is True
    assert result.working_distance == pytest.approx(_focus(fm), abs=1e-9)
    assert fm.objective.position == pytest.approx(result.working_distance)
    scores = [it.focus_score for it in result.iterations]
    assert len(scores) == 11 and result.focus_score == max(scores)
    assert result.method == method
    assert all(isinstance(it, AutoFocusIteration) for it in result.iterations)
    assert {it.pass_index for it in result.iterations} == {0}
    assert all(isinstance(it.image, np.ndarray) for it in result.iterations)


def test_far_from_focus_finds_nothing_and_puts_the_objective_back(fm):
    """Flat scores once answered completed and left the objective at the noisiest
    frame, 2 mm from focus."""
    start = _start(fm, FAR)

    result = run_autofocus(fm, z_parameters=SWEEP)

    assert result.found is False
    assert result.working_distance == pytest.approx(start)
    assert fm.objective.position == pytest.approx(start)
    assert result.to_dict()["found"] is False


def test_with_no_sweep_given_it_sweeps_10_um_either_side_in_1_um_steps(fm):
    start = _start(fm, 0.0)

    result = run_autofocus(fm)

    positions = [it.working_distance for it in result.iterations]
    assert len(positions) == 21
    assert (min(positions), max(positions)) == pytest.approx(
        (start - 10e-6, start + 10e-6)
    )


def test_a_region_scores_only_its_crop(fm):
    _start(fm, 0.0)
    height, width = fm.acquire_image().data.shape
    roi = FibsemRectangle(left=0.25, top=0.25, width=0.5, height=0.5)

    result = run_autofocus(fm, z_parameters=SWEEP, roi=roi)

    assert result.iterations[0].image.shape == (height // 2, width // 2)


def test_a_stop_during_the_sweep_puts_the_objective_back(fm):
    start = _start(fm, 6e-6)
    stop = _stop_at(fm, lambda p: p.zlevel == 4)

    assert run_autofocus(fm, z_parameters=SWEEP, stop_event=stop) is None
    assert fm.objective.position == pytest.approx(start)


def test_an_unknown_method_is_refused(fm):
    with pytest.raises(ValueError):
        run_autofocus(fm, z_parameters=SWEEP, method="invalid_method")


def test_it_refuses_where_the_fm_cannot_image():
    """The offset FM starts at the SEM orientation, away from its device."""
    microscope, _ = utils.setup_session(config_path=OFFSET_FM)
    try:
        with pytest.raises(ValueError, match="autofocus"):
            run_autofocus(microscope.fm)
    finally:
        microscope.disconnect()


# ── coarse then fine ──────────────────────────────────────────────────────────


def test_the_fine_pass_is_centred_on_the_coarse_best_and_lands_on_focus(microscope, fm):
    _start(fm, 8e-6)
    record = _recorded(microscope)
    lit = fm.filter_set.excitation_wavelength
    other = next(w for w in fm.filter_set.available_excitation_wavelengths if w != lit)
    channel = ChannelSettings(
        name="Reflection", excitation_wavelength=other, emission_filter=REFLECTION
    )
    reports = []
    fm.acquisition_progress_signal.connect(
        lambda p: reports.append((p.channel, fm.filter_set.excitation_wavelength))
    )

    result = run_coarse_fine_autofocus(fm, _two_passes(), channel_settings=channel)

    coarse = [it for it in result.iterations if it.pass_index == 0]
    fine = [it.working_distance for it in result.iterations if it.pass_index == 1]
    coarse_best = max(coarse, key=lambda it: it.focus_score).working_distance
    assert len(coarse) == 5 and len(fine) == 5
    assert (min(fine), max(fine)) == pytest.approx(
        (coarse_best - 2e-6, coarse_best + 2e-6)
    )
    assert result.found is True
    assert result.working_distance == pytest.approx(_focus(fm), abs=1e-9)
    assert fm.objective.position == pytest.approx(_focus(fm), abs=1e-9)
    # Both passes ran on the channel asked for.
    assert len(reports) == 10 and set(reports) == {("Reflection", other)}
    [line] = record
    assert line["status"] == "completed" and line["completed_passes"] == 2
    assert line["position"] == pytest.approx(result.working_distance)


def test_a_flat_coarse_pass_skips_the_fine_one_and_records_no_focus(microscope, fm):
    start = _start(fm, FAR)
    record = _recorded(microscope)

    result = run_coarse_fine_autofocus(fm, _two_passes())

    assert result.found is False
    assert {it.pass_index for it in result.iterations} == {0}
    assert fm.objective.position == pytest.approx(start)
    [line] = record
    assert line["status"] == "failed" and "no focus" in line["error"]


def test_a_stop_in_the_coarse_pass_returns_nothing(microscope, fm):
    start = _start(fm, 8e-6)
    record = _recorded(microscope)
    stop = _stop_at(fm, lambda p: p.pass_index == 1 and p.zlevel == 3)

    assert run_coarse_fine_autofocus(fm, _two_passes(), stop_event=stop) is None
    assert fm.objective.position == pytest.approx(start)
    [line] = record
    assert line["status"] == "cancelled" and line["completed_passes"] == 0


def test_a_stop_in_the_fine_pass_keeps_what_the_coarse_one_found(microscope, fm):
    _start(fm, 8e-6)
    record = _recorded(microscope)
    stop = _stop_at(fm, lambda p: p.pass_index == 2)

    result = run_coarse_fine_autofocus(fm, _two_passes(), stop_event=stop)

    assert {it.pass_index for it in result.iterations} == {0}
    best = max(result.iterations, key=lambda it: it.focus_score)
    assert result.working_distance == pytest.approx(best.working_distance)
    assert fm.objective.position == pytest.approx(best.working_distance)
    [line] = record
    assert line["status"] == "cancelled" and line["completed_passes"] == 1


def test_no_enabled_pass_is_skipped(microscope, fm):
    record = _recorded(microscope)
    settings = _two_passes()
    for sweep_pass in settings.passes:
        sweep_pass.enabled = False

    assert run_coarse_fine_autofocus(fm, settings) is None
    [line] = record
    assert line["status"] == "skipped"
