"""Tests for fibsem/autofunctions: ACB, autofocus, and plotting."""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.autofunctions.acb import (
    AutoContrastBrightnessIteration,
    AutoContrastBrightnessResult,
    AutoContrastBrightnessSettings,
    run_auto_contrast_brightness,
)
from fibsem.autofunctions.autofocus import (
    AutoFocusIteration,
    AutoFocusResult,
    AutoFocusSettings,
    FocusSweepPass,
    run_auto_focus,
)
from fibsem.autofunctions.charge_neutralisation import auto_charge_neutralisation
from fibsem.autofunctions.plotting import plot_acb_result, plot_autofocus_result
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, FibsemRectangle

# ── helpers ───────────────────────────────────────────────────────────────────


def make_image(mean_frac: float = 0.5, size: int = 64, dtype=np.uint16) -> FibsemImage:
    dtype_max = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 1.0
    base = int(dtype_max * mean_frac)
    noise = int(dtype_max * 0.02)
    rng = np.random.default_rng(42)
    data = np.clip(
        rng.integers(base - noise, base + noise + 1, size=(size, size), dtype=np.int64),
        0,
        dtype_max,
    ).astype(dtype)
    return FibsemImage(data=data, metadata=None)


def _sharpness_score(wd: float, best_wd: float) -> float:
    """Deterministic focus score that peaks at best_wd."""
    return max(0.01, 1.0 - abs(wd - best_wd) / 0.003)


class _Param:
    """A beam parameter's ``value``, recording each write."""

    def __init__(self, value):
        self._value = value
        self.writes = []

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, value):
        self.writes.append(value)
        self._value = value


def _with_beam(m, **values):
    """*m* with one beam for every beam type, its parameters at *values*."""
    beam = SimpleNamespace(**{name: _Param(v) for name, v in values.items()})
    m.beams = defaultdict(lambda: beam)
    return beam


def make_acb_result(n_iters: int = 3) -> AutoContrastBrightnessResult:
    from fibsem.structures.image import ImageStats

    iters = []
    for i in range(n_iters):
        mean = 0.3 + i * 0.07
        stats = ImageStats(
            mean=mean,
            std=0.05,
            median=mean,
            p01=mean - 0.1,
            p99=mean + 0.1,
            saturation_lo=0.0,
            saturation_hi=0.0,
            contrast_ratio=0.1,
            range_utilisation=0.2,
            snr=10.0,
            entropy=4.0,
        )
        iters.append(
            AutoContrastBrightnessIteration(
                brightness=0.3 + i * 0.05,
                contrast=0.5,
                stats=stats,
                image=make_image(mean_frac=mean),
            )
        )
    final_stats = iters[-1].stats
    return AutoContrastBrightnessResult(
        image=iters[-1].image,
        stats=final_stats,
        converged=True,
        iterations=iters,
        settings=AutoContrastBrightnessSettings(),
    )


def make_autofocus_result(n_passes: int = 1) -> AutoFocusResult:
    best_wd = 4.5e-3
    initial_wd = 7.0e-3
    passes = [
        FocusSweepPass(search_range=2.5e-3, step_size=0.5e-3) for _ in range(n_passes)
    ]
    settings = AutoFocusSettings(method="laplacian", passes=passes)
    iters = []
    centre_wd = initial_wd
    for pi, sp in enumerate(passes):
        half = sp.n_steps / 2 * sp.step_size
        wds = np.linspace(centre_wd - half, centre_wd + half, sp.n_steps + 1)
        scores = [_sharpness_score(wd, best_wd) for wd in wds]
        for wd, score in zip(wds, scores):
            iters.append(
                AutoFocusIteration(
                    pass_index=pi,
                    working_distance=float(wd),
                    focus_score=score,
                    image=make_image().data,
                )
            )
        centre_wd = float(wds[int(np.argmax(scores))])
    best_idx = int(np.argmax([it.focus_score for it in iters]))
    best = iters[best_idx]
    return AutoFocusResult(
        image=best.image,
        working_distance=best.working_distance,
        initial_working_distance=initial_wd,
        focus_score=best.focus_score,
        iterations=iters,
        settings=settings,
    )


# ── ImageStats / compute_stats ────────────────────────────────────────────────


def test_compute_stats_mid_exposure():
    img = make_image(mean_frac=0.5)
    stats = img.compute_stats()
    assert abs(stats.mean - 0.5) < 0.05
    assert stats.saturation_lo == pytest.approx(0.0)
    assert stats.saturation_hi == pytest.approx(0.0)


def test_compute_stats_all_zeros():
    img = FibsemImage(data=np.zeros((64, 64), dtype=np.uint16), metadata=None)
    stats = img.compute_stats()
    assert stats.mean == pytest.approx(0.0)
    assert stats.saturation_lo == pytest.approx(1.0)


def test_compute_stats_all_max():
    img = FibsemImage(data=np.full((64, 64), 65535, dtype=np.uint16), metadata=None)
    stats = img.compute_stats()
    assert stats.mean == pytest.approx(1.0)
    assert stats.saturation_hi == pytest.approx(1.0)


def test_compute_stats_uint8():
    img = FibsemImage(data=np.full((64, 64), 128, dtype=np.uint8), metadata=None)
    stats = img.compute_stats()
    assert abs(stats.mean - 128 / 255) < 0.01


def test_image_stats_converged():
    from fibsem.structures.image import ImageStats

    stats = ImageStats(
        mean=0.5,
        std=0.05,
        median=0.5,
        p01=0.4,
        p99=0.6,
        saturation_lo=0.0,
        saturation_hi=0.0,
        contrast_ratio=0.1,
        range_utilisation=0.2,
        snr=10.0,
        entropy=4.0,
    )
    assert stats.converged(mean_target=0.5, mean_tolerance=0.05, saturation_limit=0.005)
    assert not stats.converged(
        mean_target=0.8, mean_tolerance=0.05, saturation_limit=0.005
    )


# ── ACB settings serialisation ────────────────────────────────────────────────


def test_acb_settings_round_trip():
    s = AutoContrastBrightnessSettings(
        n_iterations=8,
        brightness_step=0.03,
        mean_target=0.45,
    )
    assert AutoContrastBrightnessSettings.from_dict(s.to_dict()) == s


# ── run_auto_contrast_brightness ──────────────────────────────────────────────


def test_run_acb_basic():
    m = MagicMock()
    _with_beam(m, detector_brightness=0.3, detector_contrast=0.5)
    call_count = [0]

    def acquire(image_settings=None):
        mean = min(0.3 + call_count[0] * 0.1, 0.5)
        call_count[0] += 1
        return make_image(mean_frac=mean)

    m.imaging.acquire.side_effect = acquire

    settings = AutoContrastBrightnessSettings(n_iterations=6)
    result = run_auto_contrast_brightness(m, settings=settings)

    assert result.settings is settings
    assert len(result.iterations) <= settings.n_iterations
    assert result.image is not None


def test_run_acb_preserves_initial_settings():
    m = MagicMock()
    _with_beam(m, detector_brightness=0.7, detector_contrast=0.9)
    m.imaging.acquire.return_value = make_image(mean_frac=0.5)

    result = run_auto_contrast_brightness(
        m, settings=AutoContrastBrightnessSettings(n_iterations=2)
    )
    assert result.iterations[0].brightness == pytest.approx(0.7)
    assert result.iterations[0].contrast == pytest.approx(0.9)


# ── ACB result serialisation ──────────────────────────────────────────────────


def test_acb_result_save_load(tmp_path):
    result = make_acb_result(n_iters=3)
    saved_dir = result.save(path=str(tmp_path))
    loaded = AutoContrastBrightnessResult.load(str(saved_dir))

    assert loaded.converged == result.converged
    assert len(loaded.iterations) == len(result.iterations)
    assert loaded.settings.n_iterations == result.settings.n_iterations
    assert loaded.stats.mean == pytest.approx(result.stats.mean, abs=1e-6)


# ── Autofocus settings serialisation ─────────────────────────────────────────


def test_autofocus_settings_round_trip():
    s = AutoFocusSettings(
        method="sobel",
        passes=[FocusSweepPass(8e-3, 1e-3), FocusSweepPass(1e-3, 0.1e-3)],
    )
    assert AutoFocusSettings.from_dict(s.to_dict()).passes[
        0
    ].step_size == pytest.approx(1e-3)
    assert AutoFocusSettings.from_dict(s.to_dict()).method == "sobel"


def test_autofocus_settings_from_dict_legacy_passes_n_steps():
    # passes serialized by the prior FocusSweepPass(n_steps, step_size) schema
    s = AutoFocusSettings.from_dict(
        {
            "method": "laplacian",
            "passes": [{"n_steps": 10, "step_size": 0.5e-3}],
        }
    )
    assert s.passes[0].step_size == pytest.approx(0.5e-3)
    assert s.passes[0].search_range == pytest.approx(10 * 0.5e-3)
    assert s.passes[0].n_steps == 10


def test_autofocus_settings_default_pass():
    s = AutoFocusSettings.from_dict(
        {
            "method": "laplacian",
            "passes": [],
            "probe_resolution": [768, 512],
            "probe_dwell_time": 0.5e-6,
            "reduced_area": None,
        }
    )
    # empty passes falls back to the default coarse/fine pair
    assert len(s.passes) == 2


def test_autofocus_settings_reduced_area_round_trip():
    ra = FibsemRectangle(left=0.1, top=0.2, width=0.5, height=0.4)
    s = AutoFocusSettings(reduced_area=ra)
    loaded = AutoFocusSettings.from_dict(s.to_dict())
    assert loaded.reduced_area.left == pytest.approx(0.1)


# ── run_auto_focus, on the sim's ion beam ─────────────────────────────────────
# The sim blurs with defocus; the ion beam at this probe size shows a clear peak.

ARCTIS = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")
# The sim's images are noisy (unseeded): a sweep lands within a few steps of focus.
NEAR = 300e-6


@pytest.fixture
def sim():
    microscope, _ = utils.setup_session(config_path=ARCTIS)
    yield microscope
    microscope.disconnect()


def _sweep(*passes) -> AutoFocusSettings:
    return AutoFocusSettings(
        passes=[FocusSweepPass(*p) for p in passes], probe_resolution=(384, 256)
    )


def _ion_wd(sim):
    return sim.beams[BeamType.ION].working_distance


def _acquiring(sim, then):
    """The sim's acquire, calling *then* with the count before each image."""
    acquire = sim.imaging.acquire
    count = [0]

    def counted(*args, **kwargs):
        count[0] += 1
        then(count[0])
        return acquire(*args, **kwargs)

    sim.imaging.acquire = counted
    return count


def test_a_sweep_lands_near_focus_and_leaves_the_beam_there(sim):
    wd = _ion_wd(sim)
    focus = wd.value
    wd.value = focus + 300e-6
    settings = _sweep((1.2e-3, 100e-6))

    result = run_auto_focus(sim, beam_type=BeamType.ION, hfw=80e-6, settings=settings)

    assert result.working_distance == pytest.approx(focus, abs=NEAR)
    assert wd.value == pytest.approx(result.working_distance)
    assert result.initial_working_distance == pytest.approx(focus + 300e-6)
    assert result.settings is settings
    assert len(result.iterations) == settings.passes[0].n_steps + 1


def test_each_pass_sweeps_about_the_last_one_s_best(sim):
    # Away from focus, so the first pass's best is not where it started.
    _ion_wd(sim).value += 400e-6
    settings = _sweep((1.2e-3, 200e-6), (200e-6, 50e-6))

    result = run_auto_focus(sim, beam_type=BeamType.ION, hfw=80e-6, settings=settings)

    first, second = (
        [it for it in result.iterations if it.pass_index == i] for i in (0, 1)
    )
    assert (len(first), len(second)) == tuple(p.n_steps + 1 for p in settings.passes)
    best = max(first, key=lambda it: it.focus_score).working_distance
    positions = [it.working_distance for it in second]
    assert (min(positions), max(positions)) == pytest.approx(
        (best - 100e-6, best + 100e-6)
    )


def test_a_hardware_error_mid_sweep_puts_the_working_distance_back(sim):
    start = _ion_wd(sim).value

    def fail_third(n):
        if n == 3:
            raise RuntimeError("hardware error")

    _acquiring(sim, fail_third)
    with pytest.raises(RuntimeError):
        run_auto_focus(sim, beam_type=BeamType.ION, settings=_sweep((1.2e-3, 100e-6)))
    assert _ion_wd(sim).value == pytest.approx(start)


def test_a_stop_before_the_sweep_takes_no_image(sim):
    from fibsem.cancellation import OperationCancelledError

    start = _ion_wd(sim).value
    stop = threading.Event()
    stop.set()
    count = _acquiring(sim, lambda n: None)

    with pytest.raises(OperationCancelledError):
        run_auto_focus(
            sim,
            beam_type=BeamType.ION,
            settings=_sweep((1.2e-3, 100e-6)),
            stop_event=stop,
        )
    assert count[0] == 0
    assert _ion_wd(sim).value == pytest.approx(start)


def test_a_stop_mid_sweep_ends_it_and_puts_the_working_distance_back(sim):
    from fibsem.cancellation import OperationCancelledError

    start = _ion_wd(sim).value
    stop = threading.Event()
    count = _acquiring(sim, lambda n: stop.set() if n == 2 else None)
    settings = _sweep((1.2e-3, 100e-6))

    with pytest.raises(OperationCancelledError):
        run_auto_focus(sim, beam_type=BeamType.ION, settings=settings, stop_event=stop)
    assert count[0] < settings.passes[0].n_steps + 1
    assert _ion_wd(sim).value == pytest.approx(start)


def test_a_beam_whose_working_distance_cannot_be_set_is_skipped(monkeypatch, caplog):
    """On a column with no working-distance control the sweep used to run, score
    images against a focus that never moved, and log a WD that was never applied."""
    import logging as _logging

    from tests.fixtures.tescan_sdk import connect

    system = utils.load_microscope_configuration(
        os.path.join(cfg.SHIPPED_CONFIG_PATH, "tescan-configuration.yaml")
    ).system
    tescan, _ = connect(monkeypatch, system)
    recorded = []
    tescan.session.record_signal.connect(lambda *line: recorded.append(line))

    with caplog.at_level(_logging.WARNING):
        assert run_auto_focus(tescan, beam_type=BeamType.ION) is None

    assert any("skipped" in r.getMessage().lower() for r in caplog.records)
    # Nothing acquired: the one line on the record is the skip.
    assert [(kind, p["status"]) for kind, p in recorded] == [("autofocus", "skipped")]


# ── AutoFocusResult serialisation ─────────────────────────────────────────────


def test_autofocus_result_save_load(tmp_path):
    result = make_autofocus_result(n_passes=2)
    saved_dir = result.save(path=str(tmp_path))
    loaded = AutoFocusResult.load(str(saved_dir))

    assert loaded.working_distance == pytest.approx(result.working_distance)
    assert loaded.initial_working_distance == pytest.approx(
        result.initial_working_distance
    )
    assert loaded.focus_score == pytest.approx(result.focus_score)
    assert len(loaded.iterations) == len(result.iterations)
    assert loaded.settings.method == result.settings.method


# ── Plotting ──────────────────────────────────────────────────────────────────


def test_plot_acb_minimal(tmp_path):
    result = make_acb_result(n_iters=1)
    out = str(tmp_path / "acb.png")
    plot_acb_result(result, save_path=out)
    assert Path(out).exists() and Path(out).stat().st_size > 0


def test_plot_acb_multi_iter(tmp_path):
    result = make_acb_result(n_iters=5)
    out = str(tmp_path / "acb.png")
    plot_acb_result(result, save_path=out)
    assert Path(out).exists() and Path(out).stat().st_size > 0


def test_plot_autofocus_single_pass(tmp_path):
    result = make_autofocus_result(n_passes=1)
    out = str(tmp_path / "af.png")
    plot_autofocus_result(result, save_path=out)
    assert Path(out).exists() and Path(out).stat().st_size > 0


def test_plot_autofocus_no_save_path(tmp_path, monkeypatch):
    # No save_path: the figure comes back and nothing is written, least of all
    # into the working directory
    monkeypatch.chdir(tmp_path)
    result = make_autofocus_result(n_passes=1)
    assert plot_autofocus_result(result) is not None
    assert list(tmp_path.iterdir()) == []


def test_plot_autofocus_multi_pass(tmp_path):
    result = make_autofocus_result(n_passes=3)
    out = str(tmp_path / "af.png")
    plot_autofocus_result(result, save_path=out)
    assert Path(out).exists() and Path(out).stat().st_size > 0


def test_plot_autofocus_threadsafe(tmp_path):
    result = make_autofocus_result(n_passes=2)
    errors = []

    def run(i):
        try:
            plot_autofocus_result(result, save_path=str(tmp_path / f"af_{i}.png"))
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert all((tmp_path / f"af_{i}.png").exists() for i in range(4))


# ── Charge neutralisation ─────────────────────────────────────────────────────


def test_auto_charge_neutralisation():
    from fibsem.structures.settings import ImageSettings

    m = MagicMock()
    image_settings = MagicMock(spec=ImageSettings)
    image_settings.hfw = 150e-6

    with patch(
        "fibsem.acquire.acquire_image", return_value=make_image()
    ) as mock_acquire_image:
        auto_charge_neutralisation(m, image_settings, n_iterations=3)
        assert mock_acquire_image.call_count == 4  # 3 discharge + 1 final


def test_wd_settable_capability_matrix(monkeypatch):
    """Read from the beam's working_distance parameter: Tescan's ion column has none
    (preset-driven focus, no FIB WD control in the SDK); every other column can set it."""
    from fibsem import config as cfg
    from fibsem import utils
    from tests.fixtures.tescan_sdk import connect

    system = utils.load_microscope_configuration(
        os.path.join(cfg.SHIPPED_CONFIG_PATH, "tescan-configuration.yaml")
    ).system
    tescan, _ = connect(monkeypatch, system)
    assert tescan.is_working_distance_settable(BeamType.ELECTRON) is True
    assert tescan.is_working_distance_settable(BeamType.ION) is False

    demo, _ = utils.setup_session(manufacturer="Demo", setup_logging=False)
    try:
        assert demo.is_working_distance_settable(BeamType.ELECTRON) is True
        assert demo.is_working_distance_settable(BeamType.ION) is True
    finally:
        demo.disconnect()


def test_run_auto_focus_puts_back_only_what_its_probe_images_changed():
    """Odemis writes an acquire's resolution, dwell time and field of view to the beam,
    so the sweep left it imaging at the probe's. The Demo's acquire leaves the beam
    alone, so this one is wrapped to write them the way Odemis does."""
    from fibsem import utils

    microscope, _ = utils.setup_session(manufacturer="Demo")
    beam = BeamType.ELECTRON
    microscope.beams[beam].resolution.value = (1536, 1024)
    microscope.beams[beam].dwell_time.value = 3e-6
    microscope.beams[beam].hfw.value = 150e-6
    real_acquire = microscope.imaging.acquire

    def acquire_writing_the_beam(image_settings=None, **kwargs):
        if image_settings is not None:
            microscope.beams[beam].resolution.value = image_settings.resolution
            microscope.beams[beam].dwell_time.value = image_settings.dwell_time
            microscope.beams[beam].hfw.value = image_settings.hfw
        return real_acquire(image_settings=image_settings, **kwargs)

    microscope.imaging.acquire = acquire_writing_the_beam
    detector_writes = []
    microscope._set_detector_settings = lambda *a, **k: detector_writes.append(a)

    result = run_auto_focus(
        microscope, beam_type=beam, hfw=80e-6, settings=AutoFocusSettings()
    )

    assert tuple(microscope.beams[beam].resolution.value) == (1536, 1024)
    assert microscope.beams[beam].dwell_time.value == pytest.approx(3e-6)
    assert microscope.beams[beam].hfw.value == pytest.approx(150e-6)
    # The working distance is the sweep's answer, and its autocontrast stays too:
    # nothing writes the detector back.
    assert microscope.beams[beam].working_distance.value == pytest.approx(
        result.working_distance
    )
    assert detector_writes == []
