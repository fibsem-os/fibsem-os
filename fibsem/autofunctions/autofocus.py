"""Image-based auto-focus for FIB-SEM images."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, List, Optional

import numpy as np

from fibsem.cancellation import (
    COMPLETED,
    FAILED,
    SKIPPED,
    OperationCancelledError,
    ended_by,
    raise_if_cancelled,
)
from fibsem.codec import NamedEnum, decode, encode
from fibsem.structures.params import Configurable, Display, param
from fibsem.structures.settings import BeamType, FibsemRectangle

if TYPE_CHECKING:
    from fibsem.microscope import FibsemMicroscope
    from fibsem.structures.settings import BeamType, ImageSettings

logger = logging.getLogger(__name__)

# A focus that moves the working distance further than this is doubtful: a
# starting guess (dark sites picked a bad WD), to be set from
# the verdicts real runs record.
MAX_WD_JUMP = 100e-6

# A sweep whose scores vary by less than this fraction of the best has no peak:
# nowhere in the range was sharper than anywhere else.
FLAT_SWEEP = 0.01
# A beam's sweep has a peak when its smoothed best stands this many times its
# image noise above the lower end of the range. A starting value from the
# simulator, to be set from the sweeps real runs save: there, sweeps through focus
# stood 5 to 34 times their noise, and sweeps far from it 0.5 to 2.8 times.
PEAK_OVER_NOISE = 4.0
NO_FOCUS = "no focus found: the scores were flat over the range searched"


def has_peak(scores: list) -> bool:
    """Whether a sweep's scores rise to a best one, rather than lying flat."""
    if len(scores) < 2:
        return True
    best = max(scores)
    return bool(best > 0 and best - min(scores) >= FLAT_SWEEP * best)


def stands_out(scores: list) -> bool:
    """Whether a beam sweep's scores rise to a best one above their own noise.

    Probe images are noisy, so the spread of the scores says little: a sweep far
    from focus spreads a few percent from noise alone, about as much as a real
    peak at a wide field of view. The noise is read off the scores themselves,
    from their second differences, which a smooth focus curve barely moves; the
    peak is the 3-point smoothed best over the lower of the two ends."""
    if len(scores) < 5:
        return has_peak(scores)
    s = np.asarray(scores, dtype=float)
    # white noise of standard deviation sigma gives second differences of
    # standard deviation sigma * sqrt(6); the median absolute value is robust
    # to the few large ones a sharp peak makes
    noise = float(np.median(np.abs(np.diff(s, 2))) / 0.6745 / np.sqrt(6))
    if noise == 0:
        return has_peak(scores)
    smooth = np.convolve(s, np.ones(3) / 3, mode="valid")
    rise = float(smooth.max() - min(smooth[0], smooth[-1]))
    return rise >= PEAK_OVER_NOISE * noise


class FocusMethod(NamedEnum, str, Enum):
    """Focus measurement methods for autofocus algorithms."""

    LAPLACIAN = "laplacian"
    SOBEL = "sobel"
    VARIANCE = "variance"
    TENENGRAD = "tenengrad"


@dataclass
class FocusSweepPass(Configurable):
    """A single pass in a multi-pass focus sweep.

    A pass sweeps ``search_range`` metres (±range/2) about its centre, sampling
    one image every ``step_size`` metres.
    """

    search_range: float = param(
        5e-3,
        unit="m",
        doc="The total span the pass sweeps, centred on its starting focus (plus and minus half of it).",
        display=Display("Search Range", scale=1e6, step=1.0, decimals=1),
    )  # metres (total span; positions cover ±range/2)
    step_size: float = param(
        0.5e-3,
        unit="m",
        doc="The focus step between the pass's images.",
        display=Display("Step Size", scale=1e6, step=0.1, decimals=2),
    )  # metres
    enabled: bool = param(True, doc="Run this pass.", display=Display("Enabled"))

    @property
    def n_steps(self) -> int:
        """Number of steps spanning the range (derived from range / step)."""
        if self.step_size <= 0:
            return 1
        return max(1, round(self.search_range / self.step_size))


# default coarse/fine passes (FM scale); FIB-SEM callers pass explicit passes
def _default_passes() -> "list[FocusSweepPass]":
    return [
        FocusSweepPass(search_range=50e-6, step_size=5e-6),  # coarse
        FocusSweepPass(search_range=10e-6, step_size=1e-6),  # fine
    ]


@dataclass
class AutoFocusSettings(Configurable):
    """Parameters controlling an image-based auto-focus sweep.

    The sweep is expressed as a list of *passes*; each pass is one sweep centred
    on the best position found by the previous pass (or the starting position
    for pass 0). A single-pass sweep is just one ``FocusSweepPass``. Use the
    ``from_coarse_fine`` factory to build a two-pass (coarse + fine) config.

    Domain-specific fields are ignored by the domain that does not use them:
    FM uses ``channel_name``; FIB-SEM uses ``probe_resolution`` /
    ``probe_dwell_time`` / ``use_autocontrast``.
    """

    method: "FocusMethod" = param(
        FocusMethod.TENENGRAD,
        doc="How each image's sharpness is measured.",
        display=Display("Method"),
    )
    passes: Optional[List[FocusSweepPass]] = param(
        None,
        doc="The sweeps, in order: each is centred on the best focus the one before it found (the first on the starting focus). Empty uses the default coarse and fine passes.",
    )
    probe_resolution: tuple = param(
        (768, 512),
        device_parameter="beam.resolution",
        doc="The resolution of the FIB-SEM sweep's images. FM ignores it.",
        display=Display("Probe Resolution", advanced=True),
    )
    probe_dwell_time: float = param(
        0.5e-6,
        device_parameter="beam.dwell_time",
        doc="The dwell time of the FIB-SEM sweep's images. FM ignores it.",
        display=Display("Probe Dwell Time", advanced=True),
    )
    reduced_area: Optional[FibsemRectangle] = param(
        None,
        doc="Measure sharpness on this part of the frame only. Empty uses the full frame.",
        display=Display("Reduced Area", advanced=True),
    )
    use_autocontrast: bool = param(
        True,
        doc="Set the contrast before the FIB-SEM sweep. FM ignores it.",
        display=Display("Auto Contrast", advanced=True),
    )
    channel_name: Optional[str] = param(
        None,
        doc="The FM channel to focus on, by name. Empty uses the current channel. FIB-SEM ignores it.",
        display=Display("Channel"),
    )

    def __post_init__(self):
        if self.passes is None:
            self.passes = _default_passes()
        if not isinstance(self.method, FocusMethod):
            self.method = FocusMethod(self.method)

    @property
    def enabled(self) -> bool:
        """True if any pass is enabled (i.e. autofocus should run)."""
        return any(p.enabled for p in self.passes)

    def to_dict(self) -> dict:
        return encode(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AutoFocusSettings":
        """Read settings written by any version (`fibsem.codec.upgrades.autofocus`)."""
        from fibsem.codec.upgrades.autofocus import settings

        return decode(cls, settings(d))


@dataclass
class AutoFocusIteration:
    """State captured at a single working-distance position in the sweep."""

    working_distance: float
    focus_score: float
    pass_index: int
    image: np.ndarray

    def to_dict(self, index: int) -> dict:
        return {
            "index": index,
            "pass_index": self.pass_index,
            "working_distance": self.working_distance,
            "focus_score": self.focus_score,
            "image": f"iter_{index:02d}.tif",
        }

    @classmethod
    def from_dict(cls, d: dict, result_dir: Path) -> "AutoFocusIteration":
        from fibsem.structures.image import load_tiff

        return cls(
            pass_index=d.get("pass_index", 0),
            working_distance=d["working_distance"],
            focus_score=d["focus_score"],
            image=load_tiff(result_dir / d["image"]),
        )


@dataclass
class AutoFocusResult:
    """Result of an image-based auto-focus run."""

    image: np.ndarray
    working_distance: float
    initial_working_distance: float
    focus_score: float
    iterations: list[AutoFocusIteration]
    settings: AutoFocusSettings = None
    method: Optional[str] = None
    # False when the scores were flat: no focus was found, and the working
    # distance is where the sweep started (`has_peak`).
    found: bool = True

    @property
    def n_iterations(self) -> int:
        return len(self.iterations)

    @property
    def at_edge(self) -> bool:
        """Whether the best working distance is the nearest or the farthest the
        sweep tried: the sharpest focus may lie beyond the range searched."""
        if not self.iterations:
            return False
        tried = [it.working_distance for it in self.iterations]
        return self.working_distance in (min(tried), max(tried))

    def check(self) -> dict:
        """Whether the result looks trustworthy, without stopping anything:
        ``passed`` or ``doubtful`` with the reasons. ``peak_ratio`` (best score
        over the sweep's median) is recorded only, to set a score rule from
        real runs later."""
        reasons = []
        if not self.found:
            reasons.append(NO_FOCUS)
        elif self.at_edge:
            reasons.append("the best focus is at the edge of the sweep")
        jump = self.working_distance - self.initial_working_distance
        if abs(jump) > MAX_WD_JUMP:
            reasons.append(
                f"the working distance moved {jump * 1e3:+.3f} mm, more than "
                f"{MAX_WD_JUMP * 1e3:g} mm"
            )
        scores = [it.focus_score for it in self.iterations]
        median = float(np.median(scores)) if scores else 0.0
        return {
            "verdict": "doubtful" if reasons else "passed",
            "reasons": reasons,
            "peak_ratio": round(self.focus_score / median, 3) if median > 0 else None,
        }

    def to_dict(self) -> dict:
        """The result without its images: the working distances, scores and
        settings, each iteration naming the file its image is saved as. What
        ``save`` writes to ``data.json``, and what the App Server answers."""
        return {
            "working_distance": self.working_distance,
            "initial_working_distance": self.initial_working_distance,
            "focus_score": self.focus_score,
            "at_edge": self.at_edge,
            "found": self.found,
            "n_iterations": self.n_iterations,
            "method": self.method,
            "settings": self.settings.to_dict() if self.settings is not None else None,
            "iterations": [it.to_dict(i) for i, it in enumerate(self.iterations)],
        }

    def plot(self, save_path: str = "autofocus.png") -> None:
        from fibsem.autofunctions.plotting import plot_autofocus_result

        plot_autofocus_result(self, save_path=save_path)

    def save(
        self, path: str = ".", name: str = "autofocus", save_plot: bool = True
    ) -> Path:
        """Save the result to ``<path>/<name>/``.

        The directory contains:
          - ``data.json``  — settings and per-iteration working distance + score
          - ``iter_00.tif``, … — probe image per iteration
          - ``best.tif`` — the sharpest probe image
          - ``plot.png`` — diagnostic plot (when ``save_plot`` is True)
        """
        result_dir = Path(path) / name
        result_dir.mkdir(parents=True, exist_ok=True)

        data = self.to_dict()

        with open(result_dir / "data.json", "w") as f:
            json.dump(data, f, indent=2)

        from fibsem.structures.image import save_tiff

        for i, it in enumerate(self.iterations):
            save_tiff(it.image, result_dir / f"iter_{i:02d}.tif")

        save_tiff(self.image, result_dir / "best.tif")

        if save_plot:
            self.plot(save_path=str(result_dir / "plot.png"))

        logger.debug("AutoFocus result saved to %s", result_dir)
        return result_dir

    @classmethod
    def load(cls, result_dir: str) -> "AutoFocusResult":
        """Load a result previously saved with :meth:`save`."""
        from fibsem.structures.image import load_tiff

        result_dir = Path(result_dir)

        with open(result_dir / "data.json") as f:
            data = json.load(f)

        iterations = [
            AutoFocusIteration.from_dict(it_data, result_dir)
            for it_data in data["iterations"]
        ]

        best_image = load_tiff(result_dir / "best.tif")
        settings_data = data.get("settings")
        settings = (
            AutoFocusSettings.from_dict(settings_data)
            if settings_data is not None
            else None
        )

        return cls(
            image=best_image,
            working_distance=data["working_distance"],
            initial_working_distance=data.get(
                "initial_working_distance", data["working_distance"]
            ),
            focus_score=data["focus_score"],
            iterations=iterations,
            settings=settings,
            method=data.get("method"),
            found=data.get("found", True),
        )


def _run_sweep(
    microscope: "FibsemMicroscope",
    probe_settings: "ImageSettings",
    focus_fn: "Callable[[np.ndarray], np.ndarray]",
    centre_wd: float,
    sweep_pass: FocusSweepPass,
    pass_index: int,
    beam_type: BeamType,
    stop_event: Optional[threading.Event] = None,
) -> "tuple[list[AutoFocusIteration], float]":
    """Acquire images across a WD range and return iterations + best WD."""
    half_range = sweep_pass.search_range / 2
    wds = np.linspace(
        centre_wd - half_range, centre_wd + half_range, sweep_pass.n_steps + 1
    )

    iterations = []
    for i, wd in enumerate(wds):
        raise_if_cancelled(
            stop_event, "AutoFocus cancelled by user."
        )  # abort between WD steps
        microscope.beams[beam_type].working_distance.value = wd
        probe = microscope.imaging.acquire(image_settings=probe_settings)
        score = float(np.mean(focus_fn(probe.filtered_data.astype(np.float32))))
        iterations.append(
            AutoFocusIteration(
                pass_index=pass_index,
                working_distance=float(wd),
                focus_score=score,
                image=probe.data,
            )
        )
        logger.debug(
            "AutoFocus pass %d step %d/%d: wd=%.4e score=%.4f",
            pass_index,
            i,
            sweep_pass.n_steps,
            wd,
            score,
        )

    best_idx = int(np.argmax([it.focus_score for it in iterations]))
    best_wd = iterations[best_idx].working_distance
    logger.debug(
        "AutoFocus pass %d complete: best WD=%.4e score=%.4f",
        pass_index,
        best_wd,
        iterations[best_idx].focus_score,
    )
    return iterations, best_wd


def _run_passes(
    microscope: "FibsemMicroscope",
    probe_settings: "ImageSettings",
    focus_fn: "Callable[[np.ndarray], np.ndarray]",
    initial_wd: float,
    active_passes: "list[FocusSweepPass]",
    beam_type: BeamType,
    stop_event: Optional[threading.Event],
) -> "tuple[list[AutoFocusIteration], list[AutoFocusIteration]]":
    """Each pass about the last one's best: every iteration, and those of the
    passes whose scores stood out, which the answer comes from. A flat pass ends
    the sweep: a finer pass about where nothing was found finds nothing either,
    and a flat finer pass leaves the coarser one's answer."""
    iterations: list[AutoFocusIteration] = []
    peaked: list[AutoFocusIteration] = []
    centre_wd = initial_wd
    for pass_index, sweep_pass in enumerate(active_passes):
        raise_if_cancelled(stop_event, "AutoFocus cancelled by user.")
        pass_iters, centre_wd = _run_sweep(
            microscope,
            probe_settings,
            focus_fn,
            centre_wd,
            sweep_pass,
            pass_index,
            beam_type,
            stop_event=stop_event,
        )
        iterations.extend(pass_iters)
        if not stands_out([it.focus_score for it in pass_iters]):
            logger.warning(
                "AutoFocus pass %d found no focus: its scores were flat", pass_index
            )
            break
        peaked.extend(pass_iters)
    return iterations, peaked


def run_auto_focus(
    microscope: "FibsemMicroscope",
    beam_type: BeamType = BeamType.ELECTRON,
    hfw: float = 150e-6,
    settings: AutoFocusSettings = None,
    stop_event: Optional[threading.Event] = None,
    path: Optional[str] = None,
    name: str = "autofocus",
) -> Optional[AutoFocusResult]:
    """Multi-pass image-based auto-focus sweep, recorded however it ends.

    Every call records one ``autofocus`` event: ``completed`` with the working
    distance it left, ``skipped`` when the working distance cannot be set,
    ``failed`` with `NO_FOCUS` when the first pass's scores were flat (the
    result's ``found`` is False, the working distance back where it started),
    ``cancelled`` or ``failed`` when it raised (and re-raises), each with when it
    ``started_at``. Given a ``path``, a completed run is saved to
    ``<path>/<name>`` first and the event says where.

    See :func:`_auto_focus` for the sweep itself.
    """
    from fibsem.util.timestamps import now_iso

    if beam_type is None:
        beam_type = BeamType.ELECTRON
    if settings is None:
        settings = AutoFocusSettings()
    started_at = now_iso()
    record = {
        "beam_type": beam_type.name,
        "method": settings.method.value,
        "hfw": hfw,
        "passes": sum(1 for p in settings.passes if p.enabled),
        "started_at": started_at,
    }
    try:
        result = _auto_focus(microscope, beam_type, hfw, settings, stop_event)
        saved = None
        if result is not None and path is not None:
            saved = str(result.save(path=path, name=name))
    except Exception as error:
        microscope.record_event("autofocus", {**record, **ended_by(error)})
        raise
    if result is None:
        microscope.record_event(  # for the experiment's record; it never raises
            "autofocus",
            {
                **record,
                "status": SKIPPED,
                "reason": f"the working distance is not settable for the "
                f"{beam_type.name} beam on this system",
            },
        )
        return None
    ended = (
        {"status": COMPLETED} if result.found else {"status": FAILED, "error": NO_FOCUS}
    )
    microscope.record_event(
        "autofocus",
        {
            **record,
            **ended,
            "steps": result.n_iterations,
            "initial_working_distance": result.initial_working_distance,
            "working_distance": result.working_distance,
            "focus_score": result.focus_score,
            "check": result.check(),
            "path": saved,
        },
    )
    return result


def _put_back(beam: Any, saved: "ImageSettings") -> None:
    """The beam's resolution, dwell time and field of view as *saved* has them. One
    the beam only reports (Tescan's resolution) has nothing to undo."""
    params = beam.parameters
    for name in ("resolution", "dwell_time", "hfw"):
        if name in params and params[name].settable:
            params[name].set_value(getattr(saved, name))


def _auto_focus(
    microscope: "FibsemMicroscope",
    beam_type: BeamType,
    hfw: float,
    settings: AutoFocusSettings,
    stop_event: Optional[threading.Event],
) -> Optional[AutoFocusResult]:
    """Multi-pass image-based auto-focus sweep.

    Each pass sweeps working distance over a range centred on the best WD
    found by the previous pass (or the current WD for pass 0), then scores
    each position with the chosen focus metric.  Passes with a narrower
    step_size progressively refine the focus position.

    Args:
        microscope: FibsemMicroscope instance.
        beam_type: Which beam to focus.
        hfw: Horizontal field width for probe images (metres).
        settings: ``AutoFocusSettings``.
        stop_event: Cancellation event, polled between passes and between working
            distance steps. On cancel the starting working distance is restored and
            ``OperationCancelledError`` is raised.

    Returns:
        ``AutoFocusResult`` with the best probe image, winning working
        distance, focus score, and full per-pass iteration history — or ``None``
        when the backend cannot set the working distance for this beam (the sweep
        is skipped with a warning rather than faking a completed focus).

    Raises:
        OperationCancelledError: if ``stop_event`` is set during the sweep.
    """
    from fibsem.autofunctions.metrics import get_focus_measure_function
    from fibsem.structures.settings import ImageSettings

    # Skip rather than fake success: on backends where the working-distance write is
    # a best-effort no-op (TESCAN ION), the sweep would run to completion, score
    # images against a focus that never moved, and log an applied WD that was never
    # applied. Gate before touching the hardware at all; None says nothing
    # happened, rather than a completed-looking result.
    if not microscope.is_working_distance_settable(beam_type):
        logger.warning(
            "AutoFocus skipped: %s cannot set the working distance for the %s beam.",
            type(microscope).__name__,
            beam_type.name,
        )
        return None

    focus_fn = get_focus_measure_function(settings.method.value)

    probe_settings = ImageSettings(
        resolution=settings.probe_resolution,
        dwell_time=settings.probe_dwell_time,
        hfw=hfw,
        beam_type=beam_type,
        autocontrast=False,
        save=False,
        reduced_area=settings.reduced_area,
    )

    active_passes = [p for p in settings.passes if p.enabled]
    if not active_passes:
        raise ValueError("AutoFocusSettings has no enabled passes")

    # warn if any pass has a wider range than the one before it
    for i in range(1, len(active_passes)):
        prev = active_passes[i - 1]
        curr = active_passes[i]
        if curr.search_range >= prev.search_range:
            logger.warning(
                "Pass %d range (%.2e m) >= pass %d range (%.2e m) — "
                "later passes should be narrower than earlier ones",
                i,
                curr.search_range,
                i - 1,
                prev.search_range,
            )

    initial_wd = microscope.beams[beam_type].working_distance.value

    # The probe images are acquired with the sweep's own resolution, dwell time and
    # field of view, and on some backends (Odemis) an acquire writes those to the beam.
    # Those three go back however the sweep ends, and nothing else: the working
    # distance is the sweep's answer, and its autocontrast (when on) is part of
    # focusing, so both stay where the sweep left them.
    saved = microscope.get_beam_settings(beam_type)
    try:
        if settings.use_autocontrast:
            microscope.imaging.autocontrast(beam_type, settings.reduced_area)

        try:
            iterations, peaked = _run_passes(
                microscope,
                probe_settings,
                focus_fn,
                initial_wd,
                active_passes,
                beam_type,
                stop_event,
            )
        except OperationCancelledError:
            logger.info("AutoFocus cancelled — restoring initial WD %.4e", initial_wd)
            microscope.beams[beam_type].working_distance.value = initial_wd
            raise
        except Exception:
            logger.exception("AutoFocus failed — restoring initial WD %.4e", initial_wd)
            microscope.beams[beam_type].working_distance.value = initial_wd
            raise

        found = bool(peaked)
        candidates = peaked or iterations
        best = candidates[int(np.argmax([it.focus_score for it in candidates]))]
        # No focus found: the working distance goes back to where it started.
        position = best.working_distance if found else initial_wd
        microscope.beams[beam_type].working_distance.value = position
    finally:
        try:
            _put_back(microscope.beams[beam_type], saved)
        except Exception:
            # Logged, not raised: it must not hide the error that ended the sweep.
            logger.exception("AutoFocus could not restore the %s beam", beam_type.name)
    logger.info(
        "AutoFocus %s: WD=%.4e score=%.4f (%d passes, %d steps total)",
        "complete" if found else "found no focus, WD put back",
        position,
        best.focus_score,
        len(settings.passes),
        len(iterations),
    )
    return AutoFocusResult(
        image=best.image,
        working_distance=position,
        initial_working_distance=initial_wd,
        focus_score=best.focus_score,
        iterations=iterations,
        settings=settings,
        method=settings.method.value,
        found=found,
    )
