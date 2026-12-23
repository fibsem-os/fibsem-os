"""Drift correction: every ``interval`` seconds of milled time, pause the mill,
image the alignment area with the milling beam, measure how far it has moved,
correct it with beam shift and resume. The drawn patterns keep their place in
the field of view, so a beam shift moves them on the sample with the image.

Not a live monitor: it images only while the pattern is paused. The reference
is the alignment area as the milling beam saw it once the alignment before
milling had run (``stage.reference_image_milling``), so every check compares
images at the same current, contrast and blur. Without one, the first check
takes the reference and corrects nothing.

Each image is milling-current dose on the alignment area, so checks image as
little as they can: one frame of the alignment area only, at ``dwell_time``
(never longer than the reference's), and while checks find nothing to correct
the interval doubles, up to ``max_interval``. A shift under 1.5 pixels is the
measurement's own noise and moves nothing.

Each check is guarded. A weak match, a shift over ``max_step`` or a correction
that would put the beam more than ``max_total`` from where the alignment left
it corrects nothing and is a notable reading; ``on_trigger`` says
whether the step then ends or carries on. No check autofocuses: a working distance change moves where the beam lands.

Its files: each check's image (``check-NNN.tif``) and a plot of the drift
against milled time (``drift.png``).
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from fibsem import acquire, alignment
from fibsem.milling.monitors.base import (
    ON_TRIGGER_END,
    ON_TRIGGER_SUGGEST,
    MillingMonitorResult,
    MillingPeriodicMonitor,
    MillingPeriodicMonitorConfig,
)
from fibsem.structures.params import Display, param
from fibsem.structures.settings import ImageSettings

logger = logging.getLogger(__name__)

# A shift under this many of the reference's pixels is the measurement's noise.
STILL_PIXELS = 1.5


@dataclass
class DriftCorrectionConfig(MillingPeriodicMonitorConfig):
    max_step: float = param(
        200e-9,
        unit="m",
        doc="The largest shift one check corrects; a larger one is refused.",
        display=Display("Largest Step", scale=1e9, unit="nm"),
    )
    max_total: float = param(
        1e-6,
        unit="m",
        doc="How far the checks of a step may move the beam, all told, from "
        "where the alignment left it; past it, checks are refused.",
        display=Display("Largest Total", scale=1e9, unit="nm"),
    )
    on_trigger: str = param(
        ON_TRIGGER_SUGGEST,
        choices=[ON_TRIGGER_SUGGEST, ON_TRIGGER_END],
        doc="On a refused check: keep milling and flag it, or end the step.",
        display=Display("On Refusal"),
    )
    dwell_time: float = param(
        0.2e-6,
        unit="s",
        doc="Dwell time of each check's image, never longer than the "
        "reference's: the alignment area takes the milling current's dose.",
        display=Display("Dwell Time", scale=1e6, unit="µs"),
    )
    max_interval: float = param(
        120.0,
        unit="s",
        doc="While checks find nothing to correct, the interval doubles up to "
        "this; the same as the interval keeps it fixed.",
    )
    save_images: bool = param(True, doc="Save each check's image.")


@dataclass
class DriftCheck:
    """One check: how far the alignment area had moved since the last
    correction, in metres (x to the right, y down), and what it did about it."""

    milled_time: float
    dx: float
    dy: float
    score: float
    applied: bool
    refused: Optional[str] = None
    still: bool = False

    def reading(self, index: int, total: Tuple[float, float]) -> Dict[str, Any]:
        reading: Dict[str, Any] = {
            "check": index,
            "milled_time": round(self.milled_time, 1),
            "dx_nm": round(self.dx * 1e9, 1),
            "dy_nm": round(self.dy * 1e9, 1),
            "score": round(float(self.score), 3),
            "applied": self.applied,
            "total_nm": round(math.hypot(*total) * 1e9, 1),
        }
        if self.refused:
            reading["refused"] = self.refused
        if self.still:
            reading["still"] = True
        return reading


def judge(
    dx: float,
    dy: float,
    success: bool,
    total: Tuple[float, float],
    config: DriftCorrectionConfig,
) -> Optional[str]:
    """Why a measured shift must not be corrected, or None to correct it.
    *total* is the step's checks' corrections added up, x and y in metres: the
    limit is on where the beam ends up, so a correction and its undoing
    cancel."""
    if not success:
        return "weak match: the alignment area was not found"
    size = math.hypot(dx, dy)
    if size > config.max_step:
        return (
            f"shift of {size * 1e9:.0f} nm is over the {config.max_step * 1e9:.0f} "
            "nm one check may correct"
        )
    if math.hypot(total[0] + dx, total[1] + dy) > config.max_total:
        return (
            f"correcting {size * 1e9:.0f} nm would move the beam over "
            f"{config.max_total * 1e9:.0f} nm from where the alignment left it"
        )
    return None


class DriftCorrectionMonitor(MillingPeriodicMonitor[DriftCorrectionConfig]):
    name = "Drift Correction"
    config_class = DriftCorrectionConfig

    def __init__(self, config: Optional[DriftCorrectionConfig] = None) -> None:
        super().__init__(config)
        self.reference: Any = None
        self.checks: List[DriftCheck] = []
        self.total = (0.0, 0.0)
        self._interval = float(self.config.interval)
        self._figure: Optional[str] = None

    def on_start(self) -> None:
        stage = self.step.stage if self.step is not None else None
        self.reference = getattr(stage, "reference_image_milling", None)
        if self.folder is not None:
            os.makedirs(self.folder, exist_ok=True)
        super().on_start()

    def on_tick(self) -> None:
        milled = self.step.milled_time()
        with self.paused("drift correction"):
            if self.step.ending.is_set():
                return  # the step ended meanwhile: no beam on it
            if self.reference is None:
                self.reference = self._acquire_first_reference()
                self.report(
                    {
                        "check": self.ticks,
                        "milled_time": round(milled, 1),
                        "reference": "taken now; nothing corrected",
                    },
                    notable=True,
                )
                return
            check, image = self._check(milled)
        self.checks.append(check)
        self._space(check)
        reading = check.reading(self.ticks, self.total)
        if self.config.save_images and self.folder is not None:
            path = os.path.join(self.folder, f"check-{self.ticks:03d}.tif")
            image.save(path)
            reading["image"] = path
        if check.refused is not None:
            self.trigger(check.refused, reading)
        else:
            self.report(reading)

    def _check(self, milled: float) -> Tuple[DriftCheck, Any]:
        """Image the alignment area, measure the shift and correct it with beam
        shift, unless it is noise or refused. The pattern is paused."""
        image = self._acquire_check()
        result = alignment._calculate_shift(self.reference, image)
        # each correction puts the image back, so this is the drift since the
        # last one: dx to the right, dy down
        dx, dy = float(result.shift.x), float(result.shift.y)
        pixel = float(self.reference.metadata.pixel_size.x)
        if result.success and math.hypot(dx, dy) < STILL_PIXELS * pixel:
            still = DriftCheck(milled, dx, dy, float(result.score), False, still=True)
            return still, image
        refused = judge(dx, dy, result.success, self.total, self.config)
        if refused is None:
            alignment._apply_shift(
                self.step.microscope,
                dx=dx,
                dy=dy,
                beam_type=self.reference.metadata.beam_type,
            )
            self.total = (self.total[0] + dx, self.total[1] + dy)
        check = DriftCheck(
            milled, dx, dy, float(result.score), refused is None, refused
        )
        return check, image

    def _acquire_check(self) -> Any:
        """One frame of the alignment area as the reference was taken, at the
        check's dwell time."""
        settings = ImageSettings.fromFibsemImage(self.reference)
        settings.autocontrast = False
        settings.save = False
        settings.dwell_time = min(float(self.config.dwell_time), settings.dwell_time)
        return acquire.acquire_image(self.step.microscope, settings)

    def _space(self, check: DriftCheck) -> None:
        """Check less often while there is nothing to correct."""
        if check.still:
            self._interval = min(2 * self._interval, float(self.config.max_interval))
        else:
            self._interval = float(self.config.interval)

    def next_interval(self) -> float:
        return max(self._interval, float(self.config.interval))

    def _acquire_first_reference(self) -> Any:
        """The alignment area now, at the milling current, when the stage has no
        reference from its alignment."""
        stage = self.step.stage
        settings = ImageSettings(
            hfw=stage.milling.hfw,
            dwell_time=self.config.dwell_time,
            resolution=(1536, 1024),
            beam_type=stage.milling.milling_channel,
            reduced_area=stage.alignment.rect,
            save=False,
        )
        return acquire.acquire_image(self.step.microscope, settings)

    def on_stop(self) -> None:
        super().on_stop()
        if self.folder is not None and self.checks:
            self._figure = self._plot()

    def _plot(self) -> Optional[str]:
        try:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
        except ImportError:
            return None
        fig = Figure(figsize=(5, 3))
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        times = [c.milled_time for c in self.checks]
        x = y = 0.0
        xs, ys = [], []
        for c in self.checks:
            if c.applied:
                x += c.dx
                y += c.dy
            xs.append(x * 1e9)
            ys.append(y * 1e9)
        ax.plot(times, xs, marker="o", label="x")
        ax.plot(times, ys, marker="o", label="y")
        refused = [c for c in self.checks if c.refused]
        for c in refused:
            ax.axvline(c.milled_time, color="grey", linestyle=":", linewidth=1)
        ax.set_xlabel("Milled time (s)")
        ax.set_ylabel("Corrected drift (nm)")
        ax.legend()
        fig.tight_layout()
        path = os.path.join(self.folder, "drift.png")
        try:
            fig.savefig(path, dpi=100)
        except Exception:  # noqa: BLE001 - the figure must not cost the record
            logger.debug("could not save the drift plot", exc_info=True)
            path = None
        return path

    def result(self) -> MillingMonitorResult:
        applied = [c for c in self.checks if c.applied]
        still = [c for c in self.checks if c.still]
        return MillingMonitorResult(
            facts={
                "Checks": len(self.checks),
                "Corrected": len(applied),
                "Within noise": len(still),
                "Refused": len(self.checks) - len(applied) - len(still),
                "Total corrected (nm)": round(math.hypot(*self.total) * 1e9, 1),
            },
            figure=self._figure,
            files=self.folder,
        )
