"""Quality flags for a beam image: each measure with the threshold it is
held to and whether it is in, so the agent can tell an image good enough to
go on with without judging its quality again by eye.

There is no overall verdict on purpose: each flag says what it measured
against what, and the fix to try when it is out. What the image shows (where
a feature sits, a band, a crack) is still the caller's to look at.

The thresholds start strict and are not yet tuned on real images: a false
"out" costs one extra fix, a false "in" lets a soft or noisy image through.
Every answer carries its numbers, so they can be loosened from a run's
record.

- contrast: the brightness and contrast routine's own targets (clipped
  fractions, centre and spread on the file's range).
- detail: the finest period the power spectrum still holds above its noise
  floor, against the detail the job needs (``need_m``), or at most
  DETAIL_MAX_PX pixels when no need is given.
- noise: the bulk of the image's range (5th to 95th percentile) over the
  pixel noise estimated from neighbouring pixels' differences.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from fibsem.analysis.spectrum import radial_spectrum
from fibsem.autofunctions.brightness_contrast import (
    BrightnessContrastSettings,
    measure,
    problems,
)

# With no need given, an image is sharp enough when its finest detail above
# the noise floor is at most this many pixels.
DETAIL_MAX_PX = 4.0
# The bulk of the range over the pixel noise must be at least this.
NOISE_MIN_RATIO = 6.0


def pixel_noise(data: np.ndarray) -> Optional[float]:
    """The pixel noise of *data* (2D) as a standard deviation, from the median
    absolute difference of horizontal neighbours: robust to edges, which are
    few, and blind to structure wider than a pixel. None when it can't be
    measured (under two columns) or comes out zero."""
    if data.ndim != 2 or data.shape[1] < 2:
        return None
    diff = np.diff(data.astype(np.float64), axis=1)
    sigma = 1.4826 * float(np.median(np.abs(diff - np.median(diff)))) / np.sqrt(2)
    return sigma if sigma > 0 else None


def _noise_ratio(data: np.ndarray) -> Optional[float]:
    """The 5th-95th percentile range over the pixel noise."""
    sigma = pixel_noise(data)
    if sigma is None:
        return None
    p5, p95 = np.percentile(data.astype(np.float64), (5, 95))
    return float(p95 - p5) / sigma


def beam_checks(
    data: np.ndarray,
    pixel_size: Optional[float] = None,
    need_m: Optional[float] = None,
) -> Dict[str, Any]:
    """The flags for one beam image's *data* (2D), its *pixel_size* in
    metres, and the detail *need_m* the job needs (metres; optional).

    Answers ``checks``: ``contrast``, ``detail`` and ``noise``, each with
    ``in`` (True, False, or None when it can't be measured), what it
    measured, its threshold and the ``fix`` to try when out; and ``out``,
    the names of those that are out."""
    settings = BrightnessContrastSettings()
    stats = measure(data, settings)
    found = problems(stats, settings)
    contrast = {
        "in": bool(not found),
        "problems": found,
        "target": {
            "max_clipped": settings.max_clipped,
            "centre": [settings.min_centre, settings.max_centre],
            "min_spread": settings.min_spread,
        },
        "fix": "beam_auto_brightness_contrast",
    }

    detail: Dict[str, Any] = {"fix": "beam_auto_focus"}
    try:
        cutoff = radial_spectrum(data)["cutoff"]
    except ValueError:
        cutoff = None
        detail["in"] = None
        detail["why"] = "too small to measure"
    if "in" not in detail:
        finest_px = 1.0 / cutoff if cutoff else None
        finest_m = finest_px * pixel_size if finest_px and pixel_size else None
        detail["finest_period_px"] = round(float(finest_px), 2) if finest_px else None
        detail["finest_period_m"] = (
            float(f"{finest_m:.3g}") if finest_m is not None else None
        )
        if finest_px is None:
            detail["in"] = False
            detail["why"] = "no detail above the noise floor"
        elif need_m is not None and finest_m is not None:
            detail["need_m"] = need_m
            detail["in"] = bool(finest_m <= need_m)
        else:
            detail["max_px"] = DETAIL_MAX_PX
            detail["in"] = bool(finest_px <= DETAIL_MAX_PX)

    ratio = _noise_ratio(data)
    noise = {
        "in": None if ratio is None else bool(ratio >= NOISE_MIN_RATIO),
        "range_over_noise": None if ratio is None else round(float(ratio), 1),
        "min": NOISE_MIN_RATIO,
        "fix": "line_integration in image_settings",
    }
    checks = {"contrast": contrast, "detail": detail, "noise": noise}
    return {
        "checks": checks,
        "out": [name for name, check in checks.items() if check["in"] is False],
        # not measured: not a pass, the image is to be looked at for these
        "unknown": [name for name, check in checks.items() if check["in"] is None],
    }


def compact(answer: Dict[str, Any]) -> Dict[str, str]:
    """*answer* (`beam_checks`) as one short line per check, for a tool that
    answers many facts at once: ``in`` or ``out``, its number against its
    threshold, and the fix when out."""
    lines = {}
    for name, check in answer["checks"].items():
        state = {True: "in", False: "out", None: "unknown"}[check["in"]]
        if name == "contrast":
            said = "; ".join(check["problems"])
        elif name == "detail":
            finest = check.get("finest_period_px")
            limit = (
                f"{check['need_m']:.2g} m"
                if "need_m" in check
                else f"{check.get('max_px', DETAIL_MAX_PX):g} px"
            )
            said = check.get("why") or f"{finest} px, at most {limit}"
        else:
            ratio = check["range_over_noise"]
            said = (
                ""
                if ratio is None
                else f"{ratio} over noise, at least {check['min']:g}"
            )
        line = f"{state}: {said}" if said else state
        if check["in"] is False:
            line += f"; fix: {check['fix']}"
        lines[name] = line
    return lines
