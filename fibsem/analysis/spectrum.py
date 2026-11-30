"""An image's radial power spectrum: what `fibsem.analysis.measure`'s
power spectrum and `fibsem.analysis.checks`' detail check both read."""

from typing import Any, Dict

import numpy as np

__all__ = ["FLOOR_FRACTION", "SIGNAL_OVER_FLOOR", "radial_spectrum"]

# A frequency has signal when its power is this many times the noise floor.
SIGNAL_OVER_FLOOR = 2.0
# The noise floor: the median power of the outermost tenth of frequencies.
FLOOR_FRACTION = 0.1


def radial_spectrum(data: np.ndarray) -> Dict[str, Any]:
    """The 2D Fourier power of *data*'s central square, Hann-windowed, and
    its average in rings: the frequencies (cycles per pixel), the radial
    power, the noise floor (the median of the outermost tenth) and the
    cutoff, the highest frequency still SIGNAL_OVER_FLOOR times the floor
    (None when none is). `fibsem.analysis.measure.power_spectrum` and `fibsem.analysis.checks`
    read
    it."""
    side = min(data.shape)
    if side < 16:
        raise ValueError(f"a power spectrum needs at least 16x16 pixels, not {side}")
    top = (data.shape[0] - side) // 2
    left = (data.shape[1] - side) // 2
    square = data[top : top + side, left : left + side].astype(np.float64)
    square -= square.mean()
    window = np.outer(np.hanning(side), np.hanning(side))
    power = np.abs(np.fft.fftshift(np.fft.fft2(square * window))) ** 2
    centre = side // 2
    yy, xx = np.indices(power.shape)
    dy, dx = yy - centre, xx - centre
    radius = np.hypot(dx, dy)
    shells = np.arange(1, side // 2)
    ring = np.rint(radius).astype(int)
    total = np.bincount(ring.ravel(), power.ravel())
    count = np.bincount(ring.ravel())
    radial = total[shells] / np.maximum(count[shells], 1)
    frequency = shells / side
    outer = max(1, int(round(len(radial) * FLOOR_FRACTION)))
    floor = float(np.median(radial[-outer:]))
    above = np.nonzero(radial > SIGNAL_OVER_FLOOR * floor)[0]
    cutoff = float(frequency[above[-1]]) if len(above) else None
    return {
        "side": side,
        "power": power,
        "radius": radius,
        "dy": dy,
        "dx": dx,
        "frequency": frequency,
        "radial": radial,
        "floor": floor,
        "cutoff": cutoff,
    }
