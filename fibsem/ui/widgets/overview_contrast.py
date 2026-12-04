"""Contrast for the overview's mosaic: the limits each tile is stretched to, taken
from its acquired pixels only, and a sample of the shown tiles in those stretched
values for the contrast panel's histogram and Auto."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import numpy as np

from fibsem.fm.composite import auto_clim

# How many pixels the contrast limits are taken from. `auto_clim`'s own cap, and for
# the same reason: the percentile over a full mosaic is the expensive part, and it is
# visually identical on a subsample.
CLIM_SAMPLES = 250_000


def contrast_limits(values: np.ndarray, acquired: np.ndarray) -> Tuple[float, float]:
    """Where to put black and white, taken from the acquired pixels only.

    The unacquired zeros are most of a part-finished mosaic and are not drawn, so letting
    them win the minimum squeezes what *is* there into the top of the range -- which
    renders a half-done overview visibly bleached.

    Percentiles rather than min/max, and the same 1st/99th `fibsem.fm.composite.auto_clim`
    picks: the boundary between an acquired tile and the nothing beside it is not
    perfectly sharp once a display filter has run over it, and a handful of pixels should
    not decide the whole stretch.
    """
    sample = values[acquired]
    if sample.size == 0:
        # Nothing acquired. Any limits will do -- every pixel is about to be transparent
        # -- but they have to be finite, and `auto_clim` indexes into what it is given.
        return 0.0, 1.0
    # `auto_clim` strides a 2-D frame down before taking percentiles, for the same
    # reason; masking has already flattened this one, so it is done here.
    return auto_clim(_subsample(sample))


def _subsample(values: np.ndarray) -> np.ndarray:
    """*values* (flat) strided down to about CLIM_SAMPLES."""
    if values.size > CLIM_SAMPLES:
        values = values[:: int(np.ceil(values.size / CLIM_SAMPLES))]
    return values


def stretched_sample(tiles: Iterable) -> Optional[np.ndarray]:
    """The acquired pixels of *tiles* in their stretched values, 0 to 1, as one row
    for the contrast panel; None when nothing is acquired. Each tile has ``grey``,
    ``acquired`` and ``clim``."""
    parts = []
    for tile in tiles:
        values = np.asarray(tile.grey, dtype=np.float32)[tile.acquired]
        lo, hi = tile.clim
        parts.append(np.clip((values - lo) / ((hi - lo) or 1.0), 0.0, 1.0))
    if not parts:
        return None
    return _subsample(np.concatenate(parts))[np.newaxis, :]
