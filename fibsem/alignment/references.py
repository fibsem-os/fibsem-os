"""Coming back to exactly one spot: a crop of an image around a point, saved so
that aligning to it with the stage centres that point again.

`crop_reference` cuts the crop and records, in its metadata, a reduced area of
the same size centred in the frame. An alignment to it (`multi_step_alignment_v2`
with the stage, or the agent's alignment tool) acquires that reduced area at the
crop's own image settings, so the patch it sees is the patch saved, and the
stage moves until the point is at the centre. Find Lamella Sites saves one per
site for Setup; saved positions, FM targets and an agent's own sites can use it
the same way.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Tuple

import numpy as np

from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import FibsemRectangle


def crop_reference(
    tile: FibsemImage, pixel: Tuple[float, float], side_fraction: float
) -> FibsemImage:
    """A crop of *tile* (any beam image) centred on ``pixel``, ``side_fraction``
    of its width on a side (less where an edge is nearer), with the tile's
    image settings and a reduced area of the same size centred in the frame:
    acquired again with the stage moved to centre the point, the reduced area
    shows the same patch."""
    h, w = tile.data.shape[:2]
    x, y = pixel
    half = int(side_fraction * w / 2)
    half_x = min(half, int(x), int(w - 1 - x))
    half_y = min(half, int(y), int(h - 1 - y))
    cx, cy = int(round(x)), int(round(y))
    data = np.ascontiguousarray(
        tile.data[cy - half_y : cy + half_y, cx - half_x : cx + half_x]
    )
    crop = FibsemImage(data=data, metadata=None)
    if tile.metadata is not None:
        meta = deepcopy(tile.metadata)
        meta.image_settings.reduced_area = FibsemRectangle(
            left=0.5 - half_x / w,
            top=0.5 - half_y / h,
            width=2 * half_x / w,
            height=2 * half_y / h,
        )
        crop.metadata = meta
    return crop
