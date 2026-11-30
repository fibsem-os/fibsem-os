"""Setup's suggested alignment area: on the FIB image's own structure, clear
of the lamella's Rough Milling footprint, near its row, and only in place of
the default area."""

import numpy as np

from fibsem.applications.autolamella.structures import Lamella
from fibsem.applications.autolamella.workflows.tasks.rough import MillRoughTaskConfig
from fibsem.applications.autolamella.workflows.tasks.select_position import (
    ALIGNMENT_CLEARANCE,
    SelectMillingPositionTaskConfig,
    suggested_alignment_area,
)
from fibsem.milling.patterning.utils import milling_footprint_mask
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import DEFAULT_ALIGNMENT_AREA, FibsemRectangle

DEFAULT = FibsemRectangle.from_dict(DEFAULT_ALIGNMENT_AREA)


def _image(textured_cols=None, seed=0):
    image = FibsemImage.generate_blank_image(resolution=(1536, 1024), hfw=100e-6)
    data = np.full(image.data.shape, 128.0)
    rng = np.random.default_rng(seed)
    cols = slice(None) if textured_cols is None else textured_cols
    data[:, cols] += rng.normal(0, 40, data[:, cols].shape)
    image.data = np.clip(data, 0, 255).astype(np.uint8)
    return image


def _lamella(tmp_path):
    lamella = Lamella(path=tmp_path, number=1, petname="01-test")
    lamella.task_config["Rough Milling"] = MillRoughTaskConfig()
    return lamella


def _stages(lamella):
    return [
        stage
        for milling in lamella.task_config["Rough Milling"].milling.values()
        for stage in milling.enabled_stages
    ]


def test_the_area_is_clear_of_the_milling_and_on_the_poi_row(tmp_path):
    image, lamella = _image(), _lamella(tmp_path)
    area = suggested_alignment_area(image, lamella, DEFAULT)
    assert area is not None and area.is_valid_reduced_area
    assert (area.width, area.height) == (DEFAULT.width, DEFAULT.height)
    h, w = image.data.shape
    px = image.metadata.pixel_size.x
    footprint = milling_footprint_mask(_stages(lamella), (h, w), px)
    box = np.zeros((h, w), dtype=bool)
    box[
        int(area.top * h) : int((area.top + area.height) * h),
        int(area.left * w) : int((area.left + area.width) * w),
    ] = True
    assert not (box & footprint).any()
    # Every part of the footprint is at least the clearance away.
    ys, xs = np.nonzero(footprint)
    gap_x = max(area.left * w - xs.max(), xs.min() - (area.left + area.width) * w)
    gap_y = max(area.top * h - ys.max(), ys.min() - (area.top + area.height) * h)
    assert max(gap_x, gap_y) * px >= ALIGNMENT_CLEARANCE * 0.9
    # On the point of interest's row (the image centre's).
    assert abs(area.top + area.height / 2 - 0.5) < 0.05


def test_the_area_goes_where_the_image_has_structure(tmp_path):
    image, lamella = _image(textured_cols=slice(0, 400)), _lamella(tmp_path)
    area = suggested_alignment_area(image, lamella, DEFAULT)
    assert area is not None
    assert area.left + area.width / 2 < 400 / 1536 + DEFAULT.width / 2
    # Nothing to align on anywhere: no suggestion.
    flat = _image(textured_cols=slice(0, 0))
    flat.data[:] = 128
    assert suggested_alignment_area(flat, lamella, DEFAULT) is None


def test_it_is_off_by_default():
    assert SelectMillingPositionTaskConfig().suggest_alignment_area is False
