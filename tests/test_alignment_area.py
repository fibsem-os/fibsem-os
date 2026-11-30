"""Choosing an alignment area: on a feature, clear of the milling, near the
site's row, from a model's mask or from the image's own texture."""

import numpy as np
import pytest

from fibsem.alignment.area import (
    area_at,
    box_avoid_mask,
    grown,
    suggest_area,
    texture_mask,
)
from fibsem.milling.patterning.patterns import TrenchPattern
from fibsem.milling.patterning.utils import footprint_overlap, milling_footprint_mask
from fibsem.structures.settings import Point


def _textured(shape=(200, 300), textured=(slice(None), slice(200, 300)), seed=0):
    """A flat image with noise only in *textured*."""
    image = np.full(shape, 128.0)
    rng = np.random.default_rng(seed)
    image[textured] += rng.normal(0, 40, image[textured].shape)
    return image


def test_texture_mask_finds_the_structured_part_of_an_image():
    mask = texture_mask(_textured())
    assert mask[:, 220:290].mean() > 0.9
    assert mask[:, 10:170].mean() < 0.05  # the window reaches 15 px


def test_the_area_is_on_texture_near_the_point_s_row():
    feature = texture_mask(_textured())
    point = suggest_area(feature, Point(x=100, y=100), (40, 30))
    assert point is not None
    # The nearest place half on the textured part: over its edge.
    r, c = int(point.y), int(point.x)
    assert feature[r - 15 : r + 15, c - 20 : c + 20].mean() >= 0.5
    assert 165 <= point.x <= 205
    assert abs(point.y - 100) <= 1  # on the point's row
    assert area_at(point, (40, 30), feature.shape).is_valid_reduced_area


def test_the_area_keeps_clear_of_what_will_be_milled():
    feature = np.ones((200, 300), dtype=bool)
    at = Point(x=150, y=100)
    avoid = grown(box_avoid_mask(feature.shape, at, (60, 20)), 5)
    point = suggest_area(feature, at, (40, 30), avoid=avoid)
    assert point is not None
    # Beside the lamella, on its row, not over it.
    assert abs(point.y - 100) <= 1
    assert abs(point.x - 150) >= (60 + 2 * 5 + 40) / 2
    # Nothing fits when the footprint covers the image.
    assert suggest_area(feature, at, (40, 30), avoid=np.ones_like(feature)) is None


def test_a_milling_footprint_covers_every_stage_and_measures_its_overlap():
    shape, px = (200, 300), 1e-7
    upper = TrenchPattern(
        width=10e-6,
        upper_trench_height=3e-6,
        lower_trench_height=3e-6,
        spacing=2e-6,
        depth=1e-6,
    )

    class _Stage:
        pattern = upper

    footprint = milling_footprint_mask([_Stage()], shape, px)
    assert footprint.any()
    assert footprint_overlap(footprint, np.zeros(shape, dtype=bool)) == 0.0
    assert footprint_overlap(footprint, np.ones(shape, dtype=bool)) == pytest.approx(
        1.0
    )
    assert footprint_overlap(np.zeros(shape, dtype=bool), footprint) == 0.0
