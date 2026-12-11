"""Milling fields in the device Parameter's vocabulary: SI limits and a Display."""

from dataclasses import dataclass

import pytest

from fibsem.milling.base import MillingStrategyConfig
from fibsem.milling.properties import distance_param
from fibsem.milling.strategy.coincidence import CoincidenceMillingStrategyConfig
from fibsem.structures.params import Display, RangeLimit, param


@dataclass
class _ExampleConfig(MillingStrategyConfig):
    """A config with one advanced field and one area, to read their metadata."""

    tuning: bool = param(
        False, doc="An advanced field.", display=Display("Tuning", advanced=True)
    )
    area: float = param(
        1e-6, unit="m²", doc="An area.", display=Display("Area", scale=1e12, unit="µm²")
    )


def test_a_distance_is_metres_shown_in_microns():
    parameter = distance_param("Width", "The width.", limits=RangeLimit(1e-6, 1e-4))
    assert parameter.unit == "m"
    assert parameter.limits == RangeLimit(1e-6, 1e-4)
    assert parameter.display.scale == 1e6
    assert parameter.display.label == "Width"


def test_hidden_and_advanced_come_from_the_display():
    """The strategy lists read the field specs, where a Display's flags land."""
    config = CoincidenceMillingStrategyConfig()
    assert "bbox" in config._hidden_attributes
    assert "tuning" in _ExampleConfig().advanced_attributes


def test_whole_number_fields_are_typed_as_ints():
    """Typed from the annotation, so the strategy form shows a whole-number box
    rather than a float one that read 1800 back as 1800.0."""
    timeout = CoincidenceMillingStrategyConfig.params["timeout"]
    assert timeout.type is int
    assert timeout.shown_range == (30, 9000)


def test_an_area_is_shown_in_square_microns():
    area = _ExampleConfig.params["area"]
    assert area.scale == pytest.approx(1e12)
    assert area.suffix == "µm²"
