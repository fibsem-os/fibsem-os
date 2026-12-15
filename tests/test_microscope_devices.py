"""``microscope.devices``: every device a microscope built, by name.

The typed attributes (``beams``, ``stage``, ``chamber_device``, ``manipulator_device``,
``fm_devices``) are views of it, so the two can't disagree. ``stage_device`` is the
stage's earlier name; the vendor stage objects that used it on Thermo and Odemis
are private (``_vendor_stage``) and their own tests drive them.
"""

import os
from types import MappingProxyType

import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.devices.stage import Stage
from fibsem.microscope import FibsemMicroscope
from fibsem.structures.settings import BeamType

OFFSET_FM = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")


def _demo(config_path=None):
    kwargs = {"config_path": config_path} if config_path else {"manufacturer": "Demo"}
    microscope, _ = utils.setup_session(setup_logging=False, **kwargs)
    return microscope


def test_every_device_is_in_the_map_by_name():
    microscope = _demo(OFFSET_FM)

    assert set(microscope.devices) == {
        "fm",
        "camera",
        "light_source",
        "filter_set",
        "objective",
        "electron",
        "ion",
        "stage",
        "chamber",
        "chamber_camera",
        "manipulator",
    }


def test_the_typed_attributes_are_the_same_devices():
    microscope = _demo(OFFSET_FM)
    devices = microscope.devices

    assert devices["stage"] is microscope.stage is microscope.stage_device
    assert isinstance(microscope.stage, Stage)
    assert devices["electron"] is microscope.beams[BeamType.ELECTRON]
    assert devices["ion"] is microscope.beams[BeamType.ION]
    assert devices["chamber"] is microscope.chamber_device
    assert devices["manipulator"] is microscope.manipulator_device
    assert devices["fm"] is microscope.fm_devices["fm"]
    assert devices["camera"] is microscope.fm_devices["camera"]
    assert list(microscope.fm_devices) == [
        "fm",
        "camera",
        "light_source",
        "filter_set",
        "objective",
    ]


def test_the_map_is_read_only():
    microscope = _demo()

    with pytest.raises(TypeError):
        microscope.devices["stage"] = None
    with pytest.raises(AttributeError):
        microscope.devices = {}


def test_assigning_a_typed_attribute_changes_the_map():
    microscope = _demo()
    stage = microscope.stage

    microscope.stage = None
    assert "stage" not in microscope.devices

    microscope.stage = stage
    assert microscope.devices["stage"] is stage
    microscope.stage_device = None  # the earlier name, both ways
    assert microscope.stage is None and "stage" not in microscope.devices
    microscope.stage_device = stage
    assert microscope.stage is stage

    electron = microscope.beams[BeamType.ELECTRON]
    microscope.beams = MappingProxyType({BeamType.ELECTRON: electron})
    assert "ion" not in microscope.devices
    assert dict(microscope.beams) == {BeamType.ELECTRON: electron}


def test_each_microscope_has_its_own_map():
    first, second = _demo(), _demo()
    assert first.devices["stage"] is not second.devices["stage"]


def test_a_backend_that_builds_no_devices_has_none():
    bare = type("Bare", (FibsemMicroscope,), {})
    bare.__abstractmethods__ = frozenset()
    microscope = bare.__new__(bare)

    assert microscope.stage is None
    assert dict(microscope.devices) == {}
