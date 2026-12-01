"""A beam's resolution choices are what its scan can be set to, and its dwell time
and field of view have limits where the driver knows them.

Thermo's, from the scan, are in ``tests/drivers/autoscript/test_autoscript_beam.py``.
"""

import logging
import os

import pytest

import fibsem.config as cfg
from fibsem import utils
from fibsem.devices.beam import DEFAULT_DWELL_TIME_LIMITS, STANDARD_RESOLUTIONS
from fibsem.microscope import UNCHECKED_WRITE
from fibsem.structures.settings import BeamType

# These pin the old forwarding methods, which warn until they go.
pytestmark = pytest.mark.filterwarnings("ignore::fibsem.microscope.MovedWarning")

E, I = BeamType.ELECTRON, BeamType.ION


def _demo():
    microscope, _ = utils.setup_session(manufacturer="Demo", setup_logging=False)
    return microscope


@pytest.mark.parametrize("beam_type", [E, I])
def test_demo_offers_the_standard_resolutions_and_its_ranges(beam_type):
    beam = _demo().beams[beam_type]
    assert list(beam.resolution.choices) == list(STANDARD_RESOLUTIONS)
    assert beam.dwell_time.limits is not None
    assert beam.hfw.limits is not None


def test_the_old_wrapper_still_writes_without_checking(caplog):
    """``set_resolution`` writes as the old key did, and warns that the device API
    would refuse it; only the device API checks."""
    microscope = _demo()
    with caplog.at_level(logging.WARNING, logger="fibsem.microscope"):
        microscope.set_resolution((1024, 1024), E)
    assert tuple(microscope.get_resolution(E)) == (1024, 1024)
    assert any(
        "electron.resolution" in m and UNCHECKED_WRITE in m for m in caplog.messages
    )


def test_the_old_wrapper_warns_on_a_number_outside_the_limits(caplog):
    microscope = _demo()
    limits = microscope.beams[E].hfw.limits
    with caplog.at_level(logging.WARNING, logger="fibsem.microscope"):
        microscope.set_field_of_view(limits.max * 10, E)
    assert microscope.get_field_of_view(E) == pytest.approx(limits.max * 10)
    assert any("electron.hfw" in m and "outside" in m for m in caplog.messages)


def test_the_old_wrapper_is_quiet_on_a_value_the_device_api_takes(caplog):
    microscope = _demo()
    with caplog.at_level(logging.WARNING, logger="fibsem.microscope"):
        microscope.set_resolution((1536, 1024), E)
    assert not [m for m in caplog.messages if UNCHECKED_WRITE in m]


def test_a_resolution_off_the_list_is_refused():
    beam = _demo().beams[E]
    with pytest.raises(ValueError, match="1024"):
        beam.resolution.set_value((1024, 1024))


def test_tescan_offers_the_standard_resolutions_read_only(monkeypatch):
    """Tescan's scan resolution is not settable on its own: the choices are listed
    for acquisition, and the parameter stays read-only."""
    from tests.fixtures.tescan_sdk import connect

    system = utils.load_microscope_configuration(
        os.path.join(cfg.SHIPPED_CONFIG_PATH, "tescan-configuration.yaml")
    ).system
    microscope, _ = connect(monkeypatch, system)
    for beam in microscope.beams.values():
        assert list(beam.resolution.choices) == list(STANDARD_RESOLUTIONS)
        assert not beam.resolution.settable
        # Tescan can't report a dwell range: the beam's default is offered
        assert beam.dwell_time.limits == DEFAULT_DWELL_TIME_LIMITS
