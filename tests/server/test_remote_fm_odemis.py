"""The Odemis FM driver served over localhost, as a METEOR's Linux PC serves it.

Its band centres carry the float noise of a metre-to-nanometre conversion
(450.00000000000006), so this is where a value snapped on the client has to reach
the server, the hardware and back again unchanged.

No odemis installation required: odemis is replaced by the stub modules in
tests/fm/_odemis_stubs.py.
"""

import sys
from types import SimpleNamespace

import pytest

from fibsem.drivers.remote.devices import DeviceClient
from fibsem.fm.remote import RemoteFluorescenceMicroscope
from fibsem.fm.structures import (
    REFLECTION,
    ChannelSettings,
)
from fibsem.microscope import FibsemMicroscope
from fibsem.server.devices import DeviceServer
from tests.fm import _odemis_stubs as stubs
from tests.waiting import wait_for


@pytest.fixture(scope="module")
def odemis_fm_module():
    saved = {}
    for name in stubs.ODEMIS_MODULE_NAMES + stubs.FIBSEM_ODEMIS_MODULE_NAMES:
        if name in sys.modules:
            saved[name] = sys.modules.pop(name)
    stubs.install_odemis_stubs()
    import fibsem.drivers.odemis.devices as drivers

    yield drivers

    stubs.remove_odemis_stubs()
    sys.modules.update(saved)


@pytest.fixture
def served(odemis_fm_module):
    drivers = odemis_fm_module
    stubs.use_components(stubs.default_components())
    devices = drivers.bind_odemis_fm()
    far = drivers.OdemisFluorescenceMicroscope(devices)
    server = DeviceServer(devices.values()).start()
    client = DeviceClient("127.0.0.1", server.port, heartbeat=0.5)
    fm = RemoteFluorescenceMicroscope.connect("127.0.0.1", server.port, client=client)
    yield far, devices, fm
    client.close()
    server.stop()


def test_an_excitation_between_bands_selects_the_nearest_band(served):
    far, devices, fm = served
    band_450 = min(
        far.filter_set.available_excitation_wavelengths, key=lambda c: abs(c - 450)
    )

    fm.filter_set.excitation_wavelength = 488

    assert far.filter_set.excitation_wavelength == band_450
    assert fm.filter_set.excitation_wavelength == band_450
    # both caches hold what the hardware applied, float noise and all
    assert devices["filter_set"].excitation_wavelength.cached == band_450
    remote = fm.devices["filter_set"].excitation_wavelength
    assert wait_for(lambda: remote.cached == band_450)


def test_a_channel_set_up_from_the_client_matches_a_local_one(served):
    far, _, fm = served
    channel = ChannelSettings(
        excitation_wavelength=488,
        emission_filter=REFLECTION,
        power=0.1,
        exposure_time=0.01,
    )

    fm.set_channel(channel)

    assert far.filter_set.excitation_wavelength == pytest.approx(450)
    assert far.filter_set.emission_filter == REFLECTION


class _StageBare:
    """odemis's stage-bare, stating where a METEOR's FM is."""

    def getMetadata(self):
        return {
            stubs.MD_CALIB: {"version": "tfs_3", "dx": 0.0487852, "dy": -8.7e-05},
            stubs.MD_FAV_FM_POS_ACTIVE: {"rx": 0.3543018, "rz": 1.8675},
        }


@pytest.fixture
def served_with_stage(odemis_fm_module):
    drivers = odemis_fm_module
    stubs.use_components({**stubs.default_components(), "stage-bare": _StageBare()})
    devices = drivers.bind_odemis_fm()
    server = DeviceServer(devices.values()).start()
    client = DeviceClient("127.0.0.1", server.port, heartbeat=0.5)
    fm = RemoteFluorescenceMicroscope.connect("127.0.0.1", server.port, client=client)
    yield fm
    client.close()
    server.stop()


def test_the_support_pc_reads_the_fm_place_from_odemis_on_the_meteor_pc(
    served_with_stage,
):
    # The support PC's microscope: only its FM matters here.
    microscope = SimpleNamespace(fm=served_with_stage)

    source = FibsemMicroscope.fm_placement_source.fget(microscope)
    origin, pose = FibsemMicroscope.vendor_fm_placement(microscope)

    assert source == "odemis"
    assert origin == pytest.approx((0.0487852, -8.7e-05))
    assert pose == pytest.approx((107.0, 20.3), abs=0.01)


def test_an_fm_with_no_stage_bare_offers_nothing_to_read(served):
    _, _, fm = served
    microscope = SimpleNamespace(fm=fm)

    assert FibsemMicroscope.fm_placement_source.fget(microscope) is None
    assert FibsemMicroscope.vendor_fm_placement(microscope) == (None, None)
