"""Serving a METEOR's FM from the computer that runs odemis.

No odemis installation required: odemis is replaced by the stub modules in
tests/fm/_odemis_stubs.py, which return components by role as odemis does.
"""

import sys

import pytest

from fibsem.api.responses import DeviceHealth
from fibsem.server import devices as server_devices
from fibsem.server.devices import device_health
from tests.fm import _odemis_stubs as stubs


@pytest.fixture
def odemis_stubs():
    saved = {}
    for name in stubs.ODEMIS_MODULE_NAMES + stubs.FIBSEM_ODEMIS_MODULE_NAMES:
        if name in sys.modules:
            saved[name] = sys.modules.pop(name)
    stubs.install_odemis_stubs()
    stubs.use_components(stubs.default_components())

    yield stubs

    stubs.remove_odemis_stubs()
    for name in stubs.FIBSEM_ODEMIS_MODULE_NAMES:
        sys.modules.pop(name, None)
    sys.modules.update(saved)


def _odemis_file(tmp_path):
    """A Device Server file naming the METEOR's FM, as INSTALLATION.md gives it."""
    import yaml

    path = tmp_path / "device-server.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "info": {"manufacturer": "Odemis"},
                "hardware": {"devices": [{"name": "fm", "type": "fm"}]},
            }
        )
    )
    return ["--config", str(path), "--token-file", str(tmp_path / "token.json")]


def odemis_fm_devices(config=None):
    """The METEOR FM's parts and group, as the Device Server serves them."""
    from fibsem.drivers.odemis.devices import bind_odemis_fm

    return list(bind_odemis_fm(config=config).values())


class _Unanswered:
    """A VA whose backend has gone away."""

    @property
    def value(self):
        raise OSError("the odemis backend did not answer")


def test_the_odemis_fm_is_served_as_its_parts(odemis_stubs):
    devices = {d.name: d for d in odemis_fm_devices()}

    assert sorted(devices) == [
        "camera",
        "filter_set",
        "fm",
        "light_source",
        "objective",
    ]
    assert device_health(devices["fm"]) == DeviceHealth(ok=True, detail=None)


def test_health_reports_an_fm_that_stopped_answering(odemis_stubs):
    devices = {d.name: d for d in odemis_fm_devices()}
    devices["camera"]._camera.exposureTime = _Unanswered()

    health = device_health(devices["fm"])

    assert health.ok is False
    assert "did not answer" in health.detail


def test_an_odemis_backend_that_is_not_running_is_named(odemis_stubs):
    odemis_stubs.use_components({})  # no components: odemis is not running

    with pytest.raises(RuntimeError, match="odemis-start.*'odemis' group"):
        odemis_fm_devices()


def test_a_computer_without_odemis_is_named(odemis_stubs, monkeypatch):
    monkeypatch.setitem(sys.modules, "odemis.acq.stream", None)  # import fails

    with pytest.raises(RuntimeError, match="cannot be imported here"):
        odemis_fm_devices()


def test_the_command_line_stops_with_the_reason(odemis_stubs, caplog, tmp_path):
    odemis_stubs.use_components({})

    with pytest.raises(SystemExit) as stopped:
        server_devices.main(_odemis_file(tmp_path))

    assert stopped.value.code == 1
    assert "odemis-start" in caplog.text


def test_a_remote_fm_shows_power_and_gain_in_the_hardwares_units(odemis_stubs):
    """Power and gain are fractions everywhere; the hardware's own full scale crosses
    the wire with their metadata, for a display to show beside them."""
    from fibsem.drivers.remote.devices import DeviceClient
    from fibsem.fm.remote import RemoteFluorescenceMicroscope
    from fibsem.server.devices import DeviceServer

    components = stubs.default_components()
    components["ccd"].gain = stubs.FakeVA(4.0, range=(0.0, 16.0))
    stubs.use_components(components)
    server = DeviceServer(odemis_fm_devices()).start()
    client = DeviceClient("127.0.0.1", server.port, heartbeat=0.5)
    try:
        fm = RemoteFluorescenceMicroscope.connect(
            "127.0.0.1", server.port, client=client
        )
        assert fm.light_source.power_native_scale == (0.4, "W")
        assert fm.camera.gain_native_scale == (16.0, None)
        assert fm.camera.gain == 0.25
    finally:
        client.close()
        server.stop()


def test_a_remote_fm_brings_each_sources_full_power(odemis_stubs):
    """A METEOR's light has one source per band, each with its own full power; they
    cross the wire for a display to show a channel's power in mW on its own band."""
    from fibsem.drivers.remote.devices import DeviceClient
    from fibsem.fm.remote import RemoteFluorescenceMicroscope
    from fibsem.server.devices import DeviceServer

    components = stubs.default_components()
    components["light"] = stubs.FakeLight(max_powers=(1.4, 0.525, 0.525, 0.3))
    stubs.use_components(components)
    server = DeviceServer(odemis_fm_devices()).start()
    client = DeviceClient("127.0.0.1", server.port, heartbeat=0.5)
    try:
        fm = RemoteFluorescenceMicroscope.connect(
            "127.0.0.1", server.port, client=client
        )
        by_band = fm.light_source.power_native_max_by_band
        assert sorted(by_band) == pytest.approx([365.0, 450.0, 550.0, 635.0])
        assert sorted(by_band.values()) == [0.3, 0.525, 0.525, 1.4]
    finally:
        client.close()
        server.stop()


def test_a_remote_fm_brings_how_its_camera_is_mounted(odemis_stubs):
    """The METEOR's server states the mount; a client applies it to every frame
    before the user's own transform, without being told it separately."""
    import numpy as np

    from fibsem.drivers.remote.devices import DeviceClient
    from fibsem.fm.remote import RemoteFluorescenceMicroscope
    from fibsem.fm.structures import CameraImageTransform
    from fibsem.server.devices import DeviceServer

    server = DeviceServer(odemis_fm_devices({"mount_transform": "flip-x"})).start()
    client = DeviceClient("127.0.0.1", server.port, heartbeat=0.5)
    try:
        fm = RemoteFluorescenceMicroscope.connect(
            "127.0.0.1", server.port, client=client
        )
        assert fm.mount_transform is CameraImageTransform.FLIP_X
        frame = np.arange(6).reshape(2, 3)
        np.testing.assert_array_equal(fm._apply_image_transform(frame), frame[:, ::-1])
    finally:
        client.close()
        server.stop()


def test_the_command_line_serves_the_odemis_fm(odemis_stubs, monkeypatch, tmp_path):
    served = {}
    monkeypatch.setattr(
        server_devices.uvicorn,
        "run",
        lambda app, host, port, **_: served.update(host=host, port=port),
    )

    server_devices.main(_odemis_file(tmp_path))

    assert served == {"host": "127.0.0.1", "port": 8765}


def test_the_light_is_off_while_the_server_starts_and_after_it_stops(
    odemis_stubs, monkeypatch, tmp_path
):
    """B2: odemis keeps the light's power when the stream that set it goes away, so
    a server that died mid-acquisition left it on, and a restarted one too."""
    light = odemis_stubs.use_components(odemis_stubs.default_components())["light"]
    light.power.value = [0.26]  # left on by a server that died
    at_start = []

    def run(app, host, port, **_):
        at_start.append(list(light.power.value))
        light.power.value = [0.26]  # on again when the server is stopped

    monkeypatch.setattr(server_devices.uvicorn, "run", run)

    server_devices.main(_odemis_file(tmp_path))

    assert at_start == [[0.0]]
    assert light.power.value == [0.0]


def test_the_old_flags_are_gone(capsys):
    """A METEOR's FM is served from a file; the flags that stood for one are refused."""
    for old in (["--serve", "odemis-fm"], ["--mount-transform", "flip-y"]):
        with pytest.raises(SystemExit) as stopped:
            server_devices.main(old)
        assert stopped.value.code == 2
