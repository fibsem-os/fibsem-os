"""The iFLM as an FM: its ``fm`` entry's keys, and its devices on simulated hardware
inside a Demo microscope, as a site's configuration would name it."""

import os

import numpy as np
import pytest
import yaml

import fibsem.config as cfg
from fibsem import utils
from fibsem.devices.entries import configured_device_entries
from fibsem.drivers import registry
from fibsem.drivers.iflm.devices import (
    FLUORESCENCE,
    GENERIC_FM_KEYS,
    open_controllers,
)
from fibsem.drivers.iflm.settings import IflmSettings
from fibsem.drivers.iflm.sim import Simulation
from fibsem.fm.structures import REFLECTION, ChannelSettings
from fibsem.structures.system import InsertableDeviceState, SystemSettings

KEYS = {
    "simulated": True,
    "led_port": "COM3",
    "filter_port": "COM6",
    "piezo_host": "192.0.2.1",
    "led_channels": {385: "C", 470: "B", 565: "D", 625: "A"},
    "led_385_limit": 0.4,
    "filter_fluorescence_position": 1060,
    "filter_reflection_position": -34154,
    "objective_limit": 3.75e-3,
    "objective_insert_position": 100e-6,
    "objective_magnification": 22,
    "objective_numerical_aperture": 0.7,
}


def _configuration() -> dict:
    """The simulated Aquilos, its FM on the iFLM driver."""
    path = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
    with open(path) as f:
        configuration = yaml.safe_load(f)
    for entry in configuration["hardware"]["devices"]:
        if entry["name"] == "fm":
            entry.update(driver="iFLM", mount_transform="flip-x", **KEYS)
    return configuration


@pytest.fixture
def microscope(tmp_path):
    path = tmp_path / "configuration.yaml"
    path.write_text(yaml.safe_dump(_configuration()))
    microscope, _ = utils.setup_session(config_path=str(path))
    yield microscope
    microscope.disconnect()


@pytest.fixture
def ready(microscope):
    """The microscope with the filter switcher homed and the objective referenced."""
    microscope.fm_devices["filter_set"].home()
    microscope.fm_devices["objective"].reference()
    return microscope


def _sim(microscope):
    return microscope.fm_devices["fm"].simulation


def _channel(**settings) -> dict:
    return ChannelSettings(**settings).to_dict()


# -- the entry ------------------------------------------------------------------------


def test_the_driver_is_named_on_an_entry_and_is_no_manufacturer():
    assert registry.normalize_name("iflm") == "iFLM"
    assert registry.device_builder("iFLM", "fm") is not None
    assert "iFLM" not in registry.registered_manufacturers()


def test_an_fm_entry_keeps_its_drivers_keys():
    system = SystemSettings.from_dict(_configuration())
    again = SystemSettings.from_dict(system.to_dict())
    options = configured_device_entries(again)["fm"].options
    assert options["led_port"] == "COM3"
    assert options["filter_reflection_position"] == -34154
    assert IflmSettings.from_entry(options, ignore=GENERIC_FM_KEYS).led_channels == {
        385: "C",
        470: "B",
        565: "D",
        625: "A",
    }


def test_the_drivers_keys_are_not_reported_as_ignored():
    unknown = utils.unrecognised_configuration_keys(_configuration())
    assert [key for key in unknown if ".fm." in key] == []


def test_a_camera_that_refuses_a_setting_is_closed_with_the_rest():
    simulation = Simulation()

    def refuse(binning, roi):
        raise RuntimeError("refused")

    simulation.camera.set_binning = refuse
    with pytest.raises(RuntimeError, match="refused"):
        open_controllers(IflmSettings.from_entry(KEYS), simulation)
    assert not simulation.camera.is_open
    assert simulation.led.closed and simulation.piezo.closed


def test_an_fm_entry_with_no_driver_keeps_no_other_keys():
    configuration = _configuration()
    for entry in configuration["hardware"]["devices"]:
        if entry["name"] == "fm":
            del entry["driver"]
    system = SystemSettings.from_dict(configuration)
    assert system.fm.driver_keys == {}


def test_a_calibrated_value_left_out_is_named():
    keys = {k: v for k, v in KEYS.items() if k != "filter_reflection_position"}
    with pytest.raises(ValueError, match="filter_reflection_position"):
        IflmSettings.from_entry(keys)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"led_prot": "COM3"}, "led_prot"),
        ({"piezo_port": "the default"}, "piezo_port"),
        ({"led_channels": {470: "B"}}, "led_channels"),
        ({"objective_insert_position": 5e-3}, "not within the objective's limit"),
        ({"has_shutter": True}, "shutter is not supported"),
    ],
)
def test_a_wrong_key_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        IflmSettings.from_entry({**KEYS, **change})


# -- connecting -----------------------------------------------------------------------


def test_connecting_moves_nothing_and_leaves_the_light_off(microscope):
    sim = _sim(microscope)
    assert not [sent for sent in sim.piezo.sent if sent.startswith(":MOVE")]
    assert sim.filter.position == 12345
    assert sim.led.lit == {}
    assert microscope.fm.objective.state is InsertableDeviceState.UNKNOWN


def test_a_frame_is_refused_until_the_filter_switcher_is_homed(microscope):
    with pytest.raises(RuntimeError, match="`home` command"):
        microscope.fm.acquire_image()
    assert _sim(microscope).led.lit == {}


def test_the_objective_is_refused_until_it_is_referenced(microscope):
    with pytest.raises(RuntimeError, match="`reference` command"):
        microscope.fm.objective.move_absolute(50e-6)
    with pytest.raises(RuntimeError, match="`reference` command"):
        microscope.fm.objective.insert()
    assert not [s for s in _sim(microscope).piezo.sent if s.startswith(":MOVE")]


def test_disconnecting_closes_every_controller(microscope):
    sim = _sim(microscope)
    microscope.disconnect()
    assert sim.led.closed and sim.filter.closed and sim.piezo.closed
    assert not sim.camera.is_open


# -- frames ---------------------------------------------------------------------------


def test_the_light_is_on_for_the_frame_and_off_after(ready):
    sim = _sim(ready)
    lit_during = []
    grab = sim.camera.grab
    sim.camera.grab = lambda: lit_during.append(dict(sim.led.lit)) or grab()

    image = ready.fm.acquire_image(
        ChannelSettings(
            excitation_wavelength=470, emission_filter=FLUORESCENCE, power=0.5
        )
    )
    assert image.data.shape == (4000, 4000)
    assert lit_during == [{"B": 50.0}]
    assert sim.led.lit == {}
    assert sim.filter.position == KEYS["filter_fluorescence_position"]


def test_reflection_moves_the_filter_switcher(ready):
    ready.fm_devices["fm"].acquire_channel(_channel(emission_filter=REFLECTION))
    assert _sim(ready).filter.position == KEYS["filter_reflection_position"]


def test_an_excitation_between_bands_takes_the_nearest(ready):
    ready.fm_devices["fm"].acquire_channel(_channel(excitation_wavelength=488))
    assert ready.fm.filter_set.excitation_wavelength == 470


def test_the_ultraviolet_band_is_capped(ready):
    sim = _sim(ready)
    lit_during = []
    grab = sim.camera.grab
    sim.camera.grab = lambda: lit_during.append(dict(sim.led.lit)) or grab()
    ready.fm_devices["fm"].acquire_channel(
        _channel(excitation_wavelength=385, power=0.5)
    )
    assert lit_during == [{"C": 20.0}]


def test_a_failed_frame_leaves_the_light_off(ready):
    sim = _sim(ready)

    def grab():
        raise RuntimeError("no frame")

    sim.camera.grab = grab
    with pytest.raises(RuntimeError, match="no frame"):
        ready.fm_devices["fm"].acquire_channel(_channel(power=0.5))
    assert sim.led.lit == {}


def test_live_view_keeps_the_light_on_until_it_stops(ready):
    sim = _sim(ready)
    group = ready.fm_devices["fm"]
    group.start_live(_channel(excitation_wavelength=565, power=0.1))
    assert sim.camera.is_live and sim.led.lit == {"D": 10.0}
    group.acquire_frame()
    assert sim.led.lit == {"D": 10.0}
    # a channel given with a frame changes the light without a restart
    group.acquire_frame(_channel(excitation_wavelength=625, power=0.2))
    assert sim.led.lit == {"A": 20.0}
    group.stop_live()
    assert not sim.camera.is_live and sim.led.lit == {}


def test_a_z_stack_moves_the_objective_and_puts_it_back(ready):
    group = ready.fm_devices["fm"]
    frames = group.acquire_z_stack(
        [_channel(power=0.1)], [10e-6, 20e-6, 30e-6], restore_position=10e-6
    )
    assert len(frames) == 3
    assert [f.metadata["objective_position"] for f in frames] == [10e-6, 20e-6, 30e-6]
    assert ready.fm.objective.position == pytest.approx(10e-6)
    assert _sim(ready).led.lit == {}


# -- units ----------------------------------------------------------------------------


def test_the_camera_speaks_seconds_and_fractions(microscope):
    camera, sim = microscope.fm.camera, _sim(microscope).camera
    camera.exposure_time = 0.25
    assert sim.exposure() == pytest.approx(250_000)
    assert camera.exposure_time == pytest.approx(0.25)
    camera.gain = 0.5
    assert sim.gain() == pytest.approx(12.0)
    assert camera.exposure_time_limits == pytest.approx((20e-6, 10.0))


def test_binning_sets_the_frame_and_its_pixels(microscope):
    camera = microscope.fm.camera
    assert camera.available_binnings == (1, 2, 4)
    assert camera.pixel_size == pytest.approx((2.74e-6 / 22,) * 2)
    camera.binning = 4
    assert camera.resolution == (1000, 1000)
    assert camera.pixel_size == pytest.approx((4 * 2.74e-6 / 22,) * 2)


def test_the_mount_flip_is_the_entrys(ready):
    sim = _sim(ready)
    frame = np.arange(12, dtype=np.uint16).reshape(3, 4)
    sim.camera.grab = lambda: frame
    assert ready.fm.camera.acquire_image() is frame
    image = ready.fm.acquire_image()
    assert np.array_equal(image.data, frame[:, ::-1])


# -- the objective --------------------------------------------------------------------


def test_the_objective_speaks_metres(ready):
    objective, sim = ready.fm.objective, _sim(ready).piezo
    objective.move_absolute(250e-6)
    assert sim.position == 250_000_000
    assert objective.position == pytest.approx(250e-6)
    objective.move_relative(-50e-6)
    assert sim.position == 200_000_000


def test_insert_and_retract_go_to_their_positions(ready):
    objective = ready.fm.objective
    assert objective.state is InsertableDeviceState.RETRACTED
    objective.insert()
    assert objective.position == pytest.approx(KEYS["objective_insert_position"])
    assert objective.state is InsertableDeviceState.INSERTED
    assert ready.fm_devices["objective"].insert() is False
    objective.retract()
    assert objective.position == 0.0


def test_a_move_past_the_limit_is_refused_before_anything_is_sent(ready):
    sim = _sim(ready).piezo
    sim.sent.clear()
    with pytest.raises(ValueError, match="moves within"):
        ready.fm.objective.move_absolute(3.76e-3)
    with pytest.raises(ValueError, match="moves within"):
        ready.fm.objective.move_relative(-1e-6)
    assert not [s for s in sim.sent if s.startswith(":MOVE")]


def test_the_limit_can_be_lowered_but_not_past_the_units_own(ready):
    objective = ready.fm.objective
    objective.limit_position = 1e-3
    with pytest.raises(ValueError, match="moves within"):
        objective.move_absolute(2e-3)
    with pytest.raises(ValueError, match="the unit's own limit"):
        ready.fm_devices["objective"].limit_position.set_value(4e-3)
    assert objective.limit_position == 1e-3
