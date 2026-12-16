"""An FM with a driver of its own gets the settings its ``fm`` entry states for that
driver: a made-up FM driver, registered as a plugin's is, in a Demo microscope."""

import os

import pytest
import yaml

import fibsem.config as cfg
from fibsem import utils
from fibsem.devices.entries import configured_device_entries
from fibsem.drivers import registry
from fibsem.drivers.demo.devices import build_demo_fm
from fibsem.drivers.registry import DeviceBuilder, DriverEntry, register_driver
from fibsem.structures.system import SystemSettings

SETTINGS = {"port": "COM9", "filters": {"green": 100}, "lens_limit": 3.0e-3}
BUILT_FROM = []


def build_fm(entry, context):
    """The made-up driver's FM: the Demo's, with the entry it was built from kept."""
    BUILT_FROM.append(entry)
    return build_demo_fm(entry, context)


@pytest.fixture
def glowco(monkeypatch):
    """The made-up driver, registered for one test."""
    monkeypatch.setattr(
        registry.DRIVER_PLUGINS, "registered", dict(registry.DRIVER_PLUGINS.registered)
    )
    BUILT_FROM.clear()
    register_driver(
        DriverEntry("GlowCo", devices={"fm": DeviceBuilder(f"{__name__}:build_fm")})
    )


def _configuration(driver="GlowCo") -> dict:
    path = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")
    with open(path) as f:
        configuration = yaml.safe_load(f)
    for entry in configuration["hardware"]["devices"]:
        if entry["name"] == "fm":
            entry.update(SETTINGS)
            if driver is not None:
                entry["driver"] = driver
    return configuration


def test_the_driver_is_given_its_settings(glowco, tmp_path):
    path = tmp_path / "configuration.yaml"
    path.write_text(yaml.safe_dump(_configuration()))
    microscope, _ = utils.setup_session(config_path=str(path))
    try:
        assert microscope.fm is not None
        (entry,) = BUILT_FROM
        assert {key: entry.options[key] for key in SETTINGS} == SETTINGS
    finally:
        microscope.disconnect()


def test_the_settings_are_written_back():
    system = SystemSettings.from_dict(_configuration())
    again = SystemSettings.from_dict(system.to_dict())
    options = configured_device_entries(again)["fm"].options
    assert {key: options[key] for key in SETTINGS} == SETTINGS


def _ignored(configuration: dict) -> set:
    unknown = utils.unrecognised_configuration_keys(configuration)
    return {key.rsplit(".", 1)[-1] for key in unknown if ".fm." in key}


def test_the_settings_are_not_reported_as_ignored():
    assert _ignored(_configuration()) == set()


def test_with_no_driver_named_they_are_dropped_and_reported():
    configuration = _configuration(driver=None)
    assert "fm" not in SystemSettings.from_dict(configuration).device_entry_keys
    assert _ignored(configuration) == set(SETTINGS)
