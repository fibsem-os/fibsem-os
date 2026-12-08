"""Configuration version 2: `hardware:` is a list of devices.

The list is an overlay on what a backend builds. An entry changes a device (switches it
off, names its driver, gives it keys) or adds one the backend cannot find for itself; a
device the file does not name is built as before. Version 1 files, with a block per
device, load unchanged, and are converted the first time anything saves them.
"""

import logging
import os

import pytest
import yaml

import fibsem.config as cfg
from fibsem import utils
from fibsem.codec.upgrades.configuration import upgrade
from fibsem.structures.system import (
    CONFIGURATION_VERSION,
    DEFAULT_STAGE_DEVICES,
    DeviceEntry,
    MicroscopeSettings,
    SystemSettings,
)

# The shipped files as they were in configuration version 1.
VERSION_1_FILES = os.path.join(
    os.path.dirname(__file__), "fixtures", "configuration_v1"
)
VERSION_1 = os.path.join(VERSION_1_FILES, "tfs-arctis-configuration.yaml")


def _version_1() -> dict:
    config = utils.load_yaml(VERSION_1)
    assert config["version"] == 1, "fixture no longer exercises a version 1 file"
    return config


def _names(config: dict) -> list:
    return [DeviceEntry.from_dict(d).name for d in config["hardware"]["devices"]]


# ---------------------------------------------------------------------------
# Version 1 and version 2 say the same thing
# ---------------------------------------------------------------------------


def test_the_writer_lists_the_devices():
    written = MicroscopeSettings.from_dict(upgrade(_version_1())).to_dict()

    assert written["version"] == CONFIGURATION_VERSION == 2
    assert list(written["hardware"]) == ["devices"]
    assert _names(written) == ["stage", "electron", "ion", "fm"]
    ion = utils.configuration_device(written, "ion")
    assert ion["type"] == "beam"
    assert ion["plasma_gas"] == "Xenon"
    assert "beam_type" not in ion, "the entry's name says which column"


def test_a_version_1_file_upgrades_to_the_list():
    upgraded = upgrade(_version_1())

    assert list(upgraded["hardware"]) == ["devices"]
    assert _names(upgraded) == ["stage", "electron", "ion"]
    assert upgraded["version"] == CONFIGURATION_VERSION


def test_the_written_list_reads_back_as_it_was_written():
    written = MicroscopeSettings.from_dict(upgrade(_version_1())).system.to_dict()

    assert SystemSettings.from_dict(written).to_dict() == written


def test_a_list_entry_wins_over_a_version_1_block_key_by_key():
    config = _version_1()
    config["hardware"]["devices"] = [{"name": "ion", "eucentric_height": 0.02}]

    ion = SystemSettings.from_dict(upgrade(config)).ion
    assert ion.eucentric_height == 0.02
    assert ion.plasma_gas == "Xenon"  # from the block, which the entry left alone


# ---------------------------------------------------------------------------
# What an entry may leave out
# ---------------------------------------------------------------------------


def test_the_name_defaults_to_the_type():
    assert DeviceEntry.from_dict({"type": "manipulator"}).name == "manipulator"


@pytest.mark.parametrize(
    "name, expected", [("ion", "beam"), ("fm", "fm"), ("manipulator", "manipulator")]
)
def test_the_type_follows_from_a_name_the_backend_builds(name, expected):
    assert DeviceEntry.from_dict({"name": name}).type == expected


def test_an_entry_naming_neither_is_an_error():
    with pytest.raises(ValueError, match="neither"):
        DeviceEntry.from_dict({"enabled": False})


def test_a_new_device_must_say_what_it_is():
    with pytest.raises(ValueError, match="type"):
        DeviceEntry.from_dict({"name": "knife"})


def test_a_beam_is_named_for_its_column():
    with pytest.raises(ValueError, match="electron"):
        DeviceEntry.from_dict({"type": "beam"})


def test_two_entries_with_one_name_are_an_error():
    """Two manipulators are two names; one name twice cannot be told apart."""
    config = {
        "hardware": {"devices": [{"type": "manipulator"}, {"name": "manipulator"}]}
    }
    with pytest.raises(ValueError, match="twice"):
        SystemSettings.from_dict(config)


def test_two_devices_of_one_type_are_two_names():
    config = {
        "hardware": {
            "devices": [
                {"type": "manipulator"},
                {
                    "name": "manipulator-w",
                    "type": "manipulator",
                    "remote": "10.0.0.3:9",
                },
            ]
        }
    }
    system = SystemSettings.from_dict(config)
    assert [e.name for e in system.other_devices] == ["manipulator", "manipulator-w"]
    assert system.other_devices[1].options == {"remote": "10.0.0.3:9"}


# ---------------------------------------------------------------------------
# The entries fill the records every reader uses
# ---------------------------------------------------------------------------


def test_a_switched_off_column_is_not_enabled():
    config = {"hardware": {"devices": [{"name": "ion", "enabled": False}]}}
    system = SystemSettings.from_dict(config)
    assert system.ion.enabled is False
    assert system.electron.enabled is True


def test_the_fm_entry_names_its_driver_and_its_keys_sit_beside_it():
    config = {"hardware": {"devices": [{"name": "fm", "remote": "10.0.0.2:8001"}]}}
    fm = SystemSettings.from_dict(config).fm
    assert (fm.driver, fm.remote) == (None, "10.0.0.2:8001")
    assert fm.enabled is None, "absent is the backend's default, not false"


def test_a_device_without_a_record_is_kept_and_written_back():
    entry = {"name": "manipulator", "type": "manipulator", "enabled": False}
    config = {"hardware": {"devices": [entry]}}

    written = SystemSettings.from_dict(config).to_dict()

    assert written["hardware"]["devices"][-1] == entry


def test_an_old_gis_entry_still_loads_and_is_written_back():
    """A file that listed a GIS before it was removed and rebuilt loads,
    and its entry is kept as it was."""
    entry = {"name": "gis", "type": "gis", "enabled": False}
    config = {"hardware": {"devices": [entry]}}

    system = SystemSettings.from_dict(config)

    assert [e.name for e in system.other_devices] == ["gis"]
    assert system.to_dict()["hardware"]["devices"][-1] == entry
    assert utils.unrecognised_configuration_keys(config) == []


def test_an_entry_of_no_known_type_is_ignored_with_a_warning(caplog):
    """An entry with no `type:` whose name is no device type, such as one for a
    device this version no longer has, is left out rather than failing the load."""
    config = {
        "hardware": {"devices": [{"name": "cryo_shield"}, {"name": "manipulator"}]}
    }

    with caplog.at_level(logging.WARNING):
        system = SystemSettings.from_dict(config)

    assert [e.name for e in system.other_devices] == ["manipulator"]
    assert "'cryo_shield' states no type" in caplog.text
    assert "It is ignored." in caplog.text


def test_an_old_gis_block_still_loads_and_is_reported_as_unread():
    config = _version_1()
    config["hardware"]["gis"] = {"enabled": True, "multichem": True}

    config = upgrade(config)
    assert SystemSettings.from_dict(config).other_devices == []
    assert "hardware.gis" in utils.unrecognised_configuration_keys(config)


def test_a_version_1_block_for_another_device_is_not_read():
    """Version 1 read four blocks under `hardware:`. A fifth was read by nothing, and
    must not start building a device now."""
    config = _version_1()
    config["hardware"]["manipulator"] = {"enabled": True}

    config = upgrade(config)
    assert SystemSettings.from_dict(config).other_devices == []
    assert "hardware.manipulator" in utils.unrecognised_configuration_keys(config)


# ---------------------------------------------------------------------------
# Unrecognised keys, in either shape
# ---------------------------------------------------------------------------


def test_a_typo_in_a_listed_device_is_reported_where_it_is():
    config = MicroscopeSettings.from_dict(upgrade(_version_1())).to_dict()
    utils.configuration_device(config, "stage")["nonsense"] = 1

    assert utils.unrecognised_configuration_keys(config) == [
        "hardware.devices.stage.nonsense"
    ]


def test_a_written_file_reports_nothing():
    config = MicroscopeSettings.from_dict(upgrade(_version_1())).to_dict()
    assert utils.unrecognised_configuration_keys(config) == []


def test_a_device_without_a_record_carries_its_drivers_keys_unpoliced():
    config = {
        "hardware": {"devices": [{"type": "manipulator", "driver": "x", "anything": 1}]}
    }
    assert utils.unrecognised_configuration_keys(config) == []


# ---------------------------------------------------------------------------
# Saving converts a version 1 file, once, and keeps the original
# ---------------------------------------------------------------------------


def _site_file(tmp_path):
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(_version_1(), sort_keys=False))
    return path


def test_saving_a_version_1_file_lists_its_devices(tmp_path):
    path = _site_file(tmp_path)
    before = MicroscopeSettings.from_dict(
        upgrade(utils.load_yaml(str(path)))
    ).system.to_dict()

    utils.write_configuration(path, {"defaults": {"ion": {"voltage": 16000}}})

    written = utils.load_yaml(str(path))
    assert written["version"] == CONFIGURATION_VERSION
    assert list(written["hardware"]) == ["devices"]
    # What the file said, as entries: it has no `fm:` block, so no FM entry.
    assert _names(written) == ["stage", "electron", "ion"]
    after = MicroscopeSettings.from_dict(written).system.to_dict()
    before["defaults"]["ion"]["voltage"] = 16000
    assert after == before
    assert utils.unrecognised_configuration_keys(written) == []


def test_the_version_1_file_is_kept_once(tmp_path):
    """Version 1 does not read the list; it would load every device's geometry as the
    defaults. The copy is what a site going back restores."""
    path = _site_file(tmp_path)
    original = path.read_text()

    utils.write_configuration(path, {"defaults": {"ion": {"voltage": 16000}}})
    utils.write_configuration(path, {"defaults": {"ion": {"voltage": 8000}}})

    assert utils.configuration_backup_path(path, before=2).read_text() == original
    assert not utils.configuration_backup_path(path).exists()


def test_a_version_2_file_is_not_copied(tmp_path):
    path = _site_file(tmp_path)
    utils.write_configuration(path, {})
    utils.configuration_backup_path(path, before=2).unlink()

    utils.write_configuration(path, {"defaults": {"ion": {"voltage": 8000}}})

    assert not utils.configuration_backup_path(path, before=2).exists()


def test_roles_are_kept_on_every_entry():
    """`roles:` binds one entry to another; nothing reads it yet, but a file stating it
    must not lose it on save, on the four with records as on any other."""
    config = {
        "hardware": {
            "devices": [
                {"name": "electron", "roles": {"scanner": "scan_generator"}},
                {"name": "scan_generator", "type": "scan_generator"},
            ]
        }
    }

    written = SystemSettings.from_dict(config).to_dict()

    assert utils.configuration_device(written, "electron")["roles"] == {
        "scanner": "scan_generator"
    }
    assert "roles" not in utils.configuration_device(written, "ion")
    assert utils.unrecognised_configuration_keys(written) == []


def test_a_beam_or_the_stage_keeps_its_driver_and_its_drivers_keys():
    """A beam on its own PC (`driver: remote`) keeps the driver and where it is on
    save, though the beam's record has no place for them."""
    remote = {"remote": "10.0.0.2:8765"}
    config = {
        "hardware": {
            "devices": [
                {"name": "electron", "required": True, **remote},
                {"name": "stage", "required": False},
            ]
        }
    }

    written = SystemSettings.from_dict(config).to_dict()

    electron = utils.configuration_device(written, "electron")
    assert {key: electron[key] for key in remote} == remote
    assert electron["required"] is True
    assert utils.configuration_device(written, "stage")["required"] is False
    assert "driver" not in utils.configuration_device(written, "ion")
    assert utils.unrecognised_configuration_keys(written) == []
    assert SystemSettings.from_dict(written).to_dict() == written


def test_a_key_on_a_beam_without_a_driver_is_still_reported():
    config = {"hardware": {"devices": [{"name": "electron", "address": "10.0.0.2"}]}}

    written = SystemSettings.from_dict(config).to_dict()

    assert "address" not in utils.configuration_device(written, "electron")
    assert utils.unrecognised_configuration_keys(config) == [
        "hardware.devices.electron.address"
    ]


# ---------------------------------------------------------------------------
# Where the stage travels for a device is on that device's entry
# ---------------------------------------------------------------------------

OFFSET_FM = os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-iflm-configuration.yaml")


def _offset_fm_entry(**keys) -> dict:
    """An FM 50 mm from the beams, stating what an offset FM must."""
    entry = {
        "name": "fm",
        "offset": {"x": 0.05},
        "range": {"x": 0.01},
        "orientations": ["FIB"],
        "objective_blocked_axes": ["t"],
    }
    return {"hardware": {"devices": [dict(entry, **keys)]}}


def test_a_device_s_origin_is_refused_naming_offset():
    old = {"hardware": {"devices": [{"name": "fm", "origin": {"x": 0.05}}]}}
    with pytest.raises(ValueError, match="states origin, which is no longer read"):
        SystemSettings.from_dict(old)


def test_driver_remote_is_refused_naming_the_remote_key():
    old = {"hardware": {"devices": [{"name": "fm", "driver": "remote"}]}}
    with pytest.raises(ValueError, match="remote: <address>:<port>"):
        SystemSettings.from_dict(old)


def test_a_version_1_stage_devices_block_is_not_read_and_is_reported():
    """Version 1 placed the devices under `stage.devices`. It was never in a release,
    so it is not upgraded: the FM keeps the default position, and the keys are
    reported rather than silently dropped."""
    config = upgrade(
        {
            "version": 1,
            "hardware": {
                "stage": {
                    "device_range": {"x": 20.0e-3},
                    "devices": {"FM": {"origin": {"x": 48.8e-3}}},
                }
            },
        }
    )

    system = SystemSettings.from_dict(config)
    assert system.stage.devices == DEFAULT_STAGE_DEVICES
    assert utils.unrecognised_configuration_keys(config) == [
        "hardware.devices.stage.device_range",
        "hardware.devices.stage.devices",
    ]


def test_the_positions_read_back_as_they_were_written():
    system = MicroscopeSettings.from_dict(upgrade(utils.load_yaml(OFFSET_FM))).system
    restored = SystemSettings.from_dict(system.to_dict())

    assert restored.stage.devices == system.stage.devices


def test_a_device_that_states_no_range_has_1_mm_on_each_axis_its_origin_sets():
    config = {"hardware": {"devices": [{"name": "fm", "offset": {"x": 0.5e-3}}]}}
    fm = SystemSettings.from_dict(config).stage.devices["FM"]

    assert (fm.range.x, fm.range.y, fm.range.z) == (1.0e-3, None, None)


@pytest.mark.parametrize("missing", ["range", "orientations", "objective_blocked_axes"])
def test_an_offset_fm_states_what_it_must(missing):
    config = _offset_fm_entry()
    del config["hardware"]["devices"][0][missing]
    with pytest.raises(
        ValueError, match=f"offset from the beams but states no {missing}"
    ):
        SystemSettings.from_dict(config)


def test_the_beams_have_no_range():
    assert SystemSettings.from_dict({}).stage.devices["FIBSEM"].range is None


def test_a_device_that_states_no_orientations_gets_its_types():
    config = {"hardware": {"devices": [{"name": "fm", "offset": {"x": 0.5e-3}}]}}
    fm = SystemSettings.from_dict(config).stage.devices["FM"]
    assert fm.available_orientations == ["FM"]


def test_an_empty_orientation_list_is_an_error():
    with pytest.raises(ValueError, match="empty"):
        SystemSettings.from_dict(_offset_fm_entry(orientations=[]))


# ---------------------------------------------------------------------------
# How the FM camera is mounted
# ---------------------------------------------------------------------------


def test_the_fm_entry_states_how_its_camera_is_mounted():
    from fibsem.structures.system import CameraImageTransform

    config = {"hardware": {"devices": [{"name": "fm", "mount_transform": "flip-x"}]}}

    system = SystemSettings.from_dict(config)

    assert system.fm.mount_transform is CameraImageTransform.FLIP_X
    fm = utils.configuration_device(system.to_dict(), "fm")
    assert fm["mount_transform"] == "flip-x"
    assert utils.unrecognised_configuration_keys(config) == []


def test_an_fm_entry_that_does_not_say_is_mounted_straight_and_saved_unchanged():
    from fibsem.structures.system import CameraImageTransform

    system = MicroscopeSettings.from_dict(upgrade(_version_1())).system

    assert system.fm.mount_transform is CameraImageTransform.NONE
    assert "mount_transform" not in utils.configuration_device(system.to_dict(), "fm")


def test_an_unknown_mount_says_where_it_is_and_what_it_could_be():
    config = {"hardware": {"devices": [{"name": "fm", "mount_transform": "rotate"}]}}

    with pytest.raises(ValueError, match="fm.*none, flip-x, flip-y, flip-xy"):
        SystemSettings.from_dict(config)


def test_the_demo_microscope_hands_the_fm_entry_to_its_fm(tmp_path):
    """The configuration's fm entry reaches the FM's devices as the binder's config,
    so the images come out the way round the mount says."""
    from fibsem.structures.system import CameraImageTransform

    config = utils.load_yaml(
        os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")
    )
    config = upgrade(config)
    utils.configuration_device(config, "fm", create=True)["mount_transform"] = "flip-xy"
    path = tmp_path / "microscope-configuration.yaml"
    path.write_text(yaml.safe_dump(config))

    microscope, _ = utils.setup_session(config_path=str(path))

    assert microscope.fm.devices["camera"].mount_transform.get_value() == "flip-xy"
    assert microscope.fm.mount_transform is CameraImageTransform.FLIP_XY


def test_remote_is_kept_on_save_with_or_without_a_driver():
    config = {
        "hardware": {
            "devices": [
                {"name": "electron", "remote": "10.0.0.2:8765"},
                {"name": "stage", "driver": "Demo", "remote": "10.0.0.2:8765"},
                {"name": "fm", "driver": "Odemis", "remote": "10.0.0.3:8765"},
            ]
        }
    }

    written = SystemSettings.from_dict(config).to_dict()

    for name in ("electron", "stage"):
        assert utils.configuration_device(written, name)["remote"] == "10.0.0.2:8765"
    fm = utils.configuration_device(written, "fm")
    assert (fm["driver"], fm["remote"]) == ("Odemis", "10.0.0.3:8765")
    assert "remote" not in utils.configuration_device(written, "ion")
    assert utils.unrecognised_configuration_keys(written) == []
    assert SystemSettings.from_dict(written).to_dict() == written


def test_the_fm_s_tunnel_is_kept_on_save():
    """The gateway opens its SSH tunnel to a remote FM's PC from the entry's
    `tunnel:`; a full save must write it back, and loading it reports nothing."""
    fm_entry = {
        "name": "fm",
        "driver": "Odemis",
        "remote": "127.0.0.1:8765",
        "tunnel": "user@meteor-pc",
    }
    config = {"hardware": {"devices": [fm_entry]}}

    assert utils.unrecognised_configuration_keys(config) == []
    written = SystemSettings.from_dict(config).to_dict()

    assert utils.configuration_device(written, "fm")["tunnel"] == "user@meteor-pc"
    assert SystemSettings.from_dict(written).to_dict() == written
    no_tunnel = SystemSettings.from_dict({}).to_dict()
    assert "tunnel" not in utils.configuration_device(no_tunnel, "fm")
