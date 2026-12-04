"""The Parameters tab: the saved values, a save that changes only their
lines, and where the choices come from."""

import json
import subprocess

import pytest

from fibsem.gateway import configuration_parameters as parameters
from fibsem.gateway.device_servers import EntryRefused

CONFIG = """\
info:
    manufacturer: Demo
hardware:
    devices:
      - name: stage
        rotation_reference: 0           # the stage's reference
      - name: ion
        type: beam
        column_tilt: 52                 # degrees
        eucentric_height: 16.5e-3
calibration:
    shuttle_pre_tilt: 0
defaults:
    apply_on_connect: false             # set the columns at connect
    electron:
        voltage: 2000
        current: 50.0e-12               # the electron current
    imaging:
        beam_type: ELECTRON
        resolution: [1536, 1024]
        hfw: 150.0e-6
"""


@pytest.fixture
def sem(tmp_path):
    path = tmp_path / "sem.yaml"
    path.write_text(CONFIG)
    return path


def test_the_saved_values_are_read(sem):
    values = parameters.read(sem)
    assert values["electron.current"] == 50e-12
    assert values["ion.column_tilt"] == 52
    assert values["imaging.resolution"] == [1536, 1024]
    assert values["ion.voltage"] is None


def test_a_save_writes_only_what_changed_and_keeps_comments(sem):
    values = parameters.read(sem)
    values.update(
        {
            "electron.current": 1e-10,
            "ion.column_tilt": 54,
            "imaging.resolution": [3072, 2048],
            "apply_on_connect": True,
            "stage.shuttle_pre_tilt": 35.0,
        }
    )
    parameters.save(sem, values)
    lines = sem.read_text().splitlines()
    assert "        current: 1.0e-10                # the electron current" in lines
    assert "        column_tilt: 54                 # degrees" in lines
    assert "        resolution: [3072, 2048]" in lines
    assert (
        "    apply_on_connect: true              # set the columns at connect" in lines
    )
    assert "    shuttle_pre_tilt: 35.0" in lines
    assert parameters.read(sem)["electron.current"] == 1e-10
    changed = [a for a, b in zip(CONFIG.splitlines(), lines) if a != b]
    assert len(changed) == 5 and len(lines) == len(CONFIG.splitlines())


def test_a_missing_key_is_added_to_its_section(sem):
    parameters.save(sem, {"ion.voltage": None, "imaging.dwell_time": 1e-6})
    assert "        dwell_time: 1.0e-06" in sem.read_text().splitlines()
    assert parameters.read(sem)["imaging.dwell_time"] == 1e-6
    with pytest.raises(EntryRefused, match="defaults.ion"):
        parameters.save(sem, {"ion.voltage": 30000})


@pytest.mark.parametrize(
    "values, words",
    [
        ({"imaging.beam_type": "PROTON"}, "ELECTRON or ION"),
        ({"imaging.resolution": [1536]}, "two whole numbers"),
        ({"electron.current": "lots"}, "a number"),
        ({"apply_on_connect": "yes"}, "on or off"),
        ({"electron.detector_type": "ETD\nhardware: {}"}, "a name"),
        ({"hardware.devices": []}, "no parameter"),
    ],
)
def test_a_bad_value_is_refused_and_writes_nothing(sem, values, words):
    with pytest.raises(EntryRefused, match=words):
        parameters.save(sem, values)
    assert sem.read_text() == CONFIG


DESCRIBED = {
    "electron": {
        "voltage": {"choices": [2000, 5000], "limits": None},
        "resolution": {"choices": [[768, 512], [1536, 1024]], "limits": None},
        "hfw": {"choices": None, "limits": {"min": 1e-7, "max": 3e-3}},
    },
    "ion": {"current": {"choices": [1e-12, 2e-11], "limits": None}},
}


def test_choices_come_from_the_app_first_then_a_simulator_then_none(sem):
    app = parameters.choices(sem, True, lambda: DESCRIBED, simulate=pytest.fail)
    assert app["source"] == "app"
    assert app["fields"]["electron.voltage"]["choices"] == [2000, 5000]
    assert app["fields"]["imaging.hfw"]["limits"] == {"min": 1e-7, "max": 3e-3}
    assert app["fields"]["ion.current"]["choices"] == [1e-12, 2e-11]
    simulated = parameters.choices(
        sem, True, lambda: None, simulate=lambda p: DESCRIBED
    )
    assert simulated["source"] == "simulator"
    assert simulated["fields"]["imaging.resolution"]["choices"][1] == [1536, 1024]
    saved = parameters.choices(sem, False, lambda: None, simulate=pytest.fail)
    assert saved["source"] == "saved" and "electron.voltage" not in saved["fields"]


def test_the_simulator_is_asked_once_until_the_file_changes(sem):
    runs = []

    def run(command, **kwargs):
        runs.append(command)
        return subprocess.CompletedProcess(
            command, 0, "starting\n" + json.dumps(DESCRIBED), ""
        )

    assert parameters._simulated(sem, run=run) == DESCRIBED
    parameters._simulated(sem, run=run)
    assert len(runs) == 1 and runs[0][-1] == str(sem)


def test_a_simulator_that_wont_start_says_why(tmp_path):
    path = tmp_path / "other.yaml"
    path.write_text(CONFIG)

    def run(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 1, "", "Traceback\nValueError: no stage"
        )

    with pytest.raises(EntryRefused, match="no stage"):
        parameters._simulated(path, run=run)
