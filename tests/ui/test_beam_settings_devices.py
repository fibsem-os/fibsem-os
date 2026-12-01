"""The beam-settings and milling-stage widgets read the beam device's parameters.

A control is hidden when the beam has no such parameter, shown read-only when the beam
reports it not settable, and a read-only combo lists only the value the beam reads. A
beam the microscope has not got shows none of them. Tescan runs over the fake SDK
(``tests/fixtures/tescan_sdk.py``), connected with and without its beam devices.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip(
    "qtpy.QtWidgets"
)  # CI installs .[test] only; the UI extra is deliberate

from qtpy.QtWidgets import QApplication

import fibsem.config as cfg
from fibsem import utils
from fibsem.devices.core import ParameterMetadata
from fibsem.drivers.tescan.microscope import TescanMicroscope
from fibsem.structures.settings import BeamType
from fibsem.ui.utils import beam_choices
from fibsem.ui.widgets.beam_settings_widget import FibsemBeamSettingsWidget
from fibsem.ui.widgets.milling_stages_widget import FibsemMillingStagesWidget
from tests.fixtures.tescan_sdk import connect

_app = QApplication.instance() or QApplication([])

E, I = BeamType.ELECTRON, BeamType.ION

CONTROLS = {
    "current": "beam_current_combo",
    "voltage": "beam_voltage_combo",
    "stigmation": "stigmation_row",
    "preset": "preset_combo",
    "working_distance": "working_distance_spinbox",
}


def _tescan(monkeypatch, devices=True):
    system = utils.load_microscope_configuration(
        os.path.join(cfg.SHIPPED_CONFIG_PATH, "tescan-configuration.yaml")
    ).system
    if not devices:
        monkeypatch.setattr(TescanMicroscope, "_build_beams", lambda self: None)
    microscope, _ = connect(monkeypatch, system)
    assert bool(microscope.beams) is devices
    return microscope


def _demo():
    microscope, _ = utils.setup_session(manufacturer="Demo", setup_logging=False)
    return microscope


def _widget(microscope, beam_type, advanced=True):
    widget = FibsemBeamSettingsWidget(microscope=microscope, beam_type=beam_type)
    widget.populate_beam_combos()
    widget.set_advanced_visible(advanced)
    return widget


def _state(widget):
    """Each control: hidden, read-only or settable."""
    state = {}
    for name, attr in CONTROLS.items():
        control = getattr(widget, attr)
        if control.isHidden():
            state[name] = "hidden"
        else:
            state[name] = "settable" if control.isEnabled() else "read-only"
    return state


@pytest.mark.parametrize("beam_type", [E, I])
def test_demo_shows_every_control_but_preset(beam_type):
    assert _state(_widget(_demo(), beam_type)) == {
        "current": "settable",
        "voltage": "settable",
        "stigmation": "settable",
        "preset": "hidden",
        "working_distance": "settable",
    }


def test_tescan_electron_reads_its_beam(monkeypatch):
    # The SEM enumerates presets on the simulator, but has no preset parameter.
    assert _state(_widget(_tescan(monkeypatch), E)) == {
        "current": "read-only",
        "voltage": "settable",
        "stigmation": "read-only",
        "preset": "hidden",
        "working_distance": "settable",
    }


def test_tescan_ion_reads_its_beam(monkeypatch):
    assert _state(_widget(_tescan(monkeypatch), I)) == {
        "current": "read-only",
        "voltage": "read-only",
        "stigmation": "read-only",
        "preset": "settable",
        "working_distance": "hidden",
    }


def test_a_read_only_combo_lists_only_the_value_read(monkeypatch):
    microscope = _tescan(monkeypatch)
    widget = _widget(microscope, I)
    combo = widget.beam_current_combo
    assert combo.count() == 1
    assert combo.currentData() == microscope.beams[I].current.value


def test_advanced_controls_hide_outside_advanced_mode(monkeypatch):
    state = _state(_widget(_tescan(monkeypatch), E, advanced=False))
    assert state["voltage"] == "hidden"
    assert state["stigmation"] == "hidden"
    assert state["current"] == "read-only"


@pytest.mark.parametrize("beam_type", [E, I])
def test_a_beam_without_a_device_shows_no_controls(monkeypatch, beam_type):
    # A disabled column (a single-beam system) has no device: nothing to set.
    assert _state(_widget(_tescan(monkeypatch, devices=False), beam_type)) == {
        "current": "hidden",
        "voltage": "hidden",
        "stigmation": "hidden",
        "preset": "hidden",
        "working_distance": "hidden",
    }


def test_a_demo_with_its_ion_column_off_builds_the_ion_controls_hidden():
    # The image settings panel builds both beams' widgets, so the missing one must
    # populate without a current or voltage to read.
    from copy import deepcopy

    from fibsem.drivers.demo.microscope import DemoMicroscope

    system = deepcopy(_demo().system)
    system.ion.enabled = False
    assert set(_state(_widget(DemoMicroscope(system), I)).values()) == {"hidden"}


@pytest.mark.parametrize(
    "make, show_preset",
    [
        (lambda mp: _demo(), False),
        (lambda mp: _tescan(mp), True),
        # no beams, so no milling service and nothing to mill with: the stage list
        # no longer guesses a preset column from the manufacturer
        (lambda mp: _tescan(mp, devices=False), False),
    ],
    ids=["demo", "tescan", "tescan-without-beam-devices"],
)
def test_milling_stages_show_preset_when_the_ion_beam_has_presets(
    monkeypatch, make, show_preset
):
    widget = FibsemMillingStagesWidget(microscope=make(monkeypatch), stages=[])
    assert widget._list._show_preset is show_preset


def test_the_current_choices_follow_a_voltage_change():
    """An instrument offers different currents at another voltage (AutoScript's ion
    column does), so changing the voltage lists the currents read again."""
    microscope = _demo()
    beam = microscope.beams[I]
    voltages = beam_choices(microscope, "voltage", I)
    assert len(voltages) >= 2
    currents = {
        v: [1e-12 * (i + 1) * v / 1e3, 2e-12 * (i + 1)] for i, v in enumerate(voltages)
    }
    beam.current._metadata_source = lambda: ParameterMetadata(
        choices=currents[beam.voltage.cached]
    )
    widget = _widget(microscope, I)

    target = next(v for v in voltages if v != beam.voltage.cached)
    widget.beam_voltage_combo.setCurrentIndex(
        widget.beam_voltage_combo.findData(target)
    )

    combo = widget.beam_current_combo
    assert [combo.itemData(i) for i in range(combo.count())] == currents[target]


def test_a_change_at_a_control_is_the_operator_s_act_on_the_record():
    from fibsem.acting import OPERATOR, current_actor
    from fibsem.workflows.actions import ACTION

    microscope = _demo()
    widget = _widget(microscope, I)
    recorded = []

    def record(kind, payload):
        recorded.append((kind, payload, current_actor()))

    microscope.session.record_signal.connect(record)
    try:
        widget.hfw_spinbox.setValue(widget.hfw_spinbox.value() * 2)
    finally:
        microscope.session.record_signal.disconnect(record)

    ((kind, payload, actor),) = [r for r in recorded if r[0] == ACTION]
    assert actor == OPERATOR
    assert payload["what"] == "Set the ION field width"
    assert payload["setting"] == "hfw" and payload["via"] == "Beam settings"
    assert payload["value"] == pytest.approx(microscope.beams[I].hfw.value)


def test_a_preset_picked_in_the_stage_list_goes_into_the_driver_block(monkeypatch):
    from fibsem.milling.base import FibsemMillingStage
    from fibsem.ui.widgets.milling_stage_list_widget import MillingStageRowWidget

    microscope = _tescan(monkeypatch)
    widget = FibsemMillingStagesWidget(microscope=microscope, stages=[])
    presets = widget._list._preset_values
    assert len(presets) >= 2
    stage = FibsemMillingStage()
    row = MillingStageRowWidget(
        stage,
        index=0,
        pattern_names=[],
        strategy_names=[],
        preset_values=presets,
        preset_setting=widget._list._preset_setting,
    )
    picked = next(p for p in presets if p != row.preset_combo.value())
    row.preset_combo.set_value(picked)
    assert stage.milling.driver["Tescan"].preset == picked
    assert stage.milling.to_dict()["driver"] == {"Tescan": {"preset": picked}}
