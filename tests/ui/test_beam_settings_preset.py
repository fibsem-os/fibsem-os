"""SEM preset hiding and worker-thread preset activation (Tescan).

Two facts from the 2026-08 simulator session drive these tests. The simulator's SEM
*enumerates* presets, so the old count-based gate showed the combo -- but activating
one raises ``PresetNotFound``: enumerability is not settability, and the hardware
session had already established SEM presets cannot be set. And ``_on_preset_changed``
ran ``set_preset`` synchronously in the Qt slot, so that raise propagated out of a
slot (an abort, per the fail-fast policy) instead of surfacing as a toast.

The widget is the real ``FibsemBeamSettingsWidget``; only the microscope is faked.
"""

from __future__ import annotations

import threading

import pytest

pytest.importorskip(
    "qtpy.QtWidgets"
)  # CI installs .[test] only; the UI extra is deliberate

from qtpy.QtCore import QEventLoop, QTimer
from qtpy.QtWidgets import QApplication

from fibsem.devices.beam import Beam
from fibsem.devices.core import ParameterMetadata
from fibsem.structures.settings import BeamType
from fibsem.ui.widgets.beam_settings_widget import FibsemBeamSettingsWidget
from tests.waiting import qt_wait_for

_app = QApplication.instance() or QApplication([])


def _pump(ms: int = 50) -> None:
    """Let queued cross-thread signals deliver."""
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


class FakeParameter:
    settable = True

    def __init__(self, name, choices=None, read=None, write=None):
        self.spec = getattr(Beam, name)
        self.choices = choices
        self.metadata = ParameterMetadata(choices=choices)
        self._read = read
        self._write = write

    def get_value(self):
        return self._read()

    def set_value(self, value):
        self._write(value)
        return value

    value = property(get_value, set_value)


class FakeBeam:
    def __init__(self, parameters):
        self.parameters = {
            name: FakeParameter(name, *spec) for name, spec in parameters.items()
        }

    def __getattr__(self, name):
        try:
            return self.__dict__["parameters"][name]
        except KeyError:
            raise AttributeError(name) from None


class FakeTescan:
    """The slice of the microscope the beam-settings widget touches, Tescan-flavoured:
    the FIB's device has a preset, the SEM's has none (its presets cannot be set)."""

    manufacturer = "Tescan"

    def __init__(self, presets, current_preset, fail_activation=False):
        current = ([1e-9], lambda: 1e-9)
        voltage = (None, lambda: 30000.0)
        self.beams = {
            BeamType.ELECTRON: FakeBeam(
                {"current": current, "voltage": voltage, "working_distance": (None,)}
            ),
            BeamType.ION: FakeBeam(
                {
                    "current": current,
                    "voltage": voltage,
                    "preset": (list(presets), self._preset, self._activate),
                }
            ),
        }
        self.presets = presets
        self.current_preset = current_preset
        self.fail_activation = fail_activation
        self.activated = []
        self.activation_threads = []

    def _preset(self):
        return self.current_preset

    def _activate(self, preset):
        self.activation_threads.append(threading.current_thread())
        if self.fail_activation:
            raise RuntimeError("PresetNotFound (5)")
        self.activated.append(preset)
        self.current_preset = preset

    def record_event(self, kind, payload):
        pass


def make_widget(beam_type, presets, current_preset="A", fail_activation=False):
    microscope = FakeTescan(presets, current_preset, fail_activation)
    widget = FibsemBeamSettingsWidget(microscope=microscope, beam_type=beam_type)
    widget.populate_beam_combos()
    return widget, microscope


# ---------------------------------------------------------------------------
# visibility: the SEM never shows the preset control
# ---------------------------------------------------------------------------


def test_sem_preset_hidden_even_when_presets_enumerate():
    """The simulator case: SEM Enum() returns presets, the control must still hide."""
    widget, _ = make_widget(BeamType.ELECTRON, presets=["A", "B"])
    assert widget.preset_combo.isHidden()
    assert widget.preset_label.isHidden()


def test_fib_preset_visible_with_presets():
    widget, _ = make_widget(BeamType.ION, presets=["A", "B"])
    assert not widget.preset_combo.isHidden()


def test_fib_preset_hidden_without_presets():
    widget, _ = make_widget(BeamType.ION, presets=[])
    assert widget.preset_combo.isHidden()


# ---------------------------------------------------------------------------
# activation: off the GUI thread, failure toasts and reverts
# ---------------------------------------------------------------------------


def test_preset_activation_runs_off_the_gui_thread(toasts):
    widget, microscope = make_widget(
        BeamType.ION, presets=["A", "B"], current_preset="A"
    )
    applied = []
    widget.settings_changed.connect(lambda s: applied.append(s))

    widget.preset_combo.setCurrentIndex(widget.preset_combo.findData("B"))

    assert qt_wait_for(lambda: microscope.activated == ["B"] and applied)
    assert microscope.activation_threads[0] is not threading.main_thread()
    # Waited for, not read: the combo is re-enabled by the worker's `finished`,
    # which arrives after the `returned` that applied the preset. Reading it
    # the instant `settings_changed` fires is a race a slow runner loses.
    assert qt_wait_for(widget.preset_combo.isEnabled)
    assert toasts == []


def test_preset_failure_toasts_and_reverts(toasts):
    widget, microscope = make_widget(
        BeamType.ION, presets=["A", "B"], current_preset="A", fail_activation=True
    )
    changed = []
    widget.settings_changed.connect(lambda s: changed.append(s))

    widget.preset_combo.setCurrentIndex(widget.preset_combo.findData("B"))

    assert qt_wait_for(lambda: bool(toasts))
    msg, level = toasts[0]
    assert "B" in msg and "PresetNotFound" in msg
    assert level == "error"
    # reverted to the preset the microscope still reports, control usable again,
    # and no settings_changed for a preset that never applied
    assert qt_wait_for(lambda: widget.preset_combo.currentData() == "A")
    # `finished` follows `errored` the same way it follows `returned`
    assert qt_wait_for(widget.preset_combo.isEnabled)
    assert changed == []


def test_preset_failure_with_no_prior_preset_clears_selection(toasts):
    widget, microscope = make_widget(
        BeamType.ION, presets=["A", "B"], current_preset=None, fail_activation=True
    )

    widget.preset_combo.setCurrentIndex(widget.preset_combo.findData("B"))

    assert qt_wait_for(lambda: bool(toasts))
    assert qt_wait_for(lambda: widget.preset_combo.currentIndex() == -1)
