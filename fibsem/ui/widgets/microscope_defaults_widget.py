"""The beam defaults a session starts from, read from the instrument and edited here.

`defaults:` in the microscope configuration holds what the columns start at -- voltage,
current, field of view, resolution, dwell time, detector -- and what the acquire tab
opens with (`defaults.imaging`). Nobody wants to type those
into a file, and somebody who does will type what they believe the instrument is doing.
So the panel reads them off the instrument ("it is set up how I like it, remember
this"), lets them be adjusted, and writes them into the configuration file the session
was started from -- that section and nothing else.

Nothing here touches the column. Apply, beside this panel, is what pushes the
defaults to the instrument; this panel only decides what they are. It is the Defaults
tab of the Microscope Configuration window, whose Save writes it.
"""

import logging
import math
from typing import Callable, Optional, Tuple

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from fibsem import utils
from fibsem.constants import METRE_TO_MICRON
from fibsem.devices.beam import STANDARD_RESOLUTIONS, Beam
from fibsem.microscope import FibsemMicroscope
from fibsem.structures.settings import BeamType, ImageSettings, Resolution
from fibsem.structures.system import BeamSystemSettings
from fibsem.theme.tokens import TEXT_COLOR
from fibsem.ui import notification_service
from fibsem.ui.icon import ICON_READ_FROM_ACQUIRE_TAB, ICON_READ_FROM_MICROSCOPE
from fibsem.ui.utils import beam_choices, beam_spec
from fibsem.ui.widgets.custom_widgets import (
    IconToolButton,
    TitledPanel,
    ValueComboBox,
    ValueSpinBox,
)
from fibsem.ui.widgets.form_builder import configure_spinbox, parameter_spec

logger = logging.getLogger(__name__)

# How the field of view and dwell time are shown: as the Image tab shows them, from
# ImageSettings' field metadata, which takes the beam's display hint and limits.
_IMAGE = ImageSettings.params

# A choice only the microscope can offer, shown without it: the file's value as plain
# text, not a greyed-out box.
_FIXED_VALUE_STYLE = (
    f"QComboBox:disabled {{ background: transparent; border: none; color: {TEXT_COLOR};"
    " padding-left: 0px; }"
    "QComboBox::drop-down:disabled { width: 0px; border: none; }"
    "QComboBox::down-arrow:disabled { image: none; }"
)


def _beam_box(name: str) -> ValueSpinBox:
    """A box for an imaging value, in the range every beam declares until a beam's
    own is applied (``_apply_beam_limits``)."""
    spinbox = ValueSpinBox()
    configure_spinbox(spinbox, beam_spec(_IMAGE[name]))
    return spinbox


def _apply_beam_limits(
    microscope: FibsemMicroscope,
    beam: BeamType,
    hfw: ValueSpinBox,
    dwell_time: ValueSpinBox,
) -> None:
    """Bound the field of view and dwell time to what ``beam`` reports."""
    for name, spinbox in (("hfw", hfw), ("dwell_time", dwell_time)):
        configure_spinbox(spinbox, beam_spec(_IMAGE[name], microscope, beam))


def _micro(value: float) -> float:
    """A µm or µs spin box value in metres or seconds, without the float noise the
    conversion leaves (100 µm is 1e-4, not 9.999999999999999e-05), so the file reads
    back what was typed."""
    return float(f"{value * 1e-6:.9g}")


def _format_voltage(v) -> str:
    return f"{float(v) / 1e3:.2f} kV"


def _format_current(a) -> str:
    a = float(a)
    if a >= 1e-9:
        return f"{a * 1e9:.2f} nA"
    return f"{a * 1e12:.1f} pA"


# Resolutions travel through the combo box as "WxH" strings: a tuple does not survive
# the QVariant round trip `findData` uses to select an item, so `set_value` fell
# back to its closest-numeric rule, which cannot compare tuples and picked index 0.
def _resolution_key(r) -> str:
    return str(Resolution(int(r[0]), int(r[1])))


def _resolution_from_key(key: str) -> Tuple[int, int]:
    return tuple(Resolution.parse(key))


def _format_resolution(key: str) -> str:
    return key.replace("x", " x ")


class BeamDefaultsForm(QWidget):
    """One column's defaults: what `defaults.electron` / `defaults.ion` carries."""

    def __init__(self, beam_type: BeamType, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.beam_type = beam_type
        # A column set by preset (the Tescan ion column) shows its preset in place
        # of a voltage and a current, which that API will not set directly.
        self.uses_presets = False

        self.preset = ValueComboBox()
        self.voltage = ValueComboBox(format_fn=_format_voltage)
        self.current = ValueComboBox(format_fn=_format_current)
        self.hfw = _beam_box("hfw")
        self.resolution = ValueComboBox(format_fn=_format_resolution)
        self.dwell_time = _beam_box("dwell_time")
        self.detector_type = ValueComboBox()
        self.detector_mode = ValueComboBox()
        # A standing choice some sites make -- a FIB run at 180 degrees -- and Apply
        # sets it like the rest, so it is a default rather than alignment state.
        self.scan_rotation = ValueSpinBox()
        configure_spinbox(self.scan_rotation, parameter_spec(Beam.scan_rotation))

        self._rows = [
            ("Preset", self.preset),
            ("Voltage", self.voltage),
            ("Current", self.current),
            ("Field of view", self.hfw),
            ("Resolution", self.resolution),
            ("Dwell time", self.dwell_time),
            ("Detector", self.detector_type),
            ("Mode", self.detector_mode),
            ("Scan rotation", self.scan_rotation),
        ]
        # A grid, not a form: a form keeps the spacing of a hidden row, which left
        # a gap under the preset and the columns' rows out of line.
        grid = QGridLayout()
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setColumnStretch(1, 1)
        self._labels = {}
        for row, (label, field) in enumerate(self._rows):
            self._labels[field] = QLabel(label)
            grid.addWidget(self._labels[field], row, 0)
            grid.addWidget(field, row, 1)
        self.setLayout(grid)
        self._show_rows_for_presets(False)

    def _show_rows_for_presets(self, uses_presets: bool) -> None:
        self.uses_presets = uses_presets
        for field, shown in (
            (self.preset, uses_presets),
            (self.voltage, not uses_presets),
            (self.current, not uses_presets),
        ):
            field.setVisible(shown)
            self._labels[field].setVisible(shown)

    def populate_choices(self, microscope: FibsemMicroscope) -> None:
        """The values this instrument can be set to, with the current one kept."""
        beam = self.beam_type

        def available(key: str) -> list:
            return beam_choices(microscope, key, beam)

        record = getattr(microscope.system, beam.name.lower())
        for combo in (
            self.preset,
            self.voltage,
            self.current,
            self.detector_type,
            self.detector_mode,
        ):
            combo.setEnabled(True)
            combo.setToolTip("")
            combo.setStyleSheet("")
        self._show_rows_for_presets(bool(microscope.beam_uses_presets(beam)))
        if self.uses_presets:
            self._set_choices(self.preset, available("preset"), record.beam.preset)
        self._set_choices(self.voltage, available("voltage"), record.beam.voltage)
        self._set_choices(self.current, available("current"), record.beam.beam_current)
        self._set_choices(
            self.resolution,
            [
                _resolution_key(r)
                for r in available("resolution") or STANDARD_RESOLUTIONS
            ],
            _resolution_key(record.beam.resolution) if record.beam.resolution else None,
        )
        self._set_choices(
            self.detector_type, available("detector_type"), record.detector.type
        )
        self._set_choices(
            self.detector_mode, available("detector_mode"), record.detector.mode
        )
        _apply_beam_limits(microscope, beam, self.hfw, self.dwell_time)

    def populate_from_file(self, record: BeamSystemSettings) -> None:
        """Without the instrument: the file's values. What the column offers (its
        voltages, currents, presets, detectors) is the instrument's to say, so those
        hold the file's value and stay as they are; the rest are editable."""
        beam = record.beam
        self._show_rows_for_presets(beam.preset is not None and beam.voltage is None)
        offline = "What this column offers is read from the microscope when connected."
        for combo, value in (
            (self.preset, beam.preset),
            (self.voltage, beam.voltage),
            (self.current, beam.beam_current),
            (self.detector_type, record.detector.type),
            (self.detector_mode, record.detector.mode),
        ):
            self._set_choices(combo, [], value)
            combo.setEnabled(False)
            combo.setToolTip(offline)
            combo.setStyleSheet(_FIXED_VALUE_STYLE)
        self._set_choices(
            self.resolution,
            [_resolution_key(r) for r in STANDARD_RESOLUTIONS],
            _resolution_key(beam.resolution) if beam.resolution else None,
        )
        for name, spinbox in (("hfw", self.hfw), ("dwell_time", self.dwell_time)):
            configure_spinbox(spinbox, beam_spec(_IMAGE[name]))

    @staticmethod
    def _set_choices(combo: ValueComboBox, choices: list, current) -> None:
        items = list(choices)
        if current is not None and current not in items:
            items.append(current)
        combo.set_values(items, value=current)

    def show_settings(self, record: BeamSystemSettings) -> None:
        beam, detector = record.beam, record.detector
        if self.uses_presets and beam.preset is not None:
            if self.preset.findData(beam.preset) == -1:
                self.preset.add_value(beam.preset)  # a file's value is never snapped
            self.preset.set_value(beam.preset)
        if beam.voltage is not None:
            self.voltage.set_value(beam.voltage)
        if beam.beam_current is not None:
            self.current.set_value(beam.beam_current)
        if beam.hfw is not None:
            self.hfw.setValue(beam.hfw * METRE_TO_MICRON)
        if beam.resolution is not None:
            self.resolution.set_value(_resolution_key(beam.resolution))
        if beam.dwell_time is not None:
            self.dwell_time.setValue(beam.dwell_time * 1e6)
        if detector.type is not None:
            self.detector_type.set_value(detector.type)
        if detector.mode is not None:
            self.detector_mode.set_value(detector.mode)
        if beam.scan_rotation is not None:
            self.scan_rotation.setValue(math.degrees(beam.scan_rotation) % 360)

    def defaults_to_dict(self) -> dict:
        """The form's values, in the file's spelling: eight, or for a column set by
        preset its preset in place of the voltage and current (the file keeps
        whatever those were)."""
        key = self.resolution.value()
        if self.uses_presets:
            head = {"preset": self.preset.value()}
        else:
            head = {"voltage": self.voltage.value(), "current": self.current.value()}
        return {
            **head,
            "hfw": _micro(self.hfw.value()),
            "resolution": list(_resolution_from_key(key)) if key else None,
            "dwell_time": _micro(self.dwell_time.value()),
            "detector_type": self.detector_type.value(),
            "detector_mode": self.detector_mode.value(),
            "scan_rotation": math.radians(self.scan_rotation.value()),
        }

    def write_into(self, record: BeamSystemSettings) -> None:
        """Copy the form into the record. Only the defaults; nothing about the column."""
        if self.uses_presets:
            record.beam.preset = self.preset.value()
        else:
            record.beam.voltage = self.voltage.value()
            record.beam.beam_current = self.current.value()
        record.beam.hfw = _micro(self.hfw.value())
        key = self.resolution.value()
        record.beam.resolution = _resolution_from_key(key) if key else None
        record.beam.dwell_time = _micro(self.dwell_time.value())
        record.detector.type = self.detector_type.value()
        record.detector.mode = self.detector_mode.value()
        record.beam.scan_rotation = math.radians(self.scan_rotation.value())


class ImagingDefaultsForm(QWidget):
    """What the acquire tab opens with: `defaults.imaging`."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.beam_type = ValueComboBox(format_fn=lambda name: str(name).title())
        self.beam_type.set_values([BeamType.ELECTRON.name, BeamType.ION.name])
        self.hfw = _beam_box("hfw")
        self.resolution = ValueComboBox(format_fn=_format_resolution)
        self.resolution.set_values([_resolution_key(r) for r in STANDARD_RESOLUTIONS])
        self.dwell_time = _beam_box("dwell_time")
        self.autocontrast = QCheckBox()

        form = QFormLayout()
        form.addRow("Beam", self.beam_type)
        form.addRow("Field of view", self.hfw)
        form.addRow("Resolution", self.resolution)
        form.addRow("Dwell time", self.dwell_time)
        form.addRow("Autocontrast", self.autocontrast)
        form.setContentsMargins(6, 6, 6, 6)
        self.setLayout(form)

    def populate_choices(self, microscope: FibsemMicroscope) -> None:
        """The resolutions the instrument's imaging beam lists, the electron beam's
        where there is one; the standard ones for a beam that lists none."""
        listed = beam_choices(microscope, "resolution", BeamType.ELECTRON) or (
            beam_choices(microscope, "resolution", BeamType.ION)
        )
        self.resolution.set_values(
            [_resolution_key(r) for r in listed or STANDARD_RESOLUTIONS]
        )

    def show_settings(self, settings: ImageSettings) -> None:
        self.beam_type.set_value(settings.beam_type.name)
        if settings.hfw is not None:
            self.hfw.setValue(settings.hfw * METRE_TO_MICRON)
        if settings.resolution is not None:
            key = _resolution_key(settings.resolution)
            if self.resolution.findData(key) == -1:
                self.resolution.add_value(key)  # a file's value is never snapped
            self.resolution.set_value(key)
        if settings.dwell_time is not None:
            self.dwell_time.setValue(settings.dwell_time * 1e6)
        self.autocontrast.setChecked(bool(settings.autocontrast))

    def defaults_to_dict(self) -> dict:
        """The form's five values, in the file's spelling."""
        key = self.resolution.value()
        return {
            "beam_type": self.beam_type.value(),
            "hfw": _micro(self.hfw.value()),
            "resolution": list(_resolution_from_key(key)) if key else None,
            "dwell_time": _micro(self.dwell_time.value()),
            "autocontrast": self.autocontrast.isChecked(),
        }

    def write_into(self, settings: ImageSettings) -> None:
        """Copy the form into the record; the rest of it (save, path) is left."""
        settings.beam_type = BeamType[self.beam_type.value()]
        settings.hfw = _micro(self.hfw.value())
        key = self.resolution.value()
        if key:
            settings.resolution = _resolution_from_key(key)
        settings.dwell_time = _micro(self.dwell_time.value())
        settings.autocontrast = self.autocontrast.isChecked()


class MicroscopeDefaultsWidget(QWidget):
    """Read the defaults from the instrument, edit them, save them to the configuration."""

    # Any value in the form changed; `is_modified` says whether it now differs
    # from what was last loaded or saved.
    changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.microscope: Optional[FibsemMicroscope] = None
        # Not connected: the configuration file's settings and where it is.
        self._file_system = None
        self._file_path: Optional[str] = None
        # What the configuration was loaded with; the acquire tab starts from it.
        self.image_settings: Optional[ImageSettings] = None
        # The acquire tab's current settings, when the application has one to offer.
        self._current_imaging: Optional[Callable[[], ImageSettings]] = None

        self.electron = BeamDefaultsForm(BeamType.ELECTRON)
        self.ion = BeamDefaultsForm(BeamType.ION)
        self.imaging = ImagingDefaultsForm()

        # Each section reads its own values from where they live: the beams from
        # the instrument, the imaging from the acquire tab.
        self.button_read_electron = IconToolButton(
            icon=ICON_READ_FROM_MICROSCOPE,
            tooltip="Take what the electron beam is doing now as its defaults.",
        )
        self.button_read_ion = IconToolButton(
            icon=ICON_READ_FROM_MICROSCOPE,
            tooltip="Take what the ion beam is doing now as its defaults.",
        )
        self.button_read_imaging = IconToolButton(
            icon=ICON_READ_FROM_ACQUIRE_TAB,
            tooltip="Take what the acquire tab is set to now as the imaging defaults.",
        )
        self.button_read_imaging.setEnabled(False)

        self.electron_panel = TitledPanel(
            "Electron Beam", content=self.electron, collapsible=False
        )
        self.electron_panel.add_header_widget(self.button_read_electron)
        self.ion_panel = TitledPanel("Ion Beam", content=self.ion, collapsible=False)
        self.ion_panel.add_header_widget(self.button_read_ion)
        self.imaging_panel = TitledPanel(
            "Imaging", content=self.imaging, collapsible=False
        )
        self.imaging_panel.add_header_widget(self.button_read_imaging)

        # `defaults.beams_on_at_connect` and `defaults.apply_on_connect`: saved with
        # the rest, acted on at connect, in this order.
        self.beams_on_at_connect = QCheckBox("Turn the beams on when connecting")
        self.beams_on_at_connect.setToolTip(
            "Turn on each column that is off each time the application connects. "
            "A beam that is on is never turned off."
        )
        self.apply_on_connect = QCheckBox("Apply these defaults when connecting")
        self.apply_on_connect.setToolTip(
            "Set the columns and detectors to these defaults each time the "
            "application connects. Beams are not switched on or off, and the stage "
            "and plasma gas are left alone."
        )

        sections = QHBoxLayout()
        for panel in (self.electron_panel, self.ion_panel, self.imaging_panel):
            sections.addWidget(panel, alignment=Qt.AlignmentFlag.AlignTop)
        layout = QVBoxLayout()
        layout.addLayout(sections)
        layout.addWidget(self.beams_on_at_connect)
        layout.addWidget(self.apply_on_connect)
        layout.addStretch()
        layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(layout)

        # What the form held when it was last loaded or saved.
        self._saved: Optional[dict] = None
        for field in self.findChildren(QComboBox):
            field.currentIndexChanged.connect(self.changed)
        for field in self.findChildren(QDoubleSpinBox):
            field.valueChanged.connect(self.changed)
        for field in self.imaging.findChildren(QCheckBox):
            field.toggled.connect(self.changed)
        self.beams_on_at_connect.toggled.connect(self.changed)
        self.apply_on_connect.toggled.connect(self.changed)

        self.button_read_electron.clicked.connect(
            lambda: self.read_from_microscope(BeamType.ELECTRON)
        )
        self.button_read_ion.clicked.connect(
            lambda: self.read_from_microscope(BeamType.ION)
        )
        self.button_read_imaging.clicked.connect(self.read_from_acquire_tab)
        self.setEnabled(False)

    def set_microscope(
        self,
        microscope: Optional[FibsemMicroscope],
        image_settings: Optional[ImageSettings] = None,
    ) -> None:
        self.microscope = microscope
        self._file_system = None
        self._file_path = None
        self.image_settings = image_settings
        self.setEnabled(microscope is not None)
        for button in (self.button_read_electron, self.button_read_ion):
            button.setEnabled(microscope is not None)
        # Without the settings the configuration was loaded with there is nothing
        # to show, and saving the form's own starting values would overwrite the
        # file's `defaults.imaging` -- so the section sits out.
        self.imaging_panel.setEnabled(image_settings is not None)
        if microscope is None:
            self.set_current_imaging(None)
            self._saved = None
            return
        for form in (self.electron, self.ion, self.imaging):
            form.populate_choices(microscope)
        self._show_loaded()

    def set_configuration(self, settings, path: Optional[str]) -> None:
        """Not connected: edit the defaults of the configuration file at *path*,
        loaded as *settings* (`MicroscopeSettings`). Reading from the instrument is
        off, and so are the values only the instrument can offer."""
        self.microscope = None
        self._file_system = settings.system
        self._file_path = path
        self.image_settings = settings.image
        self.setEnabled(True)
        self.imaging_panel.setEnabled(self.image_settings is not None)
        for button in (self.button_read_electron, self.button_read_ion):
            button.setEnabled(False)
            button.setToolTip("Connect to read the beams' values.")
        self.electron.populate_from_file(settings.system.electron)
        self.ion.populate_from_file(settings.system.ion)
        self.set_current_imaging(None)
        self._show_loaded()

    @property
    def system(self):
        """The settings the form edits: the connected microscope's, else the file's."""
        if self.microscope is not None:
            return self.microscope.system
        return self._file_system

    @property
    def configuration_path(self) -> Optional[str]:
        if self.microscope is not None:
            return getattr(self.microscope, "configuration_path", None)
        return self._file_path

    def _show_loaded(self) -> None:
        system = self.system
        self.show_system()
        self.beams_on_at_connect.setChecked(bool(system.beams_on_at_connect))
        self.apply_on_connect.setChecked(bool(system.apply_defaults_on_connect))
        self._saved = self._values()
        self.changed.emit()

    def set_current_imaging(
        self, provider: Optional[Callable[[], ImageSettings]]
    ) -> None:
        """Where "Read from Acquire Tab" reads from: the application's acquire tab."""
        self._current_imaging = provider
        self.button_read_imaging.setEnabled(
            provider is not None and self.image_settings is not None
        )

    def show_system(self) -> None:
        """The form shows what `system.electron` / `system.ion` currently hold."""
        system = self.system
        if system is None:
            return
        self.electron.show_settings(system.electron)
        self.ion.show_settings(system.ion)
        if self.image_settings is not None:
            self.imaging.show_settings(self.image_settings)

    def _values(self) -> dict:
        values = {
            "electron": self.electron.defaults_to_dict(),
            "ion": self.ion.defaults_to_dict(),
        }
        if self.image_settings is not None:
            values["imaging"] = self.imaging.defaults_to_dict()
        values["beams_on_at_connect"] = self.beams_on_at_connect.isChecked()
        values["apply_on_connect"] = self.apply_on_connect.isChecked()
        return values

    def is_modified(self) -> bool:
        """Whether the form differs from what was last loaded or saved."""
        return self._saved is not None and self._values() != self._saved

    def read_from_microscope(self, beam_type: Optional[BeamType] = None) -> None:
        """Take the live values of one beam, or of both, into the form."""
        if self.microscope is None:
            return
        self.microscope.capture_defaults(beam_type)
        # Only the forms that were read: the others may hold unsaved edits.
        for form in (self.electron, self.ion):
            if beam_type is None or form.beam_type is beam_type:
                record = getattr(self.microscope.system, form.beam_type.name.lower())
                form.show_settings(record)
        which = "the microscope" if beam_type is None else beam_type.name.lower()
        notification_service.show_toast(
            f"Defaults read from {which}. Save to keep them.", "info"
        )

    def read_from_acquire_tab(self) -> None:
        if self._current_imaging is None:
            return
        try:
            current = self._current_imaging()
        except Exception as e:  # noqa: BLE001 - the tab may be mid-teardown
            logger.warning(f"Could not read the acquire tab's settings: {e}")
            return
        self.imaging.show_settings(current)
        notification_service.show_toast(
            "Imaging defaults read from the acquire tab. Save to keep them.", "info"
        )

    def write_form_into_system(self) -> None:
        system = self.system
        if system is None:
            return
        self.electron.write_into(system.electron)
        self.ion.write_into(system.ion)
        system.beams_on_at_connect = self.beams_on_at_connect.isChecked()
        system.apply_defaults_on_connect = self.apply_on_connect.isChecked()
        if self.image_settings is not None:
            self.imaging.write_into(self.image_settings)

    def save_to_configuration(self) -> bool:
        """Write the form into the configuration file. Returns whether it was saved."""
        if self.system is None:
            return False
        path = self.configuration_path
        if not path:
            notification_service.show_toast(
                "There is no configuration file to save the defaults to.",
                "warning",
            )
            return False
        self.write_form_into_system()
        # Exactly the keys the forms show. Not the whole beam record: that also
        # carries the beam shift, stigmation and working distance, which are
        # alignment state -- written here they would be pushed back by Apply. Not the
        # whole image record either: its save path is the session's.
        updates = {"defaults": self._values()}
        try:
            utils.write_configuration(path, updates)
        except Exception as e:
            logger.error(f"Could not save the defaults: {e}")
            notification_service.show_toast(
                f"Could not save the defaults: {e}", "error"
            )
            return False
        logger.info(f"Beam defaults saved to {path}")
        notification_service.show_toast("Defaults saved to the configuration.", "info")
        self._saved = self._values()
        self.changed.emit()
        return True
