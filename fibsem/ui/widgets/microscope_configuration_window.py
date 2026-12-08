"""The microscope configuration, shown in one window.

What the connected instrument is and how it was set up, by kind of value -- the same
kinds the configuration file is divided into:

- **Instrument**: which microscope this is, the file it was started from, which
  subsystems are fitted (reported by the instrument, or the backend's own answer where
  it cannot be asked -- the file does not state them), and its geometry: the columns,
  the stage and where each device sees the sample. Set when the system is installed,
  by the guided setup; shown here, not edited.
- **Calibration**: what was measured at this instrument, one section each -- the
  Sample Holder's slots, and the Fluorescence Microscope's travel, an offset FM's
  position and its objective. Each row's button opens its guided calibration; an offset
  FM's origin and pose (`fibsem.ui.widgets.fm_placement_form`) are edited in place,
  saved by the window's Save and used from the next connect.
- **Defaults**: what the columns and the acquire tab start at -- read off the
  instrument, edited, and saved by the window's Save. Nothing here writes to the
  instrument: the saved defaults are set at connect, if the file asks.
- **Session**: what the application remembers for this configuration between
  sessions (`fibsem.session_state`) -- the file it is kept in and everything each
  section holds. Shown, not edited: each section is changed where it is used.
- **Devices**, in development mode only: every device the microscope built, a
  plugin's too, drawn from what each says about itself (`fibsem.ui.widgets.device_panel`):
  its parameters, changed here on the instrument, its commands, and its facts.

Colour is kept for what needs attention: a calibration not done, a device that failed
to build, unsaved changes. Without a connection the window shows the file's Instrument
and Defaults tabs, and Save writes the file.
"""

import math
import os
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from qtpy.QtCore import QSize, Qt
from qtpy.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from fibsem.config import load_user_preferences
from fibsem.fm.structures import ChannelSettings
from fibsem.microscope import FibsemMicroscope
from fibsem.structures.settings import ImageSettings
from fibsem.theme.tokens import (
    ACCENT_COLOR,
    BORDER_COLOR,
    PANEL_COLOR,
    ROW_ALT_COLOR,
    SURFACE_COLOR,
    TEXT_COLOR,
    TEXT_MUTED_COLOR,
    TEXT_STRONG_COLOR,
    WARN_COLOR,
)
from fibsem.ui import stylesheets
from fibsem.ui.widgets.microscope_defaults_widget import MicroscopeDefaultsWidget
from fibsem.util.durations import format_time_ago
from fibsem.util.timestamps import format_time

NOT_STATED = "—"


# ---- small pieces ---------------------------------------------------------------------


def _muted(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(f"color: {TEXT_MUTED_COLOR}; background: transparent;")
    label.setWordWrap(True)
    return label


def _status(text: str, colour: str) -> QLabel:
    """A state as coloured text."""
    label = QLabel(text)
    label.setStyleSheet(f"color: {colour}; background: transparent;")
    return label


def _value(text: str) -> QLabel:
    label = QLabel(text)
    label.setStyleSheet(f"color: {TEXT_COLOR}; background: transparent;")
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


def _form(rows: Iterable[Tuple[str, object]]) -> QWidget:
    """Name and value rows; a value is text or a widget."""
    widget = QWidget()
    form = QFormLayout(widget)
    form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.DontWrapRows)
    form.setContentsMargins(0, 0, 0, 0)
    form.setHorizontalSpacing(24)
    form.setVerticalSpacing(6)
    for name, value in rows:
        label = QLabel(name)  # not wrapped: a wrapping label is the one Qt squeezes
        label.setStyleSheet(f"color: {TEXT_MUTED_COLOR}; background: transparent;")
        label.setMinimumWidth(110)  # the forms of a tab line up
        form.addRow(label, value if isinstance(value, QWidget) else _value(value))
    return widget


def _heading(text: str, first: bool = False) -> QLabel:
    """A section's title: plain bold text, no box around the section."""
    label = QLabel(text)
    label.setStyleSheet(
        f"color: {TEXT_STRONG_COLOR}; font-weight: bold; background: transparent;"
        f" margin-top: {0 if first else 14}px; margin-bottom: 2px;"
    )
    return label


def _rule() -> QFrame:
    line = QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet(f"background: {BORDER_COLOR}; border: none;")
    return line


def _column() -> QVBoxLayout:
    column = QVBoxLayout()
    column.setSpacing(6)
    return column


def _two_columns(
    left: QVBoxLayout, right: QVBoxLayout, margins: Tuple[int, ...] = (4, 12, 4, 4)
) -> QWidget:
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(*margins)
    layout.setSpacing(40)
    layout.addLayout(left, 1)
    layout.addLayout(right, 1)
    return widget


def _table(headers: Sequence[str], rows: List[Sequence], stretch: int) -> QTableWidget:
    """A read-only table; a cell may be a string or a widget."""
    table = QTableWidget(len(rows), len(headers))
    table.setHorizontalHeaderLabels(list(headers))
    table.verticalHeader().setVisible(False)
    table.setShowGrid(False)
    table.setAlternatingRowColors(True)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.setStyleSheet(
        f"QTableWidget {{ background: {SURFACE_COLOR}; alternate-background-color: "
        f"{ROW_ALT_COLOR}; color: {TEXT_COLOR}; border: none; }}"
        f"QHeaderView::section {{ background: {PANEL_COLOR}; color: {TEXT_MUTED_COLOR};"
        f" border: none; padding: 4px 6px; }}"
    )
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if isinstance(cell, QWidget):
                holder = QWidget()
                layout = QHBoxLayout(holder)
                layout.setContentsMargins(6, 0, 6, 0)
                layout.addWidget(cell)
                layout.addStretch()
                table.setCellWidget(r, c, holder)
            else:
                table.setItem(r, c, QTableWidgetItem(str(cell)))
    header = table.horizontalHeader()
    header.setDefaultAlignment(
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
    )
    for c in range(len(headers)):
        header.setSectionResizeMode(
            c,
            QHeaderView.ResizeMode.Stretch
            if c == stretch
            else QHeaderView.ResizeMode.ResizeToContents,
        )
    table.verticalHeader().setDefaultSectionSize(26)
    table.setFixedHeight(26 * len(rows) + 30)
    return table


def _mm(metres: Optional[float]) -> str:
    return NOT_STATED if metres is None else f"{metres * 1e3:.2f} mm"


def _axes_mm(position, prefix: str = "") -> str:
    """The x, y and z a partial position sets, in mm: `x 48.80 mm, y 2.00 mm`."""
    stated = [
        f"{axis} {prefix}{_mm(getattr(position, axis))}"
        for axis in ("x", "y", "z")
        if getattr(position, axis) is not None
    ]
    return ", ".join(stated) or NOT_STATED


def _degrees(value: Optional[float]) -> str:
    return NOT_STATED if value is None else f"{value:g}°"


def _fib_rotation(microscope: FibsemMicroscope) -> float:
    """The rotation of the pose the stage declares for the ion beam, in degrees."""
    return math.degrees(microscope.stage_movement.orientation("FIB").r) % 360


# ---- the tabs -------------------------------------------------------------------------

SOURCE_LABELS = {
    "instrument": "Instrument",
    "backend": "Backend default",
    "device": "Configured device",
    "not_built": "Device failed to build",
}


def devices_rows(microscope: FibsemMicroscope) -> List[Tuple[str, bool, str, str]]:
    """(device, fitted, reported by, detail) for each subsystem the application uses."""
    sources = getattr(microscope, "capability_sources", {}) or {}
    ion = microscope.system.ion
    loader = getattr(getattr(microscope, "sample_handling", None), "magazine", None)

    def probed(key: str) -> Tuple[bool, str]:
        return (
            bool(microscope.is_available(key)),
            SOURCE_LABELS.get(sources.get(key, ""), NOT_STATED),
        )

    return [
        (
            "Electron column",
            bool(microscope.is_available("electron_beam")),
            "Instrument",
            _scan_detail(microscope, "electron"),
        ),
        (
            "Ion column",
            bool(microscope.is_available("ion_beam")),
            "Instrument",
            "  ·  ".join(
                part
                for part in (
                    f"Plasma · {ion.plasma_gas}" if ion.plasma_gas else "",
                    _scan_detail(microscope, "ion"),
                )
                if part
            ),
        ),
        (
            "Stage",
            bool(microscope.is_available("stage")),
            "Instrument",
            "" if microscope.system.stage.rotation else "No rotation",
        ),
        ("Manipulator", *probed("manipulator"), ""),
        ("Fluorescence", microscope.fm is not None, "Configuration", ""),
        ("Grid loader", loader is not None, "Instrument", ""),
        *other_device_rows(microscope),
    ]


# The devices the rows above already stand for, by name.
_SUBSYSTEMS = ("electron", "ion", "stage", "manipulator", "fm")
_LABELS = {"chamber": "Chamber", "chamber_camera": "Chamber camera"}


def other_device_rows(microscope: FibsemMicroscope) -> List[Tuple[str, bool, str, str]]:
    """A row for every other device the microscope built (a plugin's too), by its
    driver, its type and the roles it has filled; then one for each configured
    device that failed to build, with why."""
    fm = getattr(microscope, "fm", None)
    covered = set(_SUBSYSTEMS) | set(getattr(fm, "devices", None) or {})
    rows = []
    for name, device in (getattr(microscope, "devices", None) or {}).items():
        if name in covered:
            continue
        rows.append(
            (
                _LABELS.get(name, name),
                True,
                getattr(device, "driver", None) or NOT_STATED,
                _device_detail(device),
            )
        )
    for name, reason in getattr(microscope, "devices_not_built", {}).items():
        if name not in covered:
            rows.append(
                (_LABELS.get(name, name), False, SOURCE_LABELS["not_built"], reason)
            )
    return rows


def _device_detail(device) -> str:
    parts = [getattr(device, "entry_type", None) or ""]
    parts += [f"{role}: {filled.name}" for role, filled in device.roles.items()]
    return "  ·  ".join(p for p in parts if p)


def _scan_detail(microscope: FibsemMicroscope, beam: str) -> str:
    """How the beam scans: through the scanner bound to it, or the vendor's own, and
    if a scanner the configuration binds failed to build, that it fell back."""
    device = (getattr(microscope, "devices", None) or {}).get(beam)
    scanner = getattr(device, "roles", {}).get("scanner") if device else None
    if scanner is not None:
        return f"Scans with {scanner.name}"
    from fibsem.devices.entries import configured_device_entries

    entry = configured_device_entries(microscope.system).get(beam)
    wanted = (entry.roles or {}).get("scanner") if entry is not None else None
    if wanted and wanted in getattr(microscope, "devices_not_built", {}):
        return f"Vendor scan: its scanner {wanted} was not built"
    return ""


def _instrument_rows(info, path: Optional[str]) -> List[Tuple[str, str]]:
    """The instrument's name and versions, and the file it is configured by."""
    return [
        ("Name", info.name),
        ("Manufacturer", f"{info.manufacturer}  ·  {info.model}"),
        ("Serial number", str(info.serial_number)),
        ("Address", str(info.ip_address)),
        ("Software", f"{info.software_version}  (hardware {info.hardware_version})"),
        ("fibsemOS", f"{info.fibsem_version}  ·  {info.fibsem_revision}"),
        (
            "Configuration",
            os.path.basename(path) if path else "Not started from a file",
        ),
        (
            "Session state",
            f"config/session/{os.path.basename(path)}" if path else NOT_STATED,
        ),
    ]


def _device_value(fitted: bool, source: str, detail: str) -> QLabel:
    if source == SOURCE_LABELS["not_built"]:
        label = _status(f"Not built  ·  {detail}", WARN_COLOR)
    elif fitted:
        label = _value("  ·  ".join(p for p in ("Fitted", detail) if p))
    else:
        label = _status("Not fitted", TEXT_MUTED_COLOR)
    label.setToolTip(f"Reported by: {source}")
    return label


def _geometry_rows(
    system, fib_rotation: Optional[float], skip: Sequence[str] = ()
) -> List[Tuple[str, str]]:
    stage = system.stage
    ion = "  ·  ".join(
        p
        for p in (
            f"{_degrees(system.ion.column_tilt)}  ·  eucentric "
            f"{_mm(system.ion.eucentric_height)}",
            system.ion.plasma_gas or "",
        )
        if p
    )
    rows = [
        (
            "Electron column",
            f"{_degrees(system.electron.column_tilt)}  ·  eucentric "
            f"{_mm(system.electron.eucentric_height)}",
        ),
        ("Ion column", ion),
        ("Rotation reference", _degrees(stage.rotation_reference)),
    ]
    if fib_rotation is not None:
        rows.append(("Facing the ion beam", f"{_degrees(fib_rotation)}  (derived)"))
    rows += [
        ("Rotation axis", "Yes" if stage.rotation else "No"),
        ("Milling angle", _degrees(stage.milling_angle)),
    ]
    for name, device in stage.devices.items():
        if name in skip:
            continue
        where = _axes_mm(device.offset)
        if device.range is not None:
            where += f",  range {_axes_mm(device.range, '± ')}"
        if device.available_orientations:
            where += f"  ·  at {', '.join(device.available_orientations)}"
        rows.append((f"{name} position", where))
    return rows


def _instrument_page(
    info,
    system,
    path: Optional[str],
    microscope: Optional[FibsemMicroscope] = None,
    calibrated_devices: Sequence[str] = (),
) -> QWidget:
    """What the instrument is, and its geometry: from the live session, or without
    one (*microscope* None) from the file. The positions of *calibrated_devices* are
    measured, so they are on the Calibration tab instead."""
    left = _column()
    left.addWidget(_heading("Instrument", first=True))
    left.addWidget(_form(_instrument_rows(info, path)))
    if microscope is not None:
        left.addWidget(_heading("Devices"))
        left.addWidget(
            _form(
                [
                    (name, _device_value(fitted, source, detail))
                    for name, fitted, source, detail in devices_rows(microscope)
                ]
            )
        )
    left.addStretch()

    right = _column()
    right.addWidget(_heading("Geometry", first=True))
    right.addWidget(
        _form(
            _geometry_rows(
                system,
                _fib_rotation(microscope) if microscope is not None else None,
                calibrated_devices,
            )
        )
    )
    right.addWidget(_muted("Set by the guided setup when the system is installed."))
    if microscope is None:
        right.addWidget(
            _muted(
                "Devices and calibration are shown once the microscope is connected."
            )
        )
    right.addStretch()
    return _two_columns(left, right)


def instrument_tab(microscope: FibsemMicroscope) -> QWidget:
    return _instrument_page(
        microscope.system.info,
        microscope.system,
        getattr(microscope, "configuration_path", None),
        microscope,
        ("FM",) if microscope.stage_movement.travels_to_fm() else (),
    )


def file_instrument_tab(settings, path: Optional[str]) -> QWidget:
    """The Instrument tab without a connection: what the file says."""
    return _instrument_page(settings.system.info, settings.system, path)


def slot_rows(holder) -> List[Tuple[str, str, str, str, str]]:
    """(slot, state, grid, position, captured) for each slot of *holder*."""
    rows = []
    for name, slot in holder.slots.items():
        calibration = slot.calibration
        if not slot.is_calibrated:
            state = "Not calibrated"
        elif calibration is not None and calibration.is_builtin:
            state = "Built in"
        else:
            state = "Calibrated"
        position = slot.position
        rows.append(
            (
                name,
                state,
                slot.loaded_grid.name if slot.loaded_grid is not None else NOT_STATED,
                f"x {position.x * 1e3:.2f}  y {position.y * 1e3:.2f} mm"
                if position is not None and slot.is_calibrated
                else NOT_STATED,
                format_time(calibration.captured_at, "%Y-%m-%d %H:%M:%S")
                if calibration is not None and calibration.captured_at
                else NOT_STATED,
            )
        )
    return rows


def sem_to_fm_rows(microscope: FibsemMicroscope) -> List[Tuple[str, str]]:
    stage = microscope.system.stage
    record = stage.device_calibration
    if record is None:
        return [("State", "Not calibrated")]
    state = "Calibrated" if stage.fm_calibrated() else "Recheck: another holder"
    return [
        ("State", state),
        ("Measured on", record.holder or "Any holder"),
        ("When", format_time(record.when) or "—"),
        ("Travel", _axes_mm(record.translation())),
        ("Sites", str(len(record.sites)) if record.sites else "—"),
    ]


def _joined(*parts: str) -> str:
    return "  ·  ".join(p for p in parts if p and p != NOT_STATED)


def _calibration_row(
    grid: QGridLayout,
    name: str,
    state: str,
    attention: bool,
    lines: Sequence[Tuple[str, bool]] = (),
    button: Optional[QPushButton] = None,
    extra: Optional[QWidget] = None,
    part: str = "",
) -> None:
    """One calibration: its name, its state (amber when it needs doing), a line per
    detail, and the button that opens its dialog. With *part*, a sub-section under
    the section *name* starts, or under the one above when *name* is empty."""
    row = grid.rowCount() if grid.count() else 0
    if row and name:
        grid.addWidget(_rule(), row, 0, 1, 3)
        row += 1
    if name:
        title = QLabel(name)
        title.setStyleSheet(f"color: {TEXT_STRONG_COLOR}; background: transparent;")
        grid.addWidget(title, row, 0, Qt.AlignmentFlag.AlignTop)
    texts = QVBoxLayout()
    texts.setSpacing(4)
    if part:
        heading = QLabel(part)
        heading.setStyleSheet(
            f"color: {TEXT_STRONG_COLOR}; font-weight: bold; background: transparent;"
            f" margin-top: {0 if name else 6}px;"
        )
        texts.addWidget(heading)
    if state:
        texts.addWidget(_status(state, WARN_COLOR if attention else TEXT_COLOR))
    for text, needs in lines:
        line = _status(text, WARN_COLOR if needs else TEXT_MUTED_COLOR)
        line.setWordWrap(True)
        texts.addWidget(line)
    if extra is not None:
        texts.addWidget(extra)
    grid.addLayout(texts, row, 1)
    if button is not None:
        grid.addWidget(
            button, row, 2, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignRight
        )


def _calibrate_button(object_name: str, slot) -> QPushButton:
    button = QPushButton("Calibrate…")
    button.setObjectName(object_name)
    button.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
    button.clicked.connect(slot)
    return button


def _fm_parts(microscope: FibsemMicroscope, calibrate_sem_to_fm, fm_form) -> List[dict]:
    """The fluorescence microscope's section: a part for each thing measured, as
    `_calibration_row` arguments."""
    parts = []
    if calibrate_sem_to_fm is not None:
        record = dict(sem_to_fm_rows(microscope))
        state = record.pop("State")
        details = _joined(
            f"Travel {record.get('Travel', '')}" if record.get("Travel") else "",
            f"{record['Sites']} sites"
            if record.get("Sites", NOT_STATED) != NOT_STATED
            else "",
            record.get("Measured on", ""),
            record.get("When", ""),
        )
        parts.append(
            dict(
                part="Travel",
                state=state,
                attention=state != "Calibrated",
                lines=[(details, False)] if details else [],
                button=_calibrate_button("calibrate_sem_to_fm", calibrate_sem_to_fm),
            )
        )
    if fm_form is not None:
        fm_form.setMaximumWidth(340)
        parts.append(
            dict(
                part="Position",
                state="",
                attention=False,
                lines=[
                    (
                        "This session's place and orientation, filled by Use stage "
                        "pose or Read; the rows below are the file's. Saved "
                        "values apply after reconnecting.",
                        False,
                    )
                ],
                extra=fm_form,
            )
        )
    fm = microscope.system.fm
    if microscope.fm is not None:
        focus, limit = fm.focus_position, fm.limit_position
        parts.append(
            dict(
                part="Objective",
                state="Calibrated"
                if focus is not None and limit is not None
                else "Not calibrated",
                attention=focus is None or limit is None,
                lines=[
                    (
                        "Focus position  "
                        + (_mm(focus) if focus is not None else "not set"),
                        False,
                    ),
                    (
                        "Travel limit  "
                        + (_mm(limit) if limit is not None else "not set"),
                        False,
                    ),
                    ("Set with the objective controls on the Fluorescence tab.", False),
                ],
            )
        )
    return parts


def calibration_tab(
    microscope: FibsemMicroscope,
    calibrate_slots,
    calibrate_sem_to_fm=None,
    fm_form: Optional[QWidget] = None,
) -> QWidget:
    """Every calibration this instrument has, one row each. *calibrate_slots* opens
    the holder's guided calibration, or is None; *calibrate_sem_to_fm* opens the
    Fluorescence Microscope Travel calibration, or is None; *fm_form* edits an
    offset FM's measured origin and pose, or is None."""
    grid = QGridLayout()
    grid.setHorizontalSpacing(24)
    grid.setVerticalSpacing(10)
    grid.setColumnMinimumWidth(0, 200)
    grid.setColumnStretch(1, 1)

    holder = microscope.sample_handling.holder
    rows = slot_rows(holder)
    calibrated = sum(1 for _, state, *_ in rows if state != "Not calibrated")
    _calibration_row(
        grid,
        "Sample Holder",
        f"{calibrated} of {len(rows)} slots calibrated",
        calibrated < len(rows),
        [(_joined(holder.name, f"pre-tilt {_degrees(holder.pre_tilt)}"), False)]
        + [
            (_joined(slot, state, grid_name, where, when), state == "Not calibrated")
            for slot, state, grid_name, where, when in rows
        ],
        _calibrate_button("calibrate_slots", calibrate_slots)
        if calibrate_slots is not None
        else None,
    )

    parts = _fm_parts(microscope, calibrate_sem_to_fm, fm_form)
    for i, part in enumerate(parts):
        _calibration_row(grid, "Fluorescence Microscope" if i == 0 else "", **part)

    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(4, 12, 4, 4)
    layout.addLayout(grid)
    layout.addSpacing(8)
    layout.addWidget(
        _muted(
            "Measured at this instrument, never typed in. Saved into the "
            "configuration, and copied into every experiment."
        )
    )
    layout.addStretch()
    return widget


def _number(value, scale: float = 1.0, digits: int = 2, unit: str = "") -> str:
    try:
        number = f"{float(value) * scale:.{digits}f}"
    except (TypeError, ValueError):
        return NOT_STATED
    return f"{number} {unit}" if unit else number


def _angle(radians) -> str:
    try:
        return f"{math.degrees(float(radians)):.1f}°"
    except (TypeError, ValueError):
        return NOT_STATED


def _emission(channel: dict) -> str:
    return ChannelSettings.from_dict(channel).emission_filter.label


def _channel_row(channel: dict) -> Tuple[str, str, str, str, str]:
    return (
        str(channel.get("name", NOT_STATED)),
        _number(channel.get("excitation_wavelength"), digits=0, unit="nm"),
        _emission(channel),
        _number(channel.get("power"), scale=100, digits=1, unit="%"),
        _number(channel.get("exposure_time"), scale=1e3, digits=0, unit="ms"),
    )


CHANNEL_HEADERS = ("Channel", "Excitation", "Emission", "Power", "Exposure")


def _dicts(value) -> List[dict]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def session_sections(sections: dict) -> List[Tuple[str, Sequence[str], List[tuple]]]:
    """(title, headers, rows) for each section a session state holds, known ones
    first. A section with nothing in it has no rows."""
    positions = _dicts(sections.get("saved_positions"))
    occupancy = sections.get("holder_occupancy")
    occupancy = occupancy if isinstance(occupancy, dict) else {}
    fm = sections.get("fm") if isinstance(sections.get("fm"), dict) else {}
    working = fm.get("working") if isinstance(fm.get("working"), dict) else {}

    result = [
        (
            "Saved positions",
            ("Name", "x (mm)", "y (mm)", "z (mm)", "Rotation", "Tilt"),
            [
                (
                    str(p.get("name", NOT_STATED)),
                    _number(p.get("x"), 1e3),
                    _number(p.get("y"), 1e3),
                    _number(p.get("z"), 1e3),
                    _angle(p.get("r")),
                    _angle(p.get("t")),
                )
                for p in positions
            ],
        ),
        (
            "Grids in the holder",
            ("Slot", "Grid"),
            [
                (str(slot), str(grid.get("name", NOT_STATED)))
                for slot, grid in occupancy.items()
                if isinstance(grid, dict)
            ],
        ),
        (
            "Fluorescence channels",
            CHANNEL_HEADERS,
            [_channel_row(c) for c in _dicts(working.get("channel_settings"))],
        ),
        (
            "Recent channels",
            CHANNEL_HEADERS,
            [_channel_row(c) for c in _dicts(fm.get("recent_channels"))],
        ),
    ]
    known = {"saved_positions", "holder_occupancy", "fm"}
    unknown = [
        (name, type(value).__name__)
        for name, value in sections.items()
        if name not in known
    ]
    if unknown:
        result.append(("Not used by this version", ("Section", "Holds"), unknown))
    return result


def _show_in_folder(path) -> None:
    from qtpy.QtCore import QUrl
    from qtpy.QtGui import QDesktopServices

    QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def session_tab(microscope: FibsemMicroscope) -> QWidget:
    import time

    from fibsem.session_state import session_state_for

    state = session_state_for(microscope)
    path = state.path

    head = QHBoxLayout()
    if path is None:
        head.addWidget(_value("None: this session was not started from a file"))
    else:
        head.addWidget(_value(path.name))
        head.addWidget(
            _muted(
                f"written {format_time_ago(time.time() - path.stat().st_mtime)}"
                if path.exists()
                else "nothing saved yet"
            )
        )
        head.addStretch()
        show = QPushButton("Show in Folder")
        show.setObjectName("show_session_state")
        show.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        show.setToolTip(str(path))
        show.clicked.connect(lambda: _show_in_folder(path.parent))
        head.addWidget(show)

    # Positions and grids on the left, fluorescence on the right.
    columns = [_column(), _column()]
    for i, (title, headers, rows) in enumerate(session_sections(state.sections())):
        column = columns[0 if i < 2 else 1]
        first = column.count() == 0
        if rows:
            column.addWidget(_heading(f"{title}  ·  {len(rows)}", first))
            column.addWidget(_table(headers, rows, stretch=len(headers) - 1))
        else:
            column.addWidget(_heading(title, first))
            column.addWidget(_muted("Nothing saved"))
    for column in columns:
        column.addStretch()
    grid = _two_columns(*columns, margins=(0, 8, 0, 0))

    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(4, 12, 4, 4)
    layout.addLayout(head)
    layout.addWidget(
        _muted(
            "What the application remembers for this configuration between sessions. "
            "Each section is changed where it is used -- the saved positions panel, "
            "the Sample Holder, the fluorescence tab."
        )
    )
    layout.addWidget(grid, 1)
    return widget


# ---- the window -----------------------------------------------------------------------


DEFAULTS = "Defaults"
INSTRUMENT = "Instrument"
CALIBRATION = "Calibration"

# Tabs as a row of words over a rule, the chosen one underlined.
TAB_STYLE = (
    f"QTabWidget::pane {{ border: none; border-top: 1px solid {BORDER_COLOR}; }}"
    f"QTabBar::tab {{ background: transparent; color: {TEXT_MUTED_COLOR}; border: none;"
    " padding: 6px 2px; margin-right: 18px; }"
    f"QTabBar::tab:selected {{ color: {TEXT_STRONG_COLOR};"
    f" border-bottom: 2px solid {ACCENT_COLOR}; }}"
    f"QTabBar::tab:hover {{ color: {TEXT_STRONG_COLOR}; }}"
)


def _padded(page: QWidget) -> QWidget:
    """*page* with the same space above it as the other tabs."""
    widget = QWidget()
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(0, 12, 0, 0)
    layout.addWidget(page)
    return widget


def _development_mode() -> bool:
    try:
        return bool(load_user_preferences().qt.dev_mode)
    except Exception:  # preferences unreadable: the plain window
        return False


def devices_tab(microscope: FibsemMicroscope) -> QWidget:
    """Every device the microscope built, a plugin's too, drawn from what it says
    about itself: its parameters (changed here, on the instrument), its commands
    that need no arguments, and its facts."""
    from fibsem.ui.widgets.device_panel import DevicesPanel

    return DevicesPanel(getattr(microscope, "devices", None) or {})


class MicroscopeConfigurationWindow(QDialog):
    """The connected microscope's configuration, by kind. Non-modal.

    Everything is read-only except the Defaults tab and an offset FM's place, which
    the window's one Save writes into the configuration file.
    """

    def __init__(
        self,
        microscope: Optional[FibsemMicroscope],
        parent: Optional[QWidget] = None,
        image_settings: Optional[ImageSettings] = None,
        current_imaging: Optional[Callable[[], ImageSettings]] = None,
        *,
        settings=None,
        configuration_path: Optional[str] = None,
        development: Optional[bool] = None,
    ):
        """With no *microscope*, the window edits the configuration file at
        *configuration_path*, loaded as *settings* (`MicroscopeSettings`): its
        instrument and its defaults, nothing that needs the instrument.

        The Devices tab (every device's raw parameters and commands) is shown in
        development mode only; *development* overrides the preference."""
        super().__init__(parent)
        self.setWindowTitle("Microscope Configuration")
        self.setModal(False)
        self.microscope = microscope
        self.offline = microscope is None
        self._closing_without_asking = False

        info = (settings if self.offline else microscope).system.info
        path = (
            configuration_path
            if self.offline
            else getattr(microscope, "configuration_path", None)
        )
        self._file_name = os.path.basename(path) if path else ""
        head = self._build_header(info)

        self.defaults = MicroscopeDefaultsWidget()
        if self.offline:
            self.defaults.set_configuration(settings, configuration_path)
        else:
            self.defaults.set_microscope(microscope, image_settings=image_settings)
            self.defaults.set_current_imaging(current_imaging)

        self.fm_place = None
        if not self.offline and microscope.stage_movement.travels_to_fm():
            from fibsem.ui.widgets.fm_placement_form import FMPlacementForm

            self.fm_place = FMPlacementForm(microscope)
            self.fm_place.changed.connect(self._show_unsaved)

        self.tabs = QTabWidget()
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.setStyleSheet(TAB_STYLE)
        if self.offline:
            self.tabs.addTab(
                file_instrument_tab(settings, configuration_path), INSTRUMENT
            )
            self.tabs.addTab(_padded(self.defaults), DEFAULTS)
        else:
            self.tabs.addTab(instrument_tab(microscope), INSTRUMENT)
            self.tabs.addTab(self._calibration_tab(), CALIBRATION)
            self.tabs.addTab(_padded(self.defaults), DEFAULTS)
            self.tabs.addTab(session_tab(microscope), "Session")
            if _development_mode() if development is None else development:
                self.tabs.addTab(devices_tab(microscope), "Devices")
        self._calibration_dialog = None

        foot = self._build_footer()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        layout.addLayout(head)
        layout.addWidget(self.tabs, 1)
        layout.addLayout(foot)
        self.setStyleSheet(f"QDialog {{ background: {SURFACE_COLOR}; }}")
        self._size_to_content()

        self.defaults.changed.connect(self._show_unsaved)
        self.pushButton_save.clicked.connect(self.save)
        self.pushButton_close.clicked.connect(self.close)
        self._show_unsaved()

    def _build_header(self, info) -> QHBoxLayout:
        """The title, what the window shows (the file, or the instrument) and
        whether the microscope is connected."""
        title = QLabel("Microscope Configuration")
        title.setStyleSheet(
            f"color: {TEXT_STRONG_COLOR}; font-size: 15px; font-weight: bold;"
        )
        meta = (
            [self._file_name]
            + ([info.name] if info.name != os.path.splitext(self._file_name)[0] else [])
            if self.offline
            else [info.name, info.model, str(info.ip_address)]
        )
        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(title)
        head.addWidget(_status("  ·  ".join(m for m in meta if m), TEXT_MUTED_COLOR))
        head.addStretch(1)
        head.addWidget(
            _status("Not connected", WARN_COLOR)
            if self.offline
            else _status("Connected", TEXT_MUTED_COLOR)
        )
        return head

    def _build_footer(self) -> QHBoxLayout:
        """Unsaved changes, Close and Save."""
        self.label_unsaved = _status("", WARN_COLOR)
        self.pushButton_save = QPushButton("Save")
        self.pushButton_save.setToolTip(
            "Write the defaults, and an offset FM's place, into the configuration file "
            "this session was started from. Nothing else in the file is changed."
        )
        self.pushButton_save.setStyleSheet(stylesheets.PRIMARY_BUTTON_STYLESHEET)
        self.pushButton_close = QPushButton("Close")
        self.pushButton_close.setStyleSheet(stylesheets.SECONDARY_BUTTON_STYLESHEET)
        foot = QHBoxLayout()
        foot.addWidget(self.label_unsaved)
        foot.addStretch()
        foot.addWidget(self.pushButton_close)
        foot.addWidget(self.pushButton_save)
        return foot

    def _size_to_content(self) -> None:
        """As big as the largest tab needs, within the screen."""
        hint = self.sizeHint().expandedTo(QSize(900, 0))
        screen = self.screen().availableGeometry() if self.screen() else None
        if screen is not None:
            hint = hint.boundedTo(
                QSize(screen.width() * 9 // 10, screen.height() * 9 // 10)
            )
        self.resize(hint)

    # -- saving -----------------------------------------------------------------------

    def _fm_place_modified(self) -> bool:
        return self.fm_place is not None and self.fm_place.is_modified()

    def has_unsaved_changes(self) -> bool:
        return self.defaults.is_modified() or self._fm_place_modified()

    def _show_unsaved(self) -> None:
        unsaved = self.has_unsaved_changes()
        where = f"  ·  {self._file_name}" if self._file_name else ""
        what = [
            name
            for name, modified in (
                (DEFAULTS, self.defaults.is_modified()),
                (CALIBRATION, self._fm_place_modified()),
            )
            if modified
        ]
        self.label_unsaved.setText(
            f"Unsaved changes  ·  {', '.join(what)}{where}" if unsaved else ""
        )
        self.pushButton_save.setEnabled(unsaved)
        for widget_name, modified in (
            (DEFAULTS, self.defaults.is_modified()),
            (CALIBRATION, self._fm_place_modified()),
        ):
            index = next(
                (
                    i
                    for i in range(self.tabs.count())
                    if self.tabs.tabText(i).rstrip(" •") == widget_name
                ),
                None,
            )
            if index is None:
                continue
            self.tabs.setTabText(index, f"{widget_name} •" if modified else widget_name)

    def save(self) -> bool:
        """Write the window's changes into the configuration. Returns whether saved."""
        saved = True
        if self.defaults.is_modified():
            saved = self.defaults.save_to_configuration() and saved
        if self._fm_place_modified():
            saved = self.fm_place.save_to_configuration() and saved
        self._show_unsaved()
        return saved

    def reject(self) -> None:
        """Close, Escape and the title bar all come here: offer to save first."""
        if self._closing_without_asking or not self.has_unsaved_changes():
            super().reject()
            return
        answer = QMessageBox.question(
            self,
            "Unsaved changes",
            "The window has changes that are not saved to the configuration.",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if answer == QMessageBox.StandardButton.Cancel:
            return
        if answer == QMessageBox.StandardButton.Save and not self.save():
            return  # the save said why; stay open
        super().reject()

    def close_without_asking(self) -> None:
        """Close now, dropping unsaved changes: the microscope went away."""
        self._closing_without_asking = True
        self.close()

    # -- calibration ------------------------------------------------------------------

    def _calibration_tab(self) -> QWidget:
        # A holder the loader fills is calibrated by construction; there are no
        # slots to capture.
        loader = getattr(self.microscope.sample_handling, "magazine", None)
        return calibration_tab(
            self.microscope,
            None if loader is not None else self.calibrate_slots,
            self.calibrate_sem_to_fm
            if self.microscope.stage_movement.travels_to_fm()
            else None,
            self.fm_place,
        )

    def calibrate_sem_to_fm(self) -> None:
        """Open the Fluorescence Microscope Travel calibration; this tab follows when it saves."""
        from fibsem.ui.widgets.sem_to_fm_dialog import SemToFmDialog

        dialog = SemToFmDialog(
            self.microscope,
            parent=self,
            configuration_path=getattr(self.microscope, "configuration_path", None),
        )
        dialog.calibration_saved.connect(self.refresh_calibration)
        self._calibration_dialog = dialog  # non-modal; kept alive here
        dialog.show()

    def calibrate_slots(self) -> None:
        """Open the holder's guided calibration; this tab follows when it saves."""
        from fibsem.ui.widgets.holder_calibration_dialog import (
            HolderCalibrationDialog,
        )

        dialog = HolderCalibrationDialog(
            self.microscope, self.microscope.sample_handling.holder, parent=self
        )
        dialog.holder_saved.connect(self.refresh_calibration)
        self._calibration_dialog = dialog  # non-modal; kept alive here
        dialog.show()

    def refresh_calibration(self, *_) -> None:
        index = next(
            i for i in range(self.tabs.count()) if self.tabs.tabText(i) == CALIBRATION
        )
        current = self.tabs.currentIndex()
        old = self.tabs.widget(index)
        self.tabs.removeTab(index)
        self.tabs.insertTab(index, self._calibration_tab(), CALIBRATION)
        self.tabs.setCurrentIndex(current)
        old.deleteLater()
