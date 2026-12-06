"""The imaging presets control: one icon in the Image panel's header, opening a
small panel with a row per preset (the one the settings match ticked) and a button
to save the settings as a new one. A row is clicked to use it, offers update and
remove under the pointer, and is double-clicked to rename.

Picking a preset puts its values in the image settings and leaves the rest (the
field of view, where the image is saved) as they are. The icon is filled while the
settings match a preset. Presets are kept per instrument (`fibsem.imaging.presets`).
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Callable, List, Optional

from qtpy.QtCore import QSize, Qt, Signal
from qtpy.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fibsem.imaging.presets import (
    ImagingPreset,
    load_presets,
    remove_preset,
    rename_preset,
    save_preset,
)
from fibsem.session_state import SessionState
from fibsem.structures.settings import ImageSettings
from fibsem.theme.tokens import (
    ACCENT_COLOR,
    BORDER_COLOR,
    GRAY_WHITE_COLOR,
    NEUTRAL_400,
    TEXT_COLOR,
)
from fibsem.ui import notification_service
from fibsem.ui.icon import fibsem_icon
from fibsem.ui.stylesheets import CANVAS_PANEL_STYLE
from fibsem.ui.widgets.canvas.overlay_controls import panel_header
from fibsem.ui.widgets.custom_widgets import IconToolButton
from fibsem.ui.widgets.image_settings_widget import ImageSettingsWidget

# The preset the microscope configuration's imaging defaults make.
DEFAULT_NAME = "Default"

# The session state to use: called with writable=True to save.
StateFor = Callable[[bool], SessionState]


def _same(a: dict, b: dict) -> bool:
    """Whether two presets' values match (a dwell time read back from a box may
    differ in the last digit)."""
    if a.keys() != b.keys():
        return False
    for key, value in a.items():
        other = b[key]
        if isinstance(value, float) and isinstance(other, float):
            if not math.isclose(value, other, rel_tol=1e-6):
                return False
        elif value != other:
            return False
    return True


class ImagingPresetsWidget(QWidget):
    """The presets icon and its menu, for one ImageSettingsWidget."""

    def __init__(
        self,
        image_settings: ImageSettingsWidget,
        state_for: StateFor,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._image_settings = image_settings
        self._state_for = state_for
        self._presets: List[ImagingPreset] = []
        # What the microscope configuration opens with (`defaults.imaging`): offered
        # first, as "Default", and not editable here.
        self._default: Optional[ImagingPreset] = None

        # One icon in the Image panel's header; its menu holds everything.
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.btn_menu = IconToolButton(icon="mdi:bookmark-outline")
        self.btn_menu.clicked.connect(self._show_menu)
        layout.addWidget(self.btn_menu)

        image_settings.settings_changed.connect(lambda _s: self.sync())
        self.refresh()

    # ── reading ───────────────────────────────────────────────────────────

    def presets(self) -> List[ImagingPreset]:
        return list(self._presets)

    def set_default(self, settings: ImageSettings) -> None:
        """Offer *settings* as the "Default" preset."""
        self._default = ImagingPreset.from_settings(DEFAULT_NAME, settings)
        self.sync()

    def refresh(self) -> None:
        """Read the presets again."""
        self._presets = load_presets(self._state_for(False))
        self.sync()

    def current(self) -> Optional[ImagingPreset]:
        """The preset the image settings match, if any."""
        values = ImagingPreset.from_settings("", self._settings()).settings
        for preset in self._offered():
            if _same(preset.settings, values):
                return preset
        return None

    def sync(self) -> None:
        """Say on the icon which preset the settings match, if any."""
        match = self.current()
        if match is None:
            self.btn_menu.setIcon(
                fibsem_icon("mdi:bookmark-outline", color=NEUTRAL_400)
            )
            self.btn_menu.setToolTip("Imaging presets")
        else:
            self.btn_menu.setIcon(fibsem_icon("mdi:bookmark", color=GRAY_WHITE_COLOR))
            self.btn_menu.setToolTip(f"Imaging preset: {match.name}")

    def _offered(self) -> List[ImagingPreset]:
        """The default, when there is one, then the saved presets."""
        return ([self._default] if self._default else []) + self._presets

    def _settings(self):
        return deepcopy(self._image_settings.get_settings())

    # ── using one ─────────────────────────────────────────────────────────

    def apply(self, name: str) -> None:
        """Put the preset *name*'s values in the image settings."""
        preset = next((p for p in self._presets if p.name == name), None)
        if preset is not None:
            self.use(preset)

    def use(self, preset: ImagingPreset) -> None:
        """Put *preset*'s values in the image settings."""
        settings = preset.apply_to(self._settings())
        self._image_settings.update_from_settings(settings)
        self._image_settings.settings_changed.emit(self._image_settings.get_settings())
        self.sync()

    # ── editing ───────────────────────────────────────────────────────────

    def build_panel(self) -> "PresetsPanel":
        """The panel the icon opens: a row per preset, the one the settings match
        ticked, and a button to save the settings as a new one."""
        panel = PresetsPanel(self._offered(), self.current(), self._default, self)
        panel.picked.connect(self.use)
        panel.update_requested.connect(self.save_as)
        panel.remove_requested.connect(self.remove)
        panel.rename_requested.connect(self._rename)
        panel.save_requested.connect(self._save_new)
        return panel

    def _show_menu(self) -> None:
        panel = self.build_panel()
        panel.adjustSize()
        corner = self.btn_menu.mapToGlobal(self.btn_menu.rect().bottomRight())
        panel.move(corner.x() - panel.width(), corner.y() + 4)
        panel.show()

    def _ask_name(self, title: str, text: str) -> Optional[str]:
        name, ok = QInputDialog.getText(self, title, "Name:", text=text)
        name = name.strip()
        return name if ok and name else None

    def save_as(self, name: str) -> bool:
        """Save the image settings as the preset *name*, replacing one of that name."""
        preset = ImagingPreset.from_settings(name, self._settings())
        if not save_preset(preset, self._state_for(True)):
            notification_service.show_toast(
                f"Could not save the preset {name}", "warning"
            )
            return False
        self.refresh()
        return True

    def _save_new(self) -> None:
        name = self._ask_name("Save imaging preset", f"Preset {len(self._presets) + 1}")
        if name is not None:
            self.save_as(name)

    def rename(self, old: str, new: str) -> None:
        rename_preset(old, new, self._state_for(True))
        self.refresh()

    def _rename(self, old: str) -> None:
        name = self._ask_name("Rename imaging preset", old)
        if name is not None:
            self.rename(old, name)

    def remove(self, name: str) -> None:
        remove_preset(name, self._state_for(True))
        self.refresh()


# Rows highlight under the pointer, like menu entries; their labels stay clear so
# the highlight shows through.
_ROW_STYLE = (
    "#presetRow { background: transparent; border-radius: 6px; }"
    f"#presetRow:hover {{ background: {BORDER_COLOR}; }}"
    "#presetRow QLabel { background: transparent; }"
    "#presetRow QToolButton { background: transparent; border: none; }"
)


class _PresetRow(QWidget):
    """A preset: a tick when the settings match it, its name and what it sets.
    A click picks it; under the pointer it offers update and remove, and a
    double-click on it renames it."""

    picked = Signal(object)  # the ImagingPreset
    update_requested = Signal(str)
    remove_requested = Signal(str)
    rename_requested = Signal(str)

    def __init__(self, preset: ImagingPreset, current: bool, fixed: bool) -> None:
        super().__init__()
        self.preset, self.name, self.fixed = preset, preset.name, fixed
        self.setObjectName("presetRow")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(_ROW_STYLE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 4, 4, 4)
        layout.setSpacing(6)
        tick = QLabel()
        tick.setFixedWidth(14)
        if current:
            tick.setPixmap(
                fibsem_icon("mdi:check", color=ACCENT_COLOR).pixmap(QSize(14, 14))
            )
        layout.addWidget(tick)
        text = QVBoxLayout()
        text.setSpacing(0)
        text.addWidget(QLabel(preset.name))
        summary = QLabel(preset.summary())
        summary.setObjectName("panelHint")
        text.addWidget(summary)
        layout.addLayout(text, 1)
        self.btn_update = IconToolButton(
            icon="mdi:content-save-outline",
            tooltip="Update to the current settings",
            size=20,
        )
        self.btn_update.clicked.connect(lambda: self.update_requested.emit(self.name))
        self.btn_remove = IconToolButton(icon="mdi:close", tooltip="Remove", size=20)
        self.btn_remove.clicked.connect(lambda: self.remove_requested.emit(self.name))
        for button in (self.btn_update, self.btn_remove):
            # kept in the layout while hidden, so the row does not jump on hover
            policy = button.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            button.setSizePolicy(policy)
            button.hide()
            layout.addWidget(button)
        self.setToolTip(
            "From the microscope configuration"
            if fixed
            else "Click to use, double-click to rename"
        )

    def enterEvent(self, event) -> None:
        if not self.fixed:
            self.btn_update.show()
            self.btn_remove.show()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self.btn_update.hide()
        self.btn_remove.hide()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.picked.emit(self.preset)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if not self.fixed:
            self.rename_requested.emit(self.name)


class PresetsPanel(QFrame):
    """The small panel under the presets icon: a row per preset and a Save button.
    Closes when anything in it is done, or on a click outside it."""

    picked = Signal(object)  # the ImagingPreset
    update_requested = Signal(str)
    remove_requested = Signal(str)
    rename_requested = Signal(str)
    save_requested = Signal()

    def __init__(
        self,
        presets: List[ImagingPreset],
        current: Optional[ImagingPreset],
        default: Optional[ImagingPreset] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("canvasPanel")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setStyleSheet(CANVAS_PANEL_STYLE)
        self.setFixedWidth(260)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(2)
        layout.addWidget(panel_header("mdi:bookmark-outline", "Presets"))
        layout.addSpacing(4)
        self.rows: List[_PresetRow] = []
        for preset in presets:
            row = _PresetRow(preset, preset is current, fixed=preset is default)
            for signal, out in (
                (row.picked, self.picked),
                (row.update_requested, self.update_requested),
                (row.remove_requested, self.remove_requested),
                (row.rename_requested, self.rename_requested),
            ):
                signal.connect(lambda value, out=out: self._done(out, value))
            layout.addWidget(row)
            self.rows.append(row)
        if not [p for p in presets if p is not default]:
            empty = QLabel("No presets yet")
            empty.setObjectName("panelHint")
            layout.addWidget(empty)
        layout.addSpacing(6)
        self.btn_save = QPushButton(
            fibsem_icon("mdi:plus", color=TEXT_COLOR), "Save current settings"
        )
        self.btn_save.clicked.connect(lambda: self._done(self.save_requested))
        layout.addWidget(self.btn_save)

    def _done(self, signal, *args) -> None:
        # closed first, so a dialog it leads to does not open under it
        self.close()
        signal.emit(*args)
