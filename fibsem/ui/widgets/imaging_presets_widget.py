"""The imaging presets control: a list to switch presets with, and a menu to save,
update, rename and remove them, as the first row of the Image panel.

Picking a preset puts its values in the image settings and leaves the rest (the
field of view, where the image is saved) as they are. The list names the preset
the settings match, and shows "None" when they match none. Presets are kept per
instrument (`fibsem.imaging.presets`).
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Callable, List, Optional

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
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
from fibsem.ui import notification_service
from fibsem.ui.utils import install_wheel_blocker
from fibsem.ui.widgets.custom_widgets import IconToolButton, align_form
from fibsem.ui.widgets.image_settings_widget import ImageSettingsWidget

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
    """The preset list and its menu, for one ImageSettingsWidget."""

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
        # The preset last picked or saved: the one the menu updates, renames and
        # removes, still after a setting is changed away from it.
        self._last: Optional[str] = None

        # A form row, lined up with the image settings below it.
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        align_form(layout)
        layout.addWidget(QLabel("Preset"), 0, 0)
        field = QHBoxLayout()
        field.setContentsMargins(0, 0, 0, 0)
        field.setSpacing(4)
        self.combo = QComboBox()
        self.combo.setPlaceholderText("None")
        self.combo.setToolTip("Imaging preset: pick one to use its settings")
        self.combo.activated.connect(self._on_picked)
        install_wheel_blocker(self.combo)
        field.addWidget(self.combo, 1)
        self.btn_menu = IconToolButton(
            icon="mdi:dots-horizontal", tooltip="Save, update, rename or remove presets"
        )
        self.btn_menu.clicked.connect(self._show_menu)
        field.addWidget(self.btn_menu)
        layout.addLayout(field, 0, 1)

        image_settings.settings_changed.connect(lambda _s: self.sync())
        self.refresh()

    # ── reading ───────────────────────────────────────────────────────────

    def presets(self) -> List[ImagingPreset]:
        return list(self._presets)

    def refresh(self) -> None:
        """Read the presets again and list them."""
        self._presets = load_presets(self._state_for(False))
        self.combo.blockSignals(True)
        self.combo.clear()
        for preset in self._presets:
            self.combo.addItem(preset.name)
            self.combo.setItemData(
                self.combo.count() - 1, preset.summary(), Qt.ItemDataRole.ToolTipRole
            )
        self.combo.blockSignals(False)
        self.sync()

    def current(self) -> Optional[ImagingPreset]:
        """The preset the image settings match, if any."""
        values = ImagingPreset.from_settings("", self._settings()).settings
        for preset in self._presets:
            if _same(preset.settings, values):
                return preset
        return None

    def sync(self) -> None:
        """Name the preset the settings match in the list, or none."""
        match = self.current()
        index = self._presets.index(match) if match is not None else -1
        self.combo.blockSignals(True)
        self.combo.setCurrentIndex(index)
        self.combo.blockSignals(False)

    def _settings(self):
        return deepcopy(self._image_settings.get_settings())

    # ── using one ─────────────────────────────────────────────────────────

    def apply(self, name: str) -> None:
        """Put the preset *name*'s values in the image settings."""
        preset = next((p for p in self._presets if p.name == name), None)
        if preset is None:
            return
        self._last = name
        settings = preset.apply_to(self._settings())
        self._image_settings.update_from_settings(settings)
        self._image_settings.settings_changed.emit(self._image_settings.get_settings())
        self.sync()

    def _on_picked(self, index: int) -> None:
        if 0 <= index < len(self._presets):
            self.apply(self._presets[index].name)

    # ── editing ───────────────────────────────────────────────────────────

    def _show_menu(self) -> None:
        menu = QMenu(self)
        menu.addAction("Save as a new preset…", self._save_new)
        current = self._selected()
        if current is not None:
            menu.addSeparator()
            menu.addAction(f"Update “{current.name}” to these settings", self._update)
            menu.addAction(f"Rename “{current.name}”…", self._rename)
            menu.addAction(f"Remove “{current.name}”", self._remove)
        menu.exec(self.btn_menu.mapToGlobal(self.btn_menu.rect().bottomLeft()))

    def _selected(self) -> Optional[ImagingPreset]:
        """The preset the settings match, else the one last picked or saved."""
        match = self.current()
        if match is not None:
            return match
        return next((p for p in self._presets if p.name == self._last), None)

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
        self._last = name
        self.refresh()
        return True

    def _save_new(self) -> None:
        name = self._ask_name("Save imaging preset", f"Preset {len(self._presets) + 1}")
        if name is not None:
            self.save_as(name)

    def _update(self) -> None:
        current = self._selected()
        if current is not None:
            self.save_as(current.name)

    def rename(self, old: str, new: str) -> None:
        if rename_preset(old, new, self._state_for(True)) and self._last == old:
            self._last = new
        self.refresh()

    def _rename(self) -> None:
        current = self._selected()
        if current is None:
            return
        name = self._ask_name("Rename imaging preset", current.name)
        if name is not None:
            self.rename(current.name, name)

    def remove(self, name: str) -> None:
        remove_preset(name, self._state_for(True))
        self.refresh()

    def _remove(self) -> None:
        current = self._selected()
        if current is not None:
            self.remove(current.name)
