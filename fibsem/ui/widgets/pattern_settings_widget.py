from __future__ import annotations

import logging
from copy import deepcopy
from typing import List, Optional

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QLabel,
    QVBoxLayout,
    QWidget,
)

from fibsem.microscope import FibsemMicroscope
from fibsem.milling.patterning import get_pattern, get_pattern_names
from fibsem.milling.patterning.base import BasePattern
from fibsem.ui.widgets.custom_widgets import FormGrid, align_form
from fibsem.ui.widgets.drawn_shapes_panel import DrawnShapesPanel
from fibsem.ui.widgets.form_builder import AdvancedRows, Row, build_control
from fibsem.ui.widgets.pattern_combo import PatternComboBox

logger = logging.getLogger(__name__)


class FibsemPatternSettingsWidget(AdvancedRows, QWidget):
    """Metadata-driven form widget for any BasePattern subclass.

    Selecting a different pattern type from the combobox rebuilds the form.
    """

    pattern_changed = Signal(object)  # BasePattern

    def __init__(
        self,
        microscope: FibsemMicroscope,
        pattern: BasePattern,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.microscope = microscope
        self._pattern = pattern
        self._advanced_visible = False
        self._rows: List[Row] = []

        self._setup_ui()
        self._connect_signals()
        self._build_controls(pattern)

    # ------------------------------------------------------------------
    # UI Setup
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)

        # Pattern type selector — fixed row, not rebuilt
        type_form = FormGrid()
        type_form.setContentsMargins(0, 0, 0, 0)
        self._type_combo = PatternComboBox(
            get_pattern_names(), value=self._pattern.name, filterable=True
        )
        type_form.addRow("Pattern", self._type_combo)
        align_form(type_form)
        outer.addLayout(type_form)

        # Field form — rebuilt on type change
        self._fields_form = FormGrid()
        self._fields_form.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(self._fields_form)

        # The draw tools and shape list, for a pattern made of drawn shapes
        self.drawn_panel = DrawnShapesPanel()
        self.drawn_panel.shape_removed.connect(self._on_shape_removed)
        outer.addWidget(self.drawn_panel)

    def _connect_signals(self) -> None:
        self._type_combo.currentIndexChanged.connect(self._on_type_changed)

    # ------------------------------------------------------------------
    # Control building
    # ------------------------------------------------------------------

    def _build_controls(self, pattern: BasePattern) -> None:
        """Clear and rebuild the fields form for the given pattern."""
        # Clear rows BEFORE removing form widgets: if Qt moves focus during removeRow(),
        # a re-entrant set_pattern() call would iterate self._rows and call
        # blockSignals() on already-deleted C++ wrappers → seg fault.
        self._rows.clear()
        while self._fields_form.rowCount():
            self._fields_form.removeRow(0)

        for field_name, spec in pattern.params.items():
            if spec.hidden:
                continue

            control = build_control(
                spec,
                getattr(pattern, field_name),
                resolve_choices=self._instrument_choices,
                read_only_fallback=False,
            )
            if control is None:
                logger.warning("Control for '%s' is unsupported", field_name)
                continue

            label = QLabel(spec.label or field_name.replace("_", " ").title())
            tooltip = spec.doc
            if tooltip:
                label.setToolTip(tooltip)
                control.widget.setToolTip(tooltip)

            self._fields_form.addRow(label, control.widget)
            control.connect(self._on_changed)
            self._rows.append(
                Row(
                    label=label,
                    control=control,
                    field=field_name,
                    advanced=spec.advanced,
                )
            )

        align_form(self._fields_form)
        self._update_visibility()
        self._sync_drawn_panel(pattern)

    def _sync_drawn_panel(self, pattern: BasePattern) -> None:
        shapes = getattr(pattern, "drawn", None)
        self.drawn_panel.setVisible(shapes is not None)
        if shapes is None:
            self.drawn_panel.set_tool(None)
            return
        self.drawn_panel.set_shapes(shapes)

    def _on_shape_removed(self, index: int) -> None:
        shapes = getattr(self._pattern, "drawn", None)
        if shapes is None or not 0 <= index < len(shapes):
            return
        del shapes[index]
        self.drawn_panel.select(None)
        self.drawn_panel.set_shapes(shapes)
        self.pattern_changed.emit(self.get_pattern())

    def _instrument_choices(self, parameter: str):
        """The choices of a field the instrument decides: the milling service's for
        the pattern field (named as its microscope parameter), else none: the
        pattern fields are not beam parameters."""
        milling = getattr(self.microscope, "milling", None)
        if milling is not None:
            supported = milling.supported_pattern_settings().get(parameter)
            if supported is not None and supported.choices is not None:
                return list(supported.choices)
        return []

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_type_changed(self) -> None:
        name = self._type_combo.value()
        if name is None or name == self._pattern.name:
            return
        new_pattern = get_pattern(name)
        self._pattern = new_pattern
        self._build_controls(new_pattern)
        self.pattern_changed.emit(new_pattern)

    def _on_changed(self) -> None:
        self.pattern_changed.emit(self.get_pattern())

    # ------------------------------------------------------------------
    # Visibility
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_pattern(self) -> BasePattern:
        pattern = deepcopy(self._pattern)
        for row in self._rows:
            value = row.control.read()
            # A combobox with nothing selected reads None; writing that would
            # replace a real setting with nothing.
            if value is not None:
                setattr(pattern, row.field, value)
        return pattern

    def set_pattern(self, pattern: BasePattern) -> None:
        type_changed = pattern.name != self._pattern.name
        self._pattern = pattern

        if type_changed:
            self._type_combo.blockSignals(True)
            self._type_combo.set_value(pattern.name)
            self._type_combo.blockSignals(False)
            self._build_controls(pattern)
            return  # _build_controls already reads values from pattern

        # Same type — just update control values. Every control is blocked
        # before any is written, so a mid-write signal cannot read a form that
        # is half updated.
        for row in self._rows:
            row.control.set_blocked(True)
        try:
            for row in self._rows:
                row.control.write(getattr(pattern, row.field))
        finally:
            for row in self._rows:
                row.control.set_blocked(False)
        self._sync_drawn_panel(pattern)
