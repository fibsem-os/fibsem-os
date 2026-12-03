"""The milling pattern picker: patterns under headings, readable names, and
typing to filter.

The value is the pattern's saved name (``SerialSection``); only what is shown
changes (``Serial Section``, under "Lamella"). Patterns not in a group here, a
plugin's for one, are listed last under "More".
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from qtpy.QtCore import QStringListModel, Qt
from qtpy.QtGui import QBrush, QColor
from qtpy.QtWidgets import QCompleter, QStyledItemDelegate

from fibsem.theme import tokens
from fibsem.ui.widgets.custom_widgets import ValueComboBox

# Each group's patterns in the order shown: the common ones first.
GROUPS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Basic", ("Rectangle", "Circle", "Line", "Custom")),
    (
        "Lamella",
        (
            "Trench",
            "TrapezoidTrench",
            "Horseshoe",
            "HorseshoeVertical",
            "Undercut",
            "MicroExpansion",
            "WaffleNotch",
            "SerialSection",
        ),
    ),
    ("Fiducial", ("Fiducial", "Dotted Fiducial")),
    (
        "Other",
        (
            "ArrayPattern",
            "Bitmap",
            "CircularSuspension",
            "Clover",
            "Ruler",
            "TrenchBitmap",
            "TriForce",
        ),
    ),
)
_LABELS = {"ArrayPattern": "Array", "TriForce": "TriForce"}


def label(name: str) -> str:
    """A pattern's name as shown: words split, ``ArrayPattern`` as ``Array``."""
    if name in _LABELS:
        return _LABELS[name]
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)


def grouped(names: Iterable[str]) -> List[Tuple[str, List[str]]]:
    """*names* under their headings, in the order shown; empty groups dropped."""
    names = list(names)
    known = set()
    out = []
    for heading, members in GROUPS:
        known.update(members)
        present = [n for n in members if n in names]
        if present:
            out.append((heading, present))
    rest = sorted((n for n in names if n not in known), key=str.lower)
    if rest:
        out.append(("More", rest))
    return out


class _IndentDelegate(QStyledItemDelegate):
    """Patterns sit indented under their heading."""

    INDENT = 14

    def initStyleOption(self, option, index) -> None:  # noqa: N802 (Qt)
        super().initStyleOption(option, index)
        if index.data(Qt.ItemDataRole.UserRole) is not None:
            option.rect.adjust(self.INDENT, 0, 0, 0)


class PatternComboBox(ValueComboBox):
    """A combobox of pattern names under headings; with *filterable*, typing
    in it lists the patterns whose name contains what was typed."""

    def __init__(
        self,
        names: Sequence[str],
        value: Optional[str] = None,
        filterable: bool = False,
        parent=None,
    ) -> None:
        super().__init__(parent=parent)
        self._labels: Dict[str, str] = {}
        for i, (heading, members) in enumerate(grouped(names)):
            if i:
                self.insertSeparator(self.count())
            self.addItem(heading.upper(), None)
            item = self.model().item(self.count() - 1)
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            font = item.font()
            font.setBold(True)
            font.setPointSizeF(font.pointSizeF() * 0.85)
            item.setFont(font)
            item.setForeground(QBrush(QColor(tokens.ACCENT_COLOR)))
            item.setBackground(QBrush(QColor(tokens.ROW_ALT_COLOR)))
            for name in members:
                self.addItem(label(name), name)
                self._labels[label(name)] = name
        self.setItemDelegate(_IndentDelegate(self))
        self.setMaxVisibleItems(40)
        if filterable:
            self._make_filterable()
        if value is not None:
            self.set_value(value)
        else:
            self._select_first_pattern()

    def _select_first_pattern(self) -> None:
        for i in range(self.count()):
            if self.itemData(i) is not None:
                self.setCurrentIndex(i)
                return

    def _make_filterable(self) -> None:
        self.setEditable(True)
        self.setInsertPolicy(ValueComboBox.InsertPolicy.NoInsert)
        self._filter_model = QStringListModel(list(self._labels), self)
        completer = QCompleter(self._filter_model, self)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setCompletionMode(QCompleter.CompletionMode.PopupCompletion)
        completer.activated.connect(self._on_completed)
        self.setCompleter(completer)
        self.lineEdit().setPlaceholderText("Type to filter")
        self.lineEdit().editingFinished.connect(self._show_current)
        self.currentIndexChanged.connect(self._show_current)
        self._show_current()

    def _on_completed(self, text: str) -> None:
        name = self._labels.get(text)
        if name is not None:
            self.set_value(name)
        self._show_current()

    def _show_current(self, *_) -> None:
        """The edit shows the chosen pattern's name, not a half-typed filter."""
        edit = self.lineEdit()
        if edit is None:
            return
        name = self.value()
        text = label(name) if name is not None else ""
        if edit.text() != text:
            edit.setText(text)

    def value(self):
        data = self.currentData()
        return data if isinstance(data, str) else None
