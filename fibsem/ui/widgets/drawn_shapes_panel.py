"""The list of drawn shapes and the tools that draw them.

Three draw tools (rectangle, circle, line) and one row per shape, each with its
size and a trash button. It knows only :mod:`fibsem.geometry.drawn` shapes, so any
editor of drawn shapes can host it; the canvas does the drawing, and tells the
panel through :meth:`set_shapes` and :meth:`select`.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fibsem.geometry import drawn
from fibsem.ui.widgets.custom_widgets import IconToolButton

TOOLS = (
    ("rectangle", "mdi:rectangle-outline", "Draw a rectangle: drag corner to corner"),
    ("circle", "mdi:circle-outline", "Draw a circle: drag from its centre out"),
    ("line", "mdi:vector-line", "Draw a line: drag from start to end"),
)
_BTN = 24


class _ShapeRow(QWidget):
    def __init__(self, text: str, on_remove, parent=None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 0, 0, 0)
        self.label = QLabel(text)
        layout.addWidget(self.label, 1)
        self.btn_remove = IconToolButton(
            icon="mdi:trash-can-outline", tooltip="Remove shape", size=_BTN
        )
        self.btn_remove.clicked.connect(on_remove)
        layout.addWidget(self.btn_remove)


class DrawnShapesPanel(QWidget):
    """Draw tools and the shape list."""

    tool_changed = Signal(object)  # the kind to draw, or None
    selection_changed = Signal(object)  # the selected shape's index, or None
    shape_removed = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tool: Optional[str] = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        tools = QHBoxLayout()
        tools.setContentsMargins(0, 0, 0, 0)
        tools.addWidget(QLabel("Draw"))
        self.tool_buttons = {}
        for kind, icon, tip in TOOLS:
            btn = IconToolButton(icon=icon, tooltip=tip, checkable=True, size=_BTN)
            btn.clicked.connect(lambda _=False, k=kind: self._on_tool_clicked(k))
            tools.addWidget(btn)
            self.tool_buttons[kind] = btn
        tools.addStretch(1)
        layout.addLayout(tools)

        self.hint = QLabel(
            "Drag on the ion image to draw. Click a shape to select it, "
            "drag to move it, Shift+drag to move all. Delete removes it; Esc "
            "stops drawing. Right-click to add, duplicate or remove a shape."
        )
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color: gray;")
        layout.addWidget(self.hint)

        self.list = QListWidget()
        self.list.setMaximumHeight(140)
        self.list.currentRowChanged.connect(self._on_row_changed)
        layout.addWidget(self.list)

    # ── tools ─────────────────────────────────────────────────────────────

    def tool(self) -> Optional[str]:
        return self._tool

    def set_tool(self, kind: Optional[str]) -> None:
        """Arm the *kind* draw tool, or none."""
        if kind == self._tool:
            return
        self._tool = kind
        for k, btn in self.tool_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(k == kind)
            btn.blockSignals(False)
        self.tool_changed.emit(kind)

    def _on_tool_clicked(self, kind: str) -> None:
        self.set_tool(None if self._tool == kind else kind)

    # ── shapes ────────────────────────────────────────────────────────────

    def set_shapes(self, shapes: Sequence[drawn.DrawnShape]) -> None:
        """Show *shapes*, keeping the selection where it still fits."""
        keep = self.selected()
        self.list.blockSignals(True)
        self.list.clear()
        for i, shape in enumerate(shapes):
            item = QListWidgetItem()
            row = _ShapeRow(
                f"{drawn.kind_of(shape).capitalize()}  {drawn.size_text(shape)}",
                lambda _=False, i=i: self.shape_removed.emit(i),
            )
            item.setSizeHint(row.sizeHint())
            self.list.addItem(item)
            self.list.setItemWidget(item, row)
        if keep is not None and keep < len(shapes):
            self.list.setCurrentRow(keep)
        self.list.blockSignals(False)

    def row_texts(self) -> List[str]:
        return [
            self.list.itemWidget(self.list.item(i)).label.text()
            for i in range(self.list.count())
        ]

    def selected(self) -> Optional[int]:
        row = self.list.currentRow()
        return row if row >= 0 else None

    def select(self, index: Optional[int]) -> None:
        """Select row *index* (None clears) without reporting it back."""
        self.list.blockSignals(True)
        if index is None or not 0 <= index < self.list.count():
            self.list.setCurrentRow(-1)
            self.list.clearSelection()
        else:
            self.list.setCurrentRow(index)
        self.list.blockSignals(False)

    def _on_row_changed(self, row: int) -> None:
        self.selection_changed.emit(row if row >= 0 else None)

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt)
        if event.key() == Qt.Key.Key_Escape and self._tool is not None:
            self.set_tool(None)
            return
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            index = self.selected()
            if index is not None:
                self.shape_removed.emit(index)
                return
        super().keyPressEvent(event)
