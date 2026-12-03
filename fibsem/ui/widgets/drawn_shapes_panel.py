"""The list of drawn shapes, with one + button that adds or draws them.

A header with a + button over a row per shape: its kind, its size and a trash
button. The + menu adds a rectangle, circle or line at the pattern's point, or
arms a tool to draw one on the image. It knows only :mod:`fibsem.geometry.drawn`
shapes, so any editor of drawn shapes can host it; the canvas does the drawing,
and tells the panel through :meth:`set_shapes` and :meth:`select`.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from qtpy.QtCore import Qt, Signal
from qtpy.QtGui import QBrush, QColor
from qtpy.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fibsem.geometry import drawn
from fibsem.theme import tokens
from fibsem.ui.icon import fibsem_icon
from fibsem.ui.widgets.custom_widgets import IconToolButton

ICONS = {
    "rectangle": "mdi:rectangle-outline",
    "circle": "mdi:circle-outline",
    "line": "mdi:vector-line",
}
HELP = (
    "Click a shape to select it, drag to move it, Shift+drag to move all, drag "
    "a handle to resize. Delete removes it; right-click on the image adds, "
    "duplicates or removes."
)
_BTN = 24
_ROW = 26
_MAX_ROWS = 6


class DrawnShapesPanel(QWidget):
    """The shape list and its + menu."""

    tool_changed = Signal(object)  # the kind to draw, or None
    add_requested = Signal(str)  # a kind to add at the pattern's point
    selection_changed = Signal(object)  # the selected shape's index, or None
    shape_removed = Signal(int)

    COL_KIND, COL_SIZE, COL_REMOVE = range(3)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._tool: Optional[str] = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        header = QHBoxLayout()
        header.setContentsMargins(6, 0, 3, 0)
        title = QLabel("Shapes")
        title.setStyleSheet("font-weight: bold; background: transparent;")
        title.setToolTip(HELP)
        header.addWidget(title)
        header.addStretch(1)
        self.drawing = QLabel()  # "Drawing: Circle · Esc to stop"
        self.drawing.setStyleSheet(
            f"color: {tokens.ACCENT_COLOR}; background: transparent;"
        )
        self.drawing.hide()
        header.addWidget(self.drawing)
        self.btn_add = IconToolButton("mdi:plus", tooltip="Add a shape", size=_BTN)
        self.btn_add.clicked.connect(self._show_add_menu)
        header.addWidget(self.btn_add)
        layout.addLayout(header)

        self.list = QTableWidget(0, 3)
        self.list.setToolTip(HELP)
        self.list.horizontalHeader().hide()
        self.list.verticalHeader().hide()
        self.list.setShowGrid(False)
        self.list.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.list.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.verticalHeader().setDefaultSectionSize(_ROW)
        columns = self.list.horizontalHeader()
        columns.setSectionResizeMode(self.COL_KIND, QHeaderView.ResizeMode.Stretch)
        columns.setSectionResizeMode(
            self.COL_SIZE, QHeaderView.ResizeMode.ResizeToContents
        )
        columns.setSectionResizeMode(self.COL_REMOVE, QHeaderView.ResizeMode.Fixed)
        self.list.setColumnWidth(self.COL_REMOVE, _BTN + 6)
        self.list.setStyleSheet(
            f"QTableWidget {{ border: 1px solid {tokens.BORDER_COLOR};"
            " background: transparent; }"
            " QTableWidget::item { padding: 0 6px; }"
            f" QTableWidget::item:selected {{ background: {tokens.PRIMARY_ACCENT}; }}"
        )
        self.list.itemSelectionChanged.connect(self._on_row_changed)
        layout.addWidget(self.list)
        self._fit_height()

    # ── adding and drawing ────────────────────────────────────────────────

    def add_menu(self) -> QMenu:
        """The + menu: add each kind at the point, or draw it on the image."""
        menu = QMenu(self)
        for kind in drawn.KINDS:
            action = menu.addAction(fibsem_icon(ICONS[kind]), kind.capitalize())
            action.triggered.connect(lambda _=False, k=kind: self.add_requested.emit(k))
        menu.addSeparator()
        draw = menu.addMenu("Draw on Image")
        for kind in drawn.KINDS:
            action = draw.addAction(fibsem_icon(ICONS[kind]), kind.capitalize())
            action.setCheckable(True)
            action.setChecked(kind == self._tool)
            action.triggered.connect(
                lambda _=False, k=kind: self.set_tool(None if self._tool == k else k)
            )
        return menu

    def _show_add_menu(self) -> None:
        menu = self.add_menu()
        menu.exec(self.btn_add.mapToGlobal(self.btn_add.rect().bottomLeft()))

    def tool(self) -> Optional[str]:
        return self._tool

    def set_tool(self, kind: Optional[str]) -> None:
        """Arm the *kind* draw tool, or none."""
        if kind == self._tool:
            return
        self._tool = kind
        self.drawing.setText(
            f"Drawing: {kind.capitalize()} · Esc to stop" if kind else ""
        )
        self.drawing.setVisible(kind is not None)
        self.tool_changed.emit(kind)

    # ── shapes ────────────────────────────────────────────────────────────

    def set_shapes(self, shapes: Sequence[drawn.DrawnShape]) -> None:
        """Show *shapes*, keeping the selection where it still fits."""
        keep = self.selected()
        self.list.blockSignals(True)
        self.list.setRowCount(len(shapes))
        muted = QBrush(QColor(tokens.TEXT_MUTED_COLOR))
        for i, shape in enumerate(shapes):
            kind = drawn.kind_of(shape)
            name = QTableWidgetItem(fibsem_icon(ICONS[kind]), kind.capitalize())
            self.list.setItem(i, self.COL_KIND, name)
            size = QTableWidgetItem(drawn.size_text(shape))
            size.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            size.setForeground(muted)
            self.list.setItem(i, self.COL_SIZE, size)
            remove = IconToolButton(
                icon="mdi:trash-can-outline", tooltip="Remove shape", size=_BTN
            )
            remove.clicked.connect(lambda _=False, i=i: self.shape_removed.emit(i))
            self.list.setCellWidget(i, self.COL_REMOVE, remove)
        self.list.clearSelection()
        if keep is not None and keep < len(shapes):
            self.list.selectRow(keep)
        self.list.blockSignals(False)
        self._fit_height()

    def _fit_height(self) -> None:
        """As tall as its rows, up to a few; one row's height when empty."""
        rows = min(max(self.list.rowCount(), 1), _MAX_ROWS)
        self.list.setFixedHeight(rows * _ROW + 2 * self.list.frameWidth())

    def row_texts(self) -> List[Tuple[str, str]]:
        """Each row's (kind, size)."""
        return [
            (
                self.list.item(i, self.COL_KIND).text(),
                self.list.item(i, self.COL_SIZE).text(),
            )
            for i in range(self.list.rowCount())
        ]

    def selected(self) -> Optional[int]:
        rows = self.list.selectionModel().selectedRows()
        return rows[0].row() if rows else None

    def select(self, index: Optional[int]) -> None:
        """Select row *index* (None clears) without reporting it back."""
        self.list.blockSignals(True)
        self.list.clearSelection()
        if index is not None and 0 <= index < self.list.rowCount():
            self.list.selectRow(index)
        self.list.blockSignals(False)

    def _on_row_changed(self) -> None:
        self.selection_changed.emit(self.selected())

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
