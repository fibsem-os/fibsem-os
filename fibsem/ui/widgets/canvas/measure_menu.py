"""The Measure button's panel: the canvas tools that measure what is on screen.

The ruler, the loupe and the image stats each used to be a toolbar button of their
own. They are one kind of thing -- a way of reading the picture rather than changing
it -- so they sit in one panel under one button, each with its key beside it.

A tool is a checkable row (:meth:`MeasureMenu.add_tool`) that the canvas owns and
switches as it did its own button: ``row.isChecked()`` says whether the tool is on,
and a host that hides a row (``canvas.btn_toggle_ruler.hide()``) takes that tool off
the canvas. :attr:`MeasureMenu.changed` fires when a row is switched, shown or hidden,
or the panel opens or closes, so the canvas can keep its button in step.
"""

from __future__ import annotations

from typing import Callable, List, Optional

from qtpy.QtCore import QEvent, QObject, QSize, Qt, Signal
from qtpy.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from fibsem.theme.tokens import GRAY_TEXT_COLOR, TEXT_COLOR
from fibsem.ui.icon import fibsem_icon
from fibsem.ui.widgets.canvas.overlay_controls import CanvasPopover, panel_header

# Each row reads as a menu entry: its name on the left, its key on the right.
_ROW_STYLE = "QPushButton { text-align: left; padding: 5px 8px; }"


class MeasureMenu(CanvasPopover):
    """The panel under the Measure button, with one row per tool."""

    changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        body = QWidget()
        super().__init__(body, parent)
        self.setFixedWidth(184)
        self._layout = QVBoxLayout(body)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        self._layout.addWidget(panel_header("mdi:ruler", "Measure"))
        self._layout.addSpacing(4)
        self._tools: List[QPushButton] = []

    def add_tool(
        self, icon_name: str, label: str, key: str, callback: Callable[[], None]
    ) -> QPushButton:
        """Add a checkable row: *callback* runs when it is clicked, after the panel
        closes, and reads ``row.isChecked()`` for whether the tool is now on."""
        row = QPushButton(fibsem_icon(icon_name, color=TEXT_COLOR), label)
        row.setIconSize(QSize(14, 14))
        row.setCheckable(True)
        row.setCursor(Qt.CursorShape.PointingHandCursor)
        row.setToolTip(f"{label} ({key})")
        row.setStyleSheet(_ROW_STYLE)
        hint = QHBoxLayout(row)  # the key, inside the row so it hides with it
        hint.setContentsMargins(0, 0, 8, 0)
        hint.addStretch()
        key_label = QLabel(key)
        key_label.setObjectName("panelHint")
        key_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        hint.addWidget(key_label)
        # On a lit row the muted hint all but vanishes, so it takes the row's text.
        row.toggled.connect(
            lambda on: key_label.setStyleSheet(
                f"color: {GRAY_TEXT_COLOR};" if on else ""
            )
        )

        def _clicked() -> None:
            self.set_open(False)
            callback()

        row.clicked.connect(_clicked)
        row.toggled.connect(self.changed)
        row.installEventFilter(self)
        self._layout.addWidget(row)
        self._tools.append(row)
        return row

    def tools(self) -> List[QPushButton]:
        """Every row, hidden ones included."""
        return list(self._tools)

    def any_shown(self) -> bool:
        return any(not row.isHidden() for row in self._tools)

    def any_on(self) -> bool:
        return any(row.isChecked() and not row.isHidden() for row in self._tools)

    def set_open(self, open_: bool, anchor: Optional[QWidget] = None) -> None:
        super().set_open(open_, anchor)
        self.changed.emit()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent):
            self.changed.emit()
        return super().eventFilter(watched, event)
