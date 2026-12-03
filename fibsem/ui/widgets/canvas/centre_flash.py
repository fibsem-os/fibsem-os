"""A value flashed at the top centre of a canvas, where the eye already is.

For a value the person is setting by hand on the canvas (the size an edge drag
gives a pattern): larger than the status corner's chip, and over the image
rather than in the toolbar row, so it is read without looking away. It fades
a moment after the last update.
"""

from __future__ import annotations

from qtpy.QtCore import QEvent, QObject, Qt, QTimer
from qtpy.QtWidgets import QLabel, QWidget

from fibsem.theme.tokens import CANVAS_BG, PRIMARY_ACCENT

_STYLE = (
    f"QLabel {{{{ background: {CANVAS_BG}; color: #f2f2f2;"
    " border: 2px solid {border}; border-radius: 4px;"
    " padding: 4px 12px; font-size: 16px; font-weight: 600; }}"
)
_TOP = 44  # below the canvas's toolbar row, logical pixels


class CentreFlash(QObject):
    """One flashing label on *canvas*; call :meth:`show` for each new value."""

    def __init__(self, canvas: QWidget) -> None:
        super().__init__(canvas)
        self._canvas = canvas
        self._label = QLabel("", canvas)
        self._label.setStyleSheet(_STYLE.format(border=PRIMARY_ACCENT))
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # read, not operated: a click there reaches the canvas underneath
        self._label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._label.hide()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._label.hide)
        canvas.installEventFilter(self)

    @property
    def text(self) -> str:
        return "" if self._label.isHidden() else self._label.text()

    def show(
        self, text: str, duration_ms: int = 1500, border: str = PRIMARY_ACCENT
    ) -> None:
        """Show *text*, framed in *border* (the colour of what it is about)."""
        self._label.setStyleSheet(_STYLE.format(border=border))
        self._label.setText(text)
        self._label.adjustSize()
        self._place()
        self._label.show()
        self._label.raise_()
        self._timer.start(duration_ms)

    def _place(self) -> None:
        width = self._label.width()
        self._label.move(max(0, (self._canvas.width() - width) // 2), _TOP)

    def eventFilter(self, obj, event) -> bool:
        if obj is self._canvas and event.type() == QEvent.Type.Resize:
            self._place()
        return False
