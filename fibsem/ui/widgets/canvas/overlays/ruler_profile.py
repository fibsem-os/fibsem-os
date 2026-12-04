"""The intensity along the ruler: a small plot at the canvas's bottom left while the
ruler is on, from its first end (left) to its second (right), with the line's
minimum, mean and maximum under it. Read from the image as given, not as drawn, so
the contrast settings do not change it."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QPainter, QPainterPath, QPen
from qtpy.QtWidgets import QWidget

from fibsem.theme.tokens import BORDER_COLOR, SURFACE_COLOR, TEXT_MUTED_COLOR

_WIDTH, _HEIGHT = 220, 78
_PLOT_HEIGHT = 56
_MARGIN = 4
# Clear of the info bar under it, which sits in the same corner.
_ABOVE_INFO = 26
_GAP = 6


def place_bottom_left(parent: QWidget) -> None:
    """Lay out *parent*'s bottom-left panels (the loupe, the ruler's profile) left
    to right by their ``bottom_left_order``, bottom-aligned above the info bar."""
    panels = [
        child
        for child in parent.findChildren(
            QWidget, options=Qt.FindChildOption.FindDirectChildrenOnly
        )
        if hasattr(child, "bottom_left_order") and not child.isHidden()
    ]
    x = _MARGIN
    for panel in sorted(panels, key=lambda p: getattr(p, "bottom_left_order", 0)):
        panel.move(x, parent.height() - panel.height() - _ABOVE_INFO)
        x += panel.width() + _GAP


def line_profile(
    frame: np.ndarray, p1: Sequence[float], p2: Sequence[float]
) -> Optional[np.ndarray]:
    """*frame*'s values from *p1* to *p2* (x, y in pixels), one sample per pixel of
    length, nearest pixel; None for a colour frame or a line under a pixel long."""
    if frame.ndim != 2:
        return None
    length = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    n = int(length) + 1
    if n < 2:
        return None
    h, w = frame.shape
    xs = np.clip(np.rint(np.linspace(p1[0], p2[0], n)).astype(int), 0, w - 1)
    ys = np.clip(np.rint(np.linspace(p1[1], p2[1], n)).astype(int), 0, h - 1)
    return frame[ys, xs].astype(np.float64)


class RulerProfile(QWidget):
    """The profile plot, a child of the canvas it reads."""

    bottom_left_order = 1  # right of the loupe

    def __init__(self, color: str, parent: QWidget) -> None:
        super().__init__(parent)
        self._color = color
        self._values: Optional[np.ndarray] = None
        self.setFixedSize(_WIDTH, _HEIGHT)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()

    @property
    def values(self) -> Optional[np.ndarray]:
        return self._values

    def show_profile(self, values: Optional[np.ndarray]) -> None:
        """Plot *values*, or hide with None."""
        self._values = values
        if values is None or values.size < 2:
            self.hide()
            return
        self.show()
        parent = self.parentWidget()
        if parent is not None:
            place_bottom_left(parent)
        self.raise_()
        self.update()

    def paintEvent(self, _event) -> None:
        values = self._values
        if values is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        background = QColor(SURFACE_COLOR)
        background.setAlphaF(0.88)
        painter.setPen(QPen(QColor(BORDER_COLOR), 1))
        painter.setBrush(background)
        painter.drawRoundedRect(frame, 6, 6)

        plot = QRectF(8, 6, _WIDTH - 16, _PLOT_HEIGHT - 10)
        lo, hi = float(values.min()), float(values.max())
        span = hi - lo or 1.0
        n = len(values)
        path = QPainterPath()
        for i, v in enumerate(values):
            point = QPointF(
                plot.left() + i / (n - 1) * plot.width(),
                plot.bottom() - (v - lo) / span * plot.height(),
            )
            if i == 0:
                path.moveTo(point)
            else:
                path.lineTo(point)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(self._color), 1.3))
        painter.drawPath(path)

        painter.setPen(QColor(TEXT_MUTED_COLOR))
        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        whole = float(values.max()).is_integer() and float(values.min()).is_integer()
        fmt = "{:.0f}" if whole and span > 10 else "{:.3g}"
        mean = float(values.mean())
        text = f"Min {fmt.format(lo)}   Mean {fmt.format(mean)}   Max {fmt.format(hi)}"
        painter.drawText(
            QRectF(8, _PLOT_HEIGHT - 2, _WIDTH - 16, _HEIGHT - _PLOT_HEIGHT),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            text,
        )
        painter.end()
