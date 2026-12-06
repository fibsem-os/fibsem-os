"""The intensity along the ruler: a small plot at the canvas's bottom left while the
ruler is on, from its first end (left) to its second (right), with the line's
minimum, mean and maximum under it, and the width of its sharpest edge (10 to 90%),
a rough check of focus or resolution. Read from the image as given, not as drawn,
so the contrast settings do not change it."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QPainter, QPainterPath, QPen
from qtpy.QtWidgets import QWidget

from fibsem.theme.tokens import BORDER_COLOR, SURFACE_COLOR, TEXT_MUTED_COLOR
from fibsem.utils import format_distance

_WIDTH, _HEIGHT = 220, 92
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


def edge_width(values: np.ndarray) -> Optional[Tuple[float, float]]:
    """Where the sharpest edge of *values* rises (or falls) from 10% to 90% of the
    line's range, as fractional sample positions (start, end), start < end; None
    when there is no edge to measure. The edge and the range are found on lightly
    smoothed values, so one noisy pixel is not taken for either."""
    n = values.size
    if n < 5:
        return None
    padded = np.pad(values.astype(np.float64), 1, mode="edge")
    smooth = np.convolve(padded, np.ones(3) / 3.0, mode="valid")
    lo, hi = float(smooth.min()), float(smooth.max())
    if hi - lo <= 0:
        return None
    i = int(np.argmax(np.abs(np.diff(smooth))))
    falling = smooth[i + 1] < smooth[i]
    # the crossings on the values themselves: smoothing would widen a sharp edge
    t = (values.astype(np.float64) - lo) / (hi - lo)
    if falling:  # measured as a rising edge on the reversed line
        t, i = t[::-1], n - 2 - i
    # The last 10% point before the edge's first 90% one, then the first 90% point
    # after that: so each crossing lies between a sample under it and one over it.
    above = np.nonzero(t[i + 1 :] >= 0.9)[0]
    if above.size == 0:
        return None
    below = np.nonzero(t[: int(above[0]) + i + 1] <= 0.1)[0]
    if below.size == 0:
        return None
    j = int(below[-1])
    k = int(np.nonzero(t[j + 1 :] >= 0.9)[0][0]) + j + 1
    a = j + (0.1 - t[j]) / (t[j + 1] - t[j])
    b = (k - 1) + (0.9 - t[k - 1]) / (t[k] - t[k - 1])
    if falling:
        a, b = (n - 1) - b, (n - 1) - a
    return a, b


class RulerProfile(QWidget):
    """The profile plot, a child of the canvas it reads."""

    bottom_left_order = 1  # right of the loupe

    def __init__(self, color: str, parent: QWidget) -> None:
        super().__init__(parent)
        self._color = color
        self._values: Optional[np.ndarray] = None
        self._spacing: Optional[float] = None  # metres between samples, if known
        self._edge: Optional[Tuple[float, float]] = None
        self.setFixedSize(_WIDTH, _HEIGHT)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()

    @property
    def values(self) -> Optional[np.ndarray]:
        return self._values

    @property
    def edge(self) -> Optional[Tuple[float, float]]:
        return self._edge

    def show_profile(
        self, values: Optional[np.ndarray], spacing: Optional[float] = None
    ) -> None:
        """Plot *values*, *spacing* metres apart (None: in samples), or hide with
        None."""
        self._values = values
        self._spacing = spacing
        self._edge = None if values is None else edge_width(values)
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
        edge = self._edge
        if edge is not None:  # the edge measured, shaded
            wash = QColor(self._color)
            wash.setAlphaF(0.18)
            x0 = plot.left() + edge[0] / (n - 1) * plot.width()
            x1 = plot.left() + edge[1] / (n - 1) * plot.width()
            painter.fillRect(
                QRectF(x0, plot.top(), max(x1 - x0, 1.0), plot.height()), wash
            )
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
        row = (_HEIGHT - _PLOT_HEIGHT) / 2
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        painter.drawText(QRectF(8, _PLOT_HEIGHT - 4, _WIDTH - 16, row), left, text)
        painter.drawText(
            QRectF(8, _PLOT_HEIGHT - 4 + row, _WIDTH - 16, row), left, self.edge_text()
        )
        painter.end()

    def edge_text(self) -> str:
        """The sharpest edge's 10 to 90% width, or that there is none."""
        if self._edge is None:
            return "Edge —"
        width = self._edge[1] - self._edge[0]
        if self._spacing:
            return f"Edge {format_distance(width * self._spacing)} (10–90%)"
        return f"Edge {width:.1f} px (10–90%)"
