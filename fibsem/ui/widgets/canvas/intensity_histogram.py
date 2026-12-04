"""A small intensity histogram of one image, drawn with QPainter so it can redraw on
every live frame.

Counts are on a log scale, so the few bright pixels of a sharp feature still show
beside the dark background. Two lines mark the contrast limits the image is shown at.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QPainter, QPainterPath, QPen
from qtpy.QtWidgets import QSizePolicy, QWidget

from fibsem.theme.tokens import ACCENT_COLOR, BORDER_COLOR, TEXT_MUTED_COLOR

BINS = 128
# Enough pixels for the shape of the histogram; a full 2048 x 2048 frame would cost
# far more than the frame takes to draw.
MAX_SAMPLES = 250_000


def histogram(
    data: np.ndarray, bins: int = BINS, max_samples: int = MAX_SAMPLES
) -> Tuple[np.ndarray, float, float]:
    """The counts of *data* in *bins* even bins from its minimum to its maximum, and
    that minimum and maximum. A large 2-D image is strided down to about
    *max_samples* pixels first, but the minimum and maximum are of every pixel."""
    data = np.asarray(data)
    lo, hi = float(np.min(data)), float(np.max(data))
    if data.ndim == 2 and data.size > max_samples:
        step = int(np.ceil(np.sqrt(data.size / max_samples)))
        data = data[::step, ::step]
    top = hi if hi > lo else lo + 1.0
    counts, _ = np.histogram(data, bins=bins, range=(lo, top))
    return counts, lo, hi


class IntensityHistogram(QWidget):
    """One image's intensity histogram, with its contrast limits marked."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(56)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._counts: Optional[np.ndarray] = None
        self._lo = 0.0
        self._hi = 1.0
        self._clim: Optional[Tuple[float, float]] = None
        self._color = QColor(ACCENT_COLOR)

    @property
    def counts(self) -> Optional[np.ndarray]:
        return self._counts

    @property
    def data_range(self) -> Tuple[float, float]:
        return (self._lo, self._hi)

    @property
    def clim(self) -> Optional[Tuple[float, float]]:
        return self._clim

    def set_image(
        self,
        data: Optional[np.ndarray],
        clim: Optional[Tuple[float, float]] = None,
        color: Optional[str] = None,
    ) -> None:
        """Show *data*'s histogram, its contrast limits *clim*, in *color*; nothing
        when *data* is None or empty."""
        if data is None or np.asarray(data).size == 0:
            self._counts = None
        else:
            self._counts, self._lo, self._hi = histogram(data)
        self._clim = clim
        if color:
            self._color = QColor("white" if color == "gray" else color)
        self.update()

    def _x(self, value: float, width: float) -> float:
        span = self._hi - self._lo
        if span <= 0:
            return 0.0
        return (value - self._lo) / span * width

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor(BORDER_COLOR), 1))
        painter.drawRoundedRect(rect, 4, 4)
        if self._counts is None or not self._counts.any():
            painter.setPen(QColor(TEXT_MUTED_COLOR))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "No image")
            painter.end()
            return

        area = rect.adjusted(2, 3, -2, -2)
        heights = np.log1p(self._counts.astype(np.float64))
        heights /= heights.max()
        n = len(heights)
        path = QPainterPath(QPointF(area.left(), area.bottom()))
        for i, h in enumerate(heights):
            x0 = area.left() + i / n * area.width()
            x1 = area.left() + (i + 1) / n * area.width()
            y = area.bottom() - h * area.height()
            path.lineTo(QPointF(x0, y))
            path.lineTo(QPointF(x1, y))
        path.lineTo(QPointF(area.right(), area.bottom()))
        path.closeSubpath()
        fill = QColor(self._color)
        fill.setAlphaF(0.55)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawPath(path)

        if self._clim is not None:
            painter.setPen(QPen(QColor(TEXT_MUTED_COLOR), 1, Qt.PenStyle.DashLine))
            for value in self._clim:
                x = area.left() + self._x(value, area.width())
                x = min(max(x, area.left()), area.right())
                painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
        painter.end()
