"""A small intensity histogram of one image, drawn with QPainter so it can redraw on
every live frame.

It spans the camera's full range, 0 to the value a pixel saturates at, so it shows how
much of the range an exposure uses; a click zooms it to the image's own range, where a
sharpening image's bright tail is easier to see. Counts are on a log scale, so the few
bright pixels of a sharp feature still show beside the dark background. Two dashed
lines mark the contrast limits, and a curve between them how intensity maps to
brightness under the gamma.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QPainter, QPainterPath, QPen
from qtpy.QtWidgets import QSizePolicy, QWidget

from fibsem.theme.tokens import (
    ACCENT_COLOR,
    BORDER_COLOR,
    ERROR_COLOR,
    TEXT_MUTED_COLOR,
    TEXT_STRONG_COLOR,
)

BINS = 128
# Enough pixels for the shape of the histogram; a full 2048 x 2048 frame would cost
# far more than the frame takes to draw.
MAX_SAMPLES = 250_000


@dataclass(frozen=True)
class Histogram:
    """An image's counts over *span*, with its minimum and maximum (of every pixel)
    and the share of pixels at or above the saturation value."""

    counts: np.ndarray
    span: Tuple[float, float]
    minimum: float
    maximum: float
    saturated: float = 0.0


def full_scale_of(data: np.ndarray) -> Optional[float]:
    """The largest value *data*'s type holds, for an 8- or 16-bit image; None
    otherwise, as a float or wider image says nothing of the camera's range."""
    dtype = np.asarray(data).dtype
    if dtype in (np.uint8, np.uint16):
        return float(np.iinfo(dtype).max)
    return None


def histogram(
    data: np.ndarray,
    span: Optional[Tuple[float, float]] = None,
    saturation: Optional[float] = None,
    bins: int = BINS,
    max_samples: int = MAX_SAMPLES,
) -> Histogram:
    """*data*'s counts in *bins* even bins over *span*, its minimum to its maximum
    when None. A large 2-D image is strided down to about *max_samples* pixels for
    the counts and the saturated share; the minimum and maximum are of every pixel."""
    data = np.asarray(data)
    lo, hi = float(np.min(data)), float(np.max(data))
    if data.ndim == 2 and data.size > max_samples:
        step = int(np.ceil(np.sqrt(data.size / max_samples)))
        data = data[::step, ::step]
    start, stop = span if span is not None else (lo, hi)
    if stop <= start:
        stop = start + 1.0
    counts, _ = np.histogram(data, bins=bins, range=(start, stop))
    saturated = 0.0
    if saturation is not None and hi >= saturation:
        saturated = float(np.count_nonzero(data >= saturation)) / data.size
    return Histogram(counts, (start, stop), lo, hi, saturated)


class IntensityHistogram(QWidget):
    """One image's intensity histogram, with its contrast limits and gamma. Emits
    :attr:`span_changed` when a click switches between the full and the image's own
    range."""

    span_changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(56)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._hist: Optional[Histogram] = None
        self._clim: Optional[Tuple[float, float]] = None
        self._gamma = 1.0
        self._full_scale: Optional[float] = None
        self.zoomed = False  # True: the image's own range, not the full one

    @property
    def result(self) -> Optional[Histogram]:
        return self._hist

    @property
    def counts(self) -> Optional[np.ndarray]:
        return None if self._hist is None else self._hist.counts

    @property
    def span(self) -> Tuple[float, float]:
        """The intensities the width spans."""
        return (0.0, 1.0) if self._hist is None else self._hist.span

    @property
    def clim(self) -> Optional[Tuple[float, float]]:
        return self._clim

    @property
    def gamma(self) -> float:
        return self._gamma

    def set_full_scale(self, value: Optional[float]) -> None:
        """The value a pixel saturates at, when the camera says; else the image's
        8- or 16-bit type stands in for it."""
        self._full_scale = value

    def full_scale(self, data: np.ndarray) -> Optional[float]:
        return self._full_scale if self._full_scale else full_scale_of(data)

    def set_image(
        self,
        data: Optional[np.ndarray],
        clim: Optional[Tuple[float, float]] = None,
        gamma: float = 1.0,
    ) -> None:
        """Show *data*'s histogram, its contrast limits *clim* and the *gamma* curve
        between them; nothing when *data* is None or empty."""
        if data is None or np.asarray(data).size == 0:
            self._hist = None
        else:
            top = self.full_scale(data)
            span = None if self.zoomed or top is None else (0.0, top)
            self._hist = histogram(data, span=span, saturation=top)
        self._clim = clim
        self._gamma = gamma
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.zoomed = not self.zoomed
            self.span_changed.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def _x(self, value: float, area: QRectF) -> float:
        start, stop = self.span
        x = area.left() + (value - start) / (stop - start) * area.width()
        return min(max(x, area.left()), area.right())

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor(BORDER_COLOR), 1))
        painter.drawRoundedRect(rect, 4, 4)
        hist = self._hist
        if hist is None or not hist.counts.any():
            painter.setPen(QColor(TEXT_MUTED_COLOR))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "No image")
            painter.end()
            return

        area = rect.adjusted(2, 3, -2, -2)
        self._draw_counts(painter, area, hist.counts)
        if hist.saturated > 0:
            painter.setPen(QPen(QColor(ERROR_COLOR), 2))
            x = area.right() - 1
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
        if self._clim is not None:
            painter.setPen(QPen(QColor(TEXT_MUTED_COLOR), 1, Qt.PenStyle.DashLine))
            for value in self._clim:
                x = self._x(value, area)
                painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
            self._draw_gamma(painter, area)
        painter.end()

    def _draw_counts(self, painter: QPainter, area: QRectF, counts: np.ndarray) -> None:
        heights = np.log1p(counts.astype(np.float64))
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
        # One colour whatever the channel's: dark tints (blue, green) read poorly
        # on the panel, and the gamma curve is drawn in the accent.
        fill = QColor(TEXT_STRONG_COLOR)
        fill.setAlphaF(0.45)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawPath(path)

    def _draw_gamma(self, painter: QPainter, area: QRectF) -> None:
        """Brightness against intensity: dark below the low limit, full above the
        high one, and ``t ** gamma`` between, as the composite draws it."""
        assert self._clim is not None
        lo, hi = self._clim
        if hi <= lo:
            return
        x_lo, x_hi = self._x(lo, area), self._x(hi, area)
        path = QPainterPath(QPointF(area.left(), area.bottom()))
        path.lineTo(QPointF(x_lo, area.bottom()))
        for t in np.linspace(0.0, 1.0, 48):
            x = self._x(lo + t * (hi - lo), area)
            path.lineTo(QPointF(x, area.bottom() - t**self._gamma * area.height()))
        path.lineTo(QPointF(x_hi, area.top()))
        path.lineTo(QPointF(area.right(), area.top()))
        painter.save()
        painter.setClipRect(area)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(ACCENT_COLOR), 1.5))
        painter.drawPath(path)
        painter.restore()
