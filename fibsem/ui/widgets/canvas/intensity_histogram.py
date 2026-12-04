"""A small intensity histogram of one image, drawn with QPainter so it can redraw on
every live frame.

It spans the camera's full range, 0 to the value a pixel saturates at, so it shows how
much of the range an exposure uses; a click zooms it to the image's own range, where a
sharpening image's bright tail is easier to see. Counts are on a log scale, so the few
bright pixels of a sharp feature still show beside the dark background. Two dashed
lines mark the contrast limits, which can be dragged, and a curve between them how
intensity maps to brightness under the gamma. A solid line marks the value under the
canvas's cursor. Amber lines at either edge, and a readout under it, give
the share of pixels clipped at black or at saturation.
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
    TEXT_MUTED_COLOR,
    TEXT_STRONG_COLOR,
    WARN_COLOR,
)

BINS = 128
# Enough pixels for the shape of the histogram; a full 2048 x 2048 frame would cost
# far more than the frame takes to draw.
MAX_SAMPLES = 250_000


@dataclass(frozen=True)
class Histogram:
    """An image's counts over *span*, with its minimum and maximum (of every pixel),
    the share of pixels at or above the saturation value, and the share at or below
    black (the lowest value its type holds)."""

    counts: np.ndarray
    span: Tuple[float, float]
    minimum: float
    maximum: float
    saturated: float = 0.0
    black: float = 0.0


def full_scale_of(data: np.ndarray) -> Optional[float]:
    """The largest value *data*'s type holds, for an 8- or 16-bit image; None
    otherwise, as a float or wider image says nothing of the camera's range."""
    dtype = np.asarray(data).dtype
    if dtype in (np.uint8, np.uint16):
        return float(np.iinfo(dtype).max)
    return None


def black_of(data: np.ndarray) -> Optional[float]:
    """The lowest value *data*'s integer type holds, where a detector clips dark
    pixels; None for a float image, whose values say nothing of the detector."""
    dtype = np.asarray(data).dtype
    if np.issubdtype(dtype, np.integer):
        return float(np.iinfo(dtype).min)
    return None


def histogram(
    data: np.ndarray,
    span: Optional[Tuple[float, float]] = None,
    saturation: Optional[float] = None,
    black: Optional[float] = None,
    bins: int = BINS,
    max_samples: int = MAX_SAMPLES,
) -> Histogram:
    """*data*'s counts in *bins* even bins over *span*, its minimum to its maximum
    when None. A large 2-D image is strided down to about *max_samples* pixels for
    the counts and the clipped shares; the minimum and maximum are of every pixel."""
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
    clipped = 0.0
    if black is not None and lo <= black:
        clipped = float(np.count_nonzero(data <= black)) / data.size
    return Histogram(counts, (start, stop), lo, hi, saturated, clipped)


def stats_text(hist: Histogram) -> str:
    """The image's minimum and maximum, then, on a line of their own, its black and
    saturated shares in amber when any, as rich text."""
    gap = "&nbsp;" * 4
    width = hist.span[1] - hist.span[0]
    lo, hi = value_text(hist.minimum, width), value_text(hist.maximum, width)
    clipped = [
        f"{label} {share * 100:.2g}%"
        for label, share in (("Black", hist.black), ("Saturated", hist.saturated))
        if share > 0
    ]
    text = f"Min {lo}{gap}Max {hi}"
    if clipped:
        text += f"<br><span style='color:{WARN_COLOR}'>{gap.join(clipped)}</span>"
    return text


def value_text(value: float, span: float) -> str:
    """An intensity as it reads on a range *span* wide: whole counts, or two
    decimals on a [0, 1] image."""
    return f"{value:.2f}" if span <= 10 else f"{int(round(value))}"


# How near, in pixels, a press must be to a dashed limit to drag it.
_GRAB_PX = 5


class IntensityHistogram(QWidget):
    """One image's intensity histogram, with its contrast limits and gamma. Emits
    :attr:`span_changed` when a click switches between the full and the image's own
    range, and :attr:`limits_dragged` while a dashed limit is dragged."""

    span_changed = Signal()
    limits_dragged = Signal(float, float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(56)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._hist: Optional[Histogram] = None
        self._clim: Optional[Tuple[float, float]] = None
        self._gamma = 1.0
        self._full_scale: Optional[float] = None
        self._marker: Optional[float] = None  # the value under the canvas's cursor
        self._dragging: Optional[int] = None  # which limit: 0 low, 1 high
        self.limits_draggable = True  # off under Auto, as the slider is
        self.zoomed = False  # True: the image's own range, not the full one
        self.setMouseTracking(True)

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
            self._hist = histogram(
                data, span=span, saturation=top, black=black_of(data)
            )
        self._clim = clim
        self._gamma = gamma
        self.update()

    def set_clim(self, clim: Optional[Tuple[float, float]]) -> None:
        """Move the dashed limits without recounting the image."""
        self._clim = clim
        self.update()

    def set_marker(self, value: Optional[float]) -> None:
        """Mark *value* (the pixel under the canvas's cursor), or clear with None."""
        if value != self._marker:
            self._marker = value
            self.update()

    # ── mouse: drag a limit, or click to zoom ─────────────────────────────

    def _area(self) -> QRectF:
        """The plot inside the frame, as painted and as clicked."""
        return QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5).adjusted(2, 3, -2, -2)

    def _value(self, x: float) -> float:
        area = self._area()
        start, stop = self.span
        t = min(max((x - area.left()) / max(area.width(), 1.0), 0.0), 1.0)
        return start + t * (stop - start)

    def _limit_near(self, x: float) -> Optional[int]:
        """Which dashed limit is within reach of *x*, the nearer one when both."""
        if self._clim is None or not self.limits_draggable or self._hist is None:
            return None
        area = self._area()
        gaps = [abs(self._x(v, area) - x) for v in self._clim]
        best = int(np.argmin(gaps))
        return best if gaps[best] <= _GRAB_PX else None

    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        self._dragging = self._limit_near(event.pos().x())
        if self._dragging is None:
            self.zoomed = not self.zoomed
            self.span_changed.emit()
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        x = event.pos().x()
        if self._dragging is None:
            near = self._limit_near(x) is not None
            self.setCursor(
                Qt.CursorShape.SizeHorCursor
                if near
                else Qt.CursorShape.PointingHandCursor
            )
            return
        assert self._clim is not None
        lo, hi = self._clim
        value = self._value(x)
        # A limit never crosses the other: a step of the span apart at least.
        step = (self.span[1] - self.span[0]) / 1000.0
        if self._dragging == 0:
            lo = min(value, hi - step)
        else:
            hi = max(value, lo + step)
        self._clim = (lo, hi)
        self.update()
        self.limits_dragged.emit(lo, hi)

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = None
        super().mouseReleaseEvent(event)

    @property
    def dragging(self) -> bool:
        return self._dragging is not None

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

        area = self._area()
        self._draw_counts(painter, area, hist.counts)
        painter.setPen(QPen(QColor(WARN_COLOR), 2))
        for share, x in (
            (hist.black, area.left() + 1),
            (hist.saturated, area.right() - 1),
        ):
            if share > 0:
                painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
        if self._clim is not None:
            painter.setPen(QPen(QColor(TEXT_MUTED_COLOR), 1, Qt.PenStyle.DashLine))
            for value in self._clim:
                x = self._x(value, area)
                painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
            self._draw_gamma(painter, area)
        if self._marker is not None:
            x = self._x(self._marker, area)
            painter.setPen(QPen(QColor(TEXT_STRONG_COLOR), 1.5))
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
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
