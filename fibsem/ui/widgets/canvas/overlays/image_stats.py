"""Image stats: how the whole image and a box on it read, in a small panel at the
canvas's bottom left while the tool is on. Mean, SD and signal to noise, the
shares clipped black and white, how much of the detector's range is used, and a
focus score, with a trend line for the box's mean, SNR and focus over the last
frames.

Read from the image as given, not as drawn, so the contrast settings do not change
them; a colour image is read as the mean of its channels, and has no clipping or
range. The noise is the pixel noise (`fibsem.analysis.checks.pixel_noise`), the
estimate the agent's quality check uses, so structure in the box does not count
as noise. Focus is the mean Laplacian, smoothed a pixel's width first so noise
does not swamp it: only comparable between frames of one scene, which is what its
trend line is for -- it peaks as you pass through focus."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QPainter, QPainterPath, QPen
from qtpy.QtWidgets import QWidget
from scipy import ndimage

from fibsem.analysis.checks import pixel_noise
from fibsem.autofunctions.metrics import calculate_focus_quality
from fibsem.theme.tokens import (
    ACCENT_COLOR,
    BORDER_COLOR,
    SEMANTIC_WARNING_COLOR,
    SURFACE_COLOR,
    TEXT_MUTED_COLOR,
    TEXT_STRONG_COLOR,
)
from fibsem.ui.widgets.canvas.intensity_histogram import black_of
from fibsem.ui.widgets.canvas.overlays.ruler_profile import place_bottom_left

_WIDTH = 300
_LINE = 15.0
_TOP = 5.0
_ROWS = ("Mean", "SD", "SNR", "Clipped", "Range", "Focus")
_HEIGHT = int(_TOP * 2 + _LINE * (len(_ROWS) + 1))
# name, Image and Box (right edges), then the trend line
_COLUMNS = (8, 118, 186)
_TREND = QRectF(198, 0, 92, _LINE)
# Above this many pixels the mean, spread, percentiles and clipping are read from
# an even sample: as good a figure, without a pass over every pixel each frame.
_SAMPLED_ABOVE = 250_000
# The pixel noise is read from at most this many pairs of neighbours.
_NOISE_PIXELS = 100_000
# Focus reads at most this many pixels a side from the box's centre: the Laplacian
# is the costliest measure here, and a few hundred pixels hold enough edges.
_FOCUS_SIDE = 384
# How many frames the trend lines cover.
TREND_FRAMES = 60

Box = Tuple[int, int, int, int]  # x0, y0, x1, y1 in image pixels, end exclusive


@dataclass(frozen=True)
class RegionStats:
    mean: float
    std: float
    count: int  # pixels in the region
    noise: Optional[float] = None  # the pixel noise, as a standard deviation
    black: Optional[float] = None  # share of pixels at the type's lowest value
    white: Optional[float] = None  # share at or above the saturation value
    range_used: Optional[float] = None  # 0.1 to 99.9th percentile, of the full range
    focus: Optional[float] = None  # mean Laplacian; only relative

    @property
    def snr(self) -> Optional[float]:
        """Mean over the pixel noise (over the SD when the noise can't be
        measured); None for a flat region."""
        sigma = self.noise or self.std
        return self.mean / sigma if sigma > 0 else None


def _focus(frame: np.ndarray) -> Optional[float]:
    """The mean Laplacian of *frame*'s centre, smoothed a pixel's width first: the
    Laplacian of raw pixels is mostly their noise, which hides the peak on a noisy
    live frame. None under 3 pixels a side."""
    if min(frame.shape[:2]) < 3:
        return None
    fh, fw = frame.shape[:2]
    top = max(0, (fh - _FOCUS_SIDE) // 2)
    left = max(0, (fw - _FOCUS_SIDE) // 2)
    centre = frame[top : top + _FOCUS_SIDE, left : left + _FOCUS_SIDE]
    smooth = ndimage.gaussian_filter(np.asarray(centre, dtype=np.float32), 1.0)
    return calculate_focus_quality(smooth)


def region_stats(
    frame: np.ndarray,
    box: Optional[Box] = None,
    full_scale: Optional[float] = None,
    focus: bool = False,
) -> Optional[RegionStats]:
    """The stats of *frame* inside *box* (the whole frame with None); None for a
    box with no pixels in the frame. *full_scale* is the value a pixel saturates
    at, for the white share and the range used; *focus* also measures focus."""
    rgb = frame.ndim == 3
    if rgb:
        frame = frame.mean(axis=-1)
    h, w = frame.shape[:2]
    if box is not None:
        x0, y0, x1, y1 = box
        x0, x1 = max(0, min(x0, w)), max(0, min(x1, w))
        y0, y1 = max(0, min(y0, h)), max(0, min(y1, h))
        if x1 <= x0 or y1 <= y0:
            return None
        frame = frame[y0:y1, x0:x1]
    count = int(frame.size)
    step = 1
    if count > _SAMPLED_ABOVE:
        step = int(np.ceil(np.sqrt(count / _SAMPLED_ABOVE)))
    sample = frame[::step, ::step]
    values = sample.astype(np.float64, copy=False)
    # every sampled row, over a run of neighbouring columns, so neighbours stay
    # neighbours; at most _NOISE_PIXELS of them, the median being the cost
    rows = frame[::step]
    run = max(2, _NOISE_PIXELS // max(rows.shape[0], 1))
    noise = None if rgb else pixel_noise(rows[:, :run])
    black_value = None if rgb else black_of(frame)
    black = white = used = None
    if black_value is not None:
        black = float(np.count_nonzero(sample <= black_value)) / sample.size
    if full_scale and not rgb:
        white = float(np.count_nonzero(sample >= full_scale)) / sample.size
        if black_value is not None and full_scale > black_value:
            low, high = np.percentile(values, (0.1, 99.9))
            used = float(high - low) / (full_scale - black_value)
    sharp = _focus(frame) if focus else None
    return RegionStats(
        float(values.mean()),
        float(values.std()),
        count,
        noise=noise,
        black=black,
        white=white,
        range_used=used,
        focus=sharp,
    )


def _number(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"


def _percent(share: Optional[float]) -> str:
    if share is None:
        return "—"
    value = 100.0 * share
    return "0%" if value == 0 else f"{value:.2g}%" if value < 10 else f"{value:.0f}%"


class ImageStatsPanel(QWidget):
    """The stats panel, a child of the canvas it reads."""

    bottom_left_order = 2  # right of the loupe and the ruler's profile

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._rows: Tuple[Tuple[str, Optional[RegionStats]], ...] = ()
        # The box's recent values, newest last, for its trend lines.
        self._trends: Dict[str, Deque[float]] = {
            name: deque(maxlen=TREND_FRAMES) for name in ("Mean", "SNR", "Focus")
        }
        self.setFixedSize(_WIDTH, _HEIGHT)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()

    @property
    def rows(self) -> Tuple[Tuple[str, Optional[RegionStats]], ...]:
        return self._rows

    def trend(self, name: str) -> Tuple[float, ...]:
        return tuple(self._trends[name])

    def set_on(self, on: bool) -> None:
        self.setVisible(on)
        if on:
            self.raise_()
        else:
            self.reset_trend()
        parent = self.parentWidget()
        if parent is not None:
            place_bottom_left(parent)

    def reset_trend(self) -> None:
        """Forget the recent frames: the box moved, so they read somewhere else."""
        for values in self._trends.values():
            values.clear()

    def show_stats(
        self,
        image: Optional[RegionStats],
        box: Optional[RegionStats],
        box_name: str,
        new_frame: bool = False,
    ) -> None:
        """One column for the whole image and one for the box. A *new_frame* adds
        the box's figures to its trend lines; a redraw of the same frame does not."""
        self._rows = (("Image", image), (box_name, box))
        if new_frame and box is not None:
            for name, value in (
                ("Mean", box.mean),
                ("SNR", box.snr),
                ("Focus", box.focus),
            ):
                if value is not None and np.isfinite(value):
                    self._trends[name].append(float(value))
        self.update()

    # ── drawing ───────────────────────────────────────────────────────────

    def _cells(self, stats: Optional[RegionStats]) -> Tuple[str, ...]:
        if stats is None:
            return ("—",) * len(_ROWS)
        if stats.black is None and stats.white is None:
            clipped = "—"
        else:
            clipped = f"{_percent(stats.black)} / {_percent(stats.white)}"
        return (
            _number(stats.mean),
            _number(stats.std),
            _number(stats.snr),
            clipped,
            _percent(stats.range_used),
            _number(stats.focus),
        )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        background = QColor(SURFACE_COLOR)
        background.setAlphaF(0.88)
        painter.setPen(QPen(QColor(BORDER_COLOR), 1))
        painter.setBrush(background)
        painter.drawRoundedRect(frame, 6, 6)
        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter

        image = self._rows[0][1] if self._rows else None
        box_name, box = self._rows[1] if len(self._rows) > 1 else ("Box", None)
        painter.setPen(QColor(TEXT_MUTED_COLOR))
        for x, text in zip(_COLUMNS[1:], ("Image", box_name)):
            painter.drawText(QRectF(x - 70, _TOP, 70, _LINE), right, text)
        columns = (self._cells(image), self._cells(box))
        for i, name in enumerate(_ROWS):
            y = _TOP + _LINE * (i + 1)
            painter.setPen(QColor(TEXT_MUTED_COLOR))
            painter.drawText(QRectF(_COLUMNS[0], y, 60, _LINE), left, name)
            for x, cells, stats in zip(_COLUMNS[1:], columns, (image, box)):
                clipping = (
                    name == "Clipped"
                    and stats is not None
                    and (bool(stats.black) or bool(stats.white))
                )
                painter.setPen(
                    QColor(SEMANTIC_WARNING_COLOR if clipping else TEXT_STRONG_COLOR)
                )
                painter.drawText(QRectF(x - 66, y, 66, _LINE), right, cells[i])
            if name in self._trends:
                self._draw_trend(painter, name, _TREND.translated(0, y))
        painter.end()

    def _draw_trend(self, painter: QPainter, name: str, cell: QRectF) -> None:
        """A sparkline of the box's recent values, newest at the right."""
        values = self._trends[name]
        if len(values) < 2:
            return
        area = cell.adjusted(0, 3, 0, -3)
        lo, hi = min(values), max(values)
        span = hi - lo or 1.0
        step = area.width() / (TREND_FRAMES - 1)
        start = area.right() - step * (len(values) - 1)  # newest at the right

        def point(i: int, v: float) -> QPointF:
            return QPointF(
                start + i * step, area.bottom() - (v - lo) / span * area.height()
            )

        path = QPainterPath()
        for i, v in enumerate(values):
            if i == 0:
                path.moveTo(point(i, v))
            else:
                path.lineTo(point(i, v))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(ACCENT_COLOR), 1.2))
        painter.drawPath(path)
