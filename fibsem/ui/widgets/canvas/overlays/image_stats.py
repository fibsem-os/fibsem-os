"""Image stats: the mean, standard deviation and signal-to-noise of the whole image
and of a box on it, in a small panel at the canvas's bottom left while the tool is
on. Read from the image as given, not as drawn, so the contrast settings do not
change them; a colour image is read as the mean of its channels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from qtpy.QtCore import QRectF, Qt
from qtpy.QtGui import QColor, QPainter, QPen
from qtpy.QtWidgets import QWidget

from fibsem.theme.tokens import (
    BORDER_COLOR,
    SURFACE_COLOR,
    TEXT_MUTED_COLOR,
    TEXT_STRONG_COLOR,
)
from fibsem.ui.widgets.canvas.overlays.ruler_profile import place_bottom_left

_WIDTH, _HEIGHT = 236, 62
# Above this many pixels the whole image's mean and spread are read from an even
# sample of them: as good a figure, without a pass over every pixel on each frame.
_SAMPLED_ABOVE = 1_000_000

Box = Tuple[int, int, int, int]  # x0, y0, x1, y1 in image pixels, end exclusive


@dataclass(frozen=True)
class RegionStats:
    mean: float
    std: float
    count: int  # pixels in the region

    @property
    def snr(self) -> Optional[float]:
        """Mean over standard deviation; None for a flat region."""
        return self.mean / self.std if self.std > 0 else None


def region_stats(frame: np.ndarray, box: Optional[Box] = None) -> Optional[RegionStats]:
    """The stats of *frame* inside *box* (the whole frame with None); None for a
    box with no pixels in the frame."""
    if frame.ndim == 3:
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
    sample = frame
    if count > _SAMPLED_ABOVE:
        step = int(np.ceil(np.sqrt(count / _SAMPLED_ABOVE)))
        sample = frame[::step, ::step]
    values = sample.astype(np.float64, copy=False)
    return RegionStats(float(values.mean()), float(values.std()), count)


def _number(value: Optional[float]) -> str:
    if value is None:
        return "—"
    return f"{value:.0f}" if abs(value) >= 100 else f"{value:.3g}"


class ImageStatsPanel(QWidget):
    """The stats panel, a child of the canvas it reads."""

    bottom_left_order = 2  # right of the loupe and the ruler's profile

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._rows: Tuple[Tuple[str, Optional[RegionStats]], ...] = ()
        self.setFixedSize(_WIDTH, _HEIGHT)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()

    @property
    def rows(self) -> Tuple[Tuple[str, Optional[RegionStats]], ...]:
        return self._rows

    def set_on(self, on: bool) -> None:
        self.setVisible(on)
        if on:
            self.raise_()
        parent = self.parentWidget()
        if parent is not None:
            place_bottom_left(parent)

    def show_stats(
        self, image: Optional[RegionStats], box: Optional[RegionStats], box_name: str
    ) -> None:
        """One row for the whole image and one for the box."""
        self._rows = (("Image", image), (box_name, box))
        self.update()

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
        columns = (8, 96, 146, 196)  # name, mean, SD, SNR
        right = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        left = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        line = 16.0

        def cells(y: float, texts, color: str) -> None:
            painter.setPen(QColor(color))
            painter.drawText(QRectF(columns[0], y, 84, line), left, texts[0])
            for x, text in zip(columns[1:], texts[1:]):
                painter.drawText(QRectF(x - 20, y, 50, line), right, text)

        cells(5, ("", "Mean", "SD", "SNR"), TEXT_MUTED_COLOR)
        for i, (name, stats) in enumerate(self._rows):
            texts = (
                (name, "—", "—", "—")
                if stats is None
                else (
                    name,
                    _number(stats.mean),
                    _number(stats.std),
                    _number(stats.snr),
                )
            )
            cells(5 + line * (i + 1), texts, TEXT_STRONG_COLOR)
        painter.end()
