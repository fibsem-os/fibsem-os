"""The view map: a thumbnail of the whole image at the canvas's top left while the
view is zoomed in, with a box where the view is. A click or a drag on it moves the
view there."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from qtpy.QtCore import QPointF, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen
from qtpy.QtWidgets import QWidget

from fibsem.theme.tokens import ACCENT_COLOR, BORDER_COLOR, SURFACE_COLOR

_LONG_SIDE = 140  # the thumbnail's longer side, in screen pixels
_INSET = 3
_MARGIN = 4
_BELOW_READOUT = 32  # clear of the readout chip in the same corner
# Shown once the view holds less than this share of the image across or down.
ZOOMED_IN = 0.9

View = Tuple[float, float, float, float]  # x0, y0, x1, y1 as shares of the image


def thumbnail_step(height: int, width: int) -> int:
    """Every how many pixels to take for a thumbnail of an image this size."""
    return max(1, int(np.ceil(max(height, width) / _LONG_SIDE)))


def view_share(
    xlim: Tuple[float, float], ylim: Tuple[float, float], width: int, height: int
) -> View:
    """The view's limits as shares of an image *width* × *height* drawn with
    pixel centres on whole numbers, clipped to it; top-down whatever way the
    axis runs."""
    x0, x1 = sorted(xlim)
    y0, y1 = sorted(ylim)

    def share(v: float, size: int) -> float:
        return min(max((v + 0.5) / size, 0.0), 1.0)

    return share(x0, width), share(y0, height), share(x1, width), share(y1, height)


class ViewMap(QWidget):
    """The thumbnail and the view's box, a child of the canvas it maps. Emits
    :attr:`moved_to` with the point clicked, as shares of the image."""

    moved_to = Signal(float, float)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._image: Optional[QImage] = None
        self._view: View = (0.0, 0.0, 1.0, 1.0)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hide()

    @property
    def view(self) -> View:
        return self._view

    def set_thumbnail(self, rgba: Optional[np.ndarray]) -> None:
        """The whole image, coloured as drawn (rows × columns × 4, uint8)."""
        if rgba is None:
            self._image = None
        else:
            rgba = np.ascontiguousarray(rgba)
            h, w = rgba.shape[:2]
            image = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
            self._image = image.copy()  # own the pixels: rgba goes out of scope
            scale = _LONG_SIDE / max(h, w)
            self.setFixedSize(
                int(round(w * scale)) + 2 * _INSET, int(round(h * scale)) + 2 * _INSET
            )
            self.move(_MARGIN, _BELOW_READOUT)
        self.update()

    def set_view(self, view: View) -> None:
        if view != self._view:
            self._view = view
            self.update()

    def _area(self) -> QRectF:
        return QRectF(self.rect()).adjusted(_INSET, _INSET, -_INSET, -_INSET)

    def _jump(self, pos) -> None:
        area = self._area()
        fx = (pos.x() - area.left()) / max(area.width(), 1.0)
        fy = (pos.y() - area.top()) / max(area.height(), 1.0)
        self.moved_to.emit(min(max(fx, 0.0), 1.0), min(max(fy, 0.0), 1.0))

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._jump(event.position())
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._jump(event.position())
            event.accept()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        frame = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor(BORDER_COLOR), 1))
        painter.setBrush(QColor(SURFACE_COLOR))
        painter.drawRoundedRect(frame, 4, 4)
        area = self._area()
        if self._image is not None:
            painter.drawImage(area, self._image)
        x0, y0, x1, y1 = self._view
        box = QRectF(
            QPointF(area.left() + x0 * area.width(), area.top() + y0 * area.height()),
            QPointF(area.left() + x1 * area.width(), area.top() + y1 * area.height()),
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 0, 150), 3))
        painter.drawRect(box)
        painter.setPen(QPen(QColor(ACCENT_COLOR), 1.5))
        painter.drawRect(box)
        painter.end()
