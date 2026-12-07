"""The loupe: a magnified patch of the image around the pointer, at the canvas's
bottom left while it is on. Read from the full frame, not the reduced one the canvas
draws, and coloured as the canvas draws it, so the contrast and colour map apply."""

from __future__ import annotations

from typing import Optional

import numpy as np
from qtpy.QtCore import QRectF, Qt
from qtpy.QtGui import QColor, QImage, QPainter, QPen
from qtpy.QtWidgets import QWidget

from fibsem.theme.tokens import BORDER_COLOR, SURFACE_COLOR, TEXT_MUTED_COLOR
from fibsem.ui.widgets.canvas.overlays.ruler_profile import place_bottom_left

_SIZE = 150
_INSET = 4  # the patch inside the rounded frame
# How much closer than the view the loupe looks, and the limits on what it shows:
# never under one screen pixel per image pixel, never fewer than this many across.
_FACTOR = 4.0
_FEWEST = 7
_MARK_MIN = 8  # the smallest the pointer's pixel is outlined, in screen pixels


def pixels_across(zoom_percent: Optional[float]) -> int:
    """The image pixels across the loupe at the view's *zoom_percent*: odd, so the
    pixel under the pointer sits in the middle."""
    side = _SIZE - 2 * _INSET
    if not zoom_percent:
        return _FEWEST
    across = side / (_FACTOR * zoom_percent / 100.0)
    across = int(min(max(across, _FEWEST), side))
    return across if across % 2 else across - 1


def patch(frame: np.ndarray, col: int, row: int, across: int):
    """The *across* × *across* pixels of *frame* centred on (*col*, *row*), and a
    mask of those inside the frame (an edge pads with its nearest pixel)."""
    half = across // 2
    h, w = frame.shape[:2]
    rows = np.arange(row - half, row + half + 1)
    cols = np.arange(col - half, col + half + 1)
    inside = ((rows >= 0) & (rows < h))[:, None] & ((cols >= 0) & (cols < w))[None, :]
    values = frame[np.clip(rows, 0, h - 1)][:, np.clip(cols, 0, w - 1)]
    return values, inside


class Loupe(QWidget):
    """The loupe box, a child of the canvas it magnifies. The canvas hands it
    each patch, already coloured, with :meth:`show_patch`."""

    bottom_left_order = 0  # left of the ruler's profile

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._image: Optional[QImage] = None
        self.setFixedSize(_SIZE, _SIZE)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()

    @property
    def has_patch(self) -> bool:
        return self._image is not None

    def set_on(self, on: bool) -> None:
        self.setVisible(on)
        if on:
            self.raise_()
        else:
            self._image = None
        parent = self.parentWidget()
        if parent is not None:
            place_bottom_left(parent)

    def show_patch(self, rgba: Optional[np.ndarray]) -> None:
        """Draw *rgba* (rows × columns × 4, uint8), or the hint with None."""
        if rgba is None:
            self._image = None
        else:
            rgba = np.ascontiguousarray(rgba)
            h, w = rgba.shape[:2]
            image = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
            self._image = image.copy()  # own the pixels: rgba goes out of scope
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
        area = QRectF(self.rect()).adjusted(_INSET, _INSET, -_INSET, -_INSET)
        image = self._image
        if image is None:
            painter.setPen(QColor(TEXT_MUTED_COLOR))
            font = painter.font()
            font.setPixelSize(10)
            painter.setFont(font)
            painter.drawText(area, Qt.AlignmentFlag.AlignCenter, "Point at the image")
            painter.end()
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawImage(area, image)
        # the pixel under the pointer
        cell = area.width() / image.width()
        mid = image.width() // 2
        box = QRectF(area.left() + mid * cell, area.top() + mid * cell, cell, cell)
        grow = max(0.0, (_MARK_MIN - cell) / 2)  # findable when the pixels are small
        box = box.adjusted(-grow, -grow, grow, grow)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(0, 0, 0, 160), 3))
        painter.drawRect(box)
        painter.setPen(QPen(QColor(255, 255, 255), 1))
        painter.drawRect(box)
        painter.end()
