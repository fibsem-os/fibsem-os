"""The contrast controls an image panel shows: gamma, an Auto pill, the image's
intensity histogram with its readout, and a two-handle slider for the limits. The
limits can also be dragged on the histogram itself.

One copy, used by the FM channels panel (per channel) and by the contrast panel of
every other image canvas. The section holds no state of its own: its host owns the
limits, gamma and Auto, shows them with :meth:`ContrastSection.show_settings` and
:meth:`ContrastSection.show_image`, and hears the user's edits through its signals.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from superqt import QRangeSlider

from fibsem.theme.tokens import ACCENT_COLOR, BORDER_COLOR
from fibsem.ui.stylesheets import CANVAS_CONTROLS_QSS
from fibsem.ui.widgets.canvas.intensity_histogram import (
    IntensityHistogram,
    stats_text,
    value_text,
)

# The section's look, for the stylesheet of the panel that holds it.
CONTROLS_QSS = CANVAS_CONTROLS_QSS

# Steps on the limits slider's track, which spans the histogram.
STEPS = 1000


class RangeSlider(QRangeSlider):
    """Two handles on one track for the contrast limits. Paints its own handles so
    they stay visible, and dims when disabled (under Auto)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._style.brush_active = ACCENT_COLOR
        self._style.brush_inactive = BORDER_COLOR


def slider_row(root: QVBoxLayout, label: str, lo: int, hi: int, val: int):
    """A label and its value over a slider; the slider and the value label."""
    head = QHBoxLayout()
    lbl = QLabel(label)
    lbl.setObjectName("ctrlLbl")
    valw = QLabel()
    valw.setObjectName("valLbl")
    head.addWidget(lbl)
    head.addStretch()
    head.addWidget(valw)
    root.addLayout(head)
    root.addSpacing(7)
    s = QSlider(Qt.Orientation.Horizontal)
    s.setRange(lo, hi)
    s.setValue(val)
    root.addWidget(s)
    root.addSpacing(13)
    return s, valw


class ContrastSection(QWidget):
    """Gamma, Auto, the histogram and the limits slider. Emits the user's edits;
    never changes what it shows by itself."""

    gamma_edited = Signal(float)
    auto_toggled = Signal(bool)
    range_edited = Signal(float, float)

    def __init__(self, histogram_tip: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._updating = False
        self._data_lo: float = 0.0
        self._data_span: float = 1.0
        self._image = None  # (data, clim, gamma) of the last show_image, for a zoom

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.gamma, self.gamma_val = slider_row(root, "Gamma", 10, 300, 100)
        self.gamma.valueChanged.connect(self._on_gamma)

        head = QHBoxLayout()
        title = QLabel("Contrast")
        title.setObjectName("ctrlLbl")
        self.auto = QPushButton("Auto")
        self.auto.setObjectName("autoPill")
        self.auto.setCheckable(True)
        self.auto.setCursor(Qt.CursorShape.PointingHandCursor)
        self.auto.toggled.connect(self._on_auto)
        head.addWidget(title)
        head.addStretch()
        head.addWidget(self.auto)
        root.addLayout(head)
        root.addSpacing(8)

        self.histogram = IntensityHistogram()
        self.histogram.setToolTip(histogram_tip)
        self.histogram.span_changed.connect(self._redraw)
        self.histogram.limits_dragged.connect(self._on_histogram_limits)
        root.addWidget(self.histogram)
        root.addSpacing(4)
        self.stats = QLabel("")
        self.stats.setObjectName("valSm")
        self.stats.setTextFormat(Qt.TextFormat.RichText)
        self.stats.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        # Room for the clipped shares' second line from the start, so the panel
        # does not jump when a frame starts to clip.
        self.stats.setFixedHeight(32)
        root.addWidget(self.stats)
        root.addSpacing(8)

        self.limits = RangeSlider(Qt.Orientation.Horizontal)
        self.limits.setRange(0, STEPS)
        self.limits.setValue((0, STEPS))
        self.limits.valueChanged.connect(self._on_limits)
        root.addWidget(self.limits)
        root.addSpacing(8)

        values = QHBoxLayout()
        self.min_val = QLabel("0")
        self.min_val.setObjectName("valSm")
        self.max_val = QLabel("0")
        self.max_val.setObjectName("valSm")
        values.addWidget(self.min_val)
        values.addStretch()
        values.addWidget(self.max_val)
        root.addLayout(values)

    # ── showing ───────────────────────────────────────────────────────────

    def show_settings(self, gamma: float, auto: bool) -> None:
        """Show *gamma* and *auto*; the limits slider is for hand edits, so it is
        off under Auto."""
        prev, self._updating = self._updating, True
        self.gamma.setValue(int(round(gamma * 100)))
        self.gamma_val.setText(f"{gamma:.2f}")
        self.auto.setChecked(auto)
        self._set_limits_enabled(not auto)
        self._updating = prev

    def _set_limits_enabled(self, enabled: bool) -> None:
        self.limits.setEnabled(enabled)
        self.histogram.limits_draggable = enabled

    def show_image(
        self,
        data: Optional[np.ndarray],
        clim: Optional[Tuple[float, float]],
        gamma: float,
    ) -> None:
        """Redraw the histogram of *data* with *clim* dashed and the *gamma* curve,
        its readout, and the slider's handles at *clim* on a track as wide as the
        histogram. Nothing when *data* is None."""
        self._image = None if data is None else (data, clim, gamma)
        self._redraw()

    def _redraw(self) -> None:
        if self._image is None:
            self.histogram.set_image(None)
            self.stats.setText("")
            return
        data, clim, gamma = self._image
        self.histogram.set_image(data, clim, gamma)
        result = self.histogram.result
        if result is None:
            self.stats.setText("")
            return
        self.stats.setText(stats_text(result))
        if clim is None:  # drawn as it comes: from its minimum to its maximum
            clim = (result.minimum, result.maximum)
            self.histogram.set_clim(clim)
        # never move a handle being dragged, on the slider or the histogram
        if not (self.limits.isSliderDown() or self.histogram.dragging):
            self._sync_limits(*self.histogram.span, clim)

    def _sync_limits(self, lo: float, hi: float, clim: Tuple[float, float]) -> None:
        prev, self._updating = self._updating, True
        span = hi - lo if hi > lo else 1.0
        self._data_lo, self._data_span = lo, span
        clo, chi = clim
        self.limits.setValue(
            (int((clo - lo) / span * STEPS), int((chi - lo) / span * STEPS))
        )
        self.min_val.setText(value_text(clo, span))
        self.max_val.setText(value_text(chi, span))
        self._updating = prev

    # ── edits ─────────────────────────────────────────────────────────────

    def _on_gamma(self, value: int) -> None:
        self.gamma_val.setText(f"{value / 100.0:.2f}")
        if not self._updating:
            self.gamma_edited.emit(value / 100.0)

    def _on_histogram_limits(self, lo: float, hi: float) -> None:
        """A dashed limit dragged on the histogram: the slider follows, and the
        host hears it as any other edit."""
        self._sync_limits(self._data_lo, self._data_lo + self._data_span, (lo, hi))
        if not self._updating:
            self.range_edited.emit(lo, hi)

    def _on_auto(self, checked: bool) -> None:
        self._set_limits_enabled(not checked)
        if not self._updating:
            self.auto_toggled.emit(checked)

    def _on_limits(self) -> None:
        lo_n, hi_n = self.limits.value()
        lo = self._data_lo + lo_n / STEPS * self._data_span
        hi = self._data_lo + hi_n / STEPS * self._data_span
        self.min_val.setText(value_text(lo, self._data_span))
        self.max_val.setText(value_text(hi, self._data_span))
        if not self._updating and hi > lo:
            self.range_edited.emit(lo, hi)
