"""Contrast and gamma for an image canvas: a floating panel with the image's
intensity histogram, its limits and gamma, Auto, and Reset.

The panel holds the display state; the host holds the image. The host gives the
panel each new frame with :meth:`ContrastPanel.set_data` and draws through
:meth:`ContrastPanel.display` or :meth:`ContrastPanel.apply`, redrawing on
:attr:`ContrastPanel.changed`.

Limits are in the image's own values, so they hold across live frames: a limit of
40 is 40 on every frame. Until the user changes something the image is drawn as it
comes (:meth:`ContrastPanel.is_default`), stretched to its own minimum and maximum.

Typical use::

    self.contrast = ContrastPanel(self)              # floats over `self`
    self.contrast.changed.connect(self.redraw)
    self.contrast.set_data(frame)                    # each new frame
    data, clim = self.contrast.display(reduced)      # in redraw
    button.toggled.connect(lambda on: self.contrast.set_open(on, button))
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from fibsem.fm.composite import auto_clim
from fibsem.imaging.export import adjust_contrast
from fibsem.theme.tokens import BORDER_COLOR, SURFACE_COLOR
from fibsem.ui.widgets.canvas.contrast_section import CONTROLS_QSS, ContrastSection
from fibsem.ui.widgets.canvas.overlay_controls import CanvasPopover

_QSS = (
    f"QFrame#contrastPanel {{ background: {SURFACE_COLOR}; "
    f"border: 1px solid {BORDER_COLOR}; border-radius: 10px; }}" + CONTROLS_QSS
)

Limits = Tuple[float, float]


class ContrastPanel(CanvasPopover):
    """Floating contrast panel for one canvas. Emits :attr:`changed` on any edit."""

    changed = Signal()

    def __init__(
        self, parent: Optional[QWidget] = None, value_range: Optional[Limits] = None
    ) -> None:
        """*value_range* is where the host's values lie when they are already
        stretched (0 to 1 on an overview): the raw image is drawn at it. None for
        an image as acquired, drawn at its own minimum and maximum."""
        body = QWidget()
        super().__init__(body, parent)
        # The FM channels panel's look rather than the small canvas panels': the
        # same controls, so they read the same on every canvas.
        self.setObjectName("contrastPanel")
        self.setStyleSheet(_QSS)
        frame = self.layout()  # the popover's, around *body*
        if frame is not None:
            frame.setContentsMargins(14, 12, 14, 14)
        self.setFixedWidth(268)
        self._value_range = value_range
        self._data: Optional[np.ndarray] = None
        self._clim: Optional[Limits] = None  # set by hand
        self._auto_clim: Optional[Limits] = None  # of the current data, under Auto
        self._auto = False
        self._gamma = 1.0

        root = QVBoxLayout(body)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        title = QLabel("CONTRAST")
        title.setObjectName("panelTitle")
        root.addWidget(title)
        root.addSpacing(12)
        self.section = ContrastSection(
            "The image's intensities (log scale) over its type's full range, with "
            "the contrast limits dashed. Click to zoom to the image's range."
        )
        self.section.gamma_edited.connect(self._on_gamma)
        self.section.auto_toggled.connect(self._on_auto)
        self.section.range_edited.connect(self._on_range)
        root.addWidget(self.section)
        root.addSpacing(14)
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.setObjectName("resetBtn")
        self.btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset.clicked.connect(self.reset)
        root.addWidget(self.btn_reset)
        self.section.show_settings(self._gamma, self._auto)

    # ── state ─────────────────────────────────────────────────────────────

    @property
    def gamma(self) -> float:
        return self._gamma

    @property
    def auto(self) -> bool:
        return self._auto

    @property
    def clim(self) -> Optional[Limits]:
        """The limits the image is drawn at: Auto's for this frame, else the ones
        set by hand; None while the image is drawn as it comes."""
        return self._auto_clim if self._auto else self._clim

    def is_default(self) -> bool:
        """True when nothing is applied, so the host can draw the raw image."""
        return self.clim is None and self._gamma == 1.0

    def reset(self) -> None:
        self._clim, self._auto, self._gamma = None, False, 1.0
        self._auto_clim = None
        self.section.show_settings(self._gamma, self._auto)
        self._refresh()
        self.changed.emit()

    def set_data(self, data: Optional[np.ndarray]) -> None:
        """The frame now shown, for the histogram and Auto. Kept by reference;
        work is done only under Auto or while the panel is open."""
        self._data = None if data is None else np.asarray(data)
        self._auto_clim = None
        if self._auto and self._data is not None and self._data.ndim == 2:
            # the 1st and 99th percentiles, as the fluorescence channels take them
            self._auto_clim = auto_clim(self._data)
        self._refresh()

    # ── drawing ───────────────────────────────────────────────────────────

    def apply(self, data: np.ndarray) -> np.ndarray:
        """*data* through the limits and gamma, as values in [0, 1]."""
        limits = self.clim or self._value_range
        lo, hi = limits or (float(np.min(data)), float(np.max(data)))
        return adjust_contrast(np.asarray(data, dtype=np.float32), lo, hi, self._gamma)

    def display(
        self, data: Optional[np.ndarray]
    ) -> Tuple[Optional[np.ndarray], Optional[Limits]]:
        """What to draw for *data* (a greyscale frame, often reduced) and the limits
        to draw it at; ``(data, None)`` to draw it as it comes. Without gamma the
        limits alone do it, with no pass over the pixels."""
        if data is None or np.asarray(data).ndim != 2 or self.is_default():
            return data, None
        if self._gamma == 1.0 and self.clim is not None:
            return data, self.clim
        return self.apply(data), (0.0, 1.0)

    # ── popover ───────────────────────────────────────────────────────────

    def set_open(self, open_: bool, anchor: Optional[QWidget] = None) -> None:
        """Show or hide the panel; when opening, anchor it under *anchor* and draw
        the histogram of the frame now shown."""
        super().set_open(open_, anchor)
        self._refresh()

    def _refresh(self) -> None:
        if not self.isVisible():
            return
        data = self._data if self._data is not None and self._data.ndim == 2 else None
        self.section.show_image(data, self.clim, self._gamma)

    # ── edits ─────────────────────────────────────────────────────────────

    def _on_gamma(self, gamma: float) -> None:
        self._gamma = gamma
        self._refresh()
        self.changed.emit()

    def _on_auto(self, checked: bool) -> None:
        if not checked and self._auto:
            self._clim = self._auto_clim  # hand edits start where Auto was
        self._auto = checked
        self.set_data(self._data)
        self.changed.emit()

    def _on_range(self, lo: float, hi: float) -> None:
        self._clim = (lo, hi)
        self._refresh()
        self.changed.emit()
