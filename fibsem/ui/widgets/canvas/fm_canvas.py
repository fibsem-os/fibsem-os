"""Dedicated multi-channel fluorescence canvas for the quad-view FM panel.

``FMCanvasWidget`` wraps a generic :class:`FibsemImageCanvas` and adds the
FM-specific bits the bare canvas should not carry: a per-channel layer model, the
additive colour composite (:mod:`fm_composite`), and a toolbar **layers** popover
(:class:`FMLayersPanel`) for per-channel visibility / colormap / opacity / gamma /
contrast.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np
from qtpy.QtCore import QPoint, QRect, QSize, Qt, Signal
from qtpy.QtGui import QColor, QIcon, QPixmap
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from superqt import QRangeSlider

from fibsem.imaging.reduce import downsample
from fibsem.theme.tokens import (
    ACCENT_COLOR,
    BORDER_COLOR,
    DISABLED_TEXT_COLOR,
    ERROR_TEXT_COLOR,
    GRAY_FOREGROUND_COLOR,
    GRAY_HIGHLIGHT_COLOR,
    GRAY_PRIMARY_COLOR,
    PANEL_COLOR,
    PRIMARY_ACCENT,
    ROW_ALT_COLOR,
    SURFACE_COLOR,
    TEXT_COLOR,
    TEXT_MUTED_COLOR,
    TEXT_STRONG_COLOR,
)
from fibsem.ui.icon import fibsem_icon
from fibsem.ui.widgets.canvas.canvas_base import FibsemCanvasBase
from fibsem.ui.widgets.canvas.fm_composite import (
    AVAILABLE_COLORS,
    FMLayer,
    auto_clim,
    composite_fm_layers,
    to_rgba,
)
from fibsem.ui.widgets.canvas.image_canvas import FibsemImageCanvas
from fibsem.ui.widgets.canvas.intensity_histogram import (
    Histogram,
    IntensityHistogram,
)
from fibsem.ui.widgets.canvas.real_space_canvas import (
    FibsemRealSpaceCanvas,
    ImageRegion,
)

if TYPE_CHECKING:
    from fibsem.fm.structures import FluorescenceImage

_ACCENT = ACCENT_COLOR

# The checked Auto pill needs a dark tinted-blue *surface*, which the palette has
# no token for. Deriving it as a low-alpha wash of the accent means a retune of
# ACCENT_COLOR carries the pill with it; a hand-picked hex would silently fall
# out of step.
_ACCENT_WASH = "rgba({}, {}, {}, 0.16)".format(
    *(int(ACCENT_COLOR[i : i + 2], 16) for i in (1, 3, 5))
)

# The ‹ › buttons flanking the z-slider. Outside _PANEL_QSS because that stylesheet
# is applied to the floating layers panel, and these live on the z row.
_Z_STEP_BTN_STYLE = (
    f"QToolButton {{ color: {TEXT_COLOR}; background: {SURFACE_COLOR}; "
    f"border: 1px solid {BORDER_COLOR}; border-radius: 3px; font-size: 16px; "
    "padding-bottom: 2px; }"
    f"QToolButton:hover {{ background: {BORDER_COLOR}; }}"
    f"QToolButton:disabled {{ color: {TEXT_MUTED_COLOR}; }}"
)

# The dark theme for the floating layers panel. An f-string, so every
# literal QSS brace is doubled -- Qt discards a malformed rule silently, so a
# missed pair shows up as an unstyled widget rather than an error.
_PANEL_QSS = f"""
QFrame#fmPanel {{ background: {SURFACE_COLOR}; border: 1px solid {BORDER_COLOR}; border-radius: 10px; }}
QLabel {{ color: {TEXT_STRONG_COLOR}; background: transparent; }}
#panelTitle {{ color: {TEXT_MUTED_COLOR}; font-size: 12px; font-weight: 500; letter-spacing: 1px; }}
QFrame#divider {{ background: {BORDER_COLOR}; border: none; }}
#selName {{ color: {TEXT_STRONG_COLOR}; font-size: 13px; font-weight: 500; }}
#selTag {{ color: {TEXT_MUTED_COLOR}; font-size: 11px; }}
#ctrlLbl {{ color: {TEXT_MUTED_COLOR}; font-size: 12px; }}
#valLbl {{ color: {TEXT_COLOR}; font-size: 12px; }}
#valSm {{ color: {GRAY_HIGHLIGHT_COLOR}; font-size: 11px; }}
QFrame#channelRow {{ border-radius: 7px; background: transparent; }}
QFrame#channelRow:hover {{ background: {ROW_ALT_COLOR}; }}
QFrame#channelRow[selected="true"] {{ background: {BORDER_COLOR}; }}
QToolButton#eyeBtn {{ border: none; background: transparent; padding: 0; }}
QToolButton#closeBtn {{ border: none; background: transparent; border-radius: 9px; padding: 0; }}
QToolButton#closeBtn:hover {{ background: {BORDER_COLOR}; }}
#chName {{ color: {TEXT_STRONG_COLOR}; font-size: 13px; }}
QComboBox {{ background: {PANEL_COLOR}; color: {TEXT_STRONG_COLOR}; border: 1px solid {BORDER_COLOR};
            border-radius: 6px; padding: 4px 8px; font-size: 12px; }}
QComboBox::drop-down {{ border: none; width: 18px; }}
QComboBox QAbstractItemView {{ background: {PANEL_COLOR}; color: {TEXT_STRONG_COLOR};
            border: 1px solid {BORDER_COLOR}; selection-background-color: {BORDER_COLOR}; outline: none; }}
QPushButton#autoPill {{ color: {ACCENT_COLOR}; background: {_ACCENT_WASH}; border: 1px solid {PRIMARY_ACCENT};
            border-radius: 11px; padding: 3px 11px; font-size: 11px; }}
QPushButton#autoPill:!checked {{ color: {TEXT_MUTED_COLOR}; background: transparent; border: 1px solid {BORDER_COLOR}; }}
QPushButton#resetBtn {{ background: transparent; color: {TEXT_COLOR}; border: 1px solid {BORDER_COLOR};
            border-radius: 6px; padding: 8px; font-size: 12px; }}
QPushButton#resetBtn:hover {{ background: {BORDER_COLOR}; }}
QSlider {{ background: transparent; }}
QSlider::groove:horizontal {{ height: 4px; background: {BORDER_COLOR}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT_COLOR}; border-radius: 2px; }}
QSlider::add-page:horizontal {{ background: {BORDER_COLOR}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 13px; height: 13px; margin: -5px 0; border-radius: 7px;
            background: {TEXT_STRONG_COLOR}; border: 1px solid {ACCENT_COLOR}; }}
QSlider::handle:horizontal:disabled {{ background: {GRAY_PRIMARY_COLOR}; border-color: {GRAY_PRIMARY_COLOR}; }}
QSlider::sub-page:horizontal:disabled {{ background: {GRAY_FOREGROUND_COLOR}; }}
"""


def _color_icon(color: str, size: int = 14) -> QIcon:
    px = QPixmap(size, size)
    px.fill(QColor("white" if color == "gray" else color))
    return QIcon(px)


def _chip_css(color: str) -> str:
    return "background: %s; border-radius: 3px;" % (
        "white" if color == "gray" else color
    )


class _ContrastSlider(QRangeSlider):
    """Dual-handle range slider for per-channel contrast limits (min + max on one
    track). Paints its own handles so they stay visible (mirrors the correlation
    widget's ``_ClipSlider``), and dims when disabled (auto contrast)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._style.brush_active = _ACCENT
        self._style.brush_inactive = BORDER_COLOR


class _ChannelRow(QFrame):
    """One channel: eye visibility toggle + colour chip + name, click to select."""

    selected = Signal(int)
    visibility_changed = Signal(int, bool)

    def __init__(
        self, index: int, layer: FMLayer, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__(parent)
        self._index = index
        self.setObjectName("channelRow")
        self.setProperty("selected", False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(11)

        self.eye = QToolButton()
        self.eye.setObjectName("eyeBtn")
        self.eye.setCheckable(True)
        self.eye.setChecked(layer.visible)
        self.eye.setCursor(Qt.CursorShape.PointingHandCursor)
        self.eye.setIconSize(QSize(16, 16))
        self._refresh_eye(layer.visible)
        self.eye.toggled.connect(self._on_eye)

        self.chip = QLabel()
        self.chip.setFixedSize(13, 13)
        self.chip.setStyleSheet(_chip_css(layer.color))

        self.name = QLabel(layer.name)
        self.name.setObjectName("chName")

        lay.addWidget(self.eye)
        lay.addWidget(self.chip)
        lay.addWidget(self.name, 1)
        self._dim(not layer.visible)

    def _refresh_eye(self, visible: bool) -> None:
        icon = "mdi:eye" if visible else "mdi:eye-off-outline"
        self.eye.setIcon(
            fibsem_icon(icon, color=TEXT_COLOR if visible else DISABLED_TEXT_COLOR)
        )

    def _dim(self, dim: bool) -> None:
        self.name.setStyleSheet(
            f"color: {DISABLED_TEXT_COLOR};" if dim else f"color: {TEXT_STRONG_COLOR};"
        )

    def _on_eye(self, checked: bool) -> None:
        self._refresh_eye(checked)
        self._dim(not checked)
        self.visibility_changed.emit(self._index, checked)

    def set_color(self, color: str) -> None:
        self.chip.setStyleSheet(_chip_css(color))

    def set_selected(self, sel: bool) -> None:
        self.setProperty("selected", sel)
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event) -> None:
        self.selected.emit(self._index)
        super().mousePressEvent(event)


class FMCanvasWidget(QWidget):
    """FibsemImageCanvas + per-channel FM layer model + composite + layers popover.

    The channel model, the layers popover and the z-scrubbing are independent of *how*
    the blended frame is shown, so a subclass can swap the canvas (:meth:`_make_canvas`)
    and how the composite reaches it (:meth:`_show_composite`) while keeping all of it —
    see :class:`FMRealSpaceCanvasWidget`.
    """

    # The plane on screen changed: a z step, or max projection toggled. The bar under
    # the view follows it (`current_z`, `max_projection`), as its Z reads the plane.
    z_display_changed = Signal()

    def _make_canvas(self) -> FibsemCanvasBase:
        """The canvas this widget composites onto."""
        return FibsemImageCanvas()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.canvas = self._make_canvas()
        self._layers: List[FMLayer] = []
        self._pixel_size: Optional[float] = None
        self._canvas_shape: Optional[Tuple[int, int]] = None  # drawn-axes shape
        self._shape: Optional[Tuple[int, int]] = (
            None  # composite target shape (last upserted layer)
        )
        # z-stack scrubbing: keep the full ZYX stack per channel + display state
        self._stacks: Dict[str, np.ndarray] = {}  # channel name -> ZYX stack
        self._mip_clim: Dict[
            str, Tuple[float, float]
        ] = {}  # fixed clim while scrubbing
        self._z_index: int = 0
        self._z_max: int = 0  # nz - 1
        self._max_projection: bool = True  # default: MIP (behaviour-preserving)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.canvas)

        # z-slider (shown only for a multi-plane stack with max-projection off)
        self._z_row = QWidget()
        zrl = QHBoxLayout(self._z_row)
        zrl.setContentsMargins(6, 2, 6, 4)
        zrl.setSpacing(6)
        zrl.addWidget(QLabel("z"))
        # Step buttons either side of the slider: a slider alone cannot be nudged
        # one plane at a time reliably, and single-plane stepping is how you
        # actually find focus in a stack.
        self._z_prev = self._z_step_button("‹", "Previous Z-slice", -1)
        zrl.addWidget(self._z_prev)
        self._z_slider = QSlider(Qt.Orientation.Horizontal)
        self._z_slider.setMinimum(0)
        self._z_slider.setSingleStep(1)
        self._z_slider.setPageStep(1)
        self._z_slider.valueChanged.connect(self._on_z_changed)
        zrl.addWidget(self._z_slider, 1)
        self._z_next = self._z_step_button("›", "Next Z-slice", 1)
        zrl.addWidget(self._z_next)
        self._z_label = QLabel("1/1")
        zrl.addWidget(self._z_label)
        self._z_row.setVisible(False)
        lay.addWidget(self._z_row)

        self._btn_layers = self.canvas.add_toolbar_button(
            "mdi:layers", "FM channels", self._toggle_layers_panel, checkable=True
        )
        # max-projection toggle (checked = MIP; uncheck to scrub the z-slider)
        self._btn_mip = self.canvas.add_toolbar_button(
            "mdi:arrow-collapse-vertical",
            "Max projection",
            self._on_mip_button,
            checkable=True,
        )
        self._btn_mip.setChecked(True)
        self._btn_mip.setVisible(
            False
        )  # shown only once a multi-plane z-stack is loaded
        # FM contrast/gamma is per-channel (layers popover); the canvas's built-in
        # grayscale contrast button does nothing on the RGB composite — hide it.
        self.canvas.btn_contrast.hide()
        self.canvas._reposition_overlay_buttons()

        self._panel = FMLayersPanel(self)
        self._panel.changed.connect(self._on_layers_edited)
        self._panel.moved.connect(self._on_panel_moved)
        self._panel.close_requested.connect(self._close_layers_panel)
        self._panel.hide()

    # ── public API ────────────────────────────────────────────────────────

    def _upsert_layer(
        self, name: str, data: np.ndarray, color: Optional[str]
    ) -> FMLayer:
        """Create or update a channel's layer (2-D data + colour); display props preserved.

        Rebuilds the panel list only when a channel is added — a data-only update (live
        acquisition / z-scrub) must NOT reset the per-channel controls."""
        layer = next((l for l in self._layers if l.name == name), None)
        is_new = layer is None
        if is_new:
            layer = FMLayer(name=name, color=color or "gray")
            self._layers.append(layer)
        layer.data = np.asarray(data)
        if color is not None:
            layer.color = color
        self._shape = layer.data.shape[:2]
        if is_new:
            self._panel.set_layers(self._layers)
        return layer

    def retain_channels(self, names: Sequence[str]) -> None:
        """Drop the layers for channels no longer being displayed.

        `_upsert_layer` only ever adds, which is right for the live path: channels
        arrive one frame at a time and each is a partial update. But a caller showing a
        whole *image* names every channel it has, and one that is absent has to go --
        otherwise its layer stays behind still holding the previous image's pixels, and
        those get blended into the new one. Acquiring a two-channel overview and then a
        one-channel overview drew the second with the first's second channel, which was
        then recorded as the second's own, so every later contrast change faithfully
        redrew the ghost.
        """
        keep = set(names)
        if all(layer.name in keep for layer in self._layers):
            return

        survivors = []
        for layer in self._layers:
            if layer.name in keep:
                survivors.append(layer)
                continue
            self._stacks.pop(layer.name, None)
            self._mip_clim.pop(layer.name, None)
            if self._channel_still_shown(layer.name):
                # Something else on the canvas still has this channel, so its control
                # has to stay for that image to be styled through. Only the pixels go.
                layer.data = None
                layer._clim_cache = None
                survivors.append(layer)

        self._layers = survivors
        self._panel.set_layers(self._layers)

    def _channel_still_shown(self, name: str) -> bool:
        """Whether a channel absent from the current image is displayed anywhere else.

        False here: this canvas shows one image at a time, so a channel it does not
        have is a channel nothing has. Overridden where several images share the
        controls.
        """
        return False

    def set_full_scale(self, value: Optional[float]) -> None:
        """The value a camera pixel saturates at, for the histogram's full range;
        None leaves it to the image's 8- or 16-bit type."""
        self._panel.histogram.set_full_scale(value)
        self._panel.refresh_histogram()

    def set_channel(
        self, name: str, data: np.ndarray, color: Optional[str] = None
    ) -> None:
        """Upsert a channel's 2-D image (live path — no z-stack); display props preserved.

        Setting several channels? Use :meth:`set_channels`. Each call here recomposites,
        and a recomposite is not cheap.
        """
        self._set_channel_data(name, data, color)
        self._recomposite()

    def set_channels(
        self, items: Sequence[Tuple[str, np.ndarray, Optional[str]]]
    ) -> None:
        """Upsert several channels and composite **once**, where a loop composites once
        each.

        A recomposite reduces every layer of this image and then re-renders every other
        held image, reducing all of *their* layers too. So setting C channels one at a
        time does C times the work of setting them together, and C-1 of the blends are
        discarded by the next call in the same loop.

        That was invisible while the reduction was a strided view costing nothing. It is
        not invisible now it box-averages: measured on a 4-channel preview with one 10x10
        overview also on the canvas, 148 ms per update channel-by-channel against 37 ms
        batched -- for the same picture. The live overview preview updates once a tile,
        so this is the difference between a run you can watch and one you cannot.
        """
        for name, data, color in items:
            self._set_channel_data(name, data, color)
        self._recomposite()

    def _set_channel_data(
        self, name: str, data: np.ndarray, color: Optional[str]
    ) -> None:
        """The layer half of `set_channel`, without the composite."""
        had_stack = self._stacks.pop(name, None) is not None
        self._mip_clim.pop(name, None)
        layer = self._upsert_layer(name, data, color)
        if had_stack:  # leaving z-scrub for a live 2-D frame → auto-contrast again
            layer.autocontrast = True
            layer.clim = None
            self._refresh_z_controls()  # a stack went away → maybe hide the z-controls

    def set_fm_image(self, image: "FluorescenceImage") -> None:
        """Composite every channel of an acquired ``FluorescenceImage`` (CZYX), keeping the
        z-stacks so the z-slider / max-projection toggle can scrub them.

        Pixel size and per-channel name/colour come from the image metadata; channels
        upsert by name and blend additively. Defaults to
        the max-intensity projection.
        """
        md = image.metadata
        self.set_pixel_size(getattr(md, "pixel_size_x", None))
        data = np.asarray(image.data)
        self._stacks = {}
        self._mip_clim = {}
        self._z_index = 0
        for ci, channel in enumerate(md.channels):
            if data.ndim >= 4:  # CZYX
                stack = np.asarray(data[ci])
            elif data.ndim == 3:  # ZYX (single channel)
                stack = np.asarray(data)
            else:  # 2-D single plane
                stack = np.asarray(data)[None]
            self._stacks[channel.name] = stack
            self._upsert_layer(channel.name, stack.max(axis=0), channel.color)
        # After the upserts, so the panel is rebuilt once and from the final set.
        self.retain_channels([channel.name for channel in md.channels])
        self._refresh_z_controls()
        self._apply_z_mode()

    def set_layers(self, layers: List[FMLayer]) -> None:
        self._layers = list(layers)
        for l in self._layers:
            if l.data is not None:
                self._shape = l.data.shape[:2]
        self._panel.set_layers(self._layers)
        self._recomposite()

    def set_pixel_size(self, pixel_size: Optional[float]) -> None:
        self._pixel_size = pixel_size
        if pixel_size and self._canvas_shape is not None:
            self.canvas.pixel_size = pixel_size  # rescales the scalebar + redraws

    def clear(self) -> None:
        self._layers = []
        self._canvas_shape = None
        self._stacks = {}
        self._mip_clim = {}
        self._z_index = 0
        self._refresh_z_controls()  # hides the z-controls (no stacks)
        self._panel.set_layers(self._layers)
        self.canvas.clear()

    @property
    def layers(self) -> List[FMLayer]:
        return self._layers

    # ── display ───────────────────────────────────────────────────────────

    def _composite_inputs(self) -> Tuple[List[FMLayer], Optional[Tuple[int, int]]]:
        """The layers to blend and the shape to blend them at.

        A subclass that shows the composite smaller than it is can substitute reduced
        planes here, so the blend costs what is displayed rather than what was acquired.
        """
        return self._layers, self._shape

    def _recomposite(self) -> None:
        layers, shape = self._composite_inputs()
        rgb = composite_fm_layers(layers, shape)
        if rgb is None:
            return
        h, w = rgb.shape[:2]
        reshaped = self._canvas_shape != (h, w)
        self._canvas_shape = (h, w)
        self._show_composite(rgb, reshaped)
        self._panel.refresh_histogram()

    def _restyle(self) -> None:
        """Redraw under the current layer settings, the pixels being unchanged.

        Separate from :meth:`_recomposite` because the two are different questions that
        happened to have the same answer here. New pixels have to be blended; a colour,
        opacity or gamma edit only has to be *shown*, and a subclass that draws part of
        what it holds can answer that without blending everything it holds first.
        """
        self._recomposite()

    def _show_composite(self, rgb: np.ndarray, reshaped: bool) -> None:
        """Put the blended RGB frame on the canvas.

        The only place compositing touches the canvas, and so the seam a subclass
        overrides to display the same frame differently — placed in stage space rather
        than filling the view. *reshaped* is True when the frame's pixel dimensions
        changed, which is the expensive path; the steady state swaps pixels only.
        """
        if reshaped:
            # (re)build axes + scalebar at this shape and show the composite
            # directly — no fake single-channel FibsemImage needed
            self.canvas.set_array(rgb, pixel_size=self._pixel_size)
        else:
            self.canvas.update_display(rgb)  # steady state: swap pixels only

    # ── z-stack scrubbing ──────────────────────────────────────────────────

    def _refresh_z_controls(self) -> None:
        """Recompute the z-range from the current stacks and show/hide the z-controls.

        The Max-projection toggle + z-slider appear only when a multi-plane stack is
        present — so a single-frame (live microscope) FM canvas shows neither."""
        nz = max((s.shape[0] for s in self._stacks.values()), default=1)
        self._z_max = max(0, nz - 1)
        self._z_index = min(self._z_index, self._z_max)
        self._z_slider.blockSignals(True)
        self._z_slider.setMaximum(self._z_max)
        self._z_slider.setValue(self._z_index)
        self._z_slider.blockSignals(False)
        self._btn_mip.setVisible(self._z_max > 0)
        self.canvas._reposition_overlay_buttons()
        self._update_z_visibility()

    def _update_z_visibility(self) -> None:
        """The z-slider shows only for a multi-plane stack with max-projection off."""
        show = self._z_max > 0 and not self._max_projection
        self._z_row.setVisible(show)
        if show:
            self._z_label.setText(f"{self._z_index + 1}/{self._z_max + 1}")

    def _plane_for(self, stack: np.ndarray) -> np.ndarray:
        """The 2-D plane to display for a ZYX *stack* under the current mode."""
        if self._max_projection or stack.shape[0] <= 1:
            return stack.max(axis=0)
        return stack[min(self._z_index, stack.shape[0] - 1)]

    def _apply_z_mode(self) -> None:
        """Set each stacked channel's plane + contrast for the current mode, then composite.

        MIP → auto-contrast per the projection; scrub → a fixed clim (computed once off the
        MIP) held across planes, so brightness doesn't jump. Live 2-D channels (no stack)
        are left untouched."""
        for layer in self._layers:
            stack = self._stacks.get(layer.name)
            if stack is None:
                continue
            self._apply_contrast_mode(layer, stack)
            layer.data = self._plane_for(stack)
        self._recomposite()

    def _apply_contrast_mode(self, layer: FMLayer, stack: np.ndarray) -> None:
        """Set a stacked channel's contrast for the current mode; its plane is untouched."""
        if self._max_projection or stack.shape[0] <= 1:
            # single plane (incl. every live frame) or an explicit MIP: default to
            # auto-contrast UNLESS the user chose manual. Keying off layer.manual (an
            # explicit user choice) rather than layer.autocontrast (which the z-scrub
            # branch below also toggles) is what lets a MIP toggle restore auto while a
            # live feed — every frame lands here — keeps the user's manual contrast.
            if not layer.manual:
                layer.autocontrast = True
                layer.clim = None
        elif not layer.manual:
            # Same guard as above: a z-scrub holds one MIP-derived clim across
            # planes, but never over a contrast range the user set by hand.
            clim = self._mip_clim.get(layer.name)
            if clim is None:
                clim = auto_clim(stack.max(axis=0))
                self._mip_clim[layer.name] = clim
            layer.autocontrast = False
            layer.clim = clim

    def _on_layers_edited(self) -> None:
        """A layers-panel edit. A channel handed back to Auto (the pill, or Reset) takes
        the held clim at once, rather than auto-contrasting the one plane on screen
        until the next z move."""
        for layer in self._layers:
            stack = self._stacks.get(layer.name)
            if stack is not None:
                self._apply_contrast_mode(layer, stack)
        self._restyle()

    def _z_step_button(self, glyph: str, tooltip: str, delta: int) -> QToolButton:
        button = QToolButton()
        button.setText(glyph)
        # The one mouse-only way to step a single slice; 20 px read as 16 on
        # screen and was the smallest target on the canvas.
        button.setFixedSize(26, 24)
        button.setToolTip(tooltip)
        button.setStyleSheet(_Z_STEP_BTN_STYLE)
        button.clicked.connect(lambda: self.step_z(delta))
        return button

    @property
    def current_z(self) -> int:
        """The displayed z-plane. 0 while max-projection is on, which has no plane.

        Correlation reads this to give a point picked on the FM image its z.
        """
        return 0 if self._max_projection else self._z_index

    def step_z(self, delta: int) -> None:
        """Move the z-slider by *delta* planes; a no-op under max-projection."""
        if self._max_projection or self._z_max <= 0:
            return
        self._z_slider.setValue(
            max(0, min(self._z_max, self._z_slider.value() + int(delta)))
        )

    @property
    def max_projection(self) -> bool:
        """Whether the max projection is shown, rather than one plane."""
        return self._max_projection

    def _on_z_changed(self, value: int) -> None:
        self._z_index = value
        self._z_label.setText(f"{value + 1}/{self._z_max + 1}")
        self._apply_z_mode()
        self.z_display_changed.emit()

    def _on_max_projection_toggled(self, on: bool) -> None:
        self._max_projection = bool(on)
        self._update_z_visibility()
        self._apply_z_mode()
        self.z_display_changed.emit()

    def set_max_projection(self, on: bool) -> None:
        """Show the max projection, or a single z-plane.

        The setter syncs the toolbar button, so a subclass can choose a different
        default without the button disagreeing with what is drawn — correlation
        wants planes, because a projection has no z to give a picked point.
        """
        self._btn_mip.setChecked(bool(on))
        self._on_max_projection_toggled(bool(on))

    def _on_mip_button(self) -> None:
        """Toolbar toggle → max-projection on/off (checked = MIP)."""
        self._on_max_projection_toggled(self._btn_mip.isChecked())

    # ── layers popover ────────────────────────────────────────────────────

    def _toggle_layers_panel(self) -> None:
        if self._btn_layers.isChecked():
            self._panel.set_layers(self._layers)
            self._position_panel()
            self._panel.show()
            self._panel.raise_()
            self._panel.refresh_histogram()
        else:
            self._panel.hide()

    # Where the user last dragged the panel to, as an offset from the canvas's
    # top-right corner. Class-level on purpose: the correlation dialog builds a fresh
    # FM canvas per site, and the panel should reopen where it was left, not snap
    # back to the corner every site. None = never moved = the default spot.
    _panel_offset: Optional[QPoint] = None

    def _panel_anchor(self) -> QPoint:
        """The canvas's top-right corner in global coordinates (the toolbar lives there)."""
        return self.canvas.mapToGlobal(QPoint(self.canvas.width() - 8, 44))

    def _position_panel(self) -> None:
        self._panel.adjustSize()
        anchor = self._panel_anchor()
        if FMCanvasWidget._panel_offset is None:
            pos = QPoint(anchor.x() - self._panel.width(), anchor.y())
        else:
            pos = anchor + FMCanvasWidget._panel_offset
        self._panel.move(_clamp_to_screen(pos, self._panel.size(), anchor))

    def _on_panel_moved(self) -> None:
        FMCanvasWidget._panel_offset = self._panel.pos() - self._panel_anchor()

    def _close_layers_panel(self) -> None:
        self._panel.hide()
        self._btn_layers.setChecked(False)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._panel.isVisible():
            self._position_panel()

    def hideEvent(self, event) -> None:
        # The panel is a top-level tool window, so it does not go away with this
        # widget on its own: closing the correlation dialog for one site left it
        # floating over whatever came next.
        super().hideEvent(event)
        # Also reached from C++ while a parent window is being destroyed: Qt hides
        # the children first. When that destruction is a Python garbage-collection
        # pass, this wrapper's instance dict may already have been cleared, and an
        # exception raised inside a Qt virtual is fatal under PyQt5 (the process
        # aborts). So look the attributes up tolerantly and never raise here.
        panel = self.__dict__.get("_panel")
        button = self.__dict__.get("_btn_layers")
        if panel is None or button is None:
            return
        try:
            panel.hide()
            button.setChecked(False)
        except RuntimeError:  # wrapped C/C++ object already deleted
            pass


class FMRealSpaceCanvasWidget(FMCanvasWidget):
    """FM channel model and layer controls, composited onto a real-space canvas.

    Identical to :class:`FMCanvasWidget` above the display: the same channel stacks, the
    same layers popover, the same z-scrubbing. The difference is where the blended frame
    lands — placed at the stage position it was acquired at, on a black stage-space
    backdrop, rather than filling the view.

    That placement is what lets overlays work in stage coordinates: a planned tile grid
    can be drawn before anything is acquired, and position markers do not depend on there
    being an image to reproject onto.

    Layers are shared across everything placed, which is right for an overview — a mosaic
    should render uniformly, and per-image contrast would emphasise the seams rather than
    hide them.

    **The canvas is not FM-only.** It knows nothing about modality: ``add_image`` takes
    any 2-D or RGB array with a position and a pixel size, so a caller can place FIB or
    SEM images alongside the composite and they will register with it in stage space::

        widget.canvas.add_image(sem_data, centre=(x, y), pixel_size=ps, zorder=-1)

    This widget only manages the one key it composites into (:attr:`COMPOSITE_KEY`), so
    anything else placed is left alone by a layer change. What is FM-specific here is the
    *controls* — channels, blending, the layers popover — not the display.
    """

    COMPOSITE_KEY = "fm-composite"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._placement: Tuple[float, float] = (0.0, 0.0)
        self._composite_key: str = self.COMPOSITE_KEY
        # Channel planes of everything placed, so a layer change can re-render images
        # composited long ago. Only the newest is in `_layers`; the rest are here.
        self._held: Dict[str, Dict[str, np.ndarray]] = {}
        # Auto contrast limits per placed image per channel, as
        # ``{key: {channel: (source_plane, (lo, hi))}}``. See `_auto_clim`.
        self._held_clim: Dict[
            str, Dict[str, Tuple[np.ndarray, Tuple[float, float]]]
        ] = {}

    def _make_canvas(self) -> FibsemCanvasBase:
        return FibsemRealSpaceCanvas()

    def _channel_still_shown(self, name: str) -> bool:
        """True while any placed image has this channel.

        Several images share one set of controls here, so a channel dropped from the
        newest is not dropped from the canvas -- an earlier overview may well have it.
        Removing the control would leave that overview with a channel nothing can
        style, and its detail source would quietly stop drawing it: acquire a
        one-channel overview and the two-channel one beside it loses a colour.
        """
        return any(name in planes for planes in self._held.values())

    # ── placement ─────────────────────────────────────────────────────────

    def set_composite_key(self, key: str) -> None:
        """Choose which placed image subsequent channel data composites into.

        Re-using a key replaces that image; a new key adds one. So a second overview
        acquired somewhere else joins the first on the canvas rather than replacing it,
        which is the reason for placing things in stage space at all.
        """
        self._composite_key = key

    def placed_overviews(self) -> List[str]:
        """Keys of everything this widget has composited, oldest first."""
        return list(self._held)

    def forget_overview(self, key: str) -> bool:
        """Drop the channel planes held for one image. False if none were held.

        The counterpart to the canvas's `remove_image`, and it has to be called with it:
        the planes are what `_patch` draws from, so keeping them for an image no longer
        placed leaks the pixels and leaves `_channel_still_shown` answering for a channel
        nothing displays.
        """
        self._held_clim.pop(key, None)
        return self._held.pop(key, None) is not None

    def clear_overviews(self) -> None:
        """Drop every composited image, leaving overlays and the channel model alone."""
        for key in list(self._held):
            self.canvas.remove_image(key)
        self._held.clear()
        self._held_clim.clear()

    def set_placement(self, centre: Tuple[float, float]) -> None:
        """Where the composite sits, in metres from the canvas origin.

        Set before the frame it applies to. The caller projects a stage position into
        the display plane (see :mod:`fibsem.fm.reprojection`); this widget only carries
        the result through to the canvas.
        """
        self._placement = (float(centre[0]), float(centre[1]))

    def set_world_extent(
        self,
        width: Optional[float],
        height: Optional[float] = None,
        centre: Tuple[float, float] = (0.0, 0.0),
        refit: bool = True,
    ) -> None:
        """Declare the working area the canvas represents — see the canvas method."""
        self.canvas.set_world_extent(width, height, centre, refit)

    # ── display ───────────────────────────────────────────────────────────

    def _show_composite(self, rgb: np.ndarray, reshaped: bool) -> None:
        """Place the composite, rather than letting it fill the view.

        A reshaped frame has to be re-placed, since its extent depends on its pixel
        dimensions; otherwise the pixels are swapped in place, which keeps the artist and
        so its position and draw order.
        """
        if not self._pixel_size:
            return  # nothing to scale against; the caller has not said how big a pixel is
        key = self._composite_key
        # The composite is blended at display resolution, so it has fewer pixels than
        # the data it represents while covering the same ground. Placement is by pixel
        # size, so the reduction has to be spent there -- otherwise a mosaic reduced 10x
        # is placed a tenth of its size, which is what happened when the blend first
        # moved to display resolution and the pixel size did not follow.
        # The composite is blended at display resolution, so it holds fewer pixels than
        # the data it represents while covering the same ground. Say so explicitly
        # rather than letting the canvas infer the ground from shape x pixel size --
        # inferring placed a mosaic reduced 10x at a tenth of its size.
        covers = None
        if self._shape:
            covers = (
                self._shape[1] * self._pixel_size,
                self._shape[0] * self._pixel_size,
            )
        # Keep this image's planes at *acquisition* resolution: they are what `_patch`
        # slices, so how far a zoom can go is set by what is kept here. No reduction is
        # cached beside them -- the canvas holds the patch it last fetched and refetches
        # only when the view outgrows it, so a second cache would answer a question
        # nothing asks.
        self._held[key] = {
            layer.name: layer.data for layer in self._layers if layer.data is not None
        }
        # Placed over other images rather than over a background, so it goes on as
        # colour plus coverage: an opaque frame hides whatever it covers, including
        # where it holds nothing itself. That is what painted a sparse overview's
        # unacquired tiles black over the full one beneath it.
        placed = to_rgba(rgb)
        if reshaped or key not in self.canvas.placed_keys:
            self.canvas.add_image(
                placed,
                centre=self._placement,
                pixel_size=self._pixel_size,
                key=key,
                covers=covers,
                # Ordered by the *acquired* pixel size: how much detail an image holds
                # is a property of the data, not of the blend.
                zorder=self._detail_zorder(self._pixel_size),
                # Bound to the key, and held by the canvas for as long as the image is
                # placed, so dropping the image drops the source with it. `rgb` above is
                # the whole image at the display cap -- the same answer this would give
                # for `WHOLE_IMAGE` -- so it stands as the first patch and nothing is
                # blended twice to get started.
                detail=lambda region, max_px, key=key: self._patch(key, region, max_px),
            )
        else:
            self.canvas.update_image(key, placed)
        # Everything else placed is restyled through its own source, which asks only
        # about images the viewport actually intersects. `_restyle_others` re-blended
        # every held image whether it was on screen or not, which is where five
        # overviews cost five blends a frame.
        self.canvas.refresh_detail(force=True)

    def _restyle(self) -> None:
        """A layer edit changes no pixels, so there is nothing to blend up front.

        The base re-blends everything it holds and re-places it. Here the canvas asks
        each source for the part of its image that is on screen, at the resolution the
        screen can use, and skips the images that are not on screen at all.
        """
        self.canvas.refresh_detail(force=True)

    def _patch(
        self, key: str, region: ImageRegion, max_px: int
    ) -> Optional[Tuple[np.ndarray, ImageRegion]]:
        """The part of a placed overview *region* names, blended, at most *max_px* across.

        What the canvas asks for as the view moves. The blend runs **at patch
        resolution** rather than over a finished composite, which is the inversion
        `_composite_inputs` already makes for a different reason: reducing first and
        blending second costs the pixels that survive rather than the pixels held.

        Snapped outward to whole stored pixels, and the region *actually* covered is
        returned rather than the one asked for -- the canvas draws the patch over the
        rectangle this names, and a fractional-pixel disagreement between the two would
        show as a seam every time the view moved.

        Contrast comes from `_pinned`, so it belongs to the image rather than to this
        region of it. Without that a dim corner would be stretched to itself and drawn as
        bright as the sample.
        """
        planes = self._held.get(key)
        if not planes:
            return None
        layers = [layer for layer in self._layers if layer.name in planes]
        if not layers:
            return None

        height, width = planes[layers[0].name].shape[:2]
        x0 = min(max(0, int(np.floor(region.left * width))), width - 1)
        y0 = min(max(0, int(np.floor(region.top * height))), height - 1)
        x1 = min(width, max(int(np.ceil(region.right * width)), x0 + 1))
        y1 = min(height, max(int(np.ceil(region.bottom * height)), y0 + 1))

        blended = [
            self._pinned(
                key,
                layer,
                planes[layer.name],
                downsample(planes[layer.name][y0:y1, x0:x1], max_px),
            )
            for layer in layers
        ]
        # Shape passed explicitly so hiding every channel yields black rather than
        # nothing: `to_rgba` turns black into transparent, which is the image
        # disappearing. Declining here would leave the last patch drawn instead.
        rgb = composite_fm_layers(blended, blended[0].data.shape[:2])
        if rgb is None:
            return None
        return to_rgba(rgb), ImageRegion(
            x0 / width, x1 / width, y0 / height, y1 / height
        )

    def _auto_clim(
        self, key: str, name: str, source: np.ndarray
    ) -> Tuple[float, float]:
        """Auto contrast limits for one channel of one placed image, computed once.

        **Pinned to the whole image, not to what is drawn of it.** `composite_fm_layers`
        takes its own percentile from whatever array it is handed, and caches that on
        the *identity* of the array. Both are right for a live frame and wrong for a part
        of a stored one: drawing a region would stretch the contrast to that region, and
        every region is a fresh array, so panning would restyle the image under the
        cursor. Held here instead, so which part is drawn cannot change how it looks.

        Measured on the **stored** plane rather than the reduced one it is drawn through.
        `downsample`
        box-averages, and averaging narrows a histogram by however much power the image
        has at the pixel scale -- so limits taken from the reduction are limits for one
        particular display cap, and a patch drawn at a different reduction would not
        match them. Measured on white noise the reduced span is 0.45x the stored one; on
        smooth structure with shot noise, which is what fluorescence data looks like, the
        two agree to 1.00. So this is the same picture in practice and the right answer
        in principle.

        `auto_clim` strides to ~250k samples first, so reading the full plane is cheap --
        8.6 ms for a 12632 sq uint16 mosaic. It is handed the raw array deliberately:
        `np.asarray(..., dtype=np.float32)` on that plane costs 150 ms and 638 MB before
        a single percentile is taken.

        Keyed on the identity of the stored plane, which a recomposite does not rebuild
        -- keying on the reduction would miss every time and cache nothing.
        """
        cached = self._held_clim.setdefault(key, {})
        hit = cached.get(name)
        if hit is not None and hit[0] is source:
            return hit[1]
        clim = auto_clim(np.asarray(source))
        cached[name] = (source, clim)
        return clim

    def _pinned(
        self, key: str, layer: FMLayer, source: np.ndarray, reduced: np.ndarray
    ) -> FMLayer:
        """*layer* ready to blend *reduced*, with contrast that will not drift.

        A channel the user has taken off Auto keeps the limits they set -- pinning is
        about making *automatic* contrast independent of what is on screen, not about
        overriding a choice.
        """
        if not layer.autocontrast and layer.clim is not None:
            return replace(layer, data=reduced, _clim_cache=None)
        return replace(
            layer,
            data=reduced,
            clim=self._auto_clim(key, layer.name, source),
            autocontrast=False,
            _clim_cache=None,
        )

    def _reduce(self, plane: np.ndarray) -> np.ndarray:
        """A plane at the resolution the canvas will actually store.

        `downsample` box-averages, so this allocates rather than returning a view — 2 ms
        for a 1024x4712 mosaic plane, against the ~150 ms blend it saves by running
        before the blend rather than after. Striding would cost nothing but delete fine
        structure.

        Runs on every layer change, once per held image per channel, so it is the one
        place where that per-call cost is multiplied. Watch it if either count grows.
        """
        return downsample(np.asarray(plane), self.canvas.display_max_px)

    def _composite_inputs(self) -> Tuple[List[FMLayer], Optional[Tuple[int, int]]]:
        """Blend at display resolution, not acquisition resolution.

        The canvas decimates whatever it is handed, so blending a full mosaic first
        computes ~99% of a result that is then thrown away — 153 ms per layer change for
        a 1x5 overview, against 2.6 ms reduced, and it is the layer sliders that fire it
        continuously. Blending the reduced planes is the same picture for the cost of the
        pixels that survive.
        """
        key = self._composite_key
        reduced = [
            self._pinned(key, layer, layer.data, self._reduce(layer.data))
            if layer.data is not None
            else layer
            for layer in self._layers
        ]
        first = next((layer.data for layer in reduced if layer.data is not None), None)
        return reduced, (first.shape[:2] if first is not None else self._shape)

    @staticmethod
    def _detail_zorder(pixel_size: float) -> float:
        """Draw finer images over coarser ones, whatever order they arrived in.

        Arrival order is the wrong answer here. A wide, coarse overview acquired *after*
        a detailed one covers the same ground, so by default it would hide the better
        data underneath it — and the more detail an image has, the more it deserves to
        be on top. Ordering by pixel size instead means a coarse survey always sits
        behind whatever was taken at higher resolution over it.
        """
        return -pixel_size * 1e9  # nanometres/px, negated: smaller pixels draw on top

    def set_pixel_size(self, pixel_size: Optional[float]) -> None:
        """Record the scale without touching the canvas's own.

        The base assigns `canvas.pixel_size` to drive the scalebar, but here the canvas
        takes its scale from the placed image instead — assigning it directly would set a
        scalebar that disagrees with what is drawn.
        """
        self._pixel_size = pixel_size


def _clamp_to_screen(pos: QPoint, size: QSize, near: QPoint) -> QPoint:
    """Keep a top-level panel fully on the screen that holds *near*.

    A remembered offset can point off-screen once the window moves to a smaller
    display, and a frameless window with its header off-screen cannot be dragged back.
    """
    screen = QApplication.screenAt(near) or QApplication.primaryScreen()
    if screen is None:
        return pos
    avail: QRect = screen.availableGeometry()
    x = min(max(pos.x(), avail.left()), avail.right() - size.width() + 1)
    y = min(max(pos.y(), avail.top()), avail.bottom() - size.height() + 1)
    return QPoint(x, y)


def _hist_stats_text(hist: Histogram) -> str:
    """The image's minimum and maximum, and its saturated share in red when any."""
    text = f"Min {hist.minimum:.0f}&nbsp;&nbsp;&nbsp;&nbsp;Max {hist.maximum:.0f}"
    if hist.saturated > 0:
        share = f"{hist.saturated * 100:.2g}%"
        text += (
            f"&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:{ERROR_TEXT_COLOR}'>"
            f"Saturated {share}</span>"
        )
    return text


def _shown_clim(layer: FMLayer) -> Tuple[float, float]:
    """The contrast limits *layer* is drawn at: its own when set by hand, else the
    auto limits the composite worked out for these pixels."""
    if not layer.autocontrast and layer.clim is not None:
        return layer.clim
    cache = layer._clim_cache
    if cache is not None and cache[0] is layer.data:
        return cache[1]
    # no float copy of the whole frame: auto_clim samples it first
    return auto_clim(np.asarray(layer.data))


class FMLayersPanel(QFrame):
    """Floating per-channel controls — a dark channel list (eye toggle + colour chip
    + name) over a detail panel (colormap / opacity / gamma / contrast, with the
    channel's intensity histogram, redrawn on every frame for focusing) for the
    selected channel. Emits :attr:`changed` whenever an edit needs a re-composite."""

    changed = Signal()
    moved = Signal()  # the user finished dragging the panel somewhere
    close_requested = Signal()  # the × in the header

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        # Float as a separate top-level tool window: the panel overlays the
        # matplotlib canvas, and as a child widget its native sliders were forced
        # to repaint (and flicker) on every canvas redraw during a slider drag.
        self.setWindowFlags(Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint)
        # Cursor-to-window offset while the header is being dragged; None otherwise.
        self._drag_origin: Optional[QPoint] = None
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setObjectName("fmPanel")
        self.setStyleSheet(_PANEL_QSS)
        self.setFixedWidth(268)

        self._layers: List[FMLayer] = []
        self._rows: List[_ChannelRow] = []
        self._selected: int = 0
        self._updating = False  # guard so programmatic updates don't emit changed
        self._data_lo: float = 0.0
        self._data_span: float = 1.0

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 16)
        root.setSpacing(0)

        header = QHBoxLayout()
        header.setSpacing(8)
        hicon = QLabel()
        hicon.setPixmap(
            fibsem_icon("mdi:layers-triple-outline", color=TEXT_MUTED_COLOR).pixmap(
                QSize(16, 16)
            )
        )
        title = QLabel("FM CHANNELS")
        title.setObjectName("panelTitle")
        header.addWidget(hicon)
        header.addWidget(title)
        header.addStretch()
        grip = QLabel()
        grip.setToolTip("Drag to move")
        grip.setPixmap(
            fibsem_icon("mdi:drag-horizontal-variant", color=TEXT_MUTED_COLOR).pixmap(
                QSize(16, 16)
            )
        )
        header.addWidget(grip)
        self._btn_close = QToolButton()
        self._btn_close.setObjectName("closeBtn")
        self._btn_close.setToolTip("Close")
        self._btn_close.setIcon(fibsem_icon("mdi:close", color=TEXT_MUTED_COLOR))
        self._btn_close.setIconSize(QSize(14, 14))
        self._btn_close.setFixedSize(18, 18)
        self._btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_close.clicked.connect(self.close_requested)
        header.addWidget(self._btn_close)
        # The whole header row is the drag handle; kept as a widget so the mouse
        # handlers below can tell a drag from a click on the controls beneath it.
        self._header = QWidget()
        self._header.setLayout(header)
        self._header.setCursor(Qt.CursorShape.OpenHandCursor)
        root.addWidget(self._header)
        root.addSpacing(12)

        self._list_box = QVBoxLayout()
        self._list_box.setSpacing(2)
        root.addLayout(self._list_box)
        root.addSpacing(12)

        div = QFrame()
        div.setObjectName("divider")
        div.setFixedHeight(1)
        root.addWidget(div)
        root.addSpacing(12)

        # detail header (selected channel)
        dh = QHBoxLayout()
        dh.setSpacing(8)
        self.sel_chip = QLabel()
        self.sel_chip.setFixedSize(11, 11)
        self.sel_name = QLabel("—")
        self.sel_name.setObjectName("selName")
        sel_tag = QLabel("selected")
        sel_tag.setObjectName("selTag")
        dh.addWidget(self.sel_chip)
        dh.addWidget(self.sel_name)
        dh.addStretch()
        dh.addWidget(sel_tag)
        root.addLayout(dh)
        root.addSpacing(14)

        cm_row = QHBoxLayout()
        cm_lbl = QLabel("Colormap")
        cm_lbl.setObjectName("ctrlLbl")
        self.colormap = QComboBox()
        self.colormap.setFixedWidth(132)
        for c in AVAILABLE_COLORS:
            self.colormap.addItem(_color_icon(c), c)
        self.colormap.currentTextChanged.connect(self._on_colormap)
        cm_row.addWidget(cm_lbl)
        cm_row.addStretch()
        cm_row.addWidget(self.colormap)
        root.addLayout(cm_row)
        root.addSpacing(13)

        # opacity + gamma sliders (label + value, then track)
        self.opacity, self.opacity_val = self._slider_row(root, "Opacity", 0, 100, 100)
        self.opacity.valueChanged.connect(self._on_opacity)
        self.gamma, self.gamma_val = self._slider_row(root, "Gamma", 10, 300, 100)
        self.gamma.valueChanged.connect(self._on_gamma)

        # contrast header (label + Auto pill)
        ch = QHBoxLayout()
        ct_lbl = QLabel("Contrast")
        ct_lbl.setObjectName("ctrlLbl")
        self.autocontrast_cb = QPushButton("Auto")
        self.autocontrast_cb.setObjectName("autoPill")
        self.autocontrast_cb.setCheckable(True)
        self.autocontrast_cb.setChecked(True)
        self.autocontrast_cb.setCursor(Qt.CursorShape.PointingHandCursor)
        self.autocontrast_cb.toggled.connect(self._on_autocontrast)
        ch.addWidget(ct_lbl)
        ch.addStretch()
        ch.addWidget(self.autocontrast_cb)
        root.addLayout(ch)
        root.addSpacing(8)

        self._add_histogram(root)

        self.contrast = _ContrastSlider(Qt.Orientation.Horizontal)
        self.contrast.setRange(0, 1000)
        self.contrast.setValue((0, 1000))
        self.contrast.valueChanged.connect(self._on_contrast)
        root.addWidget(self.contrast)
        root.addSpacing(8)

        cv = QHBoxLayout()
        self.cmin_val = QLabel("0")
        self.cmin_val.setObjectName("valSm")
        self.cmax_val = QLabel("0")
        self.cmax_val.setObjectName("valSm")
        cv.addWidget(self.cmin_val)
        cv.addStretch()
        cv.addWidget(self.cmax_val)
        root.addLayout(cv)
        root.addSpacing(14)

        self.btn_reset = QPushButton("Reset adjustments")
        self.btn_reset.setObjectName("resetBtn")
        self.btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset.clicked.connect(self._on_reset)
        root.addWidget(self.btn_reset)

    # ── drag to move ──────────────────────────────────────────────────────

    def mousePressEvent(self, event) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._header.geometry().contains(event.pos())
        ):
            self._drag_origin = event.globalPos() - self.frameGeometry().topLeft()
            self._header.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_origin is not None:
            self.move(event.globalPos() - self._drag_origin)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_origin is not None:
            self._drag_origin = None
            self._header.setCursor(Qt.CursorShape.OpenHandCursor)
            self.moved.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _add_histogram(self, root: QVBoxLayout) -> None:
        self.histogram = IntensityHistogram()
        self.histogram.setToolTip(
            "The channel's intensities (log scale) over the camera's full range, "
            "with its contrast limits dashed. Click to zoom to the image's range."
        )
        self.histogram.span_changed.connect(self.refresh_histogram)
        root.addWidget(self.histogram)
        root.addSpacing(4)
        self.hist_stats = QLabel("")
        self.hist_stats.setObjectName("valSm")
        self.hist_stats.setTextFormat(Qt.TextFormat.RichText)
        root.addWidget(self.hist_stats)
        root.addSpacing(8)

    def _slider_row(self, root, label: str, lo: int, hi: int, val: int):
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

    # ── populate / select ─────────────────────────────────────────────────

    def set_layers(self, layers: List[FMLayer]) -> None:
        self._layers = layers
        self._updating = True
        prev = self._selected
        for row in self._rows:
            self._list_box.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self._rows = []
        for i, layer in enumerate(layers):
            row = _ChannelRow(i, layer)
            row.selected.connect(self._select_row)
            row.visibility_changed.connect(self._on_visibility)
            self._list_box.addWidget(row)
            self._rows.append(row)
        self._selected = prev if 0 <= prev < len(layers) else 0
        self._updating = False
        self._refresh_selection()
        self._sync_detail()

    def _select_row(self, index: int) -> None:
        if index == self._selected or not (0 <= index < len(self._layers)):
            return
        self._selected = index
        self._refresh_selection()
        self._sync_detail()

    def _refresh_selection(self) -> None:
        for i, row in enumerate(self._rows):
            row.set_selected(i == self._selected)

    def _current(self) -> Optional[FMLayer]:
        return (
            self._layers[self._selected]
            if 0 <= self._selected < len(self._layers)
            else None
        )

    def _sync_detail(self) -> None:
        layer = self._current()
        prev_updating = self._updating  # save/restore so a caller's guard survives
        self._updating = True
        if layer is None:
            self.sel_name.setText("—")
            self.sel_chip.setStyleSheet("background: transparent;")
        else:
            self.sel_chip.setStyleSheet(_chip_css(layer.color))
            self.sel_name.setText(layer.name)
            self.colormap.setCurrentText(layer.color)
            self.opacity.setValue(int(layer.opacity * 100))
            self.opacity_val.setText(f"{int(layer.opacity * 100)}%")
            self.gamma.setValue(int(layer.gamma * 100))
            self.gamma_val.setText(f"{layer.gamma:.2f}")
            # `manual`, not `autocontrast`: a z-scrub turns `autocontrast` off to hold
            # one clim across planes, and that is still Auto.
            self.autocontrast_cb.setChecked(not layer.manual)
            self.contrast.setEnabled(layer.manual)  # manual edits only when off
        self._updating = prev_updating
        self.refresh_histogram()

    def refresh_histogram(self) -> None:
        """Redraw the selected channel's histogram from its pixels now. Only while
        the panel is open: the canvas calls this on every frame."""
        if not self.isVisible():
            return
        layer = self._current()
        data = None if layer is None else layer.data
        if layer is None or data is None:
            self.histogram.set_image(None)
            self.hist_stats.setText("")
            return
        clim = _shown_clim(layer)
        self.histogram.set_image(data, clim, layer.gamma)
        result = self.histogram.result
        assert result is not None
        self.hist_stats.setText(_hist_stats_text(result))
        if not self.contrast.isSliderDown():  # never move a handle being dragged
            self._sync_contrast(*self.histogram.span, clim)

    def _sync_contrast(self, lo: float, hi: float, clim: Tuple[float, float]) -> None:
        """Put the contrast handles at *clim* on a track from *lo* to *hi*, the
        histogram's span, so they stay under its dashed lines."""
        prev_updating = self._updating
        self._updating = True
        span = max(hi - lo, 1.0)
        self._data_lo, self._data_span = lo, span
        clo, chi = clim
        self.contrast.setValue(
            (int((clo - lo) / span * 1000), int((chi - lo) / span * 1000))
        )
        self.cmin_val.setText(f"{int(round(clo))}")
        self.cmax_val.setText(f"{int(round(chi))}")
        self._updating = prev_updating

    # ── edits ─────────────────────────────────────────────────────────────

    def _on_visibility(self, index: int, visible: bool) -> None:
        if self._updating or not (0 <= index < len(self._layers)):
            return
        self._layers[index].visible = visible
        self.changed.emit()

    def _on_colormap(self, color: str) -> None:
        layer = self._current()
        if self._updating or layer is None or not color:
            return
        layer.color = color
        self.sel_chip.setStyleSheet(_chip_css(color))
        if 0 <= self._selected < len(self._rows):
            self._rows[self._selected].set_color(color)
        self.changed.emit()

    def _on_opacity(self, value: int) -> None:
        self.opacity_val.setText(f"{value}%")
        layer = self._current()
        if self._updating or layer is None:
            return
        layer.opacity = value / 100.0
        self.changed.emit()

    def _on_gamma(self, value: int) -> None:
        self.gamma_val.setText("%.2f" % (value / 100.0))
        layer = self._current()
        if self._updating or layer is None:
            return
        layer.gamma = value / 100.0
        self.changed.emit()
        self.refresh_histogram()

    def _on_reset(self) -> None:
        """Reset the selected channel's display adjustments (opacity / gamma /
        contrast → auto); colour + visibility are kept."""
        layer = self._current()
        if layer is None:
            return
        layer.opacity = 1.0
        layer.gamma = 1.0
        layer.autocontrast = True
        layer.manual = False
        layer.clim = None
        self._sync_detail()
        self.changed.emit()

    def _on_autocontrast(self, checked: bool) -> None:
        layer = self._current()
        if self._updating or layer is None:
            return
        layer.autocontrast = checked
        layer.manual = (
            not checked
        )  # explicit user choice — survives live frames / MIP toggles
        if not checked and layer.clim is None and layer.data is not None:
            # seed manual limits from the current auto values so the image doesn't jump
            layer.clim = auto_clim(np.asarray(layer.data, dtype=np.float32))
        self._sync_detail()  # refresh slider value + enabled state
        self.changed.emit()

    def _on_contrast(self) -> None:
        layer = self._current()
        lo_n, hi_n = self.contrast.value()
        lo = self._data_lo + lo_n / 1000.0 * self._data_span
        hi = self._data_lo + hi_n / 1000.0 * self._data_span
        self.cmin_val.setText(f"{int(round(lo))}")
        self.cmax_val.setText(f"{int(round(hi))}")
        if self._updating or layer is None:
            return
        if hi > lo:
            # a range the user set is a manual choice, so a z change keeps it
            layer.autocontrast = False
            layer.manual = True
            layer.clim = (lo, hi)
            self.changed.emit()
            self.refresh_histogram()
