"""FibsemImageCanvas — a single FibsemImage on a :class:`FibsemCanvasBase`.

Holds exactly one image artist, drawn at the origin with ``extent=(-0.5, w-0.5,
h-0.5, -0.5)``, so canvas coordinates *are* image pixels. All navigation, overlay,
toolbar and chrome behaviour comes from the base class.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional, Tuple

import numpy as np
from qtpy.QtCore import Qt

from fibsem.imaging.reduce import downsample
from fibsem.structures.image import FibsemImage
from fibsem.theme.tokens import ACCENT_COLOR
from fibsem.ui.widgets.canvas.canvas_base import (
    _MAX_DISPLAY_PX,
    FibsemCanvasBase,
)
from fibsem.ui.widgets.canvas.overlays.image_stats import ImageStatsPanel, region_stats
from fibsem.ui.widgets.canvas.overlays.loupe import Loupe, patch, pixels_across
from fibsem.ui.widgets.canvas.overlays.rect_overlay import RectOverlay
from fibsem.ui.widgets.canvas.overlays.ruler_profile import place_bottom_left
from fibsem.ui.widgets.canvas.overlays.view_map import (
    ZOOMED_IN,
    ViewMap,
    thumbnail_step,
    view_share,
)

_logger = logging.getLogger(__name__)


class FibsemImageCanvas(FibsemCanvasBase):
    """Reusable matplotlib canvas for FibsemImage.

    * Scroll-wheel zoom centred on cursor
    * Left-drag pan on empty area
    * Pluggable overlay objects via add_overlay() / remove_overlay()
    * Optional scalebar (auto-populated from FibsemImage.metadata.pixel_size)
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._frame: Optional[np.ndarray] = None  # as given, for the readout
        # What the readout says at an image pixel: its text and the value to mark
        # on the contrast histogram. Replaced by a host that knows better (the FM
        # canvas names each channel's value).
        self.pixel_readout: Callable[
            [int, int], Optional[Tuple[str, Optional[float]]]
        ] = self._frame_readout
        self.cursor_moved.connect(self._show_pixel)
        # The values the ruler's profile and the image stats are read from, in this
        # canvas's pixels; None for none. Replaced by the FM canvas, whose frame is a
        # colour composite.
        self.profile_frame: Callable[[], Optional[np.ndarray]] = lambda: self._frame
        # The value a pixel of that frame saturates at, for the image stats'
        # clipping and range; the contrast histogram's, so the two agree. Replaced
        # by the FM canvas, whose histogram is its channels panel's.
        self.full_scale: Callable[[np.ndarray], Optional[float]] = lambda data: (
            self._contrast.section.histogram.full_scale(data)
        )
        # The loupe, at the bottom left while on.
        self._loupe = Loupe(self)
        self._loupe_at: Optional[Tuple[int, int]] = None  # the image pixel it shows
        self.btn_loupe = self._measure.add_tool(
            "mdi:magnify-plus-outline", "Loupe", "Z", self.toggle_loupe
        )
        self._contrast.changed.connect(self._refresh_loupe)
        # The view map, top left while zoomed in; its thumbnail is redrawn only when
        # the frame or the contrast changes, its box whenever the view moves.
        self._view_map = ViewMap(self)
        self._view_map.moved_to.connect(self._centre_view_on)
        self._contrast.changed.connect(self._refresh_thumbnail)
        # Image stats: the panel, and the box it also reads (made when first shown).
        self._stats = ImageStatsPanel(self)
        self._stats_box: Optional[RectOverlay] = None
        self.btn_stats = self._measure.add_tool(
            "mdi:chart-box-outline", "Image stats", "S", self.toggle_stats
        )

    def _frame_readout(
        self, col: int, row: int
    ) -> Optional[Tuple[str, Optional[float]]]:
        frame = self._frame
        if frame is None:
            return None
        value = frame[row, col]
        if frame.ndim == 2:
            whole = np.issubdtype(frame.dtype, np.integer)
            return (f"{int(value)}" if whole else f"{float(value):.3f}"), float(value)
        return " ".join(str(v) for v in np.ravel(value)[:3]), None

    def _show_pixel(self, x: Optional[float], y: Optional[float]) -> None:
        """The pixel under the cursor and its value, top left, with the value
        marked on the contrast histogram and the loupe around it; cleared off the
        image."""
        at = None
        if x is not None and y is not None and self._img_w and self._img_h:
            col, row = int(round(x)), int(round(y))
            if 0 <= col < self._img_w and 0 <= row < self._img_h:
                at = (col, row)
        found = None if at is None else self.pixel_readout(*at)
        if at is not None and found is not None:
            found = (f"{at[0]}, {at[1]} · {found[0]}", found[1])
        self.set_status_readout(None if found is None else found[0])
        self._contrast.section.histogram.set_marker(None if found is None else found[1])
        if self._loupe.isVisible():
            self._loupe_at = at
            self._refresh_loupe()

    # ── loupe ─────────────────────────────────────────────────────────────

    def toggle_loupe(self) -> None:
        """Show or hide the loupe, from :attr:`btn_loupe`."""
        on = self.btn_loupe.isChecked()
        if not on:
            self._loupe_at = None
        self._loupe.set_on(on)
        self._refresh_loupe()

    def loupe_patch(self, col: int, row: int) -> Optional[np.ndarray]:
        """The loupe's pixels around (*col*, *row*), coloured as the canvas draws
        them (rows × columns × 4, uint8); None without an image."""
        frame = self._frame
        imgs = self._ax.get_images()
        if frame is None or not imgs:
            return None
        values, inside = patch(frame, col, row, pixels_across(self.zoom_percent()))
        if frame.ndim == 2:
            # gamma as drawn; the image artist holds the limits
            values = self._contrast.display(values)[0]
        rgba = imgs[0].to_rgba(np.asarray(values), bytes=True)
        rgba[~inside] = 0
        return rgba

    def _refresh_loupe(self) -> None:
        if not self._loupe.isVisible():
            return
        at = self._loupe_at
        self._loupe.show_patch(None if at is None else self.loupe_patch(*at))

    # ── view map ──────────────────────────────────────────────────────────

    def _refresh_thumbnail(self) -> None:
        base = self._display_base
        imgs = self._ax.get_images()
        if base is None or not imgs:
            self._view_map.set_thumbnail(None)
        else:
            step = thumbnail_step(*base.shape[:2])
            values = base[::step, ::step]
            if base.ndim == 2:  # gamma as drawn; the image artist holds the limits
                values = self._contrast.display(values)[0]
            rgba = imgs[0].to_rgba(np.asarray(values), bytes=True)
            self._view_map.set_thumbnail(rgba)
        self._refresh_view_map()

    def _refresh_view_map(self) -> None:
        """Show the map while zoomed in, with the view's box on it."""
        view_map = getattr(self, "_view_map", None)
        if view_map is None:  # still being built
            return
        w, h = self._img_w, self._img_h
        if not w or not h or not self._toolbar_visible:
            view_map.hide()
            return
        view = view_share(self._ax.get_xlim(), self._ax.get_ylim(), w, h)
        view_map.set_view(view)
        zoomed = (view[2] - view[0]) < ZOOMED_IN or (view[3] - view[1]) < ZOOMED_IN
        if zoomed and view_map.isHidden():
            view_map.show()
            view_map.raise_()
        elif not zoomed and not view_map.isHidden():
            view_map.hide()

    def _centre_view_on(self, fx: float, fy: float) -> None:
        """Move the view, at its zoom, to centre on (*fx*, *fy*) of the image."""
        w, h = self._img_w, self._img_h
        if not w or not h:
            return
        for get, set_, centre in (
            (self._ax.get_xlim, self._ax.set_xlim, fx * w - 0.5),
            (self._ax.get_ylim, self._ax.set_ylim, fy * h - 0.5),
        ):
            a, b = get()
            half = (b - a) / 2  # signed: keeps the axis the way it runs
            set_(centre - half, centre + half)
        self._view_moved_by_user()
        self._schedule_redraw()

    def _schedule_redraw(self) -> None:
        super()._schedule_redraw()
        self._refresh_view_map()

    def clear(self) -> None:
        super().clear()
        self._refresh_view_map()

    def set_toolbar_visible(self, visible: bool) -> None:
        super().set_toolbar_visible(visible)
        self._refresh_view_map()  # chrome, as the toolbar is

    # ── image stats ───────────────────────────────────────────────────────

    def toggle_stats(self) -> None:
        """Show or hide the image stats and their box, from :attr:`btn_stats`."""
        on = self.btn_stats.isChecked()
        if on and self._stats_box is None:
            self._stats_box = RectOverlay(
                color=ACCENT_COLOR, linestyle="--", linewidth=1, alpha=0.9
            )
            self._stats_box.rect_changed.connect(self._on_stats_box_moved)
            if self._img_w and self._img_h:  # above the ruler, which sits mid-height
                w, h = self._img_w, self._img_h
                self._stats_box.set_rect(w * 0.375, h * 0.15, w * 0.25, h * 0.25)
            self.add_overlay(self._stats_box)
        elif not on and self._stats_box is not None:
            self.remove_overlay(self._stats_box)
            self._stats_box = None
        self._stats.set_on(on)
        self._claim_input()
        self._refresh_stats()
        self.draw_idle()

    def toggle_ruler(self) -> None:
        super().toggle_ruler()
        self._claim_input()

    def _claim_input(self) -> None:
        """The ruler and the stats box share input while either is on: each is
        dragged by its own handles, so neither gets in the other's way."""
        ruler, box = self._ruler_overlay, self._stats_box
        tools = [
            tool
            for tool, button in ((ruler, self.btn_toggle_ruler), (box, self.btn_stats))
            if tool is not None and button.isChecked()
        ]
        if tools:
            self.set_active_overlay(tools[0], tools[1:])
        else:
            self.set_active_overlay(
                self._mode_overlay if self.btn_mode.isChecked() else None
            )

    def _on_stats_box_moved(self, *_args) -> None:
        self._stats.reset_trend()  # the recent frames read somewhere else
        self._refresh_stats()

    def _refresh_stats(self, new_frame: bool = False) -> None:
        """Measure the frame and the box. *new_frame*: a frame just arrived, so
        the box's figures join its trend lines."""
        if not self.btn_stats.isChecked():
            return
        frame = self.profile_frame()
        if frame is None:
            self._stats.show_stats(None, None, "Box")
            return
        full = self.full_scale(frame) if frame.ndim == 2 else None
        box_stats, name = None, "Box"
        if self._stats_box is not None and self._stats_box._patch is not None:
            r = self._stats_box.get_rect()
            box = (r["x0"], r["y0"], r["x1"], r["y1"])
            box_stats = region_stats(frame, box, full, focus=True)
            name = f"Box {r['width']}×{r['height']}"
        image_stats = region_stats(frame, None, full, focus=True)
        self._stats.show_stats(image_stats, box_stats, name, new_frame)

    # ── keys ──────────────────────────────────────────────────────────────

    def keyPressEvent(self, event) -> None:
        """Z switches the loupe (zoom) and S the image stats; every other key is the
        base canvas's."""
        button = {Qt.Key.Key_Z: self.btn_loupe, Qt.Key.Key_S: self.btn_stats}.get(
            event.key()
        )
        if button is not None and not event.modifiers() and self._tool_ready(button):
            button.click()
            event.accept()
            return
        super().keyPressEvent(event)

    def _escape(self) -> bool:
        if super()._escape():
            return True
        for button in (self.btn_stats, self.btn_loupe):
            if button.isChecked():
                button.click()
                return True
        return False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        place_bottom_left(self)
        self._refresh_view_map()

    def _content_extent(self) -> Optional[Tuple[float, float, float, float]]:
        """The image artist's extent, or None before any image is set."""
        imgs = self._ax.get_images()
        if not imgs:
            return None
        return imgs[0].get_extent()

    # ── public API ────────────────────────────────────────────────────────

    def set_image(self, image: FibsemImage, cmap: str = "gray") -> None:
        """Display a FibsemImage.  Notifies all registered overlays."""
        pixel_size = None
        try:
            if image.metadata and image.metadata.pixel_size:
                pixel_size = image.metadata.pixel_size.x
        except Exception:
            pass
        self.set_array(image.filtered_data, pixel_size=pixel_size, cmap=cmap)

    def set_array(
        self,
        arr: np.ndarray,
        pixel_size: Optional[float] = None,
        cmap: str = "gray",
    ) -> None:
        """Display a raw 2-D (grayscale) or HxWx3 (RGB) array.

        The lower-level entry point behind :meth:`set_image`, for composites/RGB
        that have no backing ``FibsemImage`` (e.g. the multi-channel FM canvas).
        *pixel_size* (metres/px) drives the scalebar; ``None`` leaves the current
        value unchanged.  Notifies all registered overlays.
        """
        arr = np.asarray(arr)
        h, w = arr.shape[:2]
        # Preserve the current zoom/pan across a same-resolution update — otherwise live
        # acquisition re-frames on every frame. Auto-fit only on the first image or a
        # resolution change; the toolbar "fit to view" (reset_view) still fits on demand.
        had_image = self._img_w is not None
        prev_wh = (self._img_w, self._img_h)
        prev_xlim, prev_ylim = self._ax.get_xlim(), self._ax.get_ylim()
        self._img_w, self._img_h = w, h

        self._ax.cla()
        self._ax.set_facecolor(self._facecolor)
        self._ax.axis("off")
        self._fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

        self._display_base = downsample(arr, _MAX_DISPLAY_PX)
        self._is_gray = arr.ndim == 2
        self._frame = arr
        # the full frame: its histogram and Auto count every pixel, not the reduced
        self._contrast.set_data(arr if self._is_gray else None)
        extent = (-0.5, w - 0.5, h - 0.5, -0.5)
        kw = dict(
            origin="upper", aspect="equal", interpolation="nearest", extent=extent
        )
        to_show, clim = self._contrast_display()
        if self._is_gray:
            im = self._ax.imshow(to_show, cmap=cmap, **kw)
            if clim is not None:
                im.set_clim(*clim)
        else:
            self._ax.imshow(to_show, **kw)

        if had_image and prev_wh == (w, h):
            self._ax.set_xlim(prev_xlim)  # same resolution -> keep the user's zoom/pan
            self._ax.set_ylim(prev_ylim)
        else:
            self._fit_view()

        # Scalebar
        self._scalebar_artist = None
        if pixel_size and pixel_size > 0:
            self._pixel_size = pixel_size
        self._refresh_scalebar()
        self._refresh_crosshair()
        # No hint or flash here either: both are the status chip, a child widget, so
        # `cla()` never took them down and there is nothing to restore.
        self._refresh_title()  # ditto: restore the remembered title
        # No info bar here either: it became a child widget with the status chip, so
        # `cla()` leaves it alone and there is nothing to restore.
        # No LIVE chip here: it is a child widget, not an artist, so `cla()` never took
        # it down and there is nothing to restore.
        self._refresh_legend()  # ditto: restore the patch legend

        self._notify_overlays(self._content_rect())
        self._refresh_zoom_chip()
        self._refresh_loupe()
        self._refresh_stats(new_frame=True)
        self._refresh_thumbnail()
        self.draw_idle()

    def update_display(
        self, arr: np.ndarray, pixel_size: Optional[float] = None
    ) -> None:
        """Fast pixel-data swap without resetting overlays.

        Use for z-slice navigation / recomposites where image dimensions don't change.
        *pixel_size* (metres/px) updates the scalebar if it changed — important when the
        same-shape swap actually carries a different scale (e.g. a real overview replacing
        a blank placeholder of matching pixel dimensions). ``None`` leaves it unchanged.
        Falls back to a no-op if no image has been set yet.
        """
        imgs = self._ax.get_images()
        if not imgs:
            return
        self._display_base = downsample(arr, _MAX_DISPLAY_PX)
        self._is_gray = arr.ndim == 2
        self._frame = arr
        self._contrast.set_data(arr if self._is_gray else None)
        to_show, clim = self._contrast_display()
        imgs[0].set_data(to_show)
        if clim is not None:
            imgs[0].set_clim(*clim)
        elif self._is_gray:
            # Rescale to the new data, matching set_array's imshow autoscale. Without
            # this the frame is drawn against the *previous* frame's intensity range:
            # scrubbing back to a dim FM timelapse frame after an intensity drop
            # rendered it near-black. RGB is excluded — imshow doesn't scale it either.
            imgs[0].set_clim(float(to_show.min()), float(to_show.max()))
        if pixel_size and pixel_size > 0 and pixel_size != self._pixel_size:
            self._pixel_size = pixel_size
            self._refresh_scalebar()
        if self._ruler_overlay is not None:
            self._ruler_overlay.refresh_profile()  # the new frame's intensities
        self._refresh_loupe()
        self._refresh_stats(new_frame=True)
        self._refresh_thumbnail()
        self.draw_idle()
