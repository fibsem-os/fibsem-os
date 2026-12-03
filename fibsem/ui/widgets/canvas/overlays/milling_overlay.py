"""Milling pattern overlay for FibsemImageCanvas.

Renders ``FibsemMillingStage`` patterns (rectangle / circle / line / polygon) on a
:class:`FibsemImageCanvas`, one colour per stage, with a crosshair at each stage's
point-of-interest. Reuses the metres→pixel converters from
``fibsem.milling.patterning.shapes`` (which already emit rotated, y-flipped pixel geometry).

A left-drag that starts on a pattern is reported to the host as ``PatternDrag`` steps
and kept from the canvas's pan; the host moves the pattern (as its right-click menu
does, through ``_move_patterns``) and the overlay draws what it is next given. Every
other press is left to the canvas: pan/zoom, double-click-to-move, the right-click menu.

Lifecycle: add it to a canvas once via ``canvas.add_overlay(overlay)``. It draws
nothing until :meth:`set_stages` is called with non-empty stages; :meth:`clear`
(or ``set_stages([], …)``) removes all artists, so it's invisible when there is no
milling.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.colors import to_rgba
from matplotlib.image import AxesImage

from fibsem.conversions import (
    image_to_microscope_image_coordinates,
    microscope_image_to_image_coordinates,
)
from fibsem.geometry import drawn
from fibsem.milling.patterning import handles as edge_handles
from fibsem.milling.patterning.plotting import bitmap_to_rgba
from fibsem.milling.patterning.shapes import (
    COLOURS,
    convert_pattern_to_napari_line,
    convert_pattern_to_napari_polygon,
    convert_pattern_to_napari_rect,
)
from fibsem.milling.patterning.utils import stage_at
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import (
    FibsemBitmapSettings,
    FibsemCircleSettings,
    FibsemLineSettings,
    FibsemPolygonSettings,
    FibsemRectangleSettings,
    Point,
)
from fibsem.theme.plots import DARK
from fibsem.theme.tokens import (
    CANVAS_BG,
)
from fibsem.ui.widgets.canvas.overlays.base import CanvasOverlay, _modifiers_from_event

if TYPE_CHECKING:
    from fibsem.ui.widgets.canvas.canvas_base import ContentRect
    from fibsem.ui.widgets.canvas.image_canvas import FibsemImageCanvas

_logger = logging.getLogger(__name__)

_CROSSHAIR_HALF_PX = 20  # crosshair arm half-length, pixels
_PATTERN_ZORDER = 6
_FILL_ALPHA = 0.4  # semi-transparent fill; edge stays solid
_LINEWIDTH = 1.0  # default pattern edge width
_LINEWIDTH_SELECTED = 2.5  # selected stage edge width
_BACKGROUND_COLOUR = "black"  # background milling stages
_EXCLUSION_COLOUR = "black"  # exclusion shapes, whatever their stage's colour
_DASHED_FILL_ALPHA = 0.15  # a preview's fill: there, but not milled yet
_LINE_GRAB_PX = 6  # how near a line pattern a press grabs it, pixels
_HANDLE_PX = 7  # an edge handle's square, pixels; a press this near grabs it
# A stage's own style, over the spec's: (linestyle, fill alpha).
STAGE_STYLES = {
    "filled": ("-", _FILL_ALPHA),
    "outline": ("-", 0.0),
    "dashed": ("--", 0.0),
}


@dataclass(frozen=True)
class PatternDrag:
    """One step of a drag on a stage's pattern: how far the cursor is from where it
    pressed, in metres (y up)."""

    index: int  # into the stages the overlay was given
    dx: float = 0.0
    dy: float = 0.0
    phase: str = "press"  # then "move"s, then one "release"
    modifiers: Tuple[str, ...] = ()
    part: str = "body"  # what was grabbed: the body moves it, an edge resizes it,
    # and "background" is a press on a background stage (index into those).
    # For a pattern of drawn shapes: "draw" starts a new shape where the press
    # was, and "shape:<handle>" drags a handle of the selected shape.
    x: float = 0.0  # where the press was, metres (y up)
    y: float = 0.0
    item: Optional[int] = None  # the drawn shape under the press, if any


class MillingPatternOverlay(CanvasOverlay):
    """Overlay rendering milling stage patterns + per-stage crosshairs.

    Call :meth:`set_stages` to (re)draw, :meth:`clear` to hide. A left-drag on a
    stage's pattern is reported to :attr:`on_drag` as :class:`PatternDrag` steps; the
    overlay moves nothing itself, it draws the stages it is next given.
    """

    def __init__(self) -> None:
        self._ax = None
        self._canvas: Optional[FibsemImageCanvas] = None
        self._artists: list = []
        self._stages: list = []
        self._background_stages: list = []
        self._selected_index: Optional[int] = None
        self._image: Optional[FibsemImage] = None
        self._legend = None
        # rows other overlays on this canvas show in this legend, by source
        self._extra_legend: Dict[int, Tuple[list, list]] = {}
        self._colour: Optional[str] = None
        self._dashed = False
        self._stage_styles: List[str] = []
        self._stage_colours: List[str] = []
        self._style_index: Optional[int] = None
        self._legend_loc = "upper right"
        self._draggable = True
        self._draw_kind: Optional[str] = None
        self._selected_item: Optional[int] = None
        self.on_drag: Optional[Callable[[PatternDrag], None]] = None
        self._drag: Optional[PatternDrag] = None
        self._drag_from = (0.0, 0.0)  # where the drag pressed, metres
        self._cids: list = []

    # ── overlay protocol ──────────────────────────────────────────────────

    def attach(self, ax, canvas: FibsemImageCanvas) -> None:
        self._ax = ax
        self._canvas = canvas
        self._cids = [
            ax.figure.canvas.mpl_connect(name, handler)
            for name, handler in (
                ("button_press_event", self._on_press),
                ("motion_notify_event", self._on_motion),
                ("button_release_event", self._on_release),
            )
        ]

    def detach(self) -> None:
        if self._ax is not None:
            for cid in self._cids:
                self._ax.figure.canvas.mpl_disconnect(cid)
        self._cids = []
        self._drag = None
        self._remove_artists()
        self._ax = None
        self._canvas = None

    def on_content_changed(self, rect: "ContentRect") -> None:
        # ax was cleared + new content drawn; re-create artists from cached stages
        self._remove_artists()
        if rect.is_empty:
            return
        if (self._stages or self._background_stages) and self._image is not None:
            self._draw_patterns()
        self._draw_legend()

    # ── public API ────────────────────────────────────────────────────────

    def set_stages(
        self,
        stages: Sequence,
        image: FibsemImage,
        *,
        background_stages: Sequence = (),
        selected_index: Optional[int] = None,
        colour: Optional[str] = None,
        dashed: bool = False,
        legend_loc: str = "upper right",
        stage_styles: Sequence[str] = (),
        stage_colours: Sequence[str] = (),
        draggable: bool = True,
        draw_kind: Optional[str] = None,
        selected_item: Optional[int] = None,
    ) -> None:
        """Display *stages* against *image*.

        ``background_stages`` are drawn in black behind the foreground stages;
        ``selected_index`` (into *stages*) is drawn with a thicker edge, on top.
        ``colour`` draws every stage in it instead of a colour each; ``dashed``
        draws them as a preview, dashed with a fainter fill. ``legend_loc`` places
        the stage legend. ``stage_styles`` gives a stage its own style, one of
        ``STAGE_STYLES``, by index: a volume's slices cut, next and still to cut;
        ``stage_colours`` a stage its own colour, by index, over ``colour``.
        ``draggable`` lets a left-drag on a stage's pattern report to ``on_drag``.
        When the selected stage's pattern is drawn shapes, ``draw_kind`` makes a
        press anywhere start a new shape of that kind, and ``selected_item`` is
        the shape whose handles are shown.
        """
        self._draggable = draggable
        self._draw_kind = draw_kind
        self._selected_item = selected_item
        self._stage_styles = list(stage_styles)
        self._stage_colours = list(stage_colours)
        self._colour = colour
        self._dashed = dashed
        self._legend_loc = legend_loc
        self._stages = list(stages)
        self._background_stages = list(background_stages)
        self._selected_index = selected_index
        self._image = image
        self._remove_artists()
        self._draw()
        if self._canvas is not None:
            self._canvas.draw_idle()

    def clear(self) -> None:
        """Remove all pattern artists (no milling → nothing drawn)."""
        self._stages = []
        self._background_stages = []
        self._selected_index = None
        self._remove_artists()
        self._draw_legend()  # rows from other overlays stay
        if self._canvas is not None:
            self._canvas.draw_idle()

    def set_extra_legend_entries(
        self, source: int, handles: Sequence, labels: Sequence[str]
    ) -> None:
        """Show another overlay's legend rows (*source* names it) above the
        stages, so the canvas has one legend: the point of interest, the spot
        burns. Empty rows take them out."""
        if handles:
            self._extra_legend[source] = (list(handles), list(labels))
        elif self._extra_legend.pop(source, None) is None:
            return
        self._draw_legend()
        if self._canvas is not None:
            self._canvas.draw_idle()

    # ── dragging: the gesture, in metres, knowing nothing of the toolkit ──

    def press(self, x: float, y: float, modifiers: Sequence[str] = ()) -> bool:
        """Grab the pattern under (x, y), the selected stage's first. False, and
        nothing grabbed, where there is none to move.

        A press on a background stage only, with nothing of this task's under it,
        reports one ``part="background"`` press (its index into the background
        stages) and no drag: a click there picks that stage, it does not move it."""
        if self._image is None:
            return False
        pixel = self._image.metadata.pixel_size.x
        mods = tuple(modifiers)
        part = self._handle_at(x, y, _HANDLE_PX * pixel)
        if part is None and self._draw_kind and self._selected_drawn() is not None:
            part = "draw"
        if part is not None:
            assert self._selected_index is not None  # handles are the selected's
            self._drag_from = (x, y)
            self._report(
                PatternDrag(
                    self._selected_index,
                    modifiers=mods,
                    part=part,
                    x=x,
                    y=y,
                    item=self._selected_item,
                )
            )
            return True
        tolerance = _LINE_GRAB_PX * pixel
        index = None
        if self._draggable:
            index = stage_at(self._stages, x, y, tolerance, prefer=self._selected_index)
        if index is None or getattr(self._stages[index], "pattern", None) is None:
            return self._press_background(x, y, tolerance)
        self._drag_from = (x, y)
        item = self._drawn_at(index, x, y, tolerance)
        self._report(PatternDrag(index, modifiers=mods, x=x, y=y, item=item))
        return True

    def _drawn_at(self, index: int, x: float, y: float, tolerance: float):
        """The drawn shape of stage *index* under (x, y), or None."""
        pattern = getattr(self._stages[index], "pattern", None)
        shapes = getattr(pattern, "drawn", None)
        if not shapes:
            return None
        point = pattern.point
        return drawn.pick(shapes, x - point.x, y - point.y, tolerance)

    def _selected_drawn(self):
        """The selected stage's pattern, when it is made of drawn shapes."""
        if not self._draggable or self._selected_index is None:
            return None
        if not 0 <= self._selected_index < len(self._stages):
            return None
        pattern = getattr(self._stages[self._selected_index], "pattern", None)
        return pattern if getattr(pattern, "drawn", None) is not None else None

    def _press_background(self, x: float, y: float, tolerance: float) -> bool:
        index = stage_at(self._background_stages, x, y, tolerance)
        if index is None or self.on_drag is None:
            return False
        self.on_drag(PatternDrag(index, part="background"))
        return True

    def _selected_handles(self) -> list:
        """The selected stage's edge handles, when its patterns can be dragged."""
        if not self._draggable or self._selected_index is None:
            return []
        if not 0 <= self._selected_index < len(self._stages):
            return []
        pattern = getattr(self._stages[self._selected_index], "pattern", None)
        if pattern is None:
            return []
        if getattr(pattern, "drawn", None) is not None:
            item = self._selected_item
            if item is None or not 0 <= item < len(pattern.drawn):
                return []
            px, py = pattern.point.x, pattern.point.y
            return [
                edge_handles.Handle(f"shape:{part}", px + hx, py + hy, 0.0, 0.0)
                for part, hx, hy in drawn.handles(pattern.drawn[item])
            ]
        return edge_handles.handles(pattern)

    def _handle_at(self, x: float, y: float, tolerance: float) -> Optional[str]:
        """The selected stage's handle under (x, y), the nearest, or None."""
        near = [
            (math.hypot(h.x - x, h.y - y), h.part)
            for h in self._selected_handles()
            if abs(h.x - x) <= tolerance and abs(h.y - y) <= tolerance
        ]
        return min(near)[1] if near else None

    def move(self, x: float, y: float) -> None:
        if self._drag is not None:
            x0, y0 = self._drag_from
            self._report(replace(self._drag, dx=x - x0, dy=y - y0, phase="move"))

    def release(self) -> None:
        if self._drag is not None:
            self._report(replace(self._drag, phase="release"))
            self._drag = None

    def _report(self, drag: PatternDrag) -> None:
        self._drag = drag
        if self.on_drag is not None:
            self.on_drag(drag)

    # ── dragging: matplotlib's mouse events, turned into the gesture ──────

    def _metres(self, event):
        """Where a mouse event is on the image, in metres, or None off it."""
        if event.inaxes is not self._ax or event.xdata is None or self._image is None:
            return None
        if self._image.metadata is None or self._image.metadata.pixel_size is None:
            return None
        return image_to_microscope_image_coordinates(
            Point(event.xdata, event.ydata),
            self._image.data,
            self._image.metadata.pixel_size.x,
        )

    def _on_press(self, event) -> None:
        if event.button != 1 or event.dblclick or self._canvas is None:
            return
        # Another overlay owns input on this canvas, or already has this press.
        if (
            not self._canvas._overlay_input_allowed(self)
            or self._canvas._overlay_consuming_event
        ):
            return
        point = self._metres(event)
        if point is not None and self.press(
            point.x, point.y, _modifiers_from_event(event)
        ):
            self._canvas._overlay_consuming_event = True  # so the canvas does not pan

    def _on_motion(self, event) -> None:
        point = self._metres(event) if self._drag is not None else None
        if point is not None:
            self.move(point.x, point.y)

    def _on_release(self, event) -> None:
        self.release()

    # ── drawing ───────────────────────────────────────────────────────────

    def _remove_artists(self) -> None:
        for a in self._artists:
            try:
                a.remove()
            except Exception:
                pass
        self._artists.clear()
        self._remove_legend()

    def _remove_legend(self) -> None:
        if self._legend is not None:
            try:
                self._legend.remove()
            except Exception:
                pass
            self._legend = None

    def _draw(self) -> None:
        self._draw_patterns()
        self._draw_legend()

    def _draw_patterns(self) -> None:
        if self._ax is None or self._image is None:
            return
        if not self._stages and not self._background_stages:
            return
        if self._image.metadata is None or self._image.metadata.pixel_size is None:
            return
        shape = self._image.data.shape[:2]
        pixelsize = self._image.metadata.pixel_size.x

        # background stages first (black, behind the foreground)
        for stage in self._background_stages:
            try:
                self._draw_stage(
                    stage,
                    shape,
                    pixelsize,
                    _BACKGROUND_COLOUR,
                    linewidth=_LINEWIDTH,
                    zorder=_PATTERN_ZORDER - 2,
                )
            except Exception:
                _logger.exception(
                    "MillingPatternOverlay: failed to draw background stage"
                )

        # foreground stages (per-colour; selected is thicker and on top)
        for i, stage in enumerate(self._stages):
            self._style_index = i
            colour = self._stage_colour(i)
            selected = i == self._selected_index
            linewidth = _LINEWIDTH_SELECTED if selected else _LINEWIDTH
            zorder = _PATTERN_ZORDER + 2 if selected else _PATTERN_ZORDER
            try:
                self._draw_stage(
                    stage, shape, pixelsize, colour, linewidth=linewidth, zorder=zorder
                )
            except Exception:
                _logger.exception(
                    "MillingPatternOverlay: failed to draw stage %r",
                    getattr(stage, "name", i),
                )
        self._style_index = None
        self._draw_handles(shape, pixelsize)

    def _draw_handles(self, shape, pixelsize: float) -> None:
        """A small square on each resizable edge of the selected stage."""
        if self._ax is None:
            return
        for h in self._selected_handles():
            centre = microscope_image_to_image_coordinates(
                Point(h.x, h.y), shape, pixelsize
            )
            artist = mpatches.Rectangle(
                (centre.x - _HANDLE_PX / 2, centre.y - _HANDLE_PX / 2),
                _HANDLE_PX,
                _HANDLE_PX,
                facecolor="white",
                edgecolor=self._stage_colour(self._selected_index or 0),
                linewidth=1.0,
                zorder=_PATTERN_ZORDER + 4,
            )
            self._ax.add_artist(artist)
            self._artists.append(artist)

    def _stage_colour(self, index: int) -> str:
        if index < len(self._stage_colours):
            return self._stage_colours[index]
        return self._colour or COLOURS[index % len(COLOURS)]

    def _stage_style(self, index: Optional[int]) -> Optional[tuple]:
        if index is None or index >= len(self._stage_styles):
            return None
        return STAGE_STYLES[self._stage_styles[index]]

    def _fill_alpha(self, index: Optional[int] = None) -> float:
        style = self._stage_style(index if index is not None else self._style_index)
        if style is not None:
            return style[1]
        return _DASHED_FILL_ALPHA if self._dashed else _FILL_ALPHA

    def _linestyle(self, index: Optional[int] = None) -> str:
        style = self._stage_style(index if index is not None else self._style_index)
        if style is not None:
            return style[0]
        return "--" if self._dashed else "-"

    def _draw_legend(self) -> None:
        """Colour-keyed legend of stage names, top-right, below the rows of
        the other overlays that share it."""
        self._remove_legend()
        if self._ax is None:
            return
        extra = [h for rows, _ in self._extra_legend.values() for h in rows]
        handles = extra + [
            mpatches.Patch(
                facecolor=to_rgba(self._stage_colour(i), self._fill_alpha(i)),
                edgecolor=self._stage_colour(i),
                linestyle=self._linestyle(i),
                label=getattr(stage, "name", f"Stage {i + 1}"),
            )
            for i, stage in enumerate(self._stages)
        ]
        if not handles:
            return
        self._legend = self._ax.legend(
            handles=handles,
            loc=self._legend_loc,
            fontsize=8,
            facecolor=CANVAS_BG,
            edgecolor=DARK.grid,
            labelcolor=DARK.text,
            framealpha=0.85,
        )
        self._legend.set_zorder(10)

    def _draw_stage(
        self,
        stage,
        shape,
        pixelsize: float,
        colour: str,
        *,
        linewidth: float,
        zorder: float,
    ) -> None:
        for pattern_settings in stage.define_patterns():
            for artist in self._shape_to_artists(
                pattern_settings, shape, pixelsize, colour, linewidth, zorder
            ):
                self._ax.add_artist(artist)
                self._artists.append(artist)
        # A stage's pattern has a point it is placed at; patterns drawn on their own
        # (an agent's mill) have none to mark.
        pattern = getattr(stage, "pattern", None)
        if pattern is not None:
            self._draw_crosshair(pattern.point, shape, pixelsize, colour, zorder + 0.5)

    def _shape_to_artists(
        self, ps, shape, pixelsize: float, colour: str, linewidth: float, zorder: float
    ) -> List:
        """Artists for one pattern shape (empty when the shape is unsupported).

        Most shapes are a single patch; a bitmap is an outline plus the image
        drawn inside it, hence the list.
        """
        if getattr(ps, "is_exclusion", False):
            # Exclusion zones are the region the mill must not touch. Black, as in
            # the report plot. Lines have no
            # is_exclusion, hence the getattr.
            colour = _EXCLUSION_COLOUR
        # Solid edge + same-colour fill at _FILL_ALPHA. Independent face/edge
        # alphas via RGBA (a patch-level ``alpha`` would dim the edge too).
        patch_kw = dict(
            edgecolor=colour,
            facecolor=to_rgba(colour, self._fill_alpha()),
            linewidth=linewidth,
            linestyle=self._linestyle(),
            zorder=zorder,
        )
        if isinstance(ps, FibsemRectangleSettings):
            verts, _ = convert_pattern_to_napari_rect(ps, shape, pixelsize)
            return [
                mpatches.Polygon(verts[:, ::-1], closed=True, **patch_kw)
            ]  # (y,x)→(x,y)
        if isinstance(ps, FibsemBitmapSettings):
            return self._bitmap_artists(ps, shape, pixelsize, colour, linewidth, zorder)
        if isinstance(ps, FibsemCircleSettings):
            return self._circle_artists(ps, shape, pixelsize, patch_kw)
        if isinstance(ps, FibsemLineSettings):
            verts, _ = convert_pattern_to_napari_line(ps, shape, pixelsize)
            (y0, x0), (y1, x1) = verts
            return [
                mlines.Line2D(
                    [x0, x1],
                    [y0, y1],
                    color=colour,
                    linewidth=linewidth,
                    linestyle=self._linestyle(),
                    zorder=zorder,
                )
            ]
        if isinstance(ps, FibsemPolygonSettings):
            verts, _ = convert_pattern_to_napari_polygon(ps, shape, pixelsize)
            return [mpatches.Polygon(verts[:, ::-1], closed=True, **patch_kw)]
        return []  # annulus / unknown — deferred

    def _circle_artists(
        self, ps: FibsemCircleSettings, shape, pixelsize: float, patch_kw
    ) -> List:
        """Circle, annulus (``thickness``) or wedge (partial angles), as the shape asks.

        ``thickness`` measures inward from ``radius``, so the ring runs from
        ``radius - thickness`` to ``radius`` — matplotlib's ``Annulus`` takes that as
        the *outer* radius plus the width, not the inner radius.
        """
        centre = microscope_image_to_image_coordinates(
            Point(x=ps.centre_x, y=ps.centre_y), shape, pixelsize
        )
        radius = ps.radius / pixelsize
        thickness = min(ps.thickness, ps.radius) / pixelsize if ps.thickness > 0 else 0

        if thickness > 0:
            return [
                mpatches.Annulus(
                    (centre.x, centre.y),
                    r=radius,
                    width=thickness,
                    angle=math.degrees(-ps.rotation),
                    **patch_kw,
                )
            ]
        if ps.start_angle != 0 or ps.end_angle != 360:
            return [
                mpatches.Wedge(
                    (centre.x, centre.y),
                    r=radius,
                    theta1=ps.start_angle,
                    theta2=ps.end_angle,
                    **patch_kw,
                )
            ]
        return [mpatches.Circle((centre.x, centre.y), radius, **patch_kw)]

    def _bitmap_artists(
        self,
        ps: FibsemBitmapSettings,
        shape,
        pixelsize: float,
        colour: str,
        linewidth: float,
        zorder: float,
    ) -> List:
        """Outline + colourised bitmap image for one bitmap pattern.

        The image is an :class:`AxesImage` on the unit square, mapped onto the
        outline through the rectangle's own transform, so rotation and size come
        out of the patch rather than being applied to the pixel data. Row 0 of the
        bitmap is drawn at the top of the pattern, matching AutoScript's top-left
        origin; ``flip_y`` mirrors it. It is built
        directly instead of via ``ax.imshow`` on purpose: ``imshow`` routes through
        ``add_image`` → ``update_datalim``, which would autoscale the axes to the
        image and throw away the user's pan/zoom.
        """
        # Imported here, not at module import: it pulls in pyplot + skimage, which
        # the rest of this overlay does not need.

        centre = microscope_image_to_image_coordinates(
            Point(x=ps.centre_x, y=ps.centre_y), shape, pixelsize
        )
        width = ps.width / pixelsize
        height = ps.height / pixelsize

        outline = mpatches.Rectangle(
            (centre.x - width / 2, centre.y - height / 2),  # bottom-left corner
            width=width,
            height=height,
            angle=math.degrees(-ps.rotation),
            rotation_point="center",
            edgecolor=colour,
            facecolor="none",
            linewidth=linewidth,
            linestyle=self._linestyle(),
            zorder=zorder,
        )
        outline.set_transform(self._ax.transData)

        # origin="lower": the patch transform maps v=0 to the rectangle's xy corner,
        # which is its TOP edge on the y-inverted image axes, so row 0 of the bitmap
        # has to go at the extent's `bottom` to land at the top of the pattern.
        image = AxesImage(self._ax, extent=(0, 1, 0, 1), origin="lower", zorder=zorder)
        image.set_data(bitmap_to_rgba(ps, width, height, colour, self._fill_alpha()))
        image.set_transform(
            outline.get_patch_transform() + outline.get_data_transform()
        )
        image.set_clip_path(self._ax.patch)  # add_artist does not clip, add_image does
        return [outline, image]

    def _draw_crosshair(
        self, point, shape, pixelsize: float, colour: str, zorder: float
    ) -> None:
        centre = microscope_image_to_image_coordinates(point, shape, pixelsize)
        cx, cy = centre.x, centre.y
        h = _CROSSHAIR_HALF_PX
        kw = dict(color=colour, linewidth=1, alpha=0.9, zorder=zorder)
        (l1,) = self._ax.plot([cx - h, cx + h], [cy, cy], **kw)
        (l2,) = self._ax.plot([cx, cx], [cy - h, cy + h], **kw)
        self._artists.extend([l1, l2])
