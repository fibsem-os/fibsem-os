"""Stage positions and the plane a canvas shows them in, in both directions.

The instrument works in stage coordinates; a display works in the plane it is showing.
Everything drawn from a stage position -- a marker, the travel limits, a planned
acquisition grid -- needs the same mapping between the two, and every click needs its
inverse.

A :class:`StageProjection` is that mapping, in metres, for one way of looking at the
sample. Which one differs by modality: a fluorescence camera projects through its own
axis tilt and image transform, a beam through scan rotation and a column tilt. Both are
here, so the display layer can be handed one and stay free of microscope geometry --
see :class:`fibsem.ui.widgets.canvas.stage_frame.StageFrame`, which composes a
projection with a canvas scale.

Deliberately outside ``fibsem/ui``. This is arithmetic over recorded geometry with no
Qt in it, and importing ``fibsem.ui`` pulls in the whole widget package -- which CI
does not install, so a projection living there could not be tested where it matters.

Microscope-free where it can be. Each class has a ``from_image`` reading the geometry
an image recorded, and a ``from_microscope`` reading the live instrument. They are not
interchangeable: ``from_image`` is what a saved overview needs, because it must project
as it was taken rather than as things stand now.
"""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Optional, Protocol, Tuple

import numpy as np

from fibsem.fm.reprojection import project_image_point, project_stage_position
from fibsem.geometry.kinematics import DeviceFrame, StageTree, stage_model_active
from fibsem.geometry.movement import (
    _image_y_flip,
    beam_view_tilt,
    inverse_view_corrected_dy,
    view_corrected_stage_movement,
)
from fibsem.structures.settings import BeamType, FibsemStagePosition, Point

if TYPE_CHECKING:  # pragma: no cover - annotation only
    from fibsem.fm.structures import FibsemHardwareGeometry
    from fibsem.microscope import FibsemMicroscope
    from fibsem.structures.image import FibsemImage

logger = logging.getLogger(__name__)


# A displayed-plane probe length for `surface_foreshortening`. Any value does: the
# projection is linear in the offset, so the ratio it is used for is scale-free.
_FORESHORTENING_PROBE = 1.0e-3


def surface_foreshortening(
    projection: "StageProjection", base: FibsemStagePosition
) -> float:
    """How much of a length **along the sample surface** survives into the image.

    1.0 where the beam looks straight down the surface normal, and `cos(theta)` where it
    looks from `theta` away -- a disc on the sample images as a circle in the first case
    and an ellipse squashed by that factor in the second.

    Measured through the projection's own inverse rather than derived again from the
    geometry, so it cannot disagree with where the frame puts a marker, and so Tescan
    and fluorescence get the same answer through their own branches. A stable move
    travels *along the surface*, which is what makes this one line: ask for a known
    displayed-plane offset, see how far the stage had to travel to produce it, and the
    ratio is the cosine. Verified against all six beam/orientation pairs at a 35 degree
    pre-tilt, where it recovers cos 0, cos 52, cos 23 and cos 75 exactly.

    Distinct from *stage-axis* spans: stepping
    stage y with no z is a move **through** the tilted surface rather than along it, and
    inflates every length by `1 / cos(pre_tilt)`. That is invisible at a pre-tilt of 0 --
    every Arctis, and every test written against one -- and 22% at 35 degrees.
    """
    moved = projection.from_plane(0.0, _FORESHORTENING_PROBE, base)
    travel = float(
        np.hypot(
            (moved.y or 0.0) - (base.y or 0.0),
            (moved.z or 0.0) - (base.z or 0.0),
        )
    )
    if not travel:
        return 1.0
    return _FORESHORTENING_PROBE / travel


class StageProjection(Protocol):
    """Stage coordinates to the displayed plane and back, both in metres.

    Metres rather than pixels on purpose. The underlying projections answer in pixels
    of a hypothetical image, but pixels are a property of a detector, not of the
    geometry, and a real-space canvas has its own scale -- so a projection that spoke
    in pixels would have to be told which pixels, and the answer would cancel out
    immediately afterwards.
    """

    def to_plane(
        self, position: FibsemStagePosition, base: FibsemStagePosition
    ) -> Tuple[float, float]:
        """Where *position* falls relative to *base*, in metres in the displayed plane."""
        ...

    def from_plane(
        self, dx: float, dy: float, base: FibsemStagePosition
    ) -> FibsemStagePosition:
        """The stage position a displayed-plane offset from *base* corresponds to."""
        ...


@dataclass(frozen=True)
class FMStageProjection:
    """The fluorescence projection: camera axis tilt, image transform, sample tilt.

    `pixel_size` and `shape` are arguments to functions that measure in pixels, not
    inputs to the geometry -- they cancel between the projection and the conversion
    back to metres, verified identical across a 27,000x range of pixel sizes. They are
    carried here so the two directions cannot be handed different ones.
    """

    geometry: "FibsemHardwareGeometry"
    pixel_size: float
    shape: Tuple[int, int]  # (height, width)
    # Where the objective focuses, for the stage tree; None reads as the beams' focus.
    device: Optional[DeviceFrame] = None

    @classmethod
    def from_microscope(
        cls, microscope: "FibsemMicroscope"
    ) -> Optional["FMStageProjection"]:
        """Read the projection off the live instrument, or None if it cannot be read.

        Live rather than from a displayed image, for two reasons. `FibsemHardwareGeometry` is
        system configuration -- camera tilt, shuttle pre-tilt, the camera flip,
        compustage or not -- and not pose; the pose enters through the frame's origin,
        as its rotation and tilt. So a recorded geometry and the live one agree by
        construction.

        And, at present, an acquired tile has no geometry to read: the metadata
        constructors that combine channels and z-planes rebuild it field by field, and
        a stitched mosaic inherits the gap. Taking it from the displayed
        image made everything drawn from a stage position vanish the moment an overview
        was acquired.
        """
        if microscope.fm is None:
            return None
        try:
            width, height = microscope.fm.camera.resolution
            pixel_size = microscope.fm.camera.pixel_size[0]
            if not pixel_size:
                return None
            return cls(
                geometry=microscope.fm_image_geometry(),
                pixel_size=pixel_size,
                shape=(height, width),
                device=StageTree.from_microscope(microscope).devices.get("FM"),
            )
        except Exception as e:
            logger.debug(f"Could not read the live FM geometry: {e}")
            return None

    @classmethod
    def from_image(cls, image) -> Optional["FMStageProjection"]:
        """Read the projection off an image's own metadata, or None if it has none.

        For placing an image rather than drawing on top of one, and the reason the
        projection is not simply always taken live: an image may have been acquired
        under a configuration the instrument is no longer in -- a different camera
        transform, or loaded from disk entirely -- and it has to be placed as it was
        taken, not as things stand now.
        """
        metadata = getattr(image, "metadata", None)
        geometry = getattr(metadata, "geometry", None)
        pixel_size = getattr(metadata, "pixel_size_x", None)
        if geometry is None or not pixel_size:
            return None
        shape = np.asarray(image.data).shape[-2:]
        return cls(geometry=geometry, pixel_size=pixel_size, shape=shape)

    def to_plane(
        self, position: FibsemStagePosition, base: FibsemStagePosition
    ) -> Tuple[float, float]:
        point = project_stage_position(
            position, base, self.pixel_size, self.shape, self.geometry, self.device
        )
        # `project_stage_position` answers in pixels measured from the corner; the
        # frame wants metres measured from the centre.
        return (
            (point.x - self.shape[1] / 2) * self.pixel_size,
            (point.y - self.shape[0] / 2) * self.pixel_size,
        )

    def from_plane(
        self, dx: float, dy: float, base: FibsemStagePosition
    ) -> FibsemStagePosition:
        # `project_image_point` is the exact inverse of `project_stage_position`,
        # sharing its sign terms, so a click on a marker resolves to the position that
        # marker was drawn from rather than to somewhere plausibly near it.
        point = Point(
            x=self.shape[1] / 2 + dx / self.pixel_size,
            y=self.shape[0] / 2 + dy / self.pixel_size,
        )
        return project_image_point(
            point, base, self.pixel_size, self.shape, self.geometry
        )


@dataclass(frozen=True)
class BeamStageProjection:
    """The beam projection: column tilt, shuttle pre-tilt, scan rotation.

    The FIB/SEM counterpart of :class:`FMStageProjection`. Both directions run one
    derivation, which is the point: today they are two. Where a stage position lands on
    an overview comes from
    :func:`~fibsem.imaging.tiling.reprojection.calculate_reprojected_stage_position2`,
    working from image metadata; where a click sends the stage comes from
    :meth:`FibsemMicroscope.project_stable_move`, working from the live instrument. They
    are meant to be inverses and are written separately, so nothing holds them together
    -- and a disagreement shows up as markers that are subtly, consistently in the wrong
    place, which looks like a calibration problem rather than a bug.

    Two consequences of taking the projection off the instrument, both wanted:

    * **No hardware read per click.** ``project_stable_move`` calls ``get_scan_rotation``
      every time, which on a TFS system is a set-then-read on the shared imaging channel
      -- from the GUI thread, on a mouse event. Here the scan rotation is read once, when
      the projection is built, and carried.
    * **A saved overview projects as it was taken.** Clicking one after the stage has
      moved, or after the scan rotation has changed, still answers about that image.

    ``scan_rotation`` is in radians and only its proximity to pi matters: both directions
    flip x and y together at 180 degrees and do nothing otherwise, matching the live path.
    Intermediate rotations are not modelled by either -- that is pre-existing, and this
    class is deliberately not the place to start.
    """

    geometry: "FibsemHardwareGeometry"
    beam_type: BeamType
    scan_rotation: float  # radians

    @classmethod
    def from_microscope(
        cls, microscope: "FibsemMicroscope", beam_type: BeamType
    ) -> Optional["BeamStageProjection"]:
        """Read the projection off the live instrument, or None if it cannot be read.

        The one hardware read is ``get_scan_rotation``, done here so it is not done per
        click. A projection built this way describes the instrument as it is *now*, so
        it is the right one for drawing on a live view and the wrong one for a saved
        image -- see :meth:`from_image`.
        """
        try:
            return cls(
                geometry=microscope.hardware_geometry(),
                beam_type=beam_type,
                scan_rotation=microscope.beams[beam_type].scan_rotation.value,
            )
        except Exception as e:
            logger.debug(f"Could not read the live beam geometry: {e}")
            return None

    @classmethod
    def from_image(cls, image: "FibsemImage") -> Optional["BeamStageProjection"]:
        """Read the projection off an image's own metadata, or None if it has none.

        For placing or clicking an image that was acquired under a configuration the
        instrument may no longer be in -- a different scan rotation, or loaded from disk
        entirely. It has to be projected as it was taken, not as things stand now.
        """
        metadata = getattr(image, "metadata", None)
        geometry = getattr(metadata, "hardware_geometry", None)
        if metadata is None or geometry is None:
            return None
        try:
            beam_type = metadata.image_settings.beam_type
            state = metadata.microscope_state
            beam = (
                state.electron_beam
                if beam_type is BeamType.ELECTRON
                else state.ion_beam
            )
            if beam is None or beam.scan_rotation is None:
                return None
            return cls(
                geometry=geometry,
                beam_type=beam_type,
                scan_rotation=beam.scan_rotation,
            )
        except Exception as e:
            logger.debug(f"Could not read the beam geometry from the image: {e}")
            return None

    # ── the protocol ──────────────────────────────────────────────────────

    def to_plane(
        self, position: FibsemStagePosition, base: FibsemStagePosition
    ) -> Tuple[float, float]:
        if stage_model_active("drawing"):
            # The tree carries the site through both positions' rotation and tilt, so
            # any turn between them is drawn, not only a half turn.
            view = self._view_tilt()
            tree = StageTree.from_geometry(self.geometry)
            x, y = tree.project(position, base, view)
            flip = _image_y_flip(self.geometry, view, base.r or 0.0, base.t or 0.0)
            return self._scan_rotated(x, -flip * y)
        position = self._compucentric_corrected(
            position, base, self.geometry.rotation_centre
        )
        delta = position - base
        dx = delta.x
        expected_y = self._expected_y(delta.y or 0.0, delta.z or 0.0, base)
        # The plane's y runs *down*, image-fashion, while `expected_y` is the
        # microscope's image-space y, which runs up. `FMStageProjection` inherits the
        # same flip from `project_stage_position`.
        return self._scan_rotated(dx or 0.0, -expected_y)

    def from_plane(
        self, dx: float, dy: float, base: FibsemStagePosition
    ) -> FibsemStagePosition:
        # Undone in the reverse order to `to_plane`, though both terms are sign flips
        # and so commute -- written this way because an inverse that reads as one is
        # easier to keep correct than one that relies on the commuting.
        dx, dy = self._scan_rotated(dx, dy)
        expected_y = -dy

        position = deepcopy(base)
        y_move, z_move = view_corrected_stage_movement(
            expected_y=expected_y,
            view_tilt=self._view_tilt(),
            geometry=self.geometry,
            stage_rotation=base.r or 0.0,
            stage_tilt=base.t or 0.0,
        )

        position.x = (position.x or 0.0) + dx
        position.y = (position.y or 0.0) + y_move
        position.z = (position.z or 0.0) + z_move
        return position

    # ── internals ─────────────────────────────────────────────────────────

    @staticmethod
    def _compucentric_corrected(
        position: FibsemStagePosition,
        base: FibsemStagePosition,
        rotation_centre: Optional[Tuple[float, float]] = None,
    ) -> FibsemStagePosition:
        """Flip a position recorded half a turn away from the view it is drawn on.

        A stage that is not a compustage reaches the ion beam by rotating 180 degrees,
        so a position recorded at the FIB orientation and drawn on an overview acquired
        at SEM (or the reverse, or either against MILLING) is expressed in a frame that
        is turned over relative to the image. Without this it lands on the wrong side of
        the grid -- **measured at 1.3 to 2.1 mm** across the affected orientation pairs
        on an Aquilos2.

        Only rotation matters, not tilt. On a *compustage* every orientation shares one
        rotation, so this never fires and all nine pairs agree without it -- which is
        why the gap was invisible on the simulator this was developed against.

        Deferred to `tiling.reprojection._transform_position` rather than reimplemented,
        so the two cannot drift: it is what the tab being replaced uses, and matching it
        exactly is what makes the swap a swap. The half turn is centred on
        ``rotation_centre``, which the caller takes from the geometry the image was
        acquired under; None (no centre recorded) turns about the stage origin.


        Not applied in :meth:`from_plane`: a click resolves to a position *at the
        overview's own orientation*, which is what `project_stable_move` returns too.
        """
        from fibsem.imaging.tiling.reprojection import _transform_position

        if position.r is None or base.r is None:
            return position
        if stage_model_active("drawing"):
            if np.isclose(position.r, base.r, atol=1e-12):
                return position
            # The same site at the base's rotation, for any turn between the two.
            cx, cy = rotation_centre or (0.0, 0.0)
            tree = StageTree(rotation_centre=(cx, cy))
            placed = tree.move_to_view(position, (base.r, position.t or 0.0))
            placed.t = position.t
            return placed
        dr = abs(np.rad2deg(base.r - position.r))
        if not np.isclose(dr, 180, atol=2):
            return position
        return _transform_position(deepcopy(position), rotation_centre)

    def _view_tilt(self) -> float:
        """How far this beam's axis is tilted from the electron column, in radians.

        The one rule, :func:`fibsem.geometry.movement.beam_view_tilt`, read from this
        view's geometry. The fluorescence path passes the camera tilt in its place --
        which is what lets all three share one projection.
        """
        return beam_view_tilt(self.beam_type, self.geometry)

    def _expected_y(self, dy: float, dz: float, base: FibsemStagePosition) -> float:
        """The image-space y-displacement a y/z stage movement corresponds to."""
        return inverse_view_corrected_dy(
            dy=dy,
            dz=dz,
            view_tilt=self._view_tilt(),
            geometry=self.geometry,
            stage_rotation=base.r or 0.0,
            stage_tilt=base.t or 0.0,
        )

    def _scan_rotated(self, x: float, y: float) -> Tuple[float, float]:
        """Apply a 180-degree scan rotation, which is its own inverse."""
        if scan_rotation_flips(self.scan_rotation):
            return -x, -y
        return x, y


def scan_rotation_flips(scan_rotation: float) -> bool:
    """Does a beam view at *scan_rotation* (radians) flip x and y? Only 180 degrees
    is modelled, so this is the whole of what a projection makes of the rotation."""
    return bool(np.isclose(scan_rotation, np.pi))


def image_stage_geometry(
    image,
) -> Optional[Tuple[StageProjection, float, FibsemStagePosition]]:
    """Where a saved image was taken and how it projects, from its own metadata:
    its projection, metres per source pixel and stage position. A beam image
    (``FibsemImage``) or a fluorescence one (``FluorescenceImage``). None when
    the image does not say, rather than placing it at a guess.

    What the stored overview canvas places an image by, and what a point on
    that image resolves to a stage position through (:func:`image_point_to_stage`).
    """
    from fibsem.fm.structures import FluorescenceImage

    metadata = getattr(image, "metadata", None)
    position = getattr(metadata, "stage_position", None)
    if metadata is None or position is None:
        return None
    if isinstance(image, FluorescenceImage):
        projection = FMStageProjection.from_image(image)
        pixel_size = getattr(metadata, "pixel_size_x", None)
    else:
        projection = BeamStageProjection.from_image(image)
        pixel_size = getattr(getattr(metadata, "pixel_size", None), "x", None)
    if projection is None or not pixel_size:
        return None
    return projection, float(pixel_size), position


def lifted(
    projection: BeamStageProjection,
    origin: FibsemStagePosition,
    place: FibsemStagePosition,
    stage: FibsemStagePosition,
    sign: float = 1.0,
) -> FibsemStagePosition:
    """*place*, moved by however far *stage* sits off the plane through *origin*
    (``sign=-1`` takes it back off). In place, and returned.

    A point on an overview resolves onto the plane it was taken on, at the height
    it was taken at. Setting coincidence or loading another grid lifts the stage
    off that plane, and a lamella marked there must be lifted with it.
    The lift is judged from the electron column, which is blind to the vertical
    move a coincidence correction makes. It is a vector, not a height: on a tilted
    stage it is y as well as z.
    """
    electron = replace(projection, beam_type=BeamType.ELECTRON)
    before_the_lift = electron.from_plane(*electron.to_plane(stage, origin), origin)
    for axis in ("x", "y", "z"):
        lift = (getattr(stage, axis) or 0.0) - (getattr(before_the_lift, axis) or 0.0)
        setattr(place, axis, (getattr(place, axis) or 0.0) + sign * lift)
    return place


def posed_like(
    place: FibsemStagePosition, stage: FibsemStagePosition
) -> FibsemStagePosition:
    """*place* in *stage*'s rotation and tilt, in place and returned: a point on
    an overview says where on the sample, not which way to look at it."""
    if stage.r is not None:
        place.r = stage.r
    if stage.t is not None:
        place.t = stage.t
    return place


def plane_point_to_stage(
    projection: StageProjection,
    origin: FibsemStagePosition,
    dx: float,
    dy: float,
    stage: Optional[FibsemStagePosition] = None,
) -> FibsemStagePosition:
    """The stage position at (*dx*, *dy*) metres on the plane through *origin*:
    how every overview resolves a click.

    Given where the *stage* is now (a beam projection only), the answer is lifted
    by however far the stage sits off that plane (:func:`lifted`) and posed like
    the stage (:func:`posed_like`): where that piece of sample is now. Without it,
    where it was when the overview was taken.
    """
    place = projection.from_plane(dx, dy, origin)
    if stage is None:
        return place
    return posed_like(lifted(projection, origin, place, stage), stage)


def image_point_to_stage(
    image, x: float, y: float, stage: Optional[FibsemStagePosition] = None
) -> FibsemStagePosition:
    """The stage position under source pixel (*x*, *y*) of a saved image (origin
    top-left, +y down), through :func:`plane_point_to_stage`. Raises ValueError
    when the image has no stage geometry."""
    geometry = image_stage_geometry(image)
    if geometry is None:
        raise ValueError("The image has no stage geometry to convert from.")
    projection, pixel_size, position = geometry
    height, width = np.asarray(image.data).shape[-2:]
    # The plane is metres from the image centre, +y down: pixel rows' way.
    return plane_point_to_stage(
        projection,
        position,
        (x - width / 2) * pixel_size,
        (y - height / 2) * pixel_size,
        stage,
    )


def reproject_pixel(source, target, x: float, y: float) -> Tuple[float, float]:
    """Source pixel (*x*, *y*) of image *source* as a pixel of image *target*:
    the same place on the sample, whatever moved or zoomed between them.

    Through the stage position under the pixel when both images say where they
    were taken (:func:`image_point_to_stage`); otherwise as the same offset from
    the image centre, in metres, which holds for a change of field of view at
    one stage position. The one way an agent's value measured on one frame is
    drawn on the frame a view shows now.
    """

    def pixel_size(image) -> float:
        size = getattr(getattr(image, "metadata", None), "pixel_size", None)
        return float(getattr(size, "x", size))

    if source is target:
        return (x, y)
    if image_stage_geometry(source) is not None:
        pixel = stage_to_pixel(target, image_point_to_stage(source, x, y))
        if pixel is not None:
            return pixel
    sh, sw = np.asarray(source.data).shape[-2:]
    th, tw = np.asarray(target.data).shape[-2:]
    size, scale = pixel_size(target), pixel_size(source)
    dx, dy = (x - sw / 2) * scale, (y - sh / 2) * scale
    return (dx / size + tw / 2, dy / size + th / 2)


def stage_to_pixel(
    image, position: FibsemStagePosition
) -> Optional[Tuple[float, float]]:
    """Where stage *position* falls on a saved *image*, as its source pixel
    (origin top-left, +y down): the inverse of :func:`image_point_to_stage`.
    None when the image has no stage geometry."""
    geometry = image_stage_geometry(image)
    if geometry is None:
        return None
    projection, size, base = geometry
    height, width = np.asarray(image.data).shape[-2:]
    dx, dy = projection.to_plane(position, base)
    return (dx / size + width / 2, dy / size + height / 2)
