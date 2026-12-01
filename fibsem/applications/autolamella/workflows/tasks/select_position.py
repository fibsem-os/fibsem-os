######## SELECT MILLING POSITION TASK DEFINITIONS ########

import logging
import os
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple, Type

import numpy as np

from fibsem import constants
from fibsem.alignment import AlignmentSubsystem, ShiftOverLimit
from fibsem.alignment.area import (
    area_at,
    box_avoid_mask,
    grown,
    suggest_area,
    texture_mask,
)
from fibsem.applications.autolamella.poses import sync_fluorescence_pose
from fibsem.applications.autolamella.structures import AutoLamellaTaskConfig
from fibsem.applications.autolamella.workflows.grid_sites import (
    ROUGH_MILLING,
    SITE_REFERENCE_FILENAME,
)
from fibsem.applications.autolamella.workflows.tasks.base import AutoLamellaTask
from fibsem.applications.autolamella.workflows.tasks.fiducial import (
    sync_fiducial_to_alignment_area,
)
from fibsem.milling.patterning.utils import milling_footprint_mask
from fibsem.structures.image import FibsemImage
from fibsem.structures.params import Display, param
from fibsem.structures.settings import (
    DEFAULT_ALIGNMENT_AREA,
    BeamType,
    FibsemRectangle,
    FibsemStagePosition,
    ImageSettings,
    Point,
)
from fibsem.workflows.proposals import (
    ALIGNMENT_AREA,
    DETECTION,
    POINT_OF_INTEREST,
    STATE,
    DecisionOutcome,
)

logger = logging.getLogger(__name__)

# How far the confirmed position may be from the one imaged before the view
# is imaged again, in metres.
MOVED_TOL = 0.5e-6

# How far a suggested alignment area keeps from the milling footprint, in metres.
ALIGNMENT_CLEARANCE = 5e-6
# The most aligning to a site may move the stage in all: the first visit misses
# by a few micrometres, so more than this is the match finding something else.
ALIGN_TO_SITE_MAX_SHIFT = 10e-6


def suggested_alignment_area(
    image: FibsemImage,
    lamella: Any,
    size: FibsemRectangle,
    clearance: float = ALIGNMENT_CLEARANCE,
) -> Optional[FibsemRectangle]:
    """An alignment area the size of *size* on *image* (the FIB view it is a
    reduced area of), with no model: on the image's own texture, clear of the
    lamella's Rough Milling footprint by *clearance*, and nearest the point of
    interest's row. None when no place fits."""
    data = np.asarray(image.data)
    if data.ndim != 2:
        return None
    h, w = data.shape
    px = float(image.metadata.pixel_size.x)
    poi = lamella.poi
    # The milling frame is metres from the image centre, y up.
    at = Point(x=w / 2 + poi.x / px, y=h / 2 - poi.y / px)
    box = (size.width * w, size.height * h)
    stages = [
        stage
        for config in lamella.task_config.values()
        if config.task_type == ROUGH_MILLING
        for milling in (getattr(config, "milling", None) or {}).values()
        for stage in milling.enabled_stages
    ]
    avoid = milling_footprint_mask(stages, (h, w), px)
    if not avoid.any():  # no milling to keep clear of: the point itself
        avoid = box_avoid_mask((h, w), at, box)
    point = suggest_area(
        texture_mask(data), at, box, avoid=grown(avoid, clearance / px)
    )
    return None if point is None else area_at(point, box, (h, w))


@dataclass
class SelectMillingPositionTaskConfig(AutoLamellaTaskConfig):
    """Configuration for the SelectMillingPositionTask."""

    milling_angle: float = param(
        15,
        unit=constants.DEGREE_SYMBOL,
        doc="The angle between the FIB and sample used for milling",
    )
    auto_milling_alignment: bool = param(
        False,
        doc="Align SEM/FIB coincidence at the current pose, then tilt "
        "to the milling angle while keeping it (from the SEM orientation "
        "or the milling angle; other start poses are not validated)",
        display=Display("Auto Coincidence Alignment"),
    )
    use_autofocus: bool = param(
        True,
        doc="Whether to autofocus before moving to the milling position",
        display=Display("Use Autofocus"),
    )

    select_poi: bool = param(
        True,
        doc="Ask you to place the point of interest on the FIB image "
        "after the position is confirmed. Off, the point is used as it "
        "stands.",
        display=Display("Select Point of Interest"),
    )
    confirm_position: bool = param(
        True,
        doc="Ask you to confirm the milling position before the point "
        "of interest is picked. Off, the position is used as arrived at, "
        "so it is only as safe as the automatic positioning "
        "(Auto Coincidence Alignment) that put the stage there.",
        display=Display("Confirm Position"),
    )
    confirm_tilt: bool = param(
        True,
        doc="Ask you before tilting to the milling angle when the "
        "stage is not already there. Off, the task tilts on its own.",
        display=Display("Confirm Tilt"),
    )
    confirm_alignment_area: bool = param(
        True,
        doc="Ask you to check the alignment area on the last FIB image "
        "before the alignment reference is taken in it. Off, the area is "
        "used as it stands.",
        display=Display("Confirm Alignment Area"),
    )
    sync_fluorescence_pose: bool = param(
        False,
        doc="Move the lamella's fluorescence pose to follow the milling "
        "position recorded here, so a fluorescence task images the site as "
        "set up rather than where the lamella was first marked. Off (the "
        "default) leaves the fluorescence pose as it was.",
        display=Display("Sync Fluorescence Pose"),
    )
    align_to_site: bool = param(
        True,
        doc="When the lamella was added by Find lamella sites, move the stage "
        "to centre the site again by aligning to the crop of the overview "
        "tile saved with it, before anything else is imaged. A weak match, or "
        "one that would move the stage more than 10 um, fails the task for "
        "this lamella rather than mill the wrong place.",
        display=Display("Align To Site"),
    )
    suggest_alignment_area: bool = param(
        False,
        doc="When the lamella still has the default alignment area, move it "
        "to a place on the FIB image with structure to align on, clear of "
        "the lamella's Rough Milling patterns and near its row, before it is "
        "checked. No model is needed. An area placed already (by Find lamella "
        "sites, or by hand) is kept.",
        display=Display("Suggest Alignment Area"),
    )
    sync_fiducial_position: bool = param(
        True,
        doc="Start the fiducial at the centre of the alignment area "
        "chosen here, so it clears the milling site. When the fiducial "
        "does not fit in the area, it keeps its configured position. You "
        "can still move it when the fiducial is milled.",
        display=Display("Sync Fiducial Position"),
    )
    task_type: ClassVar[str] = "SELECT_MILLING_POSITION"
    display_name: ClassVar[str] = "Select Milling Position"


class SelectMillingPositionTask(AutoLamellaTask):
    """Task to setup the lamella for milling."""

    # What needs a person while it runs, when supervised. The position is
    # confirmed before the point is picked, and the tilt to the milling angle
    # before it is made (both ``state``, each with a switch of its own); the
    # coincidence walk asks a detection when it is on; the point of interest
    # is placed once the position is confirmed; the alignment area is checked
    # before the reference is taken in it.
    asks = (STATE, DETECTION, POINT_OF_INTEREST, ALIGNMENT_AREA)

    @classmethod
    def asks_for(cls, config) -> Tuple[str, ...]:
        asked = {
            STATE: getattr(config, "confirm_position", True)
            or getattr(config, "confirm_tilt", True),
            DETECTION: getattr(config, "auto_milling_alignment", False),
            POINT_OF_INTEREST: getattr(config, "select_poi", True),
            ALIGNMENT_AREA: getattr(config, "confirm_alignment_area", True),
        }
        return tuple(k for k in cls.asks if asked.get(k, True))

    config: SelectMillingPositionTaskConfig
    config_cls: ClassVar[Type[SelectMillingPositionTaskConfig]] = (
        SelectMillingPositionTaskConfig
    )

    def _run(self) -> None:
        """Run the task to select the milling position for the lamella for milling."""

        # bookkeeping
        self.image_settings: ImageSettings = self.config.imaging

        self._move_to_pose()
        if self.config.align_to_site:
            self._align_to_site()

        self.log_status_message("SELECT_POSITION", "Selecting Position...")
        milling_angle = self.config.milling_angle
        movement = self.microscope.stage_movement
        is_close = movement.is_close_to_milling_angle(milling_angle=milling_angle)

        # acquire an image at the milling position
        if self.config.use_autofocus:
            self._run_autofocus(beam_type=BeamType.ELECTRON)
            self._run_autofocus(beam_type=BeamType.ION)
        self._acquire_reference_image(
            image_settings=self.image_settings,
            filename=f"ref_{self.task_name}_start",
            field_of_view=self.config.reference_imaging.field_of_view1,
        )

        if self.config.auto_milling_alignment:
            self._align_coincident_for_milling(milling_angle, is_close)

        if not is_close:
            if self.config.auto_milling_alignment:
                pass  # tilted coincidently above
            else:
                # On the record: the position before the tilt is the proposal,
                # Tilt confirms it and the tilt follows. Skip rejects it: the
                # task carries on at the angle it is at.
                current_milling_angle = movement.current_milling_angle()
                decision = self.ask(
                    STATE,
                    {"stage_position": self.microscope.stage.position.get_value()},
                    image=self._last_fib_image_file(),
                    message=f"Tilt to the milling angle ({milling_angle:.1f}"
                    f"{constants.DEGREE_SYMBOL})? The current milling angle is "
                    f"{current_milling_angle:.1f}{constants.DEGREE_SYMBOL}.",
                    provenance={
                        "positive": "Tilt",
                        "negative": "Skip",
                        "label": "Tilt",
                    },
                    decided=self._stage_position_now,
                    enabled=self.config.confirm_tilt,
                )
                if decision.outcome is not DecisionOutcome.Rejected:
                    movement.move_to_milling_angle(milling_angle=milling_angle)

            if self.config.use_autofocus:
                self._run_autofocus(beam_type=BeamType.ION)

            # reacquire image at milling angle
            self._acquire_reference_image(
                image_settings=self.image_settings,
                filename=f"ref_{self.task_name}_post_tilt",
                field_of_view=self.config.reference_imaging.field_of_view1,
            )

        # confirm with user to move to milling position
        msg = (
            f"Double click the image to move to the milling position for "
            f"{self.lamella.name}. Press Continue when done."
        )
        # The position as arrived at is the proposal; the position as it stands
        # when Continue is pressed is the decision, so the move the operator
        # made is the delta.
        asked_at = self.microscope.stage.position.get_value()
        decision = self.ask(
            STATE,
            {"stage_position": asked_at},
            image=self._last_fib_image_file(),
            message=msg,
            decided=self._stage_position_now,
            enabled=self.config.confirm_position,
        )
        confirmed_at = decision.values.get("stage_position")
        if isinstance(confirmed_at, FibsemStagePosition) and not confirmed_at.is_close2(
            asked_at, tol=MOVED_TOL, axes=["x", "y", "z"]
        ):
            # Moved since the image was taken: the point of interest, the
            # alignment area and the fiducial are placed on this view, not that
            # one.
            self._acquire_reference_image(
                image_settings=self.image_settings,
                filename=f"ref_{self.task_name}_position",
                field_of_view=self.config.reference_imaging.field_of_view1,
            )

        self._select_poi()
        self._suggest_alignment_area()

        # validate alignment area
        self._validate_alignment_area(enabled=self.config.confirm_alignment_area)
        self.sync_fiducial_milling_task_position()

        self._acquire_alignment_reference_image(
            image_settings=self.image_settings,
            reduced_area=self.lamella.alignment_area,
            field_of_view=self.config.reference_imaging.field_of_view1,
        )

        self._acquire_set_of_reference_images(self.image_settings)

        # store milling pose and angle
        self.lamella.milling_pose = self.microscope.get_state()
        self.lamella.update_milling_angle(self.microscope)
        # the task moved the lamella (the coincidence walk, the operator's own
        # centring), so the fluorescence pose derived when it was marked now
        # describes where it was. Every UI path that moves a lamella
        # syncs it; a fluorescence stack taken from the stale pose lands tens
        # of microns off the marks it is meant to show. Opt-in: the
        # default leaves the pose alone, as the task always has.
        if self.config.sync_fluorescence_pose:
            sync_fluorescence_pose(self.microscope, self.lamella, force=True)

    def _align_to_site(self) -> None:
        """Centre the site again on the crop of the overview tile it was found
        in, moving the stage, when the lamella has one (a lamella added by
        Find lamella sites). The stage misses by a few micrometres on the
        first visit, and a coat laid since the overview changes how the site
        looks only a little. The steps together move the stage at most
        ALIGN_TO_SITE_MAX_SHIFT; a larger shift is a wrong match, and fails the
        lamella with nothing moved for it."""
        if not os.path.exists(os.path.join(str(self.path), SITE_REFERENCE_FILENAME)):
            return
        try:
            result = self._align_reference_image(
                SITE_REFERENCE_FILENAME,
                subsystem=AlignmentSubsystem.STAGE,
                max_shift_m=ALIGN_TO_SITE_MAX_SHIFT,
            )
        except ShiftOverLimit as e:
            raise RuntimeError(
                f"{self.lamella.name}: the site was not found near where it should "
                f"be ({e})."
            ) from None
        if result is None:
            return
        # Stop on a weak score only: a step under the minimum response did not
        # find the site. The validation methods disagreeing by a few pixels is
        # common on a good match, so it is logged and the run goes on.
        weak = result.weak_steps
        if weak:
            raise RuntimeError(
                f"{self.lamella.name}: the site could not be found again on the "
                f"crop it was chosen on (step {', '.join(map(str, weak))} scored "
                "under the minimum response)."
            )
        check = result.check()
        if check["verdict"] == "doubtful":
            logger.warning(
                f"{self.lamella.name}: aligned to the site, but "
                f"{'; '.join(check['reasons'])}."
            )

    def _select_poi(self) -> None:
        """Ask for the point of interest on the FIB image the reference
        acquisition above displayed: a marker on the FIB view, where the
        lamella's point is now, dragged and then Continue. The point as it
        stands is the proposal, so the delta against the decision is what the
        operator moved. The decision writes the point through (the ``poi``
        writer), and every pattern that follows it moves with it."""
        poi = self.lamella.poi
        self.ask(
            POINT_OF_INTEREST,
            {"poi": Point(poi.x, poi.y)},
            image=self._last_fib_image_file(),
            message=f"Move the marker to the point of interest for "
            f"{self.lamella.name}. Press Continue when done.",
            enabled=self.config.select_poi,
        )

    def _suggest_alignment_area(self) -> None:
        """Place the alignment area on the last FIB image when the lamella
        still has the default one and the config asks for it."""
        if not self.config.suggest_alignment_area:
            return
        default = FibsemRectangle.from_dict(DEFAULT_ALIGNMENT_AREA)
        current = self.lamella.alignment_area
        if current.to_dict() != default.to_dict():
            logger.info(
                f"{self.lamella.name}: keeping the alignment area placed already."
            )
            return
        image = self._last_fib_image
        if image is None:
            return
        area = suggested_alignment_area(image, self.lamella, default)
        if area is None:
            logger.warning(
                f"{self.lamella.name}: no place on the FIB image fits an "
                "alignment area clear of the milling; keeping the default."
            )
            return
        self.lamella.alignment_area = area
        logger.info(f"{self.lamella.name}: suggested the alignment area {area}.")

    def sync_fiducial_milling_task_position(self) -> None:
        """Move the fiducial to the centre of the alignment area, on the FIB
        image the area was chosen on, if a fiducial task exists."""
        if not self.config.sync_fiducial_position:
            return
        image = self._last_fib_image
        if image is None:
            return
        sync_fiducial_to_alignment_area(self.lamella, image)

    def _stage_position_now(self) -> Dict[str, Any]:
        return {"stage_position": self.microscope.stage.position.get_value()}

    def _align_coincident_for_milling(
        self, milling_angle: float, is_close: bool
    ) -> None:
        """Make the SEM and FIB coincident at the milling angle.

        Initial scope: the task starts either AT the milling angle (align
        only) or at the SEM orientation (align there, then tilt to the
        milling angle keeping coincidence, and undo the surface walk the
        tilt produced so the site the operator chose is still centred).
        Aligning BEFORE the tilt is what makes the tilt's height-offset
        estimate - and so the walk undo - valid. Any other start pose is
        allowed but unvalidated, and says so in the log.

        A refusal never stops the task: the stage is left where the last
        reliable correction put it and the refusal is logged (policy for
        escalation - ask, spot burn - is deliberately not decided here).
        """

        from fibsem.alignment import ALIGNMENT_SUBDIR
        from fibsem.alignment.coincidence import ensure_coincident, tilt_coincident
        from fibsem.alignment.plotting import save_coincidence_diagnostics
        from fibsem.transformations import get_stage_tilt_from_milling_angle

        # the run's, beside its other alignments
        diagnostics_path = os.path.join(self.output_dir, ALIGNMENT_SUBDIR)

        def on_progress(progress) -> None:
            self.update_status_ui(progress.describe())

        self.log_status_message("ALIGN_COINCIDENCE", "Aligning SEM/FIB coincidence...")
        start = ensure_coincident(
            self.microscope, reference=BeamType.ION, on_progress=on_progress
        )
        save_coincidence_diagnostics(start, diagnostics_path, prefix="start_")
        if not start.converged:
            logger.warning(
                "SEM/FIB coincidence not reached before the tilt (%s); the tilt's "
                "height-offset estimate will be off",
                start.reason,
            )
        if is_close:
            return

        orientation = self.microscope.stage_movement.stage_orientation()
        if orientation != "SEM":
            logger.warning(
                "Coincident tilt to the milling angle starting from the %s "
                "orientation is not validated (expected SEM or MILLING)",
                orientation,
            )
        target_stage_tilt = get_stage_tilt_from_milling_angle(
            self.microscope, np.radians(milling_angle)
        )
        self.log_status_message(
            "TILT_COINCIDENT",
            f"Tilting to the milling angle ({milling_angle:.1f}"
            f"{constants.DEGREE_SYMBOL}) keeping coincidence...",
        )
        tilt = tilt_coincident(
            self.microscope,
            target_stage_tilt,
            reference=BeamType.ION,
            on_progress=on_progress,
        )
        for i, alignment in enumerate(tilt.alignments, start=1):
            save_coincidence_diagnostics(
                alignment, diagnostics_path, prefix=f"tilt{i:02d}_"
            )
        if tilt.converged:
            logger.debug(
                {
                    "msg": "milling_tilt_coincident",
                    "tilt_axis_offset": tilt.tilt_axis_offset,
                    "walk": tilt.walk,
                    "walk_undone": tilt.walk_undone,
                    "moves_applied": tilt.moves_applied,
                }
            )
        else:
            logger.warning(
                "Coincidence not restored at the milling angle (%s); continuing "
                "at the target tilt",
                tilt.reason,
            )
