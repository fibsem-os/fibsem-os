"""Overtilt trench milling: each trench of a lamella milled with the stage tilted a
little further, so the lamella's faces come out parallel instead of wedged.

The beam's tails make every trench narrow with depth, which leaves a lamella
thicker at its bottom than its top. Milling each trench with the beam turned a
degree or so towards the lamella cancels that: the wall then leans into the
lamella as it goes down.

Which way that is follows from where each trench lies relative to the beam. The
beam crosses the sample travelling away from the ion column, and in an upright
view of the sample the side away from the column is the top of the image. So the
trench on the far side of the lamella is milled steeper (a larger milling angle)
and the one on the near side shallower. Which trench is on the far side is read
off the instrument, not assumed: a scan rotation turns the image over, and the
sign of the stage's tilt differs between instruments.

Based on Schaffer et al. 2017
(https://www.sciencedirect.com/science/article/abs/pii/S1047847716301514) and
AutoLamella v1.
"""

from __future__ import annotations

import logging
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Dict, List, Optional

import numpy as np

from fibsem import acquire, alignment
from fibsem import config as fcfg
from fibsem.cancellation import raise_if_cancelled
from fibsem.geometry.projection import BeamStageProjection
from fibsem.microscope import FibsemMicroscope
from fibsem.milling import setup_milling
from fibsem.milling.base import (
    FibsemMillingStage,
    MillingStrategy,
    MillingStrategyConfig,
    MillingStrategyResult,
)
from fibsem.milling.core import get_stage_reference_image
from fibsem.milling.patterning.patterns import TrenchPattern
from fibsem.milling.progress import MillingProgress, MillingProgressStatus
from fibsem.milling.properties import angle_param, image_resolution_param
from fibsem.services.milling import report_progress
from fibsem.structures.image import FibsemImage
from fibsem.structures.params import RangeLimit, param
from fibsem.structures.settings import (
    BeamType,
    FibsemPatternSettings,
    FibsemStagePosition,
    ImageSettings,
)

logger = logging.getLogger(__name__)

UP, DOWN = "up", "down"

# The stage move used to read which way the view and the tilt run: small, so the
# projection is read about the stage's own position.
_PROBE_M = 1e-6
_PROBE_RAD = np.deg2rad(0.5)


@dataclass
class OvertiltTrenchMillingConfig(MillingStrategyConfig):
    overtilt: float = param(
        1.0,
        angle_param(
            "Overtilt",
            "How far to tilt past the milling angle for each trench: steeper for "
            "the trench on the far side of the lamella, shallower for the near one.",
            limits=RangeLimit(0.1, 10.0),
            step=0.5,
        ),
    )
    image_resolution: tuple[int, int] = param(
        parameter=image_resolution_param(
            "The resolution of the alignment reference, when the task did not take one."
        ),
        default_factory=lambda: (1536, 1024),
    )

    def __post_init__(self) -> None:
        # A loaded protocol carries a list; the beam's resolutions are tuples.
        self.image_resolution = tuple(self.image_resolution)


class OvertiltTrenchMillingStrategy(MillingStrategy[OvertiltTrenchMillingConfig]):
    """Mill a trench's two sides at opposite overtilts, realigning after each tilt."""

    name: str = "Overtilt"
    fullname: str = "Overtilt Trench Milling"
    config_class = OvertiltTrenchMillingConfig

    def run(
        self,
        microscope: FibsemMicroscope,
        stage: FibsemMillingStage,
        stop_event: Optional[threading.Event] = None,
    ) -> MillingStrategyResult:
        logger.info(f"Running {self.fullname} for {stage.name}")

        if not isinstance(stage.pattern, TrenchPattern):
            raise ValueError("Pattern must be TrenchPattern for overtilt milling")

        initial_position = deepcopy(microscope.stage.position.get_value())
        sides = trench_sides(stage)
        far = far_side(microscope, initial_position)
        tilts = side_tilts(microscope, initial_position, self.config.overtilt, far)

        # Every alignment compares against an image taken before any tilt: one
        # taken after it would align the tilted view to itself.
        saved = (
            stage.reference_image,
            stage.reference_image_full_frame,
            stage.alignment,
        )
        milled: List[str] = []
        try:
            stage.reference_image = self._reference_image(microscope, stage)
            if stage.alignment.full_frame_below > 0:
                stage.reference_image_full_frame = get_stage_reference_image(
                    microscope, stage, full_frame=True
                )
            # A tilt moves the view, so this strategy always aligns after one.
            stage.alignment = replace(stage.alignment, enabled=True)

            for side in (UP, DOWN):
                if not sides[side]:
                    continue
                self._mill_side(
                    microscope,
                    stage,
                    side=side,
                    far=side == far,
                    patterns=sides[side],
                    tilt=tilts[side],
                    initial_position=initial_position,
                    stop_event=stop_event,
                )
                milled.append(side)
        finally:
            (
                stage.reference_image,
                stage.reference_image_full_frame,
                stage.alignment,
            ) = saved
            # Always leave the stage where it was found: a cancel or a failure
            # part-way must not leave it overtilted, patterns loaded and the beam
            # at the milling current.
            try:
                microscope.milling.finish()
            except Exception as e:  # noqa: BLE001 - the stage still goes back
                logger.error(
                    f"Failed to restore imaging conditions after {self.fullname}: {e}",
                    exc_info=True,
                )
            microscope.stage.move_absolute(initial_position)

        return MillingStrategyResult(
            facts={
                "Pattern": stage.pattern.name,
                "Overtilt (deg)": float(self.config.overtilt),
                "Far side": far,
                "Upper trench tilt (deg)": round(float(np.rad2deg(tilts[UP])), 3),
                "Lower trench tilt (deg)": round(float(np.rad2deg(tilts[DOWN])), 3),
                "Sides milled": ", ".join(milled) or "none",
            }
        )

    def _reference_image(
        self, microscope: FibsemMicroscope, stage: FibsemMillingStage
    ) -> FibsemImage:
        """The task's reference of the alignment area, else one taken now."""
        if isinstance(stage.reference_image, FibsemImage):
            return stage.reference_image
        path = stage.output_dir or stage.imaging.path or fcfg.DATA_CC_PATH
        image_settings = ImageSettings(
            hfw=stage.milling.hfw,
            dwell_time=1e-6,
            resolution=self.config.image_resolution,
            beam_type=stage.milling.milling_channel,
            reduced_area=stage.alignment.rect,
            save=True,
            path=path,
            filename=f"ref_{stage.name}_overtilt_alignment",
        )
        return acquire.acquire_image(microscope, image_settings)

    def _mill_side(
        self,
        microscope: FibsemMicroscope,
        stage: FibsemMillingStage,
        side: str,
        far: bool,
        patterns: List[FibsemPatternSettings],
        tilt: float,
        initial_position: FibsemStagePosition,
        stop_event: Optional[threading.Event],
    ) -> None:
        """Tilt, align at the imaging current, then mill this side's patterns at
        the milling current (aligned again there), and tilt back."""
        raise_if_cancelled(stop_event)
        microscope.stage.move_absolute(initial_position)
        microscope.stage.move_relative(FibsemStagePosition(t=tilt))

        # At the imaging current first: the tilt can move the view further than
        # the alignment at the milling current is meant to correct.
        alignment.multi_step_alignment_v2(
            microscope=microscope,
            ref_image=stage.reference_image,
            steps=stage.alignment.steps,
            use_autocontrast=stage.alignment.use_autocontrast,
            run_name=f"{stage.name}_overtilt_{side}",
            stop_event=stop_event,  # abort between alignment steps
        )

        # The milling current, and the alignment at it against the same reference.
        setup_milling(microscope=microscope, milling_stage=stage, stop_event=stop_event)
        microscope.milling.draw(patterns=patterns)

        estimated_time = microscope.milling.estimate_time()["seconds"]
        report_progress(
            microscope,
            MillingProgress(
                status=MillingProgressStatus.STAGE_UPDATE,
                message=(
                    f"Running {stage.name}: {'upper' if side == UP else 'lower'} trench "
                    f"({'far' if far else 'near'} side) at "
                    f"{np.rad2deg(tilt):+.1f} deg..."
                ),
                stage_name=stage.name,
                start_time=time.time(),
                estimated_time=estimated_time,
            ),
        )

        raise_if_cancelled(stop_event)  # last chance before the beam starts
        microscope.milling.run(stop_event=stop_event)
        microscope.milling.finish()
        microscope.stage.move_absolute(initial_position)


def trench_sides(stage: FibsemMillingStage) -> Dict[str, List[FibsemPatternSettings]]:
    """The trench's patterns by the side of the lamella they lie on in the ion
    image: ``up`` above the lamella's centre, ``down`` below. Fillets and their
    fills go with their trench, so each side mills in one step."""
    centre_y = stage.pattern.point.y
    sides: Dict[str, List[FibsemPatternSettings]] = {UP: [], DOWN: []}
    for pattern in stage.define_patterns():
        sides[UP if pattern_centre_y(pattern) > centre_y else DOWN].append(pattern)
    return sides


def pattern_centre_y(pattern: FibsemPatternSettings) -> float:
    y = getattr(pattern, "centre_y", None)
    if y is None:  # a line
        y = (pattern.start_y + pattern.end_y) / 2
    return float(y)


def far_side(microscope: FibsemMicroscope, position: FibsemStagePosition) -> str:
    """Which side of the lamella in the ion image, ``up`` or ``down``, is away
    from the ion column. In an upright view it is the top; a scan rotation of 180
    degrees turns the view over."""
    return UP if _ion_view_is_upright(microscope, position) else DOWN


def side_tilts(
    microscope: FibsemMicroscope,
    position: FibsemStagePosition,
    overtilt_deg: float,
    far: str,
) -> Dict[str, float]:
    """The relative stage tilt, in radians, for the trench above (``up``) and
    below (``down``) the lamella in the ion image: the far trench steeper by
    ``overtilt_deg``, the near one shallower. Which sign of tilt is steeper is
    read off the instrument at ``position``."""
    steeper = _tilt_sign_for_steeper(microscope, position) * float(
        np.deg2rad(overtilt_deg)
    )
    tilts = (
        {UP: steeper, DOWN: -steeper} if far == UP else {UP: -steeper, DOWN: steeper}
    )
    logger.info(
        f"Overtilt: the {far} trench is on the far side; upper trench at "
        f"{np.rad2deg(tilts[UP]):+.2f} deg, lower at {np.rad2deg(tilts[DOWN]):+.2f} deg"
    )
    return tilts


def _ion_view_is_upright(
    microscope: FibsemMicroscope, position: FibsemStagePosition
) -> bool:
    projection = BeamStageProjection.from_microscope(microscope, BeamType.ION)
    if projection is None:
        raise RuntimeError(
            "Overtilt milling needs the ion beam's geometry to know which trench "
            "is on which side of the lamella, and it could not be read."
        )
    raised = deepcopy(position)
    raised.z = (raised.z or 0.0) + _PROBE_M
    _, plane_dy = projection.to_plane(raised, position)
    # The plane's y runs down, image-fashion.
    image_up = -plane_dy
    if abs(image_up) < 1e-3 * _PROBE_M:
        raise RuntimeError(
            "Overtilt milling could not tell which way is up in the ion view: a "
            "stage height change does not move the image at this position."
        )
    return image_up > 0


def _tilt_sign_for_steeper(
    microscope: FibsemMicroscope, position: FibsemStagePosition
) -> float:
    here = microscope.stage_movement.current_milling_angle(position)
    tilted = deepcopy(position)
    tilted.t = (tilted.t or 0.0) + _PROBE_RAD
    there = microscope.stage_movement.current_milling_angle(tilted)
    if np.isclose(here, there):
        raise RuntimeError(
            "Overtilt milling could not tell which way to tilt: a stage tilt does "
            "not change the milling angle at this position."
        )
    return 1.0 if there > here else -1.0
