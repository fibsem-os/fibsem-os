from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from enum import Enum
from threading import Event as ThreadingEvent
from typing import TYPE_CHECKING, List, Optional

import numpy as np

from fibsem import acquire, utils
from fibsem.cancellation import CANCELLED, COMPLETED, ended_by
from fibsem.constants import TIME_FILE
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import BeamType, ImageSettings, Point
from fibsem.util.timestamps import now_iso

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from fibsem.microscope import FibsemMicroscope


from fibsem.alignment.methods import (
    crosscorrelation_cv2 as crosscorrelation_cv2,
)
from fibsem.alignment.methods import (
    crosscorrelation_v2 as crosscorrelation_v2,
)
from fibsem.alignment.methods import (
    shift_from_crosscorrelation,
    shift_from_crosscorrelation_v2,
    shift_from_skimage_phase_correlation,
)
from fibsem.alignment.plotting import (
    _alignment_save_path,
    plot_multi_step_alignment,
)

logger = logging.getLogger(__name__)

ALIGNMENT_SUBDIR = "Alignment"


class AlignmentSubsystem(Enum):
    BEAM_SHIFT = "beam-shift"
    STAGE = "stage"
    STAGE_VERTICAL = "stage-vertical"


class AlignmentMethod(Enum):
    CROSS_CORRELATION = "cross-correlation"
    PHASE_CORRELATION = "phase-correlation"
    SKIMAGE_PHASE_CORRELATION = "skimage-phase-correlation"


DEFAULT_ALIGNMENT_METHOD = AlignmentMethod.CROSS_CORRELATION
# The lowest score the tasks' alignments move on, and mill after. Wrong matches
# on a real run scored about 0.05; unrelated images score near 0 and a good
# match well above.
MIN_SCORE = 0.1


@dataclass
class AlignmentIteration:
    """Result of a single alignment step."""

    shift: Point  # (x, y) shift applied, in metres
    score: float  # alignment quality score; higher = better
    image: FibsemImage  # new image acquired during this alignment step
    xcorr: Optional[np.ndarray] = None  # cross-correlation map (bandpass method only)
    success: bool = True  # False if score < minimum_response (shift was zeroed)
    method: Optional[AlignmentMethod] = None

    @property
    def shift_px(self) -> Point:
        """Shift in pixels, derived from shift (metres) and image pixel size."""
        if self.image is None or self.image.metadata is None:
            return Point(0.0, 0.0)
        px = self.image.metadata.pixel_size.x
        py = self.image.metadata.pixel_size.y
        return Point(self.shift.x / px, self.shift.y / py)

    def to_dict(self) -> dict:
        return {
            "shift": self.shift.to_dict(),
            "score": self.score,
            "shift_px": self.shift_px.to_dict(),
            "success": self.success,
            "method": self.method.value if self.method else None,
        }

    @staticmethod
    def from_dict(d: dict, image: FibsemImage) -> "AlignmentIteration":
        return AlignmentIteration(
            shift=Point.from_dict(d["shift"]),
            score=d["score"],
            image=image,
            success=d.get("success", True),
            method=AlignmentMethod(d["method"]) if d.get("method") else None,
        )


@dataclass
class AlignmentDifferential:
    """Pairwise comparison of shift estimates across alignment methods."""

    results: "list[AlignmentIteration]"  # one per method, in method order
    shifts_px: "dict[str, Point]"  # method name → shift in pixels
    max_disagreement_px: float  # max pairwise |shift_a − shift_b| in pixels
    agreement: bool  # True if max_disagreement_px < threshold
    consensus_shift: Optional[Point] = None  # score-weighted mean shift in metres

    def to_dict(self) -> dict:
        return {
            "shifts_px": {k: v.to_dict() for k, v in self.shifts_px.items()},
            "max_disagreement_px": float(self.max_disagreement_px),
            "agreement": bool(self.agreement),
            "consensus_shift": self.consensus_shift.to_dict()
            if self.consensus_shift
            else None,
        }

    @staticmethod
    def from_dict(d: dict) -> "AlignmentDifferential":
        return AlignmentDifferential(
            results=[],  # images not serialised; reload via AlignmentResult.load()
            shifts_px={k: Point.from_dict(v) for k, v in d["shifts_px"].items()},
            max_disagreement_px=d["max_disagreement_px"],
            agreement=d["agreement"],
            consensus_shift=Point.from_dict(d["consensus_shift"])
            if d.get("consensus_shift")
            else None,
        )


@dataclass
class AlignmentResult:
    """Inputs and per-step results for a single multi-step alignment operation."""

    name: str
    reference_image: FibsemImage
    subsystem: AlignmentSubsystem
    method: AlignmentMethod
    results: list[AlignmentIteration]
    final_image: Optional[FibsemImage] = None
    validation: Optional[AlignmentDifferential] = None

    @property
    def weak_steps(self) -> List[int]:
        """The steps (from 1) that scored under the minimum response and so
        did not move: the reference was not found there."""
        return [i + 1 for i, step in enumerate(self.results) if not step.success]

    def check(self) -> dict:
        """Whether the run looks trustworthy, without stopping anything:
        ``passed``, ``doubtful`` with the reasons, or ``unchecked`` when it
        was not validated and no step failed."""
        reasons = [
            f"step {i + 1} scored under the minimum response, so it did not move"
            for i, step in enumerate(self.results)
            if not step.success
        ]
        if self.validation is not None and not self.validation.agreement:
            reasons.append(
                f"the methods disagree by {self.validation.max_disagreement_px:.1f} px"
            )
        if reasons:
            verdict = "doubtful"
        else:
            verdict = "passed" if self.validation is not None else "unchecked"
        return {"verdict": verdict, "reasons": reasons}

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "subsystem": self.subsystem.value,
            "method": self.method.value,
            "results": [r.to_dict() for r in self.results],
            "validation": self.validation.to_dict() if self.validation else None,
        }

    def save(
        self, base_path: str, plot: bool = True, plot_title: Optional[str] = None
    ) -> str:
        """Save to <base_path>/<name>/. Returns the run directory path."""
        import json

        run_dir = os.path.join(base_path, self.name)
        os.makedirs(run_dir, exist_ok=True)
        self.reference_image.save(path=os.path.join(run_dir, "reference_image"))
        for i, r in enumerate(self.results):
            r.image.save(path=os.path.join(run_dir, f"new_image_{i:02d}"))
        if self.final_image:
            self.final_image.save(path=os.path.join(run_dir, "final_image"))
        fpath = os.path.join(run_dir, "data.json")
        with open(fpath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        if plot:
            try:
                self.plot(title=plot_title, path=run_dir)
            except Exception as e:
                logger.warning(f"Failed to save alignment plot: {e}")
        return run_dir

    def plot(
        self, title: Optional[str] = None, save: bool = True, path: Optional[str] = None
    ) -> "Figure":
        fig = plot_multi_step_alignment(
            self.reference_image,
            self.results,
            save=save,
            title=title,
            final_image=self.final_image,
            path=path,
            validation=self.validation,
        )
        return fig

    @classmethod
    def load(cls, run_dir: str) -> "AlignmentResult":
        """Load a previously saved AlignmentResult from its directory."""
        import json

        with open(os.path.join(run_dir, "data.json")) as f:
            d = json.load(f)

        reference_image = FibsemImage.load(os.path.join(run_dir, "reference_image.tif"))

        results = []
        for i, rd in enumerate(d["results"]):
            image = FibsemImage.load(os.path.join(run_dir, f"new_image_{i:02d}.tif"))
            results.append(AlignmentIteration.from_dict(rd, image))

        final_path = os.path.join(run_dir, "final_image.tif")
        final_image = (
            FibsemImage.load(final_path) if os.path.exists(final_path) else None
        )

        validation = (
            AlignmentDifferential.from_dict(d["validation"])
            if d.get("validation")
            else None
        )

        return cls(
            name=d["name"],
            reference_image=reference_image,
            subsystem=AlignmentSubsystem(d["subsystem"]),
            method=AlignmentMethod(d["method"]),
            results=results,
            final_image=final_image,
            validation=validation,
        )


def _acquire_from_reference_image(
    microscope: FibsemMicroscope,
    ref_image: FibsemImage,
    use_autocontrast: bool = False,
    use_autofocus: bool = False,
) -> FibsemImage:
    """Acquire a new image with the same settings as the reference image."""
    image_settings = ImageSettings.fromFibsemImage(ref_image)
    image_settings.autocontrast = False
    image_settings.save = False

    if use_autocontrast:
        microscope.imaging.autocontrast(
            beam_type=image_settings.beam_type, reduced_area=image_settings.reduced_area
        )
    if use_autofocus:
        microscope.imaging.auto_focus(
            beam_type=image_settings.beam_type, reduced_area=image_settings.reduced_area
        )

    return acquire.acquire_image(microscope, settings=image_settings)


def _calculate_shift(
    ref_image: FibsemImage,
    new_image: FibsemImage,
    method: AlignmentMethod = DEFAULT_ALIGNMENT_METHOD,
) -> AlignmentIteration:
    """Calculate the shift between two images using the specified alignment method."""
    logger.debug(f"Calculating shift using method: {method.value}...")
    if method is AlignmentMethod.SKIMAGE_PHASE_CORRELATION:
        result = shift_from_skimage_phase_correlation(ref_image, new_image)
        result.method = method
        return result
    elif method is AlignmentMethod.PHASE_CORRELATION:
        dx, dy, score = shift_from_crosscorrelation_v2(ref_image, new_image)
        xcorr = None
    else:
        dx, dy, xcorr, score = shift_from_crosscorrelation(
            ref_image,
            new_image,
            lowpass=50,
            highpass=4,
            sigma=5,
            use_rect_mask=True,
        )
    return AlignmentIteration(
        shift=Point(dx, dy),
        score=score,
        image=new_image,
        xcorr=xcorr,
        method=method,
    )


def compare_alignment_methods(
    ref_image: FibsemImage,
    new_image: FibsemImage,
    agreement_threshold_px: float = 2.0,
) -> AlignmentDifferential:
    """Run all alignment methods on the same image pair and compare their shift estimates.

    Args:
        ref_image: Reference image.
        new_image: Image to align to the reference.
        agreement_threshold_px: Methods are considered in agreement when the
            maximum pairwise shift difference is below this value (in pixels).
            Defaults to 2.0.

    Returns:
        AlignmentDifferential containing per-method results, shifts in pixels,
        the maximum pairwise disagreement, and an agreement flag.
    """
    pixel_size = new_image.metadata.pixel_size.x if new_image.metadata else 1.0

    methods = list(AlignmentMethod)
    results = [_calculate_shift(ref_image, new_image, method) for method in methods]

    shifts_px = {
        method.value: r.shift / pixel_size for method, r in zip(methods, results)
    }

    points = list(shifts_px.values())
    max_disagreement = 0.0
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            diff = np.hypot(points[i].x - points[j].x, points[i].y - points[j].y)
            max_disagreement = max(max_disagreement, diff)

    logger.debug(
        {
            "msg": "compare_alignment_methods",
            "shifts_px": {k: (v.x, v.y) for k, v in shifts_px.items()},
            "max_disagreement_px": max_disagreement,
            "agreement": max_disagreement < agreement_threshold_px,
        }
    )

    valid = [r for r in results if r.success]
    if not valid:
        valid = results  # fall back to all results if every method failed
    total_score = sum(r.score for r in valid) or 1.0
    consensus_shift = Point(
        x=sum(r.shift.x * r.score for r in valid) / total_score,
        y=sum(r.shift.y * r.score for r in valid) / total_score,
    )

    return AlignmentDifferential(
        results=results,
        shifts_px=shifts_px,
        max_disagreement_px=max_disagreement,
        agreement=max_disagreement < agreement_threshold_px,
        consensus_shift=consensus_shift,
    )


class ShiftOverLimit(RuntimeError):
    """A measured shift larger than the most the caller lets an alignment move;
    nothing was moved for it."""


def _apply_shift(
    microscope: FibsemMicroscope,
    dx: float,
    dy: float,
    beam_type: BeamType,
    subsystem: AlignmentSubsystem = AlignmentSubsystem.BEAM_SHIFT,
):
    """Apply the calculated shift to the microscope subsystem."""
    if subsystem is AlignmentSubsystem.BEAM_SHIFT:
        microscope.beams[beam_type].shift_by(-dx, dy)
    elif subsystem is AlignmentSubsystem.STAGE:
        microscope.stage_movement.stable_move(
            dx=dx,
            dy=-dy,
            beam_type=beam_type,
        )
    elif subsystem is AlignmentSubsystem.STAGE_VERTICAL:
        # the shift was measured in beam_type's view, so the correction is too.
        # A backend that cannot correct from that view raises rather than falling
        # back to the other view's geometry, which would apply the FIB's
        # 1/sin(column_tilt) to an SEM-measured shift.
        microscope.stage_movement.vertical_move(dy=-dy, dx=dx, beam_type=beam_type)


def beam_shift_alignment_v2(
    microscope: FibsemMicroscope,
    ref_image: FibsemImage,
    use_autocontrast: bool = False,
    use_autofocus: bool = False,
    subsystem: AlignmentSubsystem = AlignmentSubsystem.BEAM_SHIFT,
    method: AlignmentMethod = DEFAULT_ALIGNMENT_METHOD,
    max_shift_m: Optional[float] = None,
    min_score: Optional[float] = None,
):
    """Aligns the images by adjusting the beam shift instead of moving the stage.

    This method uses cross-correlation between the reference image and a new image to calculate the
    optimal beam shift for alignment. This approach offers increased precision, but a lower range
    compared to stage movement.

        Args:
        microscope (FibsemMicroscope): An OpenFIBSEM microscope client.
        ref_image (FibsemImage): The reference image to align to.
        use_autocontrast (bool): Whether to use autocontrast for the new image. Defaults to False.
        use_autofocus (bool): Whether to use autofocus before acquiring the new image. Defaults to False.
        subsystem (AlignmentSubsystem): The subsystem to use for alignment.
            BEAM_SHIFT applies correction via beam shift (default).
            STAGE moves the stage instead. STAGE_VERTICAL uses vertical stage movement.
        method (AlignmentMethod): Cross-correlation method to use. Defaults to DEFAULT_ALIGNMENT_METHOD.
        max_shift_m (float): The most this step may correct, in metres; a larger
            measured shift raises ShiftOverLimit and nothing moves. None: no limit.
        min_score (float): A step scoring under this did not find the reference:
            it moves nothing and is marked unsuccessful. None: no floor.

    Raises:
        ValueError: If the reference image does not have a valid beam type.

    """
    if ref_image.metadata is None or ref_image.metadata.beam_type is None:
        raise ValueError("Reference image must have a valid beam type for alignment.")

    new_image = _acquire_from_reference_image(
        microscope=microscope,
        ref_image=ref_image,
        use_autocontrast=use_autocontrast,
        use_autofocus=use_autofocus,
    )

    result = _calculate_shift(ref_image, new_image, method)
    if min_score is not None and result.score < min_score:
        logger.warning(
            f"Alignment scored {result.score:.2f}, under the {min_score:.2f} floor: "
            "the reference was not found, nothing moved."
        )
        result.success = False
        result.shift = Point(0.0, 0.0)
        return result
    size = math.hypot(result.shift.x, result.shift.y)
    if max_shift_m is not None and size > max_shift_m:
        raise ShiftOverLimit(
            f"measured a {size * 1e6:.1f} um shift, over the {max_shift_m * 1e6:.1f} "
            "um this alignment may move; nothing moved"
        )

    _apply_shift(
        microscope=microscope,
        dx=result.shift.x,
        dy=result.shift.y,
        beam_type=ref_image.metadata.beam_type,
        subsystem=subsystem,
    )

    logger.debug(
        f"Beam Shift Alignment: dx: {result.shift.x}, dy: {result.shift.y}, score: {result.score}"
    )

    return result


def multi_step_alignment_v2(
    microscope: FibsemMicroscope,
    ref_image: FibsemImage,
    steps: int = 3,
    use_autocontrast: bool = False,
    use_autofocus: bool = False,
    subsystem: AlignmentSubsystem = AlignmentSubsystem.BEAM_SHIFT,
    stop_event: Optional[ThreadingEvent] = None,
    run_name: str = "AlignmentResult",
    acquire_final_image: bool = True,
    validate: bool = True,
    path: Optional[str] = None,
    method: AlignmentMethod = DEFAULT_ALIGNMENT_METHOD,
    max_shift_m: Optional[float] = None,
    min_score: Optional[float] = None,
) -> AlignmentResult:
    """Runs the beam shift alignment multiple times. With *max_shift_m*, the
    steps together move at most that far (`ShiftOverLimit` otherwise). With
    *min_score*, a step scoring under it moves nothing and ends the run: the
    steps after it would look at the same place (`AlignmentResult.weak_steps`).

    Every run records one ``alignment`` event however it ends -- completed,
    stopped, or raising -- with its ``status`` and when it ``started_at`` (the
    event's own time is when it ended). A run that raises re-raises after.
    """
    started_at = now_iso()
    try:
        return _multi_step_alignment(
            microscope=microscope,
            ref_image=ref_image,
            steps=steps,
            use_autocontrast=use_autocontrast,
            use_autofocus=use_autofocus,
            subsystem=subsystem,
            stop_event=stop_event,
            run_name=run_name,
            acquire_final_image=acquire_final_image,
            validate=validate,
            path=path,
            method=method,
            started_at=started_at,
            max_shift_m=max_shift_m,
            min_score=min_score,
        )
    except Exception as error:
        _record_alignment_that_raised(
            microscope, ref_image, run_name, subsystem, method, steps, started_at, error
        )
        raise


def _multi_step_alignment(
    microscope: FibsemMicroscope,
    ref_image: FibsemImage,
    steps: int,
    use_autocontrast: bool,
    use_autofocus: bool,
    subsystem: AlignmentSubsystem,
    stop_event: Optional[ThreadingEvent],
    run_name: str,
    acquire_final_image: bool,
    validate: bool,
    path: Optional[str],
    method: AlignmentMethod,
    started_at: str,
    max_shift_m: Optional[float] = None,
    min_score: Optional[float] = None,
) -> AlignmentResult:
    alignment_results = []
    moved = 0.0
    aborted = False
    for i in range(steps):
        if stop_event is not None and stop_event.is_set():
            aborted = True
            break
        # only use autocontrast on first step
        use_autocontrast = use_autocontrast if i == 0 else False
        use_autofocus = use_autofocus if i == 0 else False
        result = beam_shift_alignment_v2(
            microscope=microscope,
            ref_image=ref_image,
            use_autocontrast=use_autocontrast,
            use_autofocus=use_autofocus,
            subsystem=subsystem,
            method=method,
            max_shift_m=None if max_shift_m is None else max_shift_m - moved,
            min_score=min_score,
        )
        moved += math.hypot(result.shift.x, result.shift.y)
        alignment_results.append(result)
        if min_score is not None and not result.success:
            break
    # a stop during the last step: no final image either
    if stop_event is not None and stop_event.is_set():
        aborted = True

    # Stopped before any step: no final image (more beam after the stop) and no
    # save (an empty folder), only the record, so the stop shows.
    if aborted and not alignment_results:
        run = AlignmentResult(
            name=run_name,
            reference_image=ref_image,
            subsystem=subsystem,
            method=method,
            results=[],
        )
        _record_alignment(microscope, run, steps, aborted, None, started_at)
        return run

    if validate:
        acquire_final_image = True
    # Stopped: what the steps measured is kept, but no final image is taken to
    # check them -- that would be more beam after the stop.
    if aborted:
        acquire_final_image = validate = False

    final_image = None
    validation = None
    if acquire_final_image:
        final_image = _acquire_from_reference_image(
            microscope=microscope,
            ref_image=ref_image,
            use_autocontrast=False,
            use_autofocus=False,
        )
        if validate:
            validation = compare_alignment_methods(ref_image, final_image)
            if not validation.agreement:
                logger.warning(
                    f"Alignment validation failed: max disagreement "
                    f"{validation.max_disagreement_px:.2f}px across methods."
                )

    ts = utils.current_timestamp(TIME_FILE)
    run = AlignmentResult(
        name=f"{run_name}-{ts}",
        reference_image=ref_image,
        subsystem=subsystem,
        method=method,
        results=alignment_results,
        final_image=final_image,
        validation=validation,
    )

    save_path: str = path if path is not None else _alignment_save_path(ref_image)[0]
    run_dir = run.save(save_path, plot_title=run_name)
    _record_alignment(microscope, run, steps, aborted, run_dir, started_at)

    # one line per run; each step's shift is logged at debug level
    if alignment_results:
        last = alignment_results[-1]
        logger.info(
            f"{run_name}: {len(alignment_results)}/{steps} steps, last shift "
            f"({last.shift.x * 1e9:.0f}, {last.shift.y * 1e9:.0f}) nm, "
            f"score {last.score:.2f}"
        )

    return run


def _record_alignment(
    microscope: FibsemMicroscope,
    run: AlignmentResult,
    steps: int,
    aborted: bool,
    path: Optional[str],
    started_at: str,
) -> None:
    """Record an alignment run: one event, with every step's measured shift.

    A stopped run is ``cancelled``, with whatever steps it took. The
    corrections are recorded by the microscope, as beam shifts or stage moves.
    Never raises: an alignment that cannot be described still aligned.
    """
    try:
        payload = {
            **run.to_dict(),
            "beam_type": run.reference_image.metadata.beam_type.name,
            "steps": steps,
            "aborted": aborted,
            "path": path,
            "status": CANCELLED if aborted else COMPLETED,
            "started_at": started_at,
        }
        if not aborted:
            payload["check"] = run.check()
    except Exception:  # noqa: BLE001 - recording must not matter
        logger.debug("could not record an alignment", exc_info=True)
        return
    microscope.record_event("alignment", payload)


def _record_alignment_that_raised(
    microscope: FibsemMicroscope,
    ref_image: FibsemImage,
    run_name: str,
    subsystem: AlignmentSubsystem,
    method: AlignmentMethod,
    steps: int,
    started_at: str,
    error: BaseException,
) -> None:
    """Record an alignment run that raised: ``failed`` with the error, or
    ``cancelled`` for a Stop. Never raises, so the alignment's own error is the
    one the caller sees."""
    try:
        payload = {
            "name": run_name,
            "subsystem": subsystem.value,
            "method": method.value,
            "results": [],
            "validation": None,
            "beam_type": ref_image.metadata.beam_type.name,
            "steps": steps,
            "path": None,
            "started_at": started_at,
            **ended_by(error),
        }
    except Exception:  # noqa: BLE001 - recording must not matter
        logger.debug("could not record an alignment", exc_info=True)
        return
    microscope.record_event("alignment", payload)
