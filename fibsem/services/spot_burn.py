"""Spot burn as a service: points on the sample exposed one after another with a beam
held still, and the beam put back as it was found.

`SpotBurn` is what every backend shares. It burns with the ion beam only. ``run`` takes a `SpotBurnSettings`: it drops
the points outside the image (0 to 1), records what it is about to burn, reports
``progress`` as it goes and once more at the end (finished, cancelled or failed), and
puts the beam back afterwards however the run ends. A restore that fails is logged
and never hides the error that ended the run.

The burn itself is the point-by-point one any beam with the scan commands can do:
blank, park the beam on the point (the ``spot`` command), unblank, wait the exposure
time, then back to full frame at the end. Demo, ThermoFisher and Odemis burn this way.
A driver whose instrument burns another way overrides ``_burn``.

Before burning, a run aligns at the burn current (``settings.align``): a full-frame
reference at the imaging current, then the burn current, then a beam shift alignment
onto that reference, so the shift a current change brings doesn't move the spots off
where they were placed. The same alignment milling does before it mills.

What a run changes is the burn current, and the beam shift when it aligns, so those
are what it saves and writes back (``saved_conditions``); a driver that burns with
other conditions names them.

`FibsemMicroscope.run_spot_burn` goes to the microscope's service,
``microscope.spot_burn``, and keeps its signature on every backend.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime
from typing import (
    Any,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
)

# At import, not under TYPE_CHECKING: the App Server decodes a command's arguments
# from its type hints (a SpotBurnSettings sent as a dict).
from fibsem import config as fcfg
from fibsem.cancellation import AnyStopEvent
from fibsem.constants import TIME_FILE
from fibsem.devices.beam import Beam
from fibsem.devices.core import DeviceParameter, ParameterMetadata, Role, command, query
from fibsem.imaging.spot import SpotBurnProgress, SpotBurnSettings, SpotBurnStatus
from fibsem.services.core import Service, save_beam_conditions
from fibsem.structures.settings import BeamType, ImageSettings, Point
from fibsem.util import wording

logger = logging.getLogger(__name__)

_S = TypeVar("_S", bound="SpotBurn")


# --- A command as the operator reads it, in an agent's request (wording) ---

_ESTIMATE = "/microscope/services/spot_burn/queries/estimate"


def _run_line(kwargs: Dict[str, Any], ctx: wording.ActionContext) -> Dict[str, Any]:
    """ "Burn 2 spots (01 centre, edge), 60 pA for 5 s each, about 10 s"."""
    settings = kwargs.get("settings")
    if not isinstance(settings, dict):
        return {"what": "Spot burn", "change": "Burn the spots"}
    points = [p for p in settings.get("coordinates") or [] if isinstance(p, dict)]
    change = f"Burn {wording.plural(len(points), 'spot')}"
    names = [str(p["name"]) for p in points if p.get("name")]
    if names:
        change += f" ({wording.names_cut(names)})"
    if settings.get("milling_current") is not None:
        change += f", {wording.current(settings['milling_current'])}"
    if settings.get("exposure_time") is not None:
        each = " each" if len(points) > 1 else ""
        change += f" for {wording.seconds(float(settings['exposure_time']))}{each}"
    if len(points) > 1:
        change += wording.about(
            wording.result_of(ctx.get(_ESTIMATE, {"settings": settings}))
        )
    if settings.get("align", True):
        change += ", aligned at the burn current first"
    table = [
        (
            str(p.get("name") or i + 1),
            f"{wording.number(float(p.get('x', 0)) * 100)}%, "
            f"{wording.number(float(p.get('y', 0)) * 100)}% of the frame",
        )
        for i, p in enumerate(points)
    ]
    return {
        "what": "Spot burn",
        "change": change,
        "details": wording.table(("Spot", "Where"), table) if table else None,
    }


class SpotBurn(Service):
    """Spot burns with the ion beam.

    ``run`` burns the points of a `SpotBurnSettings` and returns how it ended;
    ``stop`` ends a run from another thread; ``estimate`` says how long one takes.
    """

    ion = Role(Beam, doc="The ion beam, which burns.")

    # Reported by `run` as it goes; reading it doesn't touch the instrument.
    progress = DeviceParameter(
        SpotBurnProgress, doc="The run's point and times; read-only."
    )

    # How often a run reports while a point exposes, in seconds.
    poll_interval: float = 1.0

    # The beam conditions a run changes and puts back, in the order they are written
    # back. An aligned run puts the beam shift back after them.
    saved_conditions: Tuple[str, ...] = ("current",)

    # The `SpotBurnSettings` fields this driver's ``run`` reads; it ignores the rest.
    setting_names: Tuple[str, ...] = (
        "coordinates",
        "exposure_time",
        "milling_current",
        "align",
        "align_steps",
    )

    def __init__(self, name: str = "spot_burn", **kwargs: Any):
        super().__init__(name, **kwargs)
        self._progress: Optional[SpotBurnProgress] = None
        self._stop_requested = threading.Event()

    def connect(self: _S) -> _S:
        super().connect()
        # Read once, so that every report from a run is a change and signals.
        self.progress.get_value()
        return self

    def read_progress(self) -> Optional[SpotBurnProgress]:
        return self._progress

    def _report(self, progress: SpotBurnProgress) -> None:
        self._progress = progress
        self.progress.report(progress)

    def supported_settings(self) -> Dict[str, ParameterMetadata]:
        """The `SpotBurnSettings` fields this instrument burns with, each with its
        choices and limits; the fields left out it ignores.

        The burn current has the ion beam's own current metadata, and is left out
        when the beam can't set its current.
        """
        beam = self.ion
        supported: Dict[str, ParameterMetadata] = {}
        for name in self.setting_names:
            if name != "milling_current":
                supported[name] = ParameterMetadata()
            elif "current" in beam.parameters and beam.current.settable:
                supported[name] = beam.current.metadata
        return supported

    # -- commands ----------------------------------------------------------------

    @command(long=True, line=_run_line)
    def run(
        self,
        settings: SpotBurnSettings,
        stop_event: Optional[Union[threading.Event, AnyStopEvent]] = None,
        path: Optional[str] = None,
    ) -> SpotBurnStatus:
        """Burn the points of ``settings`` and return how the run ended.

        With ``settings.align`` it aligns at the burn current first, saving the
        reference and the alignment run under *path* (by default the
        cross-correlation data folder).

        A ``stop_event`` set while it runs, or ``stop`` from another thread, blanks
        the beam and ends the run as cancelled, without raising. A failure is
        reported and raised. The beam is put back either way.
        """
        # Protocol-editor fields can arrive as strings ("3e-11"). Read into locals:
        # the settings belong to the caller.
        exposure_time = float(settings.exposure_time)
        current = float(settings.milling_current)
        align = "align" in self.setting_names and bool(settings.align)
        points, dropped = in_bounds(settings.coordinates)
        beam = self.ion
        self._stop_requested.clear()

        self._record_started(points, exposure_time, current, len(dropped))
        total = len(points) * exposure_time
        self._report(
            SpotBurnProgress(
                status=SpotBurnStatus.BURNING,
                current_point=0,
                total_points=len(points),
                remaining_time=exposure_time,
                total_remaining_time=total,
                total_estimated_time=total,
            )
        )
        if not points:
            logger.warning("No spot burn coordinates to burn.")
            self._report_end(SpotBurnStatus.FINISHED, 0)
            return SpotBurnStatus.FINISHED

        conditions = self.saved_conditions + (("shift",) if align else ())
        saved = save_beam_conditions(beam, conditions)
        try:
            reference = self._alignment_reference(beam, path) if align else None
            self._setup(beam, current)
            if reference is not None:
                self._align(reference, int(settings.align_steps), path, stop_event)
            status = self._burn(beam, points, exposure_time, current, stop_event)
            self._report_end(status, len(points))
            return status
        except Exception as e:
            logger.error(f"Error in run_spot_burn: {e}")
            self._report(SpotBurnProgress(status=SpotBurnStatus.FAILED, error=str(e)))
            raise
        finally:
            self._finish(beam)
            for name in conditions:
                if name in saved:
                    try:
                        # what the beam read before: put back as it was, unchecked
                        getattr(beam, name).write_through(saved[name])
                    except Exception:
                        logger.exception(
                            f"Failed to restore the beam {name} after the spot burn"
                        )

    @command
    def stop(self) -> None:
        """End the run in progress as cancelled."""
        self._stop_requested.set()

    @query
    def estimate(self, settings: SpotBurnSettings) -> float:
        """How long burning ``settings`` takes, in seconds. Moves nothing, so a
        query."""
        points, _ = in_bounds(settings.coordinates)
        return len(points) * float(settings.exposure_time)

    # -- the run's parts ----------------------------------------------------------

    def _stopped(
        self, stop_event: Optional[Union[threading.Event, AnyStopEvent]]
    ) -> bool:
        if self._stop_requested.is_set():
            return True
        return stop_event is not None and stop_event.is_set()

    def _record_started(
        self,
        points: List[Point],
        exposure_time: float,
        current: float,
        dropped: int,
    ) -> None:
        """Record what the run is about to burn, for the experiment's record.

        The coordinates are fractions of the beam's scan field, so the field of view
        is what places them on an image taken at another width. How the burn ends is
        already on the progress. Never raises: a burn that cannot be described still
        burns.
        """
        # A driver that ignores the requested current records none.
        if "milling_current" not in self.setting_names:
            current = cast(Any, None)
        field_of_view = None
        try:
            if "hfw" in self.ion.parameters:
                field_of_view = self.ion.hfw.get_value()
        except Exception:  # noqa: BLE001 - recording must not matter
            logger.debug("spot burn recorded without its field of view", exc_info=True)
        self.session.record(
            "spot_burn_started",
            {
                "beam_type": BeamType.ION.name,
                "coordinates": [[point.x, point.y] for point in points],
                "field_of_view": field_of_view,
                "exposure_time": exposure_time,
                "milling_current": current,
                "dropped": dropped,
            },
        )

    def _report_end(self, status: SpotBurnStatus, points: int) -> None:
        self._report(
            SpotBurnProgress(status=status, current_point=points, total_points=points)
        )

    def _alignment_reference(self, beam: Beam, path: Optional[str]) -> Any:
        """A full-frame ion image at the beam's present field of view and current
        (the imaging current, before the burn current is set), saved under *path*."""
        settings = ImageSettings(
            hfw=beam.hfw.get_value(),
            beam_type=BeamType.ION,
            save=True,
            path=path or fcfg.DATA_CC_PATH,
            filename=f"ref_spot_burn_alignment_{datetime.now().strftime(TIME_FILE)}",
        )
        return self.parent.imaging.acquire_image(settings)

    def _align(
        self,
        reference: Any,
        steps: int,
        path: Optional[str],
        stop_event: Optional[Union[threading.Event, AnyStopEvent]],
    ) -> None:
        """Beam shift align onto *reference* at the burn current. A stop ends it
        between steps, and the burn then ends as cancelled before any point."""
        from fibsem import alignment

        stop = (
            self._stop_requested
            if stop_event is None
            # A stop is only asked `is_set()`, which the composite answers.
            else AnyStopEvent(self._stop_requested, cast(threading.Event, stop_event))
        )
        alignment.multi_step_alignment_v2(
            microscope=self.parent,
            ref_image=reference,
            steps=steps,
            use_autocontrast=True,
            run_name="spot_burn",
            stop_event=cast(threading.Event, stop),
            path=os.path.join(path or fcfg.DATA_CC_PATH, alignment.ALIGNMENT_SUBDIR),
        )

    # -- what a driver may override ---------------------------------------------

    def _setup(self, beam: Beam, current: float) -> None:
        """Set the beam up to burn: the burn current."""
        beam.current.value = current

    def _burn(
        self,
        beam: Beam,
        points: Sequence[Point],
        exposure_time: float,
        current: float,
        stop_event: Optional[Union[threading.Event, AnyStopEvent]],
    ) -> SpotBurnStatus:
        """Expose each point in turn, reporting as it goes: blank, park the beam on
        the point, unblank, wait. Returns FINISHED, or CANCELLED when stopped."""
        n = len(points)
        total_remaining = n * exposure_time
        for i, point in enumerate(points, 1):
            if self._stopped(stop_event):
                logger.info(f"Spot burn cancelled before point {i}/{n}.")
                return SpotBurnStatus.CANCELLED
            # The experiment replay reads this line from the log (its `_SPOT`), so
            # keep its wording and this method's name.
            logger.info(
                f"burning spot {i}: {point}, exposure time: {exposure_time}, "
                f"milling current: {current}"
            )
            beam.blank()
            beam.spot(point)
            beam.unblank()

            remaining = exposure_time
            while remaining > 0:
                if self._stopped(stop_event):
                    beam.blank()
                    logger.info(f"Spot burn cancelled during point {i}/{n}.")
                    return SpotBurnStatus.CANCELLED
                # The last wait is only what is left, so an exposure that isn't a
                # whole number of polls is timed exactly.
                step = min(self.poll_interval, remaining)
                self._wait(step)
                remaining -= step
                total_remaining -= step
                self._report(
                    SpotBurnProgress(
                        status=SpotBurnStatus.BURNING,
                        current_point=i,
                        total_points=n,
                        remaining_time=max(0.0, remaining),
                        total_remaining_time=max(0.0, total_remaining),
                        total_estimated_time=n * exposure_time,
                    )
                )
        return SpotBurnStatus.FINISHED

    def _finish(self, beam: Beam) -> None:
        """Put the scan back after a run, however it ended: full frame."""
        try:
            beam.full_frame()
        except Exception:
            logger.exception(
                "Failed to restore full-frame scanning after the spot burn"
            )

    def _wait(self, seconds: float) -> None:
        """Wait while a point exposes."""
        time.sleep(seconds)

    @classmethod
    def _can_burn(cls, beam: Optional[Beam]) -> bool:
        """Whether this driver can burn with *beam*: the point-by-point burn needs
        a beam that blanks and parks."""
        return (
            beam is not None
            and beam.commands["spot"].available
            and beam.commands["blank"].available
        )


def in_frame(point: Point) -> bool:
    """Whether *point* is inside the image: 0 to 1 on both axes."""
    return 0 <= point.x <= 1 and 0 <= point.y <= 1


def in_bounds(points: Sequence[Point]) -> Tuple[List[Point], List[Point]]:
    """The points inside the image (0 to 1 on both axes), and the ones dropped, with
    a warning: the instruments refuse a spot outside the scan field."""
    kept: List[Point] = []
    dropped: List[Point] = []
    for point in points:
        (kept if in_frame(point) else dropped).append(point)
    if dropped:
        logger.warning(
            f"Skipping {len(dropped)} spot burn coordinate(s) outside image bounds "
            f"(0-1): {dropped}"
        )
    return kept, dropped


def bind_spot_burn(service: Type[_S], microscope: Any) -> Optional[_S]:
    """Build a microscope's spot burn service of class *service* over its ion beam,
    or None when that beam can't burn (no ion beam, or one that can't park), and
    ``run_spot_burn`` then raises."""
    ion = microscope.beams.get(BeamType.ION)
    if not service._can_burn(ion):
        return None
    spot_burn = service(parent=microscope)
    spot_burn.fill_roles(ion=ion)
    spot_burn.connect()
    return spot_burn
