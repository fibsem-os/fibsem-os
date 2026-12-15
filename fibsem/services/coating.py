"""Coating as a service: a GIS deposition and a sputter coat, each one command.

`Coating` runs over the ``gis`` and ``sputter_coater`` devices, whichever the
instrument has. The devices keep their single commands (insert, open, run, ...); the
service runs the sequences the operator and the agent ask for:

``deposit(seconds, grid)`` moves the stage to the deposition position, inserts
the needle, warms the gas, opens the valve for ``seconds``, closes it, retracts
the needle and moves the stage back to where it started. The valve is closed,
the needle retracted and the stage moved back however the run ends, a stop and
a failure included. With ``purge_seconds`` it first warms the gas and purges the
line with the needle still out, so the first gas goes into the chamber rather
than onto the grid. ``purge(seconds)`` is that purge on its own. The heater is
left on, as the GIS driver leaves it between grids.

A Safety Halt during a deposition ends the wait at once: the valve is closed, the
needle retracted and `SafetyHalted` raised. ``stop`` and the GIS's ``close`` and
``retract`` are safety commands, so they still run during a halt.

``sputter(seconds)`` coats with the sputter coater, at ``current`` when given. Where
the instrument moves the stage to the coater and back itself (the Arctis), that is
the whole procedure.

On an Arctis the deposition position is fixed (``ARCTIS_DEPOSITION_POSITION``)
and ``grid`` is not needed. Elsewhere it is the GIS position saved for the
*grid*'s holder slot (`GIS_DEPOSITION_POSITION`, captured in the sample holder
calibration), or with no *grid* for the slot the stage is over. A deposition
over no slot, or on a slot with none, is refused before anything moves: the
instrument's interlock checks the height but not the shuttle's pre-tilt, so only
a position the operator checked for clearance is used.

Before the needle goes in, the stage must be at the deposition position (within
``AT_POSITION_TOLERANCE`` and ``AT_POSITION_ANGLE_TOLERANCE``), and an FM
objective must read retracted: the instrument doesn't know about another vendor's
objective, and one that can't be read counts as in.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional, Sequence, Type, TypeVar, Union, cast

from fibsem.cancellation import AnyStopEvent
from fibsem.devices.core import DeviceParameter, Role, SafetyHalted, command
from fibsem.devices.gis import GasInjector
from fibsem.devices.sputter_coater import SputterCoater
from fibsem.services.core import Service
from fibsem.structures.settings import GIS_DEPOSITION_POSITION, FibsemStagePosition
from fibsem.structures.system import InsertableDeviceState
from fibsem.util import wording

logger = logging.getLogger(__name__)

_C = TypeVar("_C", bound="Coating")

ARCTIS_DEPOSITION_POSITION = FibsemStagePosition(
    x=0.0, y=0.0, z=-990e-6, t=math.radians(10), coordinate_system="RAW"
)
"""Where an Arctis deposits from: x and y 0, z -990 µm, tilted 10°."""

PURGE_SECONDS = 5.0
"""A purge's default time: the valve open with the needle out, in seconds."""

AT_POSITION_TOLERANCE = 20e-6
"""Metres: how far the stage may be from a saved GIS position on x, y and z and
still deposit there."""

AT_POSITION_ANGLE_TOLERANCE = math.radians(0.5)
"""Radians: the same for rotation and tilt."""


class CoatingStatus(str, Enum):
    """What a coating run is doing, or how it ended."""

    RUNNING = "running"
    FINISHED = "finished"
    CANCELLED = "cancelled"
    FAILED = "failed"

    @property
    def is_terminal(self) -> bool:
        return self is not CoatingStatus.RUNNING


@dataclass(frozen=True)
class CoatingProgress:
    """One report on the coating service's ``progress``: the step a run is on,
    and while the valve is open or the coater runs, the seconds left of it."""

    status: CoatingStatus
    step: str = ""
    remaining_time: Optional[float] = None
    total_time: Optional[float] = None
    error: Optional[str] = None


def position_text(position: Optional[FibsemStagePosition]) -> str:
    """ "x 12.35 mm, y 0 µm, z 4.1 mm, r 107°, t 20.3°", or "the grid's GIS
    position"."""
    if position is None:
        return "the grid's GIS position"
    parts = [
        f"{axis} {wording.coordinate(value)}"
        for axis, value in (("x", position.x), ("y", position.y), ("z", position.z))
        if value is not None
    ]
    parts += [
        f"{axis} {wording.degrees(value)}"
        for axis, value in (("r", position.r), ("t", position.t))
        if value is not None
    ]
    return ", ".join(parts)


# --- A command as the operator reads it, in an agent's request (wording) ---


def _deposit_line(kwargs: Dict[str, Any], ctx: wording.ActionContext) -> Dict[str, Any]:
    """ "Deposit on grid-a for 30 s: insert, ..., then move back"."""
    change = "Deposit"
    if kwargs.get("grid"):
        change += f" on {kwargs['grid']}"
    if kwargs.get("seconds") is not None:
        change += f" for {wording.seconds(float(kwargs['seconds']))}"
    steps = "insert, warm, open, close, retract, then move back"
    if kwargs.get("purge_seconds"):
        purge = wording.seconds(float(kwargs["purge_seconds"]))
        steps = f"warm, purge {purge} with the needle out, " + steps
    return {"what": "GIS deposition", "change": f"{change}: {steps}"}


def _purge_line(kwargs: Dict[str, Any], ctx: wording.ActionContext) -> Dict[str, Any]:
    """ "Purge for 5 s with the needle out"."""
    seconds = float(kwargs.get("seconds") or PURGE_SECONDS)
    return {
        "what": "GIS purge",
        "change": f"Warm the gas, then purge for {wording.seconds(seconds)} "
        "with the needle out",
    }


def _sputter_line(kwargs: Dict[str, Any], ctx: wording.ActionContext) -> Dict[str, Any]:
    """ "Sputter for 30 s at 120 nA"."""
    change = "Sputter"
    if kwargs.get("seconds") is not None:
        change += f" for {wording.seconds(float(kwargs['seconds']))}"
    if kwargs.get("current") is not None:
        change += f" at {wording.current(kwargs['current'])}"
    if kwargs.get("grids"):
        change += f" on grids {', '.join(str(n) for n in kwargs['grids'])}"
    return {"what": "Sputter coat", "change": change}


class Coating(Service):
    """GIS deposition and sputter coating.

    ``deposit`` and ``sputter`` each run one coat and return how it ended; ``stop``
    ends a deposition from another thread (a sputter run can't be stopped).
    """

    gis = Role(GasInjector, required=False, doc="The gas injection system.")
    sputter_coater = Role(SputterCoater, required=False, doc="The sputter coater.")

    progress = DeviceParameter(
        CoatingProgress, doc="The run's step and time left; read-only."
    )
    deposition_position = DeviceParameter(
        FibsemStagePosition,
        doc="Where a deposition moves the stage to, fixed by the instrument; "
        "absent where it moves to the grid's saved GIS position.",
    )

    # How often a deposition reports while the valve is open, in seconds.
    poll_interval: float = 1.0

    def __init__(
        self,
        name: str = "coating",
        position: Optional[FibsemStagePosition] = None,
        **kwargs: Any,
    ):
        super().__init__(name, **kwargs)
        self._position = position
        self._progress: Optional[CoatingProgress] = None
        self._stop_requested = threading.Event()

    def connect(self: _C) -> _C:
        super().connect()
        self.progress.get_value()
        return self

    def read_progress(self) -> Optional[CoatingProgress]:
        return self._progress

    def available_deposition_position(self) -> bool:
        return self._position is not None

    def read_deposition_position(self) -> FibsemStagePosition:
        # Asked only where `available_deposition_position` says there is one.
        return cast(FibsemStagePosition, self._position)

    def _report(self, progress: CoatingProgress) -> None:
        self._progress = progress
        self.progress.report(progress)

    def _has_gis(self) -> bool:
        return "gis" in self._roles

    def _has_coater(self) -> bool:
        return "sputter_coater" in self._roles

    # -- commands ----------------------------------------------------------------

    @command(available=_has_gis, long=True, line=_deposit_line)
    def deposit(
        self,
        seconds: float,
        grid: Optional[str] = None,
        purge_seconds: float = 0.0,
        stop_event: Optional[Union[threading.Event, AnyStopEvent]] = None,
    ) -> CoatingStatus:
        """Deposit with the GIS on *grid* for *seconds* with the valve open: move
        to the deposition position, insert, warm, open, wait, close, retract, and
        move back. Without a fixed deposition position the position is the GIS
        position saved for *grid*'s holder slot (the slot the stage is over when
        *grid* is None), and a deposition without one is refused. It refuses
        with an FM objective in. With *purge_seconds* it warms the gas and
        purges the line, needle out, before inserting. A stop closes the valve
        early and ends the run as cancelled; a Safety Halt closes it early too,
        retracts the needle and raises `SafetyHalted`. The valve, needle and stage
        are put back however it ends (the stage not during a halt)."""
        seconds = float(seconds)
        if seconds <= 0:
            raise ValueError(f"A deposition cannot last {seconds} s.")
        purge_seconds = float(purge_seconds or 0.0)
        if purge_seconds < 0:
            raise ValueError(f"A purge cannot last {purge_seconds} s.")
        target = (
            self._position
            if self._position is not None
            else self._grid_gis_position(grid)
        )
        self._stop_requested.clear()
        self.session.record(
            "coating_deposit_started",
            {
                "seconds": seconds,
                "grid": grid,
                "purge_seconds": purge_seconds,
                "position": position_text(target),
            },
        )
        gis = self.gis
        start = None
        try:
            self._refuse_unlinked()
            start = self.parent.stage.position.get_value()
            self._step("Moving to the deposition position")
            self._move_to(target)
            self._refuse_away_from(target)
            self._refuse_with_the_objective_in()
            if purge_seconds > 0:
                self._purge(gis, purge_seconds)
                if self._stopped(stop_event):
                    return self._end(CoatingStatus.CANCELLED)
            self._step("Inserting the needle")
            gis.insert()
            if purge_seconds <= 0:
                self._step("Warming the gas")
                gis.heater_on()
            if self._stopped(stop_event):
                return self._end(CoatingStatus.CANCELLED)
            self._step("Depositing", seconds, seconds)
            gis.open()
            status = self._hold_open(seconds, stop_event)
            self._close_and_retract(gis)
            halt = self.safety_halt.reason
            if halt is not None:
                raise SafetyHalted(
                    f"The deposition stopped for a Safety Halt ({halt}); the valve "
                    "is closed and the needle retracted."
                )
            if start is not None:
                self._step("Moving back")
                self._move_to(start)
                start = None
            return self._end(status)
        except Exception as e:
            logger.error(f"The deposition failed: {e}")
            self._report(CoatingProgress(status=CoatingStatus.FAILED, error=str(e)))
            raise
        finally:
            self._put_back(gis, start)

    @command(available=_has_gis, long=True, line=_purge_line)
    def purge(self, seconds: float = PURGE_SECONDS) -> CoatingStatus:
        """Warm the gas, then purge the GIS line: the valve open with the needle
        retracted for *seconds*, then closed, so the gas goes into the chamber.
        Refuses with the needle in. The stage doesn't move."""
        seconds = float(seconds)
        if seconds <= 0:
            raise ValueError(f"A purge cannot last {seconds} s.")
        try:
            self._purge(self.gis, seconds)
            return self._end(CoatingStatus.FINISHED)
        except Exception as e:
            logger.error(f"The purge failed: {e}")
            self._report(CoatingProgress(status=CoatingStatus.FAILED, error=str(e)))
            raise

    @command(available=_has_coater, long=True, line=_sputter_line)
    def sputter(
        self,
        seconds: float,
        current: Optional[float] = None,
        grids: Optional[Sequence[int]] = None,
    ) -> CoatingStatus:
        """Sputter for *seconds*, at *current* (amperes) when given, on the
        numbered *grids* where the coater moves to each itself. The coater's run
        is one call to the instrument: `stop` does not end it, and a coat runs
        its full time once started."""
        seconds = float(seconds)
        coater = self.sputter_coater
        self.session.record(
            "coating_sputter_started",
            {
                "seconds": seconds,
                "current": current,
                "grids": None if grids is None else [int(n) for n in grids],
            },
        )
        try:
            if current is not None:
                coater.current.set_value(float(current))
            self._step("Sputtering", seconds, seconds)
            coater.run(seconds, grids)
            return self._end(CoatingStatus.FINISHED)
        except Exception as e:
            logger.error(f"The sputter coat failed: {e}")
            self._report(CoatingProgress(status=CoatingStatus.FAILED, error=str(e)))
            raise

    @command(safety=True)
    def stop(self) -> None:
        """End the deposition in progress as cancelled: the valve closes, the needle
        retracts and the stage moves back. A sputter coat can't be stopped."""
        self._stop_requested.set()

    # -- what a deposition refuses ------------------------------------------------

    def _grid_gis_position(self, grid: Optional[str]) -> FibsemStagePosition:
        """The GIS position saved for *grid*'s holder slot, or with no *grid*
        for the slot the stage is over now. Refuses a grid not in a holder slot,
        a stage over no slot, and a slot with none saved."""
        sample_handling = getattr(self.parent, "sample_handling", None)
        holder = getattr(sample_handling, "holder", None)
        if sample_handling is None or holder is None:
            raise ValueError(
                "No sample holder is defined, so there is no GIS position."
            )
        if grid:
            slot = holder.find_slot_by_grid_name(grid)
            if slot is None:
                raise ValueError(
                    f"Grid '{grid}' is not in a holder slot. Load it first."
                )
        else:
            here = self.parent.stage.position.get_value()
            slot = sample_handling.slot_at_position(here)
            if slot is None:
                raise ValueError(
                    "The stage is not over a holder slot. Choose the grid to "
                    "deposit on, or move to it first."
                )
        position = slot.named_position(GIS_DEPOSITION_POSITION)
        if position is None:
            raise ValueError(
                f"No GIS deposition position is saved for {slot.name}. "
                "Save one in the sample holder calibration (the pencil in the "
                "Sample Holder panel on the Microscope tab) first."
            )
        return position

    def _refuse_unlinked(self) -> None:
        """Refuse on a stage that can be linked but reads unlinked: the
        instrument refuses the GIS needle until the stage height is linked to
        the working distance. A stage with no link (a compustage) passes."""
        stage = self.parent.stage
        if "linked" not in stage.parameters:
            return
        try:
            linked = stage.linked.get_value()
        except Exception as e:
            raise RuntimeError(
                f"Can't read whether the stage is linked, so the GIS needle "
                f"stays out: {e}"
            ) from e
        if not linked:
            raise RuntimeError(
                "The stage is not linked, and the instrument refuses the GIS "
                "needle until it is. Focus the SEM at the grid centre with the "
                "stage at the SEM orientation, link the stage (the operator's step), "
                "then deposit."
            )

    def _refuse_away_from(self, target: FibsemStagePosition) -> None:
        """Refuse unless the stage reached *target*."""
        here = self.parent.stage.position.get_value()
        if not _at(here, target):
            raise RuntimeError(
                "The stage did not reach the deposition position, so the needle "
                f"stays out: it is at {position_text(here)}, not "
                f"{position_text(target)}."
            )

    def _refuse_with_the_objective_in(self) -> None:
        """Refuse while an FM objective reads anything but retracted, or can't
        be read."""
        fm = getattr(self.parent, "fm", None)
        if fm is None:
            return
        try:
            state = fm.objective.state
        except Exception as e:
            raise RuntimeError(
                f"Can't read the FM objective, so the GIS needle stays out: {e}"
            ) from e
        if state is not InsertableDeviceState.RETRACTED:
            raise RuntimeError(
                f"The FM objective is {getattr(state, 'value', state)}: retract it "
                "before a GIS deposition, so the needle can't meet it."
            )

    # -- the run's parts ----------------------------------------------------------

    def _step(
        self,
        step: str,
        remaining: Optional[float] = None,
        total: Optional[float] = None,
    ) -> None:
        logger.info(f"Coating: {step}")
        self._report(
            CoatingProgress(
                status=CoatingStatus.RUNNING,
                step=step,
                remaining_time=remaining,
                total_time=total,
            )
        )

    def _end(self, status: CoatingStatus) -> CoatingStatus:
        self._report(CoatingProgress(status=status))
        return status

    def _stopped(
        self, stop_event: Optional[Union[threading.Event, AnyStopEvent]]
    ) -> bool:
        if self._stop_requested.is_set():
            return True
        return stop_event is not None and stop_event.is_set()

    def _hold_open(
        self,
        seconds: float,
        stop_event: Optional[Union[threading.Event, AnyStopEvent]],
    ) -> CoatingStatus:
        """Wait *seconds* with the valve open, reporting as it goes. CANCELLED when
        stopped or when a Safety Halt is set."""
        remaining = seconds
        while remaining > 0:
            if self._stopped(stop_event):
                logger.info("Deposition stopped with the valve open.")
                return CoatingStatus.CANCELLED
            if self.safety_halt.reason is not None:
                logger.warning("Safety Halt with the GIS valve open: closing it.")
                return CoatingStatus.CANCELLED
            step = min(self.poll_interval, remaining)
            self._wait(step)
            remaining -= step
            self._step("Depositing", max(0.0, remaining), seconds)
        return CoatingStatus.FINISHED

    def _purge(self, gis: GasInjector, seconds: float) -> None:
        """Warm the gas, then purge for *seconds* with the needle out; the device
        refuses with it in and closes the valve however the wait ends."""
        self._step("Warming the gas")
        gis.heater_on()
        self._step("Purging the line", seconds, seconds)
        gis.purge(seconds)

    def _close_and_retract(self, gis: GasInjector) -> None:
        self._step("Closing the valve")
        gis.close()
        self._step("Retracting the needle")
        gis.retract()

    def _put_back(self, gis: GasInjector, start: Optional[FibsemStagePosition]) -> None:
        """After a run that didn't finish cleanly: close the valve, retract the
        needle and move the stage back, each tried whatever the others do. A failure
        here is logged, never raised over the error that ended the run."""
        for what, done, undo in (
            ("close the valve", lambda: not gis.opened.get_value(), gis.close),
            (
                "retract the needle",
                lambda: gis.state.get_value() is InsertableDeviceState.RETRACTED,
                gis.retract,
            ),
        ):
            try:
                if not done():
                    undo()
            except Exception:
                logger.exception(f"After the deposition, failed to {what}")
        if start is not None:
            try:
                self._move_to(start)
            except Exception:
                logger.exception("After the deposition, failed to move the stage back")

    def _move_to(self, position: FibsemStagePosition) -> None:
        """The safe move, with the FM objective out first: it must not be over the
        sample while the stage moves. One already out is left alone."""
        fm = getattr(self.parent, "fm", None)
        if fm is not None and not _objective_out(fm.objective):
            fm.objective.retract()
        self.parent.stage_movement.safe_absolute_stage_movement(position)

    def _wait(self, seconds: float) -> None:
        """Wait while the valve is open."""
        time.sleep(seconds)


def _objective_out(objective: Any) -> bool:
    """Whether the FM objective reads retracted. One that can't be read isn't, so
    it is retracted before the stage moves."""
    try:
        return objective.state is InsertableDeviceState.RETRACTED
    except Exception:  # noqa: BLE001 - unread is treated as in
        return False


def _at(here: FibsemStagePosition, there: FibsemStagePosition) -> bool:
    """Whether *here* is at *there*: x, y and z within ``AT_POSITION_TOLERANCE``,
    rotation and tilt within ``AT_POSITION_ANGLE_TOLERANCE``. An axis *there* has
    no value for isn't compared; one *here* can't read is not at it."""
    linear = [a for a in ("x", "y", "z") if getattr(there, a) is not None]
    angular = [a for a in ("r", "t") if getattr(there, a) is not None]
    return here.is_close2(there, tol=AT_POSITION_TOLERANCE, axes=linear) and (
        not angular
        or here.is_close2(there, tol=AT_POSITION_ANGLE_TOLERANCE, axes=angular)
    )


def bind_coating(
    microscope: Any,
    service: Type[_C] = Coating,
    position: Optional[FibsemStagePosition] = None,
) -> Optional[_C]:
    """Build a microscope's coating service over its gas injector and sputter
    coater, or None when it has neither. *position* is where a
    deposition moves the stage to; None deposits where the stage is."""
    roles: Dict[str, Any] = {}
    for device in microscope.devices.values():
        for role, interface in (
            ("gis", GasInjector),
            ("sputter_coater", SputterCoater),
        ):
            if isinstance(device, interface) and role not in roles:
                roles[role] = device
    if not roles:
        return None
    coating = service(parent=microscope, position=position)
    coating.fill_roles(**roles)
    coating.connect()
    return coating
