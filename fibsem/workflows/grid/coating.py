"""The GIS Deposition and Sputter Coating grid tasks: thin wrappers over the coating service.

Each runs on one grid, like every grid task, and is turned on per protocol.
The procedures are the service's (`fibsem.services.coating.Coating`):

* **GIS Deposition** deposits for ``seconds``. Where the instrument has a fixed
  deposition position (an Arctis) the service moves there and back itself;
  elsewhere the task moves to the deposition position registered for the grid's
  holder slot (`GridSlot.named_positions`, ``gis_deposition``), and refuses a slot without one.
  A grid run with the task refuses to start for such a grid
  (`missing_deposition_positions`). The service checks the stage reached it
  before the needle goes in.
* **Sputter Coating** sputters for ``seconds``. A coater that moves the stage to
  each grid itself is given this grid's number (`SputterCoater.grid_number`); a
  coater that coats whatever is under it is used after moving to the grid. The
  coater's run is one call to the instrument that nothing can interrupt, so Stop
  and a Safety Halt are checked just before it starts; once it starts, the coat
  runs its full time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, List, Sequence, Type

from fibsem import timing
from fibsem.devices.core import RoleUnfilled
from fibsem.services.coating import CoatingStatus
from fibsem.structures.params import Display, RangeLimit, param
from fibsem.structures.settings import GIS_DEPOSITION_POSITION
from fibsem.structures.system import BEAM_ORIENTATIONS
from fibsem.workflows.grid.base import GridTask, GridTaskConfig

if TYPE_CHECKING:
    from fibsem.services.coating import Coating


@dataclass
class GisDepositionGridTaskConfig(GridTaskConfig):
    """Deposit a protective layer on the grid with the GIS. Focus the SEM and
    link Z first, so the needle inserts at the right height."""

    task_type: ClassVar[str] = "GIS_DEPOSITION_GRID"
    display_name: ClassVar[str] = "GIS Deposition"

    seconds: float = param(
        30.0,
        unit="s",
        limits=RangeLimit(1.0, 600.0),
        doc="How long the valve is open.",
        display=Display("Time", step=1.0, decimals=0),
    )

    @property
    def estimated_duration(self) -> float:
        return timing.stage_move_cost(2) + self.seconds


def no_deposition_position_message(slot_name: str) -> str:
    return (
        f"No GIS deposition position is registered for {slot_name}. Capture one "
        "in the sample holder calibration (the pencil in the Sample Holder panel "
        "on the Microscope tab) first."
    )


def needs_registered_position(microscope: Any) -> bool:
    """Whether GIS Deposition on this instrument needs a position per slot: it
    has a GIS and no fixed deposition position of its own."""
    coating = getattr(microscope, "coating", None)
    if coating is None:
        return False
    try:
        _ = coating.gis
    except RoleUnfilled:
        return False
    return not coating.available_deposition_position()


def missing_deposition_positions(
    experiment: Any, microscope: Any, task_names: Sequence[str], grid_names: Any
) -> List[str]:
    """The holder slots of the named grids (every occupied slot when None) that a
    GIS Deposition among the tasks would refuse: no registered position. A grid
    not in a holder slot yet is the task's to refuse once loaded."""
    configs = experiment.grid_protocol.task_config
    if not any(
        isinstance(configs.get(name), GisDepositionGridTaskConfig)
        for name in task_names
    ):
        return []
    if not needs_registered_position(microscope):
        return []
    holder = getattr(getattr(microscope, "sample_handling", None), "holder", None)
    if holder is None:
        return []
    if grid_names is None:
        slots = holder.occupied_slots
    else:
        slots = [holder.find_slot_by_grid_name(name) for name in grid_names]
    return [
        slot.name
        for slot in slots
        if slot is not None and slot.named_position(GIS_DEPOSITION_POSITION) is None
    ]


@dataclass
class SputterCoatingGridTaskConfig(GridTaskConfig):
    """Sputter a conductive layer on the grid."""

    task_type: ClassVar[str] = "SPUTTER_COATING_GRID"
    display_name: ClassVar[str] = "Sputter Coating"

    seconds: float = param(
        120.0,
        unit="s",
        limits=RangeLimit(1.0, 1200.0),
        doc="How long the coater runs on this grid.",
        display=Display("Time", step=1.0, decimals=0),
    )
    current: float = param(
        0.0,
        unit="A",
        limits=RangeLimit(0.0, 1e-3),
        doc="The sputter current; 0 leaves the coater's own.",
        display=Display("Current", scale=1e9, unit="nA", advanced=True),
    )
    orientation: str = param(
        "SEM",
        choices=BEAM_ORIENTATIONS,
        doc="Where the coater coats what is under it: the stage orientation the "
        "grid is moved to before sputtering.",
        display=Display("Orientation", advanced=True),
    )

    @property
    def estimated_duration(self) -> float:
        return timing.stage_move_cost(2) + self.seconds


class _CoatGridTask(GridTask):
    def coating(self) -> "Coating":
        coating = getattr(self.microscope, "coating", None)
        if coating is None:
            raise RuntimeError("This instrument has no coating service.")
        return coating

    def device(self, role: str, what: str):
        try:
            return getattr(self.coating(), role)
        except RoleUnfilled:
            raise RuntimeError(f"This instrument has no {what}.") from None

    def move_to_deposition_position(self) -> None:
        slot = self.slot
        if slot is None:
            raise RuntimeError(
                f"Grid '{self.grid.name}' is not in a holder slot. Load it first."
            )
        if slot.named_position(GIS_DEPOSITION_POSITION) is None:
            raise RuntimeError(no_deposition_position_message(slot.name))
        self.log_status_message(
            "MOVE_TO_DEPOSITION", f"Moving to {slot.name}'s GIS deposition position"
        )
        self.microscope.stage_movement.safe_absolute_stage_movement(
            slot.named_position(GIS_DEPOSITION_POSITION)
        )
        self._check_for_abort()

    def move_to_grid(self, orientation: str) -> None:
        self.log_status_message("MOVE_TO_GRID", f"Moving to {self.grid.name}")
        self.microscope.stage_movement.safe_absolute_stage_movement(
            self.grid_centre(orientation)
        )
        self._check_for_abort()

    def ended(self, status: CoatingStatus, what: str) -> None:
        if status is CoatingStatus.CANCELLED:
            raise InterruptedError(f"The {what} was stopped.")
        self._check_for_abort()
        self.log_status_message("FINISHED", f"{what.capitalize()} done")


class GisDepositionGridTask(_CoatGridTask):
    config_cls: ClassVar[Type[GridTaskConfig]] = GisDepositionGridTaskConfig
    config: GisDepositionGridTaskConfig

    def _run(self) -> None:
        coating = self.coating()
        self.device("gis", "GIS")
        if not coating.available_deposition_position():
            self.move_to_deposition_position()
        self.log_status_message(
            "DEPOSIT", f"Depositing on {self.grid.name} for {self.config.seconds:g} s"
        )
        status = coating.deposit(self.config.seconds, stop_event=self._stop_event)
        self.ended(status, "GIS deposition")


class SputterCoatingGridTask(_CoatGridTask):
    config_cls: ClassVar[Type[GridTaskConfig]] = SputterCoatingGridTaskConfig
    config: SputterCoatingGridTaskConfig

    def _run(self) -> None:
        coating = self.coating()
        coater = self.device("sputter_coater", "sputter coater")
        grids = None
        if coater.coats_grids:
            slot = self.slot
            if slot is None:
                raise RuntimeError(
                    f"Grid '{self.grid.name}' is not in a holder slot. Load it first."
                )
            grids = [coater.grid_number(slot.index)]
        else:
            self.move_to_grid(self.config.orientation)
        # The coater's run is one call to the instrument that can't be
        # interrupted, so a Stop is checked last thing before it starts (a
        # Safety Halt refuses the run itself).
        self._check_for_abort()
        self.log_status_message(
            "SPUTTER",
            f"Sputtering {self.grid.name} for {self.config.seconds:g} s "
            "(a coat can't be stopped once it starts)",
        )
        status = coating.sputter(
            self.config.seconds, current=self.config.current or None, grids=grids
        )
        self.ended(status, "sputter coat")
