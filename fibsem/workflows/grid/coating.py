"""The GIS Deposition and Sputter Coating grid tasks: thin wrappers over the coating service.

Each runs on one grid, like every grid task, and is turned on per protocol.
The procedures are the service's (`fibsem.services.coating.Coating`):

* **GIS Deposition** deposits for ``seconds``. Where the instrument has a fixed
  deposition position (an Arctis) the service moves there and back itself;
  elsewhere the task first moves to the grid, and the deposition runs there.
* **Sputter Coating** sputters for ``seconds``. A coater that moves the stage to
  each grid itself is given this grid's number on the shuttle; a coater that
  coats whatever is under it is used after moving to the grid.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Type

from fibsem import timing
from fibsem.devices.core import RoleUnfilled
from fibsem.services.coating import CoatingStatus
from fibsem.structures.params import Display, RangeLimit, param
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
    orientation: str = param(
        "SEM",
        choices=BEAM_ORIENTATIONS,
        doc="Where the instrument has no fixed deposition position: the stage "
        "orientation the grid is moved to before depositing.",
        display=Display("Orientation", advanced=True),
    )

    @property
    def estimated_duration(self) -> float:
        return timing.stage_move_cost(2) + self.seconds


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

    def move_to_grid(self, orientation: str) -> None:
        self.log_status_message("MOVE_TO_GRID", f"Moving to {self.grid.name}")
        self.microscope.safe_absolute_stage_movement(self.grid_centre(orientation))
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
            self.move_to_grid(self.config.orientation)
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
            grids = [slot.index + 1]  # the coater numbers the shuttle's grids from 1
        else:
            self.move_to_grid(self.config.orientation)
        self.log_status_message(
            "SPUTTER", f"Sputtering {self.grid.name} for {self.config.seconds:g} s"
        )
        status = coating.sputter(
            self.config.seconds, current=self.config.current or None, grids=grids
        )
        self.ended(status, "sputter coat")
