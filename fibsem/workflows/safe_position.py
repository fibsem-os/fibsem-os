"""Where a run leaves the stage: the grid under it in the SEM orientation, when the
run's options ask for it (`WorkflowOptions.return_to_safe_position`).

Asked by `BaseTaskManager.execute` as a run ends, before the beams go off, while
the run still holds the microscope. It moves only after a run that completed or was
stopped: after a failed task or an error the stage stays where it is, for a person
to look at before it moves again. It never raises, so the beams still go off.
"""

from __future__ import annotations

import logging
from typing import Any

from fibsem.structures.system import InsertableDeviceState

logger = logging.getLogger(__name__)

SAFE_ORIENTATION = "SEM"


def wants_safe_position(experiment: Any) -> bool:
    """Whether the experiment's run options ask for the safe position."""
    options = getattr(getattr(experiment, "task_protocol", None), "options", None)
    return bool(getattr(options, "return_to_safe_position", False))


def return_to_safe_position(microscope: Any, failed: bool) -> None:
    """Retract the objective and move to the grid under the stage in the SEM
    orientation; or log why the stage was left where it is."""
    if failed:
        logger.warning(
            "The run had a failure, so the stage is left where it is rather than "
            "returned to the safe position."
        )
        return
    handling = getattr(microscope, "sample_handling", None)
    try:
        position = microscope.stage.position.get_value()
        slot = handling.slot_at_position(position) if handling is not None else None
        if slot is None:
            logger.warning(
                "No grid is known under the stage, so it is left where it is rather "
                "than returned to the safe position."
            )
            return
        fm = getattr(microscope, "fm", None)
        objective = getattr(fm, "objective", None)
        if objective is not None and objective.state is InsertableDeviceState.INSERTED:
            objective.retract()
        handling.move_to_slot(slot.name, SAFE_ORIENTATION)
        logger.info(
            f"Returned to {slot.name} in the {SAFE_ORIENTATION} orientation, the "
            f"safe position."
        )
    except Exception as e:  # noqa: BLE001 - logged; the beams still go off
        logger.error(f"Could not return to the safe position: {e}", exc_info=True)
