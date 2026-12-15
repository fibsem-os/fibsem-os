"""The coating tools. Their actions are said by the coating service's commands (`fibsem.services.coating`)."""

from typing import List, Tuple

from fibsem.api.catalog.spec import ToolSpec, arg, kwargs_body

TOOLS: Tuple[ToolSpec, ...] = (
    ToolSpec(
        name="coating_deposit",
        irreversible=True,
        description=(
            "Deposit with the GIS on a grid, as the Sample tab's Deposit does: move "
            "the stage to the deposition position (service_get_parameter coating "
            "deposition_position, the instrument's own; with none, the GIS "
            "position saved for grid's holder slot, or for the slot the stage is "
            "over when grid is left out; refused where there is none), insert "
            "the needle, warm the gas, open the valve for seconds, close it, "
            "retract and move the stage back. The valve, needle and stage are put "
            "back however it ends. It refuses with the FM objective in, and on a "
            "stage that can be linked but is not: linking is the operator's, so "
            "ask them to focus the SEM at the grid centre and link the stage. "
            "The GIS's "
            "own commands are not the agent's. A long command: it answers with its "
            "run at once; service_wait_for_run coating says how it ended; "
            "service_call_command coating stop, with a reason, closes the valve "
            "early."
        ),
        method="POST",
        path="/microscope/services/coating/commands/deposit",
        result_key="run",
        level="drive",
        hardware=True,
        params={
            "seconds": arg("how long the valve stays open, seconds", float),
            "grid": "the grid's name; left out, the grid the stage is over",
            "purge_seconds": arg(
                "seconds to purge the line with the needle out before inserting; "
                "left out, no purge",
                float,
            ),
        },
        optional=("grid", "purge_seconds"),
        call=lambda a: (
            {},
            kwargs_body(
                seconds=float(a["seconds"]),
                grid=a.get("grid") or None,
                purge_seconds=float(a.get("purge_seconds") or 0.0),
            ),
        ),
    ),
    ToolSpec(
        name="coating_sputter",
        irreversible=True,
        description=(
            "Sputter coat, as the Sample tab's Sputter does, for seconds (whole "
            "seconds on a Thermo coater) at current (amperes, one of the "
            "sputter_coater's current choices; left out, as it is). On an Arctis "
            "the coater moves the stage to it and back itself. grids, the coater's "
            "1-based grid numbers, only where it coats each grid itself "
            "(device_describe sputter_coater: coats_grids). The coater's own commands "
            "are not the agent's. A long command that can't be stopped: it answers "
            "with its run at once; service_wait_for_run coating says how it ended."
        ),
        method="POST",
        path="/microscope/services/coating/commands/sputter",
        result_key="run",
        level="drive",
        hardware=True,
        params={
            "seconds": arg("how long to sputter, seconds", float),
            "current": arg("sputter current in amperes", float),
            "grids": arg(
                "the grid numbers to coat, where the coater takes them", List[int]
            ),
        },
        optional=("current", "grids"),
        call=lambda a: (
            {},
            kwargs_body(
                seconds=float(a["seconds"]),
                current=None if a.get("current") is None else float(a["current"]),
                grids=a.get("grids"),
            ),
        ),
    ),
)
