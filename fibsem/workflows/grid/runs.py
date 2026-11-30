"""A grid run, for every app that has grids: what the runner checks before one
starts, and the manager it runs on (see ``fibsem.workflows.runner``)."""

from __future__ import annotations

from typing import Any, List, Tuple, Union

from fibsem.workflows.grid.coating import (
    missing_deposition_positions,
    no_deposition_position_message,
)
from fibsem.workflows.grid.manager import GridTaskManager, plan_grid_run
from fibsem.workflows.runner import (
    QueueEdit,
    RunRequest,
    RunRules,
    RunStart,
    not_edited,
    refused,
)

# What a grid request may carry beyond its tasks and grids.
# ``lamellae_at_end`` starts the lamella workflow when the grid run completes,
# over the lamellae on its grids that are on the stage then.
GRID_OPTIONS = ("inventory_first", "unload_at_end", "report_at_end", "lamellae_at_end")


def check_grid_run(experiment: Any, microscope: Any, request: RunRequest) -> RunStart:
    """The grid tasks and grids named, or why not.

    ``inventory_first`` is "Screen all grids": the run inventories and runs
    over every present grid, so it names none. Otherwise no grids named means
    every grid the experiment records.
    """
    unknown_options = [o for o in request.options if o not in GRID_OPTIONS]
    if unknown_options:
        return refused(f"unknown options: {unknown_options!r}")
    if request.option("lamellae_at_end") and request.option("unload_at_end"):
        return refused(
            "the lamella workflow cannot start after the grid run if its last "
            "grid is unloaded; choose one"
        )
    task_names = list(request.task_names)
    known_tasks = list(experiment.grid_protocol.ordered_task_names)
    unknown = [t for t in task_names if t not in known_tasks]
    if not task_names or unknown:
        return refused(
            f"unknown grid tasks: {unknown!r}" if unknown else "no tasks",
            "not_found" if unknown else "invalid",
            task_names=known_tasks,
        )
    known_grids = [g.name for g in experiment.grids]
    screen_all = request.option("inventory_first")
    names = request.names
    if screen_all:
        if names is not None:
            return refused(
                "screen_all runs over every present grid; do not name grids with it"
            )
    elif names is None:
        names = tuple(known_grids)
    else:
        missing = [n for n in names if n not in known_grids]
        if missing:
            return refused(
                f"unknown grids: {missing!r}", "not_found", grid_names=known_grids
            )
    if not screen_all and not names:
        return refused("no grids", grid_names=known_grids)
    unregistered = missing_deposition_positions(
        experiment, microscope, task_names, None if screen_all else names
    )
    if unregistered:
        return refused(
            " ".join(no_deposition_position_message(s) for s in unregistered)
        )
    details: dict = {"screen_all": screen_all}
    if not screen_all:
        details["plan"] = [
            {"grid": grid, "step": step}
            for grid, step in plan_grid_run(task_names, list(names))
        ]
    return RunStart(
        started=True,
        details=details,
        request=RunRequest(
            kind=request.kind,
            task_names=tuple(task_names),
            names=names,
            options=dict(request.options),
        ),
    )


def plan_grid_addition(
    queue: Any, request: RunRequest, run_next: bool
) -> Union[List[Tuple[str, str]], QueueEdit]:
    """Each grid's load, then its tasks, less what is already waiting, at the
    end of the queue whatever ``run_next`` says: run next would put an
    exchange in front of the grid that is loaded, then exchange back."""
    pending = {(i.item_name, i.task_name) for i in queue.pending}
    pairs = [
        p
        for p in plan_grid_run(list(request.task_names), list(request.names))
        if p not in pending
    ]
    if not pairs:
        return not_edited("Everything named is already queued.", "already_queued")
    return pairs


def make_grid_manager(
    microscope: Any,
    experiment: Any,
    request: RunRequest,
    hook_manager: Any = None,
    responder: Any = None,
    deciders: Any = None,
    images: Any = None,
) -> GridTaskManager:
    return GridTaskManager(
        microscope=microscope,
        experiment=experiment,
        hook_manager=hook_manager,
        responder=responder,
        deciders=deciders,
        images=images,
        unload_at_end=request.option("unload_at_end"),
        report_at_end=request.option("report_at_end"),
        inventory_first=request.option("inventory_first"),
    )


GRID_RUNS = RunRules(
    check=check_grid_run,
    make_manager=make_grid_manager,
    plan_addition=plan_grid_addition,
)
