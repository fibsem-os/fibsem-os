"""The grid tools: the sample handling service's, and the experiment's grid records."""

from typing import Any, Dict, List, Tuple

from fibsem.api.catalog.spec import ToolSpec, arg, kwargs_body
from fibsem.api.parts import GRIDS, LAMELLAE
from fibsem.util import wording


def _grid_add(a: Dict[str, Any], ctx: wording.ActionContext) -> Dict[str, Any]:
    """Which grids the inventory read will record: those present and not yet
    in the experiment."""
    inventory = wording.result_of(
        ctx.get("/microscope/services/sample_handling/queries/get_inventory")
    )
    records = ctx.get("/app/experiment/grids")
    if not isinstance(inventory, list) or not isinstance(records, dict):
        change = "Record the inventory's grids the experiment has no record of"
        return {"what": "Grids", "change": change}
    known = {g.get("name") for g in records.get("items") or []}
    new = [
        e.get("name")
        for e in inventory
        if e.get("name")
        and e.get("state") in ("loaded", "occupied")
        and e.get("name") not in known
    ]
    if not new:
        change = "Record the inventory's grids: every one is recorded already"
    else:
        change = f"Record {wording.names_cut(new)} from the inventory"
    return {"what": "Grids", "change": change}


def _grid_rename(a: Dict[str, Any], ctx: wording.ActionContext) -> Dict[str, Any]:
    return {
        "what": f"Grid '{a.get('grid_name')}'",
        "change": f"Rename it '{a.get('name')}', on its slot and in the experiment",
    }


def _grid_set_quality(a: Dict[str, Any], ctx: wording.ActionContext) -> Dict[str, Any]:
    verdict = str(a.get("verdict", "")).upper()
    reason = a.get("reason")
    return {
        "what": f"Grid '{a.get('grid_name')}'",
        "change": "Clear its verdict"
        if verdict == "UNASSESSED"
        else f"Mark it {verdict.lower()}" + (f": {reason}" if reason else ""),
    }


def _grid_set_note(a: Dict[str, Any], ctx: wording.ActionContext) -> Dict[str, Any]:
    note = str(a.get("note") or "")
    return {
        "what": f"Grid '{a.get('grid_name')}'",
        "change": f"Note: {wording.clip(note)}" if note else "Clear its note",
    }


def _grid_set_sites(a: Dict[str, Any], ctx: wording.ActionContext) -> Dict[str, Any]:
    sites = [s for s in a.get("sites") or [] if isinstance(s, dict)]
    names = [str(s.get("name")) for s in sites]
    return {
        "what": f"Grid '{a.get('grid_name')}' sites",
        "change": f"Keep {wording.names_cut(names)}" if names else "Keep no sites",
    }


def _grid_remove(a: Dict[str, Any], ctx: wording.ActionContext) -> Dict[str, Any]:
    return {
        "what": f"Grid '{a.get('grid_name')}'",
        "change": "Stop tracking it; its files stay, its lamellae keep no grid",
    }


def _grid_assign_items(a: Dict[str, Any], ctx: wording.ActionContext) -> Dict[str, Any]:
    names = [str(n) for n in a.get("item_names") or []]
    return {
        "what": ", ".join(names) or "No lamellae",
        "change": f"Record as on grid '{a.get('grid_name')}'",
    }


# How many of a role's files grid_get lists before it gives their count.
_LISTED_FILES = 3


def _grid_files(answer: Dict[str, Any], a: Dict[str, Any]) -> Dict[str, Any]:
    """grid_get's answer: a role with more than a few files (an overview's
    tiles) as their count and its first and last file, unless files asks for
    them all."""
    if a.get("files"):
        return answer

    def cut(names: List[str]) -> Any:
        if len(names) <= _LISTED_FILES:
            return names
        return {"count": len(names), "first": names[0], "last": names[-1]}

    tasks = [
        dict(task, files={role: cut(names) for role, names in task["files"].items()})
        if isinstance(task.get("files"), dict)
        else task
        for task in answer.get("tasks") or []
    ]
    return dict(answer, tasks=tasks)


TOOLS: Tuple[ToolSpec, ...] = (
    ToolSpec(
        name="grid_list",
        returns="Grids",
        description="Every grid the experiment records: quality verdict, task status, completed tasks, linked item count, and the basename of its latest SEM/FIB/FM overview by role. Records only — not the live slot inventory (grid_get_inventory).",
        method="GET",
        path="/app/experiment/grids",
        level="watch",
        router="app",
        part=GRIDS,
    ),
    ToolSpec(
        name="grid_get",
        returns="GridDetail",
        description="One grid: its summary (description, quality, status, latest overviews and their paths) plus every task run with the files it recorded by role, and the names of the items linked to it. A role with more than 3 files (an overview's tiles) comes as their count and its first and last file; files=true lists them all.",
        method="GET",
        path="/app/experiment/grids/{grid_name}",
        level="watch",
        router="app",
        part=GRIDS,
        params={
            "grid_name": "the grid name",
            "files": arg(
                "optional: true lists every file of every run (default false)", bool
            ),
        },
        optional=("files",),
        shape=_grid_files,
    ),
    ToolSpec(
        name="grid_get_output_image",
        description="One saved overview (mosaic) of a grid, as an image you can look at: a 768 px JPEG preview of a file grid_list / grid_get lists. A preview, not the data; grid_get_markers places the items on it. A beam image comes with its metadata block (pixel size, preview_pixelsize, stage position, beam, detector). A name it neither lists nor finds in the experiment is refused with the valid ones. With cells, the overview is shown cut into named cells (its tiles; columns A, B, ..., rows 1, 2, ...), each listed in the metadata with its box and centre stage position, to crop by name with analysis_crop_image.",
        method="GET",
        path="/app/experiment/grids/{grid_name}/outputs/{filename}",
        level="watch",
        router="app",
        part=GRIDS,
        params={
            "grid_name": "the grid name",
            "filename": "an overview basename from grid_list / grid_get, or any saved image's path in the experiment",
            "cells": arg(
                "optional: true draws the overview's named cells and lists them (default false)",
                bool,
            ),
        },
        optional=("cells",),
    ),
    ToolSpec(
        name="grid_get_stage_position",
        returns="OverviewStagePosition",
        description="The stage position under a point of a grid overview (one grid_get lists, or any saved image in the experiment): the inverse of grid_get_markers, from the overview's own metadata, so it holds wherever the stage is now. Give x, y in source pixels (as the markers use), or fx, fy from 0 to 1 for a point read off a preview. Nothing moves.",
        method="GET",
        path="/app/experiment/grids/{grid_name}/outputs/{filename}/stage_position",
        level="watch",
        router="app",
        part=GRIDS,
        params={
            "grid_name": "the grid name",
            "filename": "an overview basename from grid_list / grid_get, or any saved image's path in the experiment",
            "x": arg("source-pixel x (with y)", float),
            "y": arg("source-pixel y, +y down (with x)", float),
            "fx": arg("fraction across the image, 0-1 (with fy)", float),
            "fy": arg("fraction down the image, 0-1 (with fx)", float),
        },
        optional=("x", "y", "fx", "fy"),
    ),
    ToolSpec(
        name="grid_get_markers",
        returns="GridMarkers",
        description="Where the experiment's items fall on one overview (one grid_get lists, or any saved image in the experiment), in source-image pixels with each item's status, the grid's site list (grid_set_sites) under sites with each site's state and score, plus the image's scale block (size, pixel size, field width, stage position). Computed server-side; never re-derive stage geometry. Items that cannot be placed are listed with the reason.",
        method="GET",
        path="/app/experiment/grids/{grid_name}/outputs/{filename}/markers",
        level="watch",
        router="app",
        part=GRIDS,
        params={
            "grid_name": "the grid name",
            "filename": "an overview basename from grid_list / grid_get, or any saved image's path in the experiment",
        },
    ),
    ToolSpec(
        name="grid_draw_milling",
        returns="MillingOnOverview",
        description="Items' milling patterns drawn on an overview of their grid, to check the layout from above before milling (bars, neighbours), not a placement: judge that on the FIB image (item_draw_milling). Each pattern's outline (trench, stress relief, fiducial, polishing) carried from the item's FIB frame at its pose onto the grid's latest SEM overview (or any saved image with stage metadata), cropped to the items with a grid square's margin so the bars show. Judge a fiducial or trench on a bar by eye. Answers per item its footprint's box on the sample surface (metres from the overview centre) and its nearest neighbour's edge-to-edge distance and which cuts, the nearest pair (drawn as a line), what could not be placed, and caveats on the projection. Saved as drawn/<image>-milling.png beside the overview (replaced when drawn again): cite it as evidence. Items on another grid than the overview's are refused. Nothing moves.",
        method="POST",
        path="/app/experiment/images/milling",
        level="watch",
        router="app",
        part=LAMELLAE,
        params={
            "item_names": arg(
                "the items to draw (default: every item on grid_name)", List[str]
            ),
            "grid_name": "the grid whose items and latest SEM overview to use (default: the items' grid)",
            "path": "optional: an overview or other saved image inside the experiment to draw on",
            "task_names": arg(
                "optional: the milling tasks to draw (default: every milling task)",
                List[str],
            ),
            "box": arg(
                "optional: draw this region instead, [x, y, width, height] in the image's pixels",
                List[float],
            ),
        },
        optional=("item_names", "grid_name", "path", "task_names", "box"),
    ),
    ToolSpec(
        name="grid_add",
        returns="GridEdit",
        description=(
            "Record every grid in the inventory that the experiment has no record "
            "of, as the Grids tab's inventory read does: the loader's last scan "
            "(grid_run_inventory scans again); nothing moves. Answers the names "
            "added and every grid the experiment now records."
        ),
        method="POST",
        path="/app/experiment/grids",
        level="drive",
        router="app",
        part=GRIDS,
        line=_grid_add,
    ),
    ToolSpec(
        name="grid_rename",
        returns="GridEdit",
        description=(
            "Rename a grid as the Grids tab's Rename does: the slot that holds it "
            "first (the loader's slot description, or the holder's record), then "
            "the experiment's record, with its history and lamellae. Refused for "
            "a grid that has run (its folder and images carry the name), a name "
            "another grid has, and while a run is on it or one of its lamellae "
            "or has it queued."
        ),
        method="POST",
        path="/app/experiment/grids/{grid_name}/rename",
        level="drive",
        router="app",
        part=GRIDS,
        params={
            "grid_name": "the grid's name now, from grid_list or grid_get_inventory",
            "name": "its new name",
        },
        line=_grid_rename,
    ),
    ToolSpec(
        name="grid_set_quality",
        returns="GridEdit",
        description="Judge a grid, as its card's quality menu does: GOOD, REWORK or FAILED with a reason the operator reads, or UNASSESSED to clear it. Signed as the agent's; saved.",
        method="POST",
        path="/app/experiment/grids/{grid_name}/quality",
        level="drive",
        router="app",
        part=GRIDS,
        params={
            "grid_name": "the grid name, from grid_list",
            "verdict": "GOOD, REWORK, FAILED, or UNASSESSED to clear",
            "reason": arg("why, for the operator", default=""),
        },
        optional=("reason",),
        line=_grid_set_quality,
    ),
    ToolSpec(
        name="grid_set_note",
        returns="GridEdit",
        description="Keep a note on a grid's record, as the Grids tab's Note does; an empty note clears it. Apart from the verdict, so judging the grid again keeps it. Saved, and a note (not a clearing) goes on the record as your note on the grid.",
        method="POST",
        path="/app/experiment/grids/{grid_name}/note",
        level="drive",
        router="app",
        part=GRIDS,
        params={
            "grid_name": "the grid name, from grid_list",
            "note": "the note, at most 4000 characters ('' clears it)",
        },
        line=_grid_set_note,
    ),
    ToolSpec(
        name="grid_set_sites",
        run_record=True,
        returns="GridSites",
        description=(
            "Keep candidate sites on a grid's site list (sites.yaml in its folder), "
            "the one list of every site considered, kept or dropped and why. By "
            "name: a new name adds a site (state waiting), a known one updates only "
            "the fields you give (null clears one; status and metadata key by key); "
            "nothing is deleted, so a site no longer wanted is state dropped with "
            "a reason. Fields, all but name optional: name; stage_position {x, y, "
            "z, r, t}; status {state (waiting, visited, kept, dropped), actor "
            "(default agent), score (0-1, ranks the list), reason (words, or a "
            "code such as on_grid_bar)}; item_name (the lamella made from it); "
            "metadata (your own fields, kept as given: your skill says which, "
            "e.g. grade, square, overview, pixel). Answers the names added and "
            "updated and the counts by state. grid_get_sites reads it back; "
            "grid_get_markers places it."
        ),
        method="POST",
        path="/app/experiment/grids/{grid_name}/sites",
        level="watch",  # a working record, like the plan: it moves nothing
        router="app",
        part=GRIDS,
        params={
            "grid_name": "the grid name, from grid_list",
            "sites": arg("the sites to add or update, each with a name", list),
        },
        line=_grid_set_sites,
    ),
    ToolSpec(
        name="grid_get_sites",
        returns="GridSites",
        description=(
            "A grid's site list (grid_set_sites): sites with a score best first, "
            "then the rest in the order added. Filter by state, e.g. 'waiting' "
            "for the best site left to visit. Always answers the counts of the "
            "whole list by state."
        ),
        method="GET",
        path="/app/experiment/grids/{grid_name}/sites",
        level="watch",
        router="app",
        part=GRIDS,
        params={
            "grid_name": "the grid name, from grid_list",
            "state": "optional: states to keep, comma-separated (waiting, visited, kept, dropped)",
        },
        optional=("state",),
    ),
    ToolSpec(
        name="grid_remove",
        returns="GridEdit",
        description="Stop tracking a grid, as the Grids tab's Remove does: its files stay on disk, and its lamellae stay with no grid (answered as items_without_grid). Refused while a run is on it or one of its lamellae.",
        method="DELETE",
        path="/app/experiment/grids/{grid_name}",
        level="drive",
        router="app",
        part=GRIDS,
        params={"grid_name": "the grid name, from grid_list"},
        line=_grid_remove,
    ),
    ToolSpec(
        name="grid_assign_items",
        returns="GridEdit",
        description="Record lamellae as on a grid, as a lamella row's Assign to Grid does: for lamellae marked before the grid had a record (no grid, or the wrong one). The grid must already have a record (grid_add makes them from the inventory); nothing moves. Answers the lamellae that changed grid (assigned). Refused for a lamella the run is on, or one on a grid the run is on.",
        method="POST",
        path="/app/experiment/grids/{grid_name}/items",
        level="drive",
        router="app",
        part=GRIDS,
        params={
            "grid_name": "the grid name, from grid_list",
            "item_names": arg("the lamellae to put on it, by name", list),
        },
        line=_grid_assign_items,
    ),
    # The grids on the hardware: the sample handling service, which loads them
    # onto the stage and names them where the loader keeps names.
    ToolSpec(
        name="grid_get_inventory",
        description=(
            "The grids on the hardware now: every slot of the autoloader's "
            "magazine (or of the holder, without one), the grid in it by name and "
            "its state: loaded (on the stage, ready to use), occupied (in the "
            "magazine), empty, or unknown (not scanned since the magazine was "
            "docked). The loader's last scan, read at once; grid_run_inventory "
            "scans again. Not the experiment's records (grid_list)."
        ),
        method="POST",
        path="/microscope/services/sample_handling/queries/get_inventory",
        result_key="inventory",
        level="watch",
        call=lambda a: ({}, kwargs_body()),
    ),
    ToolSpec(
        name="grid_get_current",
        description=(
            "Where the stage is among the holder's slots: the slot it is at and "
            "the grid loaded there, each null when it is at none. Moves nothing."
        ),
        method="POST",
        path="/microscope/services/sample_handling/queries/current",
        result_key="current",
        level="watch",
        call=lambda a: ({}, kwargs_body()),
    ),
    ToolSpec(
        name="grid_set_current",
        description=(
            "Say which grid is on the stage, by name, without a load cycle: for "
            "a grid the loader's record lost, as after an application restart "
            "(grid_get_inventory shows no grid loaded, or one called "
            "Grid-on-stage), so workflow_plan and workflow_start accept its "
            "lamellae. Only on the operator's word for which grid it is: ask "
            "them, never guess it. slot_name is the magazine slot it came from, "
            "if they know it (a default name Grid-NN goes home to Slot-NN when "
            "that slot reads empty). Refused when the loader reads that grid in "
            "the magazine, when slot_name holds another grid, and when the "
            "loader reports nothing on the stage. Nothing moves; with no "
            "autoloader it is refused (grid_rename names a holder slot's grid)."
        ),
        method="POST",
        path="/microscope/services/sample_handling/commands/set_current",
        result_key="current",
        level="drive",
        hardware=True,
        params={
            "grid_name": "the grid's name, as the experiment records it (grid_list)",
            "slot_name": arg(
                "the magazine slot it came from, e.g. Slot-03, if known", default=""
            ),
        },
        optional=("slot_name",),
        call=lambda a: (
            {},
            kwargs_body(
                grid_name=str(a["grid_name"]), slot_name=str(a.get("slot_name") or "")
            ),
        ),
    ),
    ToolSpec(
        name="grid_get_holder_slots",
        description=(
            "The holder's slots in order: each one's stage position (null until "
            "it is calibrated), its calibration and the grid loaded in it. "
            "grid_move_to_slot goes to one."
        ),
        method="POST",
        path="/microscope/services/sample_handling/queries/holder_slots",
        result_key="slots",
        level="watch",
        call=lambda a: ({}, kwargs_body()),
    ),
    ToolSpec(
        name="grid_run_inventory",
        description=(
            "Scan the magazine slot by slot and answer the inventory, as "
            "grid_get_inventory gives it. With an autoloader it takes minutes "
            "and needs the magazine shut; on a fixed holder it is the same "
            "instant read. A long command: it answers with its run at once; "
            "service_wait_for_run sample_handling gives the inventory."
        ),
        method="POST",
        path="/microscope/services/sample_handling/commands/run_inventory",
        result_key="run",
        level="drive",
        hardware=True,
        call=lambda a: ({}, kwargs_body()),
    ),
    ToolSpec(
        name="grid_load",
        description=(
            "Bring a grid onto the stage, by its name in grid_get_inventory. With "
            "an autoloader it is an exchange: the grid on the stage goes back to "
            "the magazine first, then this one is loaded, minutes in all. Already "
            "loaded, or on a fixed holder (every grid already sits in a slot), "
            "nothing moves. It does not move the stage: grid_move_to follows it. "
            "A grid not in the inventory is refused (409). A long command: it "
            "answers with its run at once; service_wait_for_run sample_handling "
            "gives the slot it is in."
        ),
        method="POST",
        path="/microscope/services/sample_handling/commands/ensure_loaded",
        result_key="run",
        level="drive",
        hardware=True,
        params={"grid_name": "the grid's name, from grid_get_inventory"},
        call=lambda a: ({}, kwargs_body(grid_name=str(a["grid_name"]))),
    ),
    ToolSpec(
        name="grid_unload",
        description=(
            "Return the grid on the stage to the magazine. Nothing to do on a "
            "fixed holder. A long command: it answers with its run at once; "
            "service_wait_for_run sample_handling says how it ended."
        ),
        method="POST",
        path="/microscope/services/sample_handling/commands/unload",
        result_key="run",
        level="drive",
        hardware=True,
        call=lambda a: ({}, kwargs_body()),
    ),
    ToolSpec(
        name="grid_move_to",
        description=(
            "Move the stage to the holder slot that holds a grid, by name: the "
            "slot's calibrated position, rotation and tilt included. The grid "
            "must be on the stage (grid_load first, with an autoloader); a slot "
            "not calibrated is refused."
        ),
        method="POST",
        path="/microscope/services/sample_handling/commands/move_to_grid",
        result_key="position",
        level="drive",
        hardware=True,
        params={"grid_name": "the grid's name"},
        call=lambda a: ({}, kwargs_body(grid_name=str(a["grid_name"]))),
    ),
    ToolSpec(
        name="grid_move_to_slot",
        description=(
            "Move the stage to a holder slot, by name from grid_get_holder_slots: "
            "its calibrated position, rotation and tilt included. orientation "
            "and device carry the slot across first, as the grid canvas draws it: "
            "orientation FIB puts the slot centre under the beams in the FIB pose, "
            "device FM puts it under the FM (travelling, objective out on the "
            "way, where the FM is beside the FIB-SEM). A slot not calibrated is "
            "refused."
        ),
        method="POST",
        path="/microscope/services/sample_handling/commands/move_to_slot",
        result_key="position",
        level="drive",
        hardware=True,
        params={
            "slot_name": "the holder slot's name",
            "orientation": "the pose to arrive in (SEM, FIB, MILLING); left out, "
            "as calibrated, or the device's own when device is given",
            "device": "the device to arrive at (FIBSEM or FM, as "
            "stage_get_geometry names them); left out, the beams",
        },
        optional=("orientation", "device"),
        call=lambda a: (
            {},
            kwargs_body(
                slot_name=str(a["slot_name"]),
                orientation=(
                    str(a["orientation"]).upper() if a.get("orientation") else None
                ),
                device=str(a["device"]) if a.get("device") else None,
            ),
        ),
    ),
)
