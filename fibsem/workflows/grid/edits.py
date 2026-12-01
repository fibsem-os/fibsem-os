"""Edits to a grid's record that the Grids tab and the App Server both make:
a note, the lamellae on it and a removal, each saved. Renaming is :mod:`fibsem.workflows.grid.naming`'s;
a verdict is saved by ``Experiment.save_verdict``."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

__all__ = ["assign_items_to_grid", "keep_grid_note", "remove_grid_record"]


def keep_grid_note(
    experiment, grid, note: str, evidence: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Keep *note* on *grid*'s record, apart from its verdict; an empty note
    clears it. Saved. The note record for the session's record, or None for
    a clearing; the caller records it, as whoever wrote it."""
    kept = grid.set_note(note, **({"evidence": evidence} if evidence else {}))
    experiment.save()
    return kept


def remove_grid_record(experiment, grid) -> List[str]:
    """Stop tracking *grid*: its files stay, and its items stay with no
    grid. Saved. The names of the items it leaves without one."""
    orphaned = [item.name for item in experiment.items_on_grid(grid)]
    experiment.remove_grid(grid.name)
    experiment.save()
    return orphaned


def assign_items_to_grid(experiment, grid, items) -> List[str]:
    """Record *items* as on *grid*, the grid record every grid view and a
    run's on-the-stage check read. Saved. The names of those that were not on
    it before."""
    moved = [p.name for p in items if p.grid_id != grid.id]
    for item in items:
        item.grid_id = grid.id
    experiment.save()
    return moved
