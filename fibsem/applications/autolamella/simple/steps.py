"""Where each lamella is in a simple run, read from its record, and how each
step shows it: a chip's word and tone and one line under it.

Which lamellae the person approved or left out at Site Setup is kept beside
the experiment in ``simple-mode.json``, since the lamella record has no place
for it: an approval says "mill this one", a skip "leave it out".
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from typing import AbstractSet, Any, Dict, List, Optional, Sequence, Set, Tuple

from fibsem.applications.autolamella.simple.settings import (
    MILL,
    PLACE,
    POLISH,
    phase_of_tasks,
)
from fibsem.workflows.status import TaskStatus

logger = logging.getLogger(__name__)

APPROVALS_FILE = "simple-mode.json"

# What a lamella reads as, in run order.
NEW, PLACED, MILLED, DONE, FAILED = "new", "placed", "milled", "done", "failed"
_ORDER = (NEW, PLACED, MILLED, DONE)

# What a lamella not finished has got to, as the Lamellae view says it.
_STAGE_LINE = {NEW: "not placed", PLACED: "placed", MILLED: "milled"}

# A chip's tone: how a page colours it.
QUIET, ACTIVE, ATTENTION, OK, BAD = "quiet", "active", "attention", "ok", "bad"


@dataclass(frozen=True)
class Chip:
    word: str
    tone: str
    line: str = ""
    dimmed: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def workflow_phases(experiment: Any) -> Dict[str, List[str]]:
    """The protocol's workflow split into the place, mill and polish steps."""
    protocol = getattr(experiment, "task_protocol", None)
    if protocol is None:
        return {PLACE: [], MILL: [], POLISH: []}
    names = [t.name for t in protocol.workflow_config.tasks]
    return phase_of_tasks(names, protocol.task_config)


def _done(lamella: Any, tasks: Sequence[str]) -> bool:
    return all(lamella.has_completed_task(t) for t in tasks)


def stage_of(lamella: Any, phases: Dict[str, List[str]]) -> str:
    """How far *lamella* has got: each step counts once all its tasks completed."""
    if lamella.is_failure:
        return FAILED
    if phases[PLACE] and not _done(lamella, phases[PLACE]):
        return NEW
    if not _done(lamella, phases[MILL]):
        return PLACED
    if not _done(lamella, phases[POLISH]):
        return MILLED
    return DONE


def running(lamella: Any, tasks: Sequence[str] = ()) -> bool:
    state = getattr(lamella, "task_state", None)
    if state is None or state.status is not TaskStatus.InProgress:
        return False
    return not tasks or state.name in tasks


def needs_person(lamella: Any) -> bool:
    """Its last task did not finish: it failed, or was stopped."""
    state = getattr(lamella, "task_state", None)
    return state is not None and state.status in (
        TaskStatus.Failed,
        TaskStatus.Cancelled,
    )


def ready_for(
    step: str,
    lamellae: Sequence[Any],
    phases: Dict[str, List[str]],
    approved: Optional[Set[str]] = None,
    skipped: AbstractSet[str] = frozenset(),
) -> List[Any]:
    """The lamellae a step runs on: those that finished the step before and not
    this one, are not failed or skipped, and (milling) were approved. One the
    last run stopped on runs again: the person started the step."""
    want = {PLACE: NEW, MILL: PLACED, POLISH: MILLED}[step]
    out = [
        lam
        for lam in lamellae
        if stage_of(lam, phases) == want and lam.id not in skipped
    ]
    if step == MILL and approved is not None:
        out = [lam for lam in out if lam.id in approved]
    return out


def placement_chip(lamella, phases, approved, skipped) -> Chip:
    """How a lamella reads at Site Setup."""
    if lamella.id in skipped:
        return Chip("Skipped", QUIET, dimmed=True)
    if running(lamella, phases[PLACE]):
        return Chip("Placing…", ACTIVE)
    stage = stage_of(lamella, phases)
    if stage == FAILED:
        return Chip("Failed", BAD, "marked as failure", True)
    if stage == NEW and needs_person(lamella):
        return Chip("Needs you", ATTENTION)
    if stage == NEW:
        return Chip("Waiting", QUIET)
    if lamella.id in approved or stage in (MILLED, DONE):
        return Chip("Approved", OK)
    return Chip("To check", ATTENTION)


def _last_task(lamella) -> str:
    history = getattr(lamella, "task_history", None) or []
    return history[-1].name if history else ""


def phase_chip(lamella, phases, phase: str, skipped) -> Chip:
    """How a lamella reads on the Mill or Polish step."""
    if lamella.id in skipped:
        return Chip("Skipped", QUIET, "left out at Site Setup", True)
    if running(lamella, phases[phase]):
        word = "Milling…" if phase == MILL else "Polishing…"
        return Chip(word, ACTIVE, getattr(lamella.task_state, "name", ""))
    stage = stage_of(lamella, phases)
    if stage == FAILED:
        return Chip("Failed", BAD, "marked as failure", True)
    if stage == NEW:
        return Chip("Not placed", QUIET, dimmed=True)
    if needs_person(lamella):
        return Chip("Needs you", ATTENTION, f"{lamella.task_state.name} did not finish")
    done = MILLED if phase == MILL else DONE
    if _ORDER.index(stage) >= _ORDER.index(done):
        return Chip("Milled" if phase == MILL else "Polished", OK, _last_task(lamella))
    return Chip("Waiting", QUIET)


def review_chip(lamella, phases, skipped) -> Chip:
    """How a lamella reads in the Lamellae view."""
    if lamella.id in skipped:
        return Chip("Skipped", QUIET, "left out at Site Setup", True)
    for phase, word in (
        (PLACE, "Placing…"),
        (MILL, "Milling…"),
        (POLISH, "Polishing…"),
    ):
        if running(lamella, phases[phase]):
            return Chip(word, ACTIVE, getattr(lamella.task_state, "name", ""))
    stage = stage_of(lamella, phases)
    if stage == FAILED:
        reason = getattr(lamella.defect, "reason", "") or "marked as failure"
        return Chip("Failed", BAD, reason, True)
    if stage == DONE:
        return Chip("Done", OK)
    if needs_person(lamella):
        return Chip("Needs you", ATTENTION, f"{lamella.task_state.name} did not finish")
    return Chip("Not finished", QUIET, _STAGE_LINE.get(stage, ""))


def through_todo(
    lamellae: Sequence[Any], phases: Dict[str, List[str]], approvals: "Approvals"
) -> Tuple[Tuple[str, ...], List[Any]]:
    """What the hands-off run after Site Setup runs next: milling and polishing
    for the approved lamellae still to mill, else polishing for those milled."""
    kw = {"approved": approvals.approved, "skipped": approvals.skipped}
    mill = ready_for(MILL, lamellae, phases, **kw)
    if mill:
        return tuple(phases[MILL]) + tuple(phases[POLISH]), mill
    return tuple(phases[POLISH]), ready_for(POLISH, lamellae, phases, **kw)


class Approvals:
    """The approvals and skips of one experiment, read from and written to its
    ``simple-mode.json``."""

    def __init__(self) -> None:
        self._path = ""
        self.approved: Set[str] = set()
        self.skipped: Set[str] = set()

    def load(self, experiment: Any) -> "Approvals":
        folder = str(getattr(experiment, "path", "") or "")
        path = os.path.join(folder, APPROVALS_FILE) if folder else ""
        if path == self._path:
            return self
        self._path = path
        self.approved, self.skipped = set(), set()
        if not path:
            return self
        try:
            with open(path) as f:
                data = json.load(f)
            self.approved = set(data.get("approved", []))
            self.skipped = set(data.get("skipped", []))
        except FileNotFoundError:
            pass
        except Exception:  # noqa: BLE001 - a broken file starts empty
            logger.exception("could not read %s", path)
        return self

    def _save(self) -> None:
        if not self._path:
            return
        data = {"approved": sorted(self.approved), "skipped": sorted(self.skipped)}
        # Written beside and moved over, so a crash never leaves half a file.
        partial = f"{self._path}.partial"
        try:
            with open(partial, "w") as f:
                json.dump(data, f, indent=2)
            os.replace(partial, self._path)
        except Exception:  # noqa: BLE001 - the approval stands in memory
            logger.exception("could not write %s", self._path)

    def approve(self, lamella_id: str) -> None:
        self.approved.add(lamella_id)
        self.skipped.discard(lamella_id)
        self._save()

    def skip(self, lamella_id: str) -> None:
        self.skipped.add(lamella_id)
        self.approved.discard(lamella_id)
        self._save()

    def clear(self, lamella_id: str) -> None:
        self.approved.discard(lamella_id)
        self.skipped.discard(lamella_id)
        self._save()
