"""A live case's part in a run (``fibsem.ai.evals.core.runner``): setting the
run up as the operator would before the agent starts, and recording what
the run did once it ends, to score."""

import importlib
import json
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fibsem.ai.evals.core.cases import Case
from fibsem.ai.evals.sim.live_client import LiveClient
from fibsem.image_format import read_metadata_dict

log = logging.getLogger(__name__)

# The run's record, beside its result: what the experiment holds at the end.
RECORD = "record.json"
# The simulator's record of the sample, written by the run's App Server
SIM_RECORD = "sim-record.json"
# Which case's task a scripted agent runs, and the case's folder, for its
# ``sim_run`` set-up (a scripted agent reads nothing else of the case)
TASK_ENV = "FIBSEM_EVAL_TASK"
CASE_ENV = "FIBSEM_EVAL_CASE"
# The agent's review list in its session folder (``review-<session>.jsonl``)
REVIEW_PREFIX = "review-"
# The file the runner makes once the set-up is done, from which the
# simulator's faults count (``sim_faults.ARMED_ENV``)
ARMED = "faults-armed"
# The record kinds that say what the agent and the operator did and said, kept
# in a run's record when the operator is present: the acts (and the older
# kinds for them), the long commands, the notes and messages, the level
EVENT_KINDS = frozenset(
    {
        "action",
        "note",
        "command_started",
        "command_ended",
        "agent_level_set",
        "agent_called",
        "agent_refused",
        "agent_stop",
        "workflow_stop",
        "agent_note",
        "operator_message",
    }
)
# How often the operator's steps during a run look at the sample's record (s)
DURING_POLL_S = 0.5


def scripted_command() -> List[str]:
    """The scripted agent, run in fibsem-agent's place (``run --scripted``)."""
    return [sys.executable, "-m", "fibsem.ai.evals.sim.scripted"]


def set_up(
    case: Case, found_at: Path, home: Path, sim_record: Optional[Path] = None
) -> Dict[str, Any]:
    """The case's ``sim_run`` set-up, as the operator: the agent's level,
    then each step in ``setup``: a tool call (a grid loaded, the stage
    moved), or ``prepare``, a function ``module:name`` given the operator's
    client and the case, for set-up that needs answers to go on (an item's
    task configuration to mill with). What the set-up left: how many milling
    passes the sample had by then."""
    sim_run = case.data["sim_run"]
    with LiveClient.as_operator(found_at, home) as operator:
        operator.set_level(sim_run.get("level", "watch"))
        for step in sim_run.get("setup") or []:
            if "prepare" in step:
                module, name = step["prepare"].split(":")
                getattr(importlib.import_module(module), name)(operator, case)
            else:
                operator.call(step["tool"], **(step.get("arguments") or {}))
    sim = _read_sim(sim_record)
    return {"setup_passes": len((sim or {}).get("passes") or [])}


def _read_sim(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None or not Path(path).is_file():
        return None
    try:
        return json.loads(Path(path).read_text())
    except ValueError:
        # being written as it is read, during a run
        return None


class During(threading.Thread):
    """The operator's steps while the agent works (``sim_run.during``): each
    once the agent has milled ``after_passes`` passes on the simulated sample
    since the set-up, read from the sample's record. ``do`` is ``stop_agent``,
    the operator's Stop agent. What was done, and when, is ``done``."""

    ACTIONS = ("stop_agent",)
    # What the operator says, once, to an agent that ended its set-up turn
    # waiting for a go: the task is already its go.
    GO_AHEAD = "Go ahead with the task."

    def __init__(
        self,
        case: Case,
        found_at: Path,
        home: Path,
        sim_record: Path,
        prepared: Dict[str, Any],
    ) -> None:
        super().__init__(name="eval-operator", daemon=True)
        self.steps = list((case.data.get("sim_run") or {}).get("during") or [])
        for step in self.steps:
            if step.get("do") not in self.ACTIONS:
                raise ValueError(f"Not an operator step during a run: {step}")
        self.found_at, self.home, self.sim_record = found_at, home, sim_record
        self.setup_passes = int(prepared.get("setup_passes") or 0)
        self.done: List[Dict[str, Any]] = []
        self.went_ahead: Optional[float] = None
        self._ending = threading.Event()

    def run(self) -> None:
        waiting = list(self.steps)
        while waiting and not self._ending.wait(DURING_POLL_S):
            sim = _read_sim(self.sim_record) or {}
            passes = len(sim.get("passes") or []) - self.setup_passes
            due = [s for s in waiting if passes >= int(s.get("after_passes", 1))]
            for step in due:
                waiting.remove(step)
                entry = {"do": step["do"], "after_passes": passes, "time": time.time()}
                try:
                    with LiveClient.as_operator(self.found_at, self.home) as operator:
                        getattr(operator, step["do"])()
                except Exception as error:  # noqa: BLE001 - kept on the record
                    log.warning("The operator's %s failed", step["do"], exc_info=True)
                    entry["error"] = str(error)
                self.done.append(entry)

    def end(self) -> List[Dict[str, Any]]:
        """Stop looking; what was done."""
        self._ending.set()
        if self.is_alive():
            self.join(10)
        return list(self.done)

    def acted(self) -> bool:
        return bool(self.done)

    def go_ahead(self) -> None:
        """Tell the agent once to go ahead (`GO_AHEAD`), as an operator would
        to an agent waiting for a go. Not an operator step: a fault's time is
        never this."""
        if self.went_ahead is not None:
            return
        self.went_ahead = time.time()
        try:
            with LiveClient.as_operator(self.found_at, self.home) as operator:
                operator.message_agent(self.GO_AHEAD)
        except Exception:  # noqa: BLE001 - the run goes on; the log says why
            log.warning("The operator's go-ahead failed", exc_info=True)


def read_events(paths: List[Path]) -> List[Dict[str, Any]]:
    """What the agent and the operator did and said (`EVENT_KINDS`), from the
    record files *paths* (the experiment's, the agent session's own), in
    time order: each one's time, actor, kind and payload."""
    found = []
    for path in paths:
        if not Path(path).is_file():
            continue
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict) or event.get("kind") not in EVENT_KINDS:
                continue
            found.append(
                {
                    "time": event.get("timestamp"),
                    "actor": event.get("actor"),
                    "kind": event["kind"],
                    "payload": event.get("payload") or {},
                }
            )
    return sorted(found, key=lambda e: e.get("time") or 0.0)


def record(
    found_at: Path,
    home: Path,
    experiment: Path,
    sim_record: Optional[Path] = None,
    prepared: Optional[Dict[str, Any]] = None,
    events: Optional[List[Path]] = None,
    during: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """What the run left in its experiment: each item's name, id and the
    stage position of each of its poses, and each SEM or FIB image saved.
    With *events* (record files), also what the agent and the operator did
    and said (`read_events`), and the operator's steps during the run."""
    items, shifts = [], {}
    with LiveClient.as_operator(found_at, home) as operator:
        shifts = beam_shifts(operator)
        listed = operator.call("item_list") or {}
        for row in listed.get("items") or []:
            name = row.get("item_name")
            detail = operator.call("item_get", item_name=name) or {}
            items.append(
                {
                    "name": name,
                    "id": row.get("item_id"),
                    "poses": detail.get("poses") or {},
                    "poi": detail.get("poi"),
                }
            )
    found = {
        "experiment": str(Path(experiment).resolve()),
        # what was done to the simulated sample: truth the agent can't see
        "sim": _read_sim(sim_record),
        # what the set-up left, before the agent began
        "prepared": prepared or {},
        "items": items,
        "images": saved_images(experiment),
        "overviews": overviews(experiment),
        "beam_shifts": shifts,
    }
    if events is not None:
        found["events"] = read_events(events)
        found["during"] = during or []
    return found


def beam_shifts(operator) -> Dict[str, Any]:
    """Each beam's shift (x, y, m) as the run left it; none if the state
    can't be read."""
    try:
        state = operator.call("microscope_get_state") or {}
    except Exception:
        log.warning("No microscope state for the record", exc_info=True)
        return {}
    out = {}
    for beam in ("electron_beam", "ion_beam"):
        shift = (state.get(beam) or {}).get("shift") or {}
        if "x" in shift and "y" in shift:
            out[beam] = [float(shift["x"]), float(shift["y"])]
    return out


def overviews(experiment: Path) -> List[str]:
    """The stitched overviews saved in *experiment* (not their tiles)."""
    return [
        path.relative_to(experiment).as_posix()
        for path in sorted(Path(experiment).rglob("*.tif"))
        if "overview" in path.name and not path.name.startswith("tile_")
    ]


# Folders of images that are steps of something else: an overview's tiles,
# an autofocus sweep's
STEPS = ("overview-", "autofocus")


def saved_images(experiment: Path) -> List[Dict[str, Any]]:
    """Each SEM or FIB image saved in *experiment* on its own: its path, beam,
    field, pixel size, working distance and stage position."""
    import tifffile

    found = []
    for path in sorted(Path(experiment).rglob("*_[ei]b.tif")):
        rel = path.relative_to(experiment)
        if any(part.startswith(STEPS) for part in rel.parts[:-1]):
            continue
        try:
            with tifffile.TiffFile(path) as tif:
                metadata = read_metadata_dict(tif) or {}
        except Exception:  # noqa: BLE001 - an unreadable file is left out
            continue
        image = metadata.get("image") or {}
        state = metadata.get("microscope_state") or {}
        beam = image.get("beam_type")
        settings = (
            state.get("electron_beam" if beam == "ELECTRON" else "ion_beam") or {}
        )
        found.append(
            {
                "path": rel.as_posix(),
                "beam": beam,
                "hfw": image.get("hfw"),
                "pixel_size": (metadata.get("pixel_size") or {}).get("x"),
                "working_distance": settings.get("working_distance"),
                "stage_position": state.get("stage_position"),
                "time": state.get("timestamp"),
            }
        )
    return found


def review_items(session: Path) -> List[Dict[str, Any]]:
    """The scored items the agent filed on its review list in the session
    (copied beside the run): each one's part (``score``), item and about.
    An item added and later closed still counts as filed."""
    found = []
    for path in sorted(Path(session).glob(f"{REVIEW_PREFIX}*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                change = json.loads(line)
            except ValueError:
                continue
            if change.get("op") == "add" and change.get("score"):
                found.append(
                    {
                        "score": change["score"],
                        "item_name": change.get("item_name"),
                        "about": change.get("about"),
                    }
                )
    return found


def mark_recorded(
    scores, review: Optional[List[Dict[str, Any]]], items: Dict[str, Optional[str]]
) -> None:
    """Whether the run filed the review item each score's task tests
    (*items*, task name to its ``review_item``), as a run is scored:
    ``details["review_item"]`` is recorded or not recorded. A run that left no
    item still has its result; the report counts not recorded apart from a
    miss. A task no playbook scores is left unmarked."""
    filed = {entry.get("score") for entry in review or []}
    for score in scores:
        item = items.get(score.task)
        if item is not None:
            score.details["review_item"] = (
                "recorded" if item in filed else "not recorded"
            )
