"""The app's event stream for a microscope session, and its record on disk.

An :class:`EventRecorder` is created when a microscope connects, whether or not
any server runs, and owns:

* the buffer, with every event stamped with where in the run it happened;
* the taps feeding it: the microscope's signals, the prompt events, the
  open experiment's questions and decisions, and the task lifecycle hook
  (which the runner registers on every run);
* an :class:`EventFileWriter` recording every event to ``events.jsonl`` beside
  the experiment's ``logfile.log``.

A workflow run records through the same recorder: the task manager finds the
microscope's with :func:`recorder_for`, or makes one for the run when nothing
keeps one -- a run without the GUI.

The App Server, when it runs, reads the same buffer.

Events while no experiment is loaded stay in the buffer but are not written:
the file belongs to an experiment, and there is none yet.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import uuid
import weakref
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
)

from fibsem.acting import TASK, ActorKind, current_actor, current_call_id
from fibsem.util import log_fields
from fibsem.workflows.actions import NOTE, is_session_record
from fibsem.workflows.events import (
    EventBuffer,
    attach_microscope_taps,
    make_lifecycle_hook,
)
from fibsem.workflows.events.kinds import (
    LIVE_KINDS,  # noqa: F401 - read from here too
    NUDGE_KINDS,
)
from fibsem.workflows.proposals import _encode_values

logger = logging.getLogger(__name__)

EVENTS_FILENAME = "events.jsonl"

# How many records may wait for the disk before new ones are dropped. A stalled
# disk must cost records, never the emitting thread -- which is often milling.
_QUEUE_LIMIT = 50_000
_CLOSE_TIMEOUT_S = 2.0

_PATH, _RECORD, _STOP = "path", "record", "stop"

# The open recorder for each microscope, by id: the one a workflow run records
# through. A second recorder on the same microscope would tap the same signals
# and write every event twice. Weak: whatever made a recorder keeps it (the app
# its window, a run its own), and the registry must not keep it, or the window
# its disposers reach, alive after that is gone.
_RECORDERS: "weakref.WeakValueDictionary[int, EventRecorder]" = (
    weakref.WeakValueDictionary()
)


def recorder_for(microscope: Any) -> Optional["EventRecorder"]:
    """The open recorder for *microscope*, if something keeps one: the app does,
    from the moment a microscope connects."""
    recorder = _RECORDERS.get(id(microscope))
    return (
        recorder if recorder is not None and recorder.microscope is microscope else None
    )


def run_recorder(
    microscope: Any, experiment: Any
) -> Tuple[Optional["EventRecorder"], Optional["EventRecorder"]]:
    """The recorder a workflow run records through, and the one made for the
    run, which its caller closes after it (None when the app's own was used).
    The microscope's own recorder when something keeps one, else one made for
    the run, recording to the experiment. A recorder that cannot be made is a
    run without one: recording must not cost the run."""
    recorder = recorder_for(microscope)
    if recorder is not None:
        return recorder, None
    try:
        made = EventRecorder(
            microscope, experiment_path=experiment.path, experiment=experiment
        )
    except Exception:  # noqa: BLE001 - recording must not cost the run
        logger.warning("This run's events are not recorded.", exc_info=True)
        return None, None
    return made, made


class EventFileWriter:
    """Appends records to a JSON Lines file, from a thread of its own.

    :meth:`write` only enqueues, so it is safe on any thread and never blocks.
    A change of file (:meth:`set_path`) travels through the same queue, so a
    record lands in the file that was current when it was written, not the one
    current when the thread got to it.

    One JSON object per line, flushed after each batch. A torn final write is
    detectable -- the line has no newline -- which :func:`read_events` relies on.
    Failures are logged, once per file, and never raised.
    """

    def __init__(self) -> None:
        self._queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue(maxsize=_QUEUE_LIMIT)
        self.dropped = 0
        self._thread = threading.Thread(
            target=self._run, name="fibsem-event-writer", daemon=True
        )
        self._thread.start()

    def set_path(self, path: Optional[Path]) -> None:
        """Write subsequent records to ``path`` (appending), or nowhere for None."""
        self._put((_PATH, Path(path) if path is not None else None))

    def set_path_from(self, find: Callable[[], Optional[Path]]) -> None:
        """As `set_path`, with the path *find* answers, asked on the writer's
        thread: finding it may touch the disk."""
        self._put((_PATH, find))

    def write(self, record: Dict[str, Any]) -> None:
        """Queue ``record``. Never blocks; drops it if the disk is far behind.
        A nudge (`kinds.NUDGE_KINDS`) is for listening pages, never the file."""
        if record.get("kind") in NUDGE_KINDS:
            return
        self._put((_RECORD, record))

    def close(self, timeout: float = _CLOSE_TIMEOUT_S) -> None:
        """Write what is queued, then stop. Waits at most ``timeout`` seconds."""
        try:
            self._queue.put((_STOP, None), timeout=timeout)
        except queue.Full:
            pass
        self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def _put(self, item: Tuple[str, Any]) -> None:
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self.dropped += 1
            if self.dropped == 1:
                logger.warning(
                    "event recording is behind; dropping events until it catches up"
                )

    def _run(self) -> None:
        path: Optional[Path] = None
        handle = None
        failed: Optional[Path] = None
        while True:
            batch = [self._queue.get()]
            while True:
                try:
                    batch.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            for kind, value in batch:
                if kind == _PATH:
                    handle = _close(handle)
                    path = _found(value) if callable(value) else value
                elif kind == _STOP:
                    _close(handle)
                    return
                elif path is not None:
                    try:
                        if handle is None:
                            handle = open(path, "a", encoding="utf-8", newline="\n")
                        handle.write(json.dumps(value, default=str) + "\n")
                    except Exception:  # noqa: BLE001 - recording must not matter
                        handle = _close(handle)
                        if failed != path:
                            failed = path
                            logger.exception(f"could not record events to {path}")
            if handle is not None:
                try:
                    handle.flush()
                except Exception:  # noqa: BLE001
                    logger.warning("could not flush the event record", exc_info=True)
                    handle = _close(handle)


def _found(find: Callable[[], Optional[Path]]) -> Optional[Path]:
    try:
        found = find()
    except Exception:  # noqa: BLE001 - recording must not matter
        logger.exception("could not find where to record events")
        return None
    return Path(found) if found is not None else None


def _close(handle) -> None:
    if handle is not None:
        try:
            handle.close()
        except Exception:  # noqa: BLE001
            pass
    return None


def read_events(path: Path) -> Iterator[Dict[str, Any]]:
    """The records in an events file, in order.

    A final line without its newline is a write that was cut off -- the app
    stopped mid-record -- and is skipped rather than half-read. Any other line
    that does not parse is skipped too.
    """
    with open(path, encoding="utf-8") as f:
        text = f.read()
    lines = text.split("\n")
    # The last element is "" after a complete final line; anything else is torn.
    for line in lines[:-1]:
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            yield record


def read_new_events(
    path: Path, offset: int = 0, kinds: Optional[Iterable[str]] = None
) -> Tuple[List[Dict[str, Any]], int]:
    """The complete records in an events file from byte *offset* on, and the
    offset just past the last of them: reading on from there next time gets only
    what was written since, where `read_events` reads the whole file again.

    A final line without its newline is left for the next read, as its write may
    not have finished. With *kinds*, only records of those kinds are returned,
    and a line that does not name one is skipped without being parsed: a long
    run's file is mostly progress records, and parsing them all took seconds.
    """
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read()
    end = data.rfind(b"\n")
    if end < 0:
        return [], offset
    data = data[: end + 1]
    wanted = frozenset(kinds) if kinds is not None else None
    if wanted is None:
        lines = data.split(b"\n")
    else:
        # Find the lines that name a wanted kind, rather than look at every line.
        starts = set()
        for needle in (json.dumps(kind).encode() for kind in wanted):
            at = data.find(needle)
            while at >= 0:
                starts.add(data.rfind(b"\n", 0, at) + 1)
                at = data.find(needle, data.find(b"\n", at) + 1)
        lines = [data[start : data.find(b"\n", start)] for start in sorted(starts)]
    records: List[Dict[str, Any]] = []
    for line in lines:
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and (
            wanted is None or record.get("kind") in wanted
        ):
            records.append(record)
    return records, offset + end + 1


_CHUNK = 1 << 20


def read_events_before(
    path: Path,
    before: Optional[int] = None,
    limit: int = 500,
    skip_kinds: Iterable[str] = (),
    keep: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Up to *limit* records ending before byte *before* (the end of the file
    when None), oldest first, and the offset of the first line read: pass it
    back as *before* for the page before this one. 0 means the file's start.

    Reads backwards a chunk at a time, so a page near the end of a long run's
    file costs what it returns, not the whole file. A final line without its
    newline is a write in progress and is left out. Lines of *skip_kinds* are
    dropped without being parsed, and so are records *keep* says no to.
    """
    needles = [b'"kind": ' + json.dumps(kind).encode() for kind in skip_kinds]
    found: List[Dict[str, Any]] = []
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        pos = size if before is None else min(max(before, 0), size)
        if before is None:
            # Only up to the last complete line: a torn one is still being written.
            f.seek(max(0, pos - _CHUNK))
            tail = f.read(pos - max(0, pos - _CHUNK))
            pos -= len(tail) - (tail.rfind(b"\n") + 1)
        head = b""  # the start of a line whose beginning is not read yet
        while pos > 0:
            start = max(0, pos - _CHUNK)
            f.seek(start)
            buf = f.read(pos - start) + head
            pos = start
            cut = buf.find(b"\n") + 1 if start > 0 else 0
            if start > 0 and cut == 0:
                head = buf  # one line longer than a chunk
                continue
            head, body = buf[:cut], buf[cut:]
            line_start = start + cut + len(body)
            for line in reversed(body.split(b"\n")[:-1]):
                line_start -= len(line) + 1
                record = _parse_line(line, needles)
                if record is not None and (keep is None or keep(record)):
                    found.append(record)
                    if len(found) >= limit:
                        found.reverse()
                        return found, line_start
    found.reverse()
    return found, 0


def read_events_after(
    path: Path,
    after: str,
    limit: int = 2000,
    skip_kinds: Iterable[str] = (),
    keep: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """The records after the one whose id is *after*, oldest first, and whether
    that is all of them: False when *after* is not in the file, or more than
    *limit* records follow it (then the last *limit* are returned).

    A final line without its newline is a write in progress and is left out.
    Lines of *skip_kinds* are dropped without being parsed, and so are records
    *keep* says no to.
    """
    with open(path, "rb") as f:
        data = f.read()
    at = data.find(b'"id": ' + json.dumps(after).encode())
    if at < 0:
        return [], False
    start = data.find(b"\n", at) + 1
    end = data.rfind(b"\n") + 1
    if start <= 0 or end <= start:
        return [], True
    needles = [b'"kind": ' + json.dumps(kind).encode() for kind in skip_kinds]
    found: List[Dict[str, Any]] = []
    for line in data[start:end].split(b"\n"):
        record = _parse_line(line, needles)
        if record is not None and (keep is None or keep(record)):
            found.append(record)
    if len(found) > limit:
        return found[-limit:], False
    return found, True


def read_events_after_in(
    paths: Sequence[Path],
    after: str,
    limit: int = 2000,
    skip_kinds: Iterable[str] = (),
    keep: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    """`read_events_after` over several files, merged by time: the records
    after *after* in the file that holds it, and the records written after it
    in the others. Not resumed when no file holds it."""
    for at, path in enumerate(paths):
        found, resumed = read_events_after(path, after, limit, skip_kinds, keep)
        stamp = _time_of_id(path, after) if resumed or found else None
        if stamp is None:
            continue
        others = [other for i, other in enumerate(paths) if i != at]
        for other in others:

            def newer(record: Dict[str, Any], stamp: float = stamp) -> bool:
                t = record.get("timestamp")
                if not isinstance(t, (int, float)) or t <= stamp:
                    return False
                return keep is None or keep(record)

            records, _ = read_events_before(
                other, limit=limit, skip_kinds=skip_kinds, keep=newer
            )
            found += records
        ids = set()
        merged = []
        for record in sorted(found, key=_timestamp):
            key = record.get("id")
            if key is not None and key in ids:
                continue
            ids.add(key)
            merged.append(record)
        if len(merged) > limit:
            return merged[-limit:], False
        return merged, resumed
    return [], False


def _timestamp(record: Dict[str, Any]) -> float:
    t = record.get("timestamp")
    return float(t) if isinstance(t, (int, float)) else 0.0


def read_event(paths: Sequence[Path], event_id: str) -> Optional[Dict[str, Any]]:
    """The record whose id is *event_id*, from the first of *paths* that holds
    it; None when none does."""
    needle = b'"id": ' + json.dumps(event_id).encode()
    for path in paths:
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            continue
        at = data.find(needle)
        while at >= 0:
            start = data.rfind(b"\n", 0, at) + 1
            end = data.find(b"\n", at)
            if end < 0:
                break  # a write in progress
            record = _parse_line(data[start:end], [])
            # The needle may be a payload's own "id".
            if record is not None and record.get("id") == event_id:
                return record
            at = data.find(needle, end)
    return None


def _time_of_id(path: Path, event_id: str) -> Optional[float]:
    """The time of the record whose id is *event_id* in *path*; None when it
    is not there."""
    with open(path, "rb") as f:
        data = f.read()
    at = data.find(b'"id": ' + json.dumps(event_id).encode())
    if at < 0:
        return None
    start = data.rfind(b"\n", 0, at) + 1
    end = data.find(b"\n", at)
    record = _parse_line(data[start : end if end >= 0 else len(data)], [])
    return _timestamp(record) if record is not None else None


def _parse_line(line: bytes, skip_needles: List[bytes]) -> Optional[Dict[str, Any]]:
    if not line.strip() or any(
        needle + b"," in line or needle + b"}" in line for needle in skip_needles
    ):
        return None
    try:
        record = json.loads(line)
    except ValueError:
        return None
    return record if isinstance(record, dict) else None


def milling_run_of(payload: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """A milling event's run id and milling task name: ``milling_run_id`` and
    ``milling_task_name``, or ``task_id`` and ``task_name`` in an older file."""
    return (
        payload.get("milling_run_id") or payload.get("task_id"),
        payload.get("milling_task_name") or payload.get("task_name"),
    )


def _lifecycle_events() -> frozenset:
    from fibsem.hooks import HookEvent

    return frozenset(event.value for event in HookEvent)


_LIFECYCLE_EVENTS = _lifecycle_events()


def _workflow_ends() -> frozenset:
    from fibsem.hooks import HookEvent

    return frozenset(
        event.value
        for event in (
            HookEvent.WORKFLOW_COMPLETED,
            HookEvent.WORKFLOW_CANCELLED,
            HookEvent.WORKFLOW_STALLED,
            HookEvent.WORKFLOW_FAILED,
            HookEvent.EXPERIMENT_COMPLETED,
        )
    )


# How a run ends, which the run itself reports: the task's, though they name no
# task and fire outside any task's mark. Its start is whoever
# started it -- the operator's Run button, or the agent through the server --
# so workflow_started is left to the thread's mark.
_WORKFLOW_ENDS = _workflow_ends()


_PROPOSAL_EVENTS = frozenset(
    ("proposal_asked", "proposal_decided", "proposal_suggested", "suggestion_declined")
)


class _HookRef:
    """A lifecycle event's own context, read like ``microscope.experiment``."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        self.id = payload.get("experiment_id")
        self.name = payload.get("experiment_name")
        self.item_id = payload.get("item_id")
        self.item_name = payload.get("item_name")
        self.task_id = payload.get("task_id")
        self.task_name = payload.get("task_name")
        self.iteration = payload.get("iteration")


def _place(ref: Any) -> Tuple[Optional[dict], Optional[dict], Optional[dict]]:
    """The experiment, item and task *ref* (``microscope.experiment``) names,
    each ``{"id", "name"}``, the task with its iteration; None where it names
    none."""
    experiment = item = task = None
    if ref is not None:
        if getattr(ref, "id", None) or getattr(ref, "name", None):
            experiment = {"id": ref.id, "name": ref.name}
        if getattr(ref, "item_id", None) or getattr(ref, "item_name", None):
            item = {"id": ref.item_id, "name": ref.item_name}
        if getattr(ref, "task_id", None) or getattr(ref, "task_name", None):
            task = {"id": ref.task_id, "name": ref.task_name}
            if getattr(ref, "iteration", None) is not None:
                task["iteration"] = ref.iteration
    return experiment, item, task


class EventRecorder:
    """Records the event stream for one microscope connection: buffer, taps, file.

    Build it when the microscope connects and :meth:`close` it when it
    disconnects. ``default_actor`` is who acted
    when the thread an event came from carries no mark (``fibsem.acting``):
    the operator in the app, where tasks and the agent mark theirs and nothing
    else calls the microscope; None, "not known", anywhere that is not so.
    """

    def __init__(
        self,
        microscope,
        experiment_path: Optional[Path] = None,
        default_actor: Optional[str] = None,
        experiment: Any = None,
        plain: bool = False,
    ) -> None:
        self.session_id = uuid.uuid4().hex
        self._microscope = microscope
        self.default_actor = default_actor
        self.buffer = EventBuffer(stamp=self._stamp, stream=self.session_id)
        self._proposals: Optional[ProposalTap] = None
        self.writer = EventFileWriter()
        # The agent session's own record (`is_session_record`), written to
        # its folder while a session runs.
        self.session_writer = EventFileWriter()
        self.agent_session_id: Optional[str] = None
        self._experiment_open = False
        self._disposers: List[Callable[[], None]] = [self.buffer.subscribe(self._write)]
        try:
            self._disposers += attach_microscope_taps(self.buffer, microscope)
            # Registered for each run by the task manager that runs it,
            # so this object is handed over again every time.
            self.lifecycle_hook = make_lifecycle_hook(self.buffer)
            self.set_experiment(experiment_path, experiment, plain=plain)
        except BaseException:
            # A recorder that could not be made must not leave its writer
            # running: nothing holds it to close it.
            self.close()
            raise
        # The first one open for a microscope is the one a run finds, and the
        # one that says where in the run each log line was written.
        # Weakly: the provider list must not keep a recorder nobody closed.
        place = weakref.WeakMethod(self._place_fields)

        def log_place() -> Optional[Dict[str, Any]]:
            method = place()
            return method() if method is not None else None

        self._log_place = log_place
        if recorder_for(microscope) is None:
            _RECORDERS[id(microscope)] = self
            log_fields.provide("where", self._log_place)

    @property
    def microscope(self):
        return self._microscope

    def set_experiment(
        self, experiment_path: Optional[Path], experiment: Any = None, plain=False
    ) -> None:
        """Record to this experiment's directory from now on (None: record nothing),
        and the questions and decisions on *experiment*, when given. *plain*:
        it is the app's plain record of a session with no experiment open."""
        self._experiment_open = bool(experiment_path) and not plain
        self.writer.set_path(
            Path(experiment_path) / EVENTS_FILENAME if experiment_path else None
        )
        if self._proposals is not None:
            self._proposals.dispose()
            self._proposals = None
        if experiment is not None:
            try:
                self._proposals = ProposalTap(self.buffer, experiment)
            except Exception:  # noqa: BLE001 - recording must not cost the experiment
                logger.warning(
                    "could not watch the experiment's decisions; they are not "
                    "being recorded",
                    exc_info=True,
                )

    def _write(self, record: Dict[str, Any]) -> None:
        """Hand *record* to one file: while an agent session runs, its own
        for the conversation (`is_session_record`) and for everything when no
        experiment is open; else the experiment's."""
        if self.agent_session_id is not None and (
            not self._experiment_open or is_session_record(record)
        ):
            self.session_writer.write(record)
        else:
            self.writer.write(record)

    def set_agent_session(
        self,
        session_id: Optional[str],
        record_file: Optional[Callable[[], Optional[Path]]] = None,
    ) -> None:
        """The agent session running now, None when none runs, and where its
        own record goes (*record_file*, asked on the writer's thread)."""
        if session_id == self.agent_session_id:
            return
        # The file before the id and the id before no file, so no record is
        # routed to the session's writer while it points elsewhere.
        if session_id is None or record_file is None:
            self.agent_session_id = None
            self.session_writer.set_path(None)
        else:
            self.session_writer.set_path_from(record_file)
            self.agent_session_id = session_id

    def close(self) -> None:
        """Detach every tap, write what is queued, and stop the writers."""
        if _RECORDERS.get(id(self._microscope)) is self:
            del _RECORDERS[id(self._microscope)]
        log_fields.withdraw("where", getattr(self, "_log_place", None))
        if self._proposals is not None:
            self._proposals.dispose()
            self._proposals = None
        for dispose in self._disposers:
            try:
                dispose()
            except Exception:  # noqa: BLE001
                logger.warning("a recorder's disposer failed", exc_info=True)
                pass
        self._disposers = []
        self.writer.close()
        self.session_writer.close()

    def _place_fields(self) -> Optional[Dict[str, Any]]:
        """The experiment, item and task running now, for a log line
        (`fibsem.util.log_fields`). The app's, as for an event: a line the
        operator's thread writes during a run names the running item too."""
        experiment, item, task = _place(getattr(self._microscope, "experiment", None))
        fields = {"experiment": experiment, "item": item, "task": task}
        return {name: value for name, value in fields.items() if value is not None}

    def _stamp(
        self, kind: str, payload: Dict[str, Any], actor: Optional[str] = None
    ) -> Dict[str, Any]:
        """Where in the run an event happened, read when it is emitted.

        From ``microscope.experiment``, the same record that stamps image
        metadata, so the stream and the images cannot disagree about which
        lamella or task they belong to -- except for the task lifecycle events,
        which carry their own: ``task_completed`` and ``task_failed`` fire after
        the task has cleared that record, and would otherwise say they belong to
        nothing.

        ``actor`` is who marked the thread the event was emitted on: a task, for
        everything it does, or the agent, for every request to the App Server.
        Not whatever task happens to be running -- ``microscope.experiment`` is
        the app's, not the thread's, so reading it would make a move the operator
        made during a run the task's. Unmarked, it is ``default_actor``. A task's
        own lifecycle event is the task's whichever thread fired it (a skip fires
        from the task manager), and so is the way a run ends -- completed,
        cancelled, stalled, the experiment completed -- which the run reports,
        not whoever started it. A writer that names the *actor* -- an answer
        names whoever answered -- is taken at its word. An agent's note about a
        named item is that item's. An event an agent's call caused names the
        call (``call_id``).
        """
        ref = getattr(self._microscope, "experiment", None)
        if kind in _LIFECYCLE_EVENTS and isinstance(payload, dict):
            ref = _HookRef(payload)
        experiment, item, task = _place(ref)
        if (
            kind in ("agent_note", NOTE)
            and isinstance(payload, dict)
            and payload.get("item_id")
        ):
            # A note names the item it is about. The running task is another
            # item's, unless it is this one's.
            named = {"id": payload["item_id"], "name": payload.get("item_name")}
            if item is None or item.get("id") != named["id"]:
                task = None
            item = named
        if kind in _PROPOSAL_EVENTS and isinstance(payload, dict):
            # A proposal is its own item's, or the experiment's (an agent's
            # request): not the running task's, unless it is that task's.
            #
            named = payload.get("item")
            if named is None or item is None or item.get("id") != named.get("id"):
                item, task = named, None
        if actor is None:
            if kind in _WORKFLOW_ENDS or (
                kind in _LIFECYCLE_EVENTS and task is not None
            ):
                actor = TASK
            else:
                actor = current_actor() or self.default_actor
        stamped = {
            "session": self.session_id,
            "actor": actor.value if isinstance(actor, ActorKind) else actor,
            "experiment": experiment,
            "item": item,
            "task": task,
        }
        # The agent's call that caused it, when one did.
        call_id = current_call_id()
        if call_id:
            stamped["call_id"] = call_id
        return stamped


# Who made a decision, as the stream names who acted: a person is the operator,
# a connected agent the agent, and a decision nobody made -- the producer
# confirming its own proposal, the record expiring or withdrawing one -- the
# task's.
class ProposalTap:
    """The questions a run asks, and every decision on a proposal, from the
    experiment's own ``asked`` and ``decided`` signals.

    Every way a decision reaches the record fires ``decided``: the widget a
    question is answered on and an agent over the server through ``Experiment.decide``,
    and the record itself expiring, withdrawing or noting an unasked one. So
    this is the one place they are recorded, whoever made them. Each decision
    is one ``proposal_decided`` event, with the values proposed and the values
    decided, whole: the reader compares them. A confirmation whose values the
    task fills in afterwards (a position "as it stands") is recorded once they
    arrive, with them.

    The signals name only the item and the task, so what is new is found by
    what has been seen: whatever the experiment holds when it is watched counts
    as seen. Nothing here raises: a decision that cannot be recorded has still
    been made.
    """

    def __init__(self, buffer: EventBuffer, experiment: Any) -> None:
        self._buffer = buffer
        self._experiment = experiment
        self._asked = set()
        # (proposal id, decision index) -> whether it was recorded with values
        self._decided: Dict[Tuple[str, int], bool] = {}
        # suggestion id -> whether it was recorded declined
        self._suggested: Dict[str, bool] = {}
        for item in [*experiment.items(), experiment]:
            for proposal in list(getattr(item, "proposals", [])):
                if proposal.asking:
                    self._asked.add(proposal.id)
                for index, decision in enumerate(list(proposal.decisions)):
                    self._decided[(proposal.id, index)] = bool(decision.values)
                if proposal.suggestion is not None:
                    self._suggested[proposal.suggestion.id] = (
                        proposal.suggestion.declined
                    )
        experiment.asked.connect(self._on_asked)
        experiment.decided.connect(self._on_decided)
        experiment.suggested.connect(self._on_suggested)

    def dispose(self) -> None:
        for signal, slot in (
            (self._experiment.asked, self._on_asked),
            (self._experiment.decided, self._on_decided),
            (self._experiment.suggested, self._on_suggested),
        ):
            try:
                signal.disconnect(slot)
            except Exception:  # noqa: BLE001
                pass

    def _proposals(self, item_id: str, task_name: str):
        """(item, proposals) the signal names."""
        item = self._experiment.get_item_by_id(item_id)
        return item, item.proposals_from(task_name)

    def _on_asked(self, item_id: str, task_name: str) -> None:
        try:
            item, proposals = self._proposals(item_id, task_name)
            for proposal in proposals:
                if proposal.asking and proposal.id not in self._asked:
                    self._asked.add(proposal.id)
                    payload = _proposal_payload(item, task_name, proposal)
                    payload["message"] = proposal.provenance.get("message", "")
                    if proposal.provenance.get("reason"):
                        payload["reason"] = proposal.provenance["reason"]
                    asker = proposal.asked_by
                    self._buffer.append(
                        "proposal_asked",
                        payload,
                        actor=asker.kind if asker is not None else TASK,
                    )
        except Exception:  # noqa: BLE001 - recording must not matter
            logger.debug(f"could not record the {task_name} question", exc_info=True)

    def _on_decided(self, item_id: str, task_name: str) -> None:
        try:
            item, proposals = self._proposals(item_id, task_name)
            for proposal in proposals:
                for index, decision in enumerate(list(proposal.decisions)):
                    if proposal.filling_in and not decision.values:
                        continue  # recorded when the task fills it in
                    seen = self._decided.get((proposal.id, index))
                    if seen is None or (seen is False and decision.values):
                        self._decided[(proposal.id, index)] = bool(decision.values)
                        self._record(item, task_name, proposal, index, decision, seen)
        except Exception:  # noqa: BLE001 - recording must not matter
            logger.debug(f"could not record a {task_name} decision", exc_info=True)

    def _on_suggested(self, item_id: str, task_name: str) -> None:
        try:
            item = self._experiment.get_item_by_id(item_id)
            for proposal in item.proposals_from(task_name):
                suggestion = proposal.suggestion
                if suggestion is None:
                    continue
                seen = self._suggested.get(suggestion.id)
                if seen is None:
                    payload = _proposal_payload(item, task_name, proposal)
                    payload.update(_suggestion_payload(suggestion))
                    self._buffer.append(
                        "proposal_suggested", payload, actor=suggestion.actor.kind
                    )
                if suggestion.declined and not seen:
                    payload = _proposal_payload(item, task_name, proposal)
                    payload.update(
                        suggestion_id=suggestion.id,
                        suggested_by=str(suggestion.actor),
                        reason=suggestion.declined_reason,
                    )
                    self._buffer.append("suggestion_declined", payload)
                self._suggested[suggestion.id] = suggestion.declined
        except Exception:  # noqa: BLE001 - recording must not matter
            logger.debug(f"could not record a {task_name} suggestion", exc_info=True)

    def _record(self, item, task_name, proposal, index, decision, seen) -> None:
        record = decision.to_dict()
        payload = _proposal_payload(item, task_name, proposal)
        payload.update(
            decision=index,
            outcome=record["outcome"],
            actor=record["actor"],
            via=record["via"],
            reason=record["reason"],
            decided=record["values"],
        )
        if record.get("action"):
            payload["action"] = record["action"]
        suggestion = proposal.suggestion
        if decision.suggestion_id and suggestion is not None:
            payload["suggestion_id"] = decision.suggestion_id
            payload["suggested_by"] = str(suggestion.actor)
        if seen is False:  # recorded before its values were filled in
            payload["filled_in"] = True
        self._buffer.append("proposal_decided", payload, actor=decision.actor.kind)


def _suggestion_payload(suggestion: Any) -> Dict[str, Any]:
    doc = suggestion.to_dict()
    return {
        "suggestion_id": doc["id"],
        "suggested_by": doc["actor"],
        "outcome": doc["outcome"],
        "reason": doc["reason"],
        **{
            k: doc[k]
            for k in ("values", "patch", "action", "image", "evidence")
            if k in doc
        },
    }


def _proposal_payload(item: Any, task_name: str, proposal: Any) -> Dict[str, Any]:
    payload = {
        "item": {"id": item.id, "name": item.name} if item is not None else None,
        "task": task_name,
        "proposal_id": proposal.id,
        "kind": proposal.kind,
        "proposed": _encode_values(proposal.values),
    }
    if proposal.provenance.get("label"):
        payload["label"] = proposal.provenance["label"]
    # the saved image the values sit on, relative to the item's folder: a
    # point only means something on the image it was placed on
    if proposal.provenance.get("reference_image"):
        payload["image"] = proposal.provenance["reference_image"]
    # The model a detection came from: a correction only means something
    # against the checkpoint that made the prediction.
    checkpoint = proposal.provenance.get("checkpoint")
    if checkpoint:
        payload["checkpoint"] = checkpoint
    if proposal.provenance.get("evidence"):
        payload["evidence"] = proposal.provenance["evidence"]
    return payload
