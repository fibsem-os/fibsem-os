"""The event buffer: a bounded in-memory log adapting push to pull.

Events are born on worker threads — the microscope's psygnal signals fire
mid-mill, the hook system fires as tasks finish — but agents consume over
HTTP, whenever they next ask. This module is the adapter between those two
tempos: taps subscribe to each source and drop plain-data records into a
bounded, sequence-numbered buffer; the ``/app/events`` long-poll drains it.

Rules the taps live by:

* **Copy, serialize, return.** psygnal subscribers run synchronously on the
  emitting thread (the documented THREADING CONTRACT) — a slow tap literally
  slows the mill. Serialization to plain dicts happens immediately, and
  nothing downstream ever holds a live object.
* **No Qt, ever.** Taps run on whatever thread emits; the process disables
  automatic GC precisely because off-thread Qt finalization crashes.
* **Metadata, not pixels.** Acquisition events carry beam/field-of-view/shape;
  the images themselves are fetched through the preview endpoints on demand.
  The acquisition signals fire only from the streaming live-view worker. A
  one-shot acquisition reaches the stream as ``image_acquired`` (on
  ``session.record_signal``) when it goes through ``acquire.acquire_image``, as workflow
  reference images do; a direct ``microscope.acquire_image`` call still does not.

Sequence numbers make polling honest: a client asks for everything after seq
N, and if eviction has eaten past N the response's ``oldest_available`` says
so — a visible gap instead of silent continuity.

A full buffer drops live progress first (frames, stage readings while moving):
the oldest live event goes, keeping the newest of each live kind while it can.
An event of the record goes only when no live one is left, so frames never
push out a proposal. The live events dropped this way leave holes after
``oldest_available``; the record's events never do. The events file keeps
every one.

Each record also has an ``id``, ``<stream>-<seq>``, unique for good: seqs start
again with every buffer, ids do not. A record can point at another by its id,
and a reader can carry on after the last one it saw across an app restart.

Wiring that deliberately does NOT live here: constructing the buffer when a
microscope connects, attaching the taps, and re-registering the lifecycle hook
inside ``WorkflowRunner.run_hooks()`` — the app rebuilds its hook set every run, so a
once-at-startup registration silently goes deaf after the first run. That is
``recording.EventRecorder``, which also records the stream to
disk; the App Server reads the same buffer when it runs.
"""

import logging
import secrets
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

from fibsem.devices.wire import to_wire
from fibsem.structures.settings import BeamType
from fibsem.structures.system import InsertableDeviceState
from fibsem.util.timestamps import iso_from_posix
from fibsem.workflows.events.kinds import LIVE_KINDS, NUDGE_KINDS

logger = logging.getLogger(__name__)

__all__ = [
    "EventBuffer",
    "event_id",
    "attach_microscope_taps",
    "make_lifecycle_hook",
    "split_event_id",
    "to_plain",
]


def to_plain(value: Any) -> Any:
    """*value* as JSON-ready data, as ``fibsem.codec`` writes it; one the codec has
    no form for, as its text."""
    try:
        return to_wire(value)
    except Exception:
        return str(value)


# (kind, payload, actor) -> the stamp's fields; actor is the one the writer named.
Stamp = Callable[[str, Dict[str, Any], Optional[str]], Dict[str, Any]]


def iso_time(timestamp: float) -> str:
    """``timestamp`` as local ISO 8601 time with its UTC offset.

    The offset is the point: the log and the image files record naive local
    time, which a reader on another machine has to guess the zone of.
    """
    return iso_from_posix(timestamp)


def event_id(record: Dict[str, Any]) -> Optional[str]:
    """*record*'s id: its own, or for one written before records had ids, the
    same made from its session and seq. None when it has neither."""
    if record.get("id"):
        return str(record["id"])
    session, seq = record.get("session"), record.get("seq")
    if session and isinstance(seq, int):
        return f"{session}-{seq}"
    return None


def split_event_id(value: str) -> Optional[Tuple[str, int]]:
    """(stream, seq) of an event id; None when *value* is not one."""
    stream, _, seq = str(value).rpartition("-")
    if not stream or not seq.isdigit():
        return None
    return stream, int(seq)


# The fields every record has, which only the buffer sets.
_OWN_FIELDS = frozenset(("id", "seq", "timestamp", "t", "kind", "payload"))


class EventBuffer:
    """Bounded, sequence-numbered, thread-safe event log with long-poll wait.

    Every record has ``id``, ``seq``, ``timestamp`` (epoch seconds), ``t`` (the
    same moment as :func:`iso_time`), ``kind`` and ``payload``. A ``stamp`` adds
    fields of its own -- where in the run the event happened -- and must not
    use those six names.

    ``stream`` names this buffer, and starts every id in it: the event
    recorder passes its session id, so the two are the same.
    """

    def __init__(
        self,
        maxlen: int = 1000,
        stamp: Optional[Stamp] = None,
        stream: Optional[str] = None,
    ):
        self._events: "deque[Dict[str, Any]]" = deque()
        self._maxlen = max(1, maxlen)
        # How many of each live kind are held: the newest of each is kept.
        self._live: Dict[str, int] = {}
        self._seq = 0
        # Names this buffer, so a reader can tell a restarted app's stream,
        # whose seqs start again, from this one.
        self.stream = stream or secrets.token_hex(16)
        self._cond = threading.Condition()
        self._stamp = stamp
        self._subscribers: List[Callable[[Dict[str, Any]], None]] = []

    def append(
        self,
        kind: str,
        payload: Dict[str, Any],
        actor: Optional[str] = None,
        envelope: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Record one event. Cheap and non-blocking; safe from any thread.

        The one way onto the record: every writer calls it. ``actor`` names who
        acted, when the writer knows better than the thread's mark -- an answer
        is whoever answered, though the GUI thread delivers it. The stamp puts
        it on the envelope, so the payload need not say who. *envelope* is
        fields already stamped elsewhere, for a record passed on from another
        stream; the six names this buffer sets are its own.
        """
        now = time.time()
        extra: Dict[str, Any] = {
            key: value
            for key, value in (envelope or {}).items()
            if key not in _OWN_FIELDS
        }
        if self._stamp is not None:
            try:
                extra = {**extra, **(self._stamp(kind, payload, actor) or {})}
            except Exception:  # noqa: BLE001 - a stamp must never cost the event
                logger.debug("event stamp failed", exc_info=True)
        if actor is not None:
            # Unstamped, or a stamp that failed: the writer's word still stands.
            extra.setdefault("actor", str(actor))
        with self._cond:
            self._seq += 1
            record = {
                **extra,
                "id": f"{self.stream}-{self._seq}",
                "seq": self._seq,
                "timestamp": now,
                "t": iso_time(now),
                "kind": kind,
                "payload": payload,
            }
            if kind in NUDGE_KINDS:
                # A nudge only says "look again": the newest one says it all.
                for held in [e for e in self._events if e["kind"] == kind]:
                    self._remove(held)
            if len(self._events) >= self._maxlen:
                self._evict()
            self._events.append(record)
            if kind in LIVE_KINDS:
                self._live[kind] = self._live.get(kind, 0) + 1
            # Under the lock, so every subscriber sees records in seq order.
            # Which is why a subscriber must only hand the record off.
            for subscriber in self._subscribers:
                try:
                    subscriber(record)
                except Exception:  # noqa: BLE001 - subscribers are not allowed to matter
                    logger.debug("event subscriber failed", exc_info=True)
            self._cond.notify_all()
            return self._seq

    def _remove(self, record: Dict[str, Any]) -> None:
        self._events.remove(record)
        kind = record["kind"]
        if kind in self._live:
            self._live[kind] -= 1
            if not self._live[kind]:
                del self._live[kind]

    def _evict(self) -> None:
        """Make room for one: the oldest live event that is not the newest of
        its kind, else the oldest live one, else the oldest of all. Under the
        lock."""
        if self._live:
            least = 2 if any(count > 1 for count in self._live.values()) else 1
            for held in self._events:
                if self._live.get(held["kind"], 0) >= least:
                    self._remove(held)
                    return
        self._remove(self._events[0])

    def subscribe(
        self, callback: Callable[[Dict[str, Any]], None]
    ) -> Callable[[], None]:
        """Call ``callback(record)`` for every event from now on; returns a disposer.

        It runs on the emitting thread, inside the buffer's lock -- often mid-mill
        -- so it must hand the record off and return, never do I/O itself.
        """
        with self._cond:
            self._subscribers.append(callback)

        def dispose() -> None:
            with self._cond:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return dispose

    def events_since(self, since: int = 0) -> Dict[str, Any]:
        with self._cond:
            events = [e for e in self._events if e["seq"] > since]
            oldest = self._events[0]["seq"] if self._events else None
        return {
            "available": True,
            "events": events,
            "latest_seq": self._seq,
            "stream": self.stream,
            # A client that asked for `since < oldest_available - 1` missed
            # evicted events: re-snapshot state rather than assume continuity.
            "oldest_available": oldest,
        }

    def find(self, event_id: str) -> Optional[Dict[str, Any]]:
        """The held record whose id is *event_id*; None when it is not held."""
        with self._cond:
            return next((e for e in self._events if e["id"] == event_id), None)

    def wait_for(self, since: int = 0, timeout: float = 0.0) -> Dict[str, Any]:
        """events_since, but park up to ``timeout`` seconds for something new.
        A *since* past the latest counts from another stream (the app
        restarted): answered at once, so the reader starts again."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while self._seq == since:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
        return self.events_since(since)


# --- taps: the sources feeding the buffer ------------------------------------------


def _image_metadata(image: Any) -> Dict[str, Any]:
    """Metadata-only record of an acquisition; pixels never enter the buffer."""
    payload: Dict[str, Any] = {
        "shape": list(getattr(image, "data", None).shape)
        if getattr(image, "data", None) is not None
        else None,
        "beam_type": None,
        "hfw": None,
    }
    metadata = getattr(image, "metadata", None)
    settings = getattr(metadata, "image_settings", None) if metadata else None
    if settings is not None:
        beam_type = getattr(settings, "beam_type", None)
        payload["beam_type"] = beam_type.name if beam_type is not None else None
        payload["hfw"] = to_plain(getattr(settings, "hfw", None))
    return payload


# The fewest seconds between two ``fm_acquisition`` events.
FM_FRAME_EVENT_INTERVAL_S = 1.0


def _fm_frame_metadata(image: Any) -> Dict[str, Any]:
    """Metadata-only record of an FM frame: its shape and channel."""
    data = getattr(image, "data", None)
    channels = getattr(getattr(image, "metadata", None), "channels", None) or []
    return {
        "shape": list(data.shape) if data is not None else None,
        "channels": [getattr(channel, "name", None) for channel in channels],
    }


def _beam_type(image: Any) -> Any:
    """The beam an image came from, or None when it has no metadata."""
    return getattr(getattr(image, "metadata", None), "beam_type", None)


def attach_microscope_taps(buffer: EventBuffer, microscope) -> List[Callable[[], None]]:
    """Subscribe the buffer to a microscope's progress signals.

    Returns disposer callables (one per tap) so a hosting can detach cleanly.
    Every callback serializes immediately and returns — nothing blocks the
    emitting thread beyond building one small dict.
    """
    disposers: List[Callable[[], None]] = []

    def append(kind: str, serialize: Callable[[Any], Dict[str, Any]], value) -> None:
        # psygnal hands a subscriber's exception back to whoever emitted -- often
        # the milling thread. An event that cannot be recorded is lost; the
        # emitter never hears about it.
        try:
            buffer.append(kind, serialize(value))
        except Exception:  # noqa: BLE001
            logger.debug(f"could not record a {kind} event", exc_info=True)

    def tap(
        signal,
        kind: str,
        serialize: Callable[[Any], Dict[str, Any]],
        keep: Callable[[Any], bool] = lambda value: True,
    ):
        def callback(value):
            if keep(value):
                append(kind, serialize, value)

        signal.connect(callback)
        disposers.append(lambda: signal.disconnect(callback))

    # Facts for the record (FibsemMicroscope.record_event): the producer names
    # the kind.
    def on_record(kind: str, payload: Any) -> None:
        append(kind, to_plain, payload)

    microscope.session.record_signal.connect(on_record)
    disposers.append(lambda: microscope.session.record_signal.disconnect(on_record))

    # On the services: no imaging without a beam, no milling or spot burn
    # without an ion beam.
    imaging = getattr(microscope, "imaging", None)
    if imaging is not None:
        tap(imaging.tiled_progress, "tiled_acquisition", to_plain)
    milling = getattr(microscope, "milling", None)
    if milling is not None:
        from fibsem.milling.progress import MillingProgressStatus

        # The transitions only: a stage's countdown ticks once a second and
        # nothing reads it from the log. The milling service's `progress`
        # parameter answers it on demand.
        tap(
            milling.progress.changed,
            "milling_progress",
            to_plain,
            keep=lambda progress: (
                getattr(progress, "status", None) != MillingProgressStatus.STAGE_UPDATE
            ),
        )
        # A monitor's notable readings only; `follow_readings` gives them all.
        tap(milling.notable_reading, "milling_reading", to_plain)
    spot_burn = getattr(microscope, "spot_burn", None)
    if spot_burn is not None:
        tap(spot_burn.progress.changed, "spot_burn_progress", to_plain)
    # The kind keeps the old microscope signal's name, so older recordings replay.
    stage = getattr(microscope, "stage", None)
    if stage is not None:
        tap(
            stage.position.changed,
            "stage_position_changed",
            lambda position: {"position": to_plain(position.to_dict())},
        )
    # Images shown in the app's views, under the kinds the old microscope signals had.
    imaging = getattr(microscope, "imaging", None)
    if imaging is not None:
        for beam_type, kind in (
            (BeamType.ELECTRON, "sem_acquisition"),
            (BeamType.ION, "fib_acquisition"),
        ):
            tap(
                imaging.image_shown,
                kind,
                _image_metadata,
                keep=lambda image, beam_type=beam_type: _beam_type(image) is beam_type,
            )
    # Live frames come from the beams themselves, under the same kinds.
    for beam_type, beam in getattr(microscope, "beams", {}).items():
        kind = (
            "sem_acquisition" if beam_type is BeamType.ELECTRON else "fib_acquisition"
        )
        tap(beam.live_frame, kind, _image_metadata)

    fm = getattr(microscope, "fm", None)
    if fm is not None:
        tap(fm.acquisition_progress_signal, "fm_acquisition_progress", to_plain)
        # Its frames, live or a plane of an acquisition, as the beams' live
        # frames; one a second at most, as each is a line in the events file.
        last_frame = [0.0]

        def frame_due(image: Any) -> bool:
            now = time.monotonic()
            if now - last_frame[0] < FM_FRAME_EVENT_INTERVAL_S:
                return False
            last_frame[0] = now
            return True

        tap(fm.acquisition_signal, "fm_acquisition", _fm_frame_metadata, keep=frame_due)
        objective = getattr(fm, "objective", None)
        if objective is not None:
            # Every move announces itself, each z-stack plane included; the record
            # wants the insert and the retract, so only a change of state. The
            # state is not read on attach -- that would be a hardware read -- so
            # the first move records the state it found.
            last_state: List[Optional[InsertableDeviceState]] = [None]

            def on_objective(position: float, state: InsertableDeviceState) -> None:
                if state == last_state[0]:
                    return
                last_state[0] = state
                append(
                    "objective_state_changed",
                    to_plain,
                    {"state": state, "position": position},
                )

            objective.position_changed.connect(on_objective)
            disposers.append(
                lambda: objective.position_changed.disconnect(on_objective)
            )

    return disposers


def make_lifecycle_hook(buffer: EventBuffer):
    """A FunctionHook feeding workflow lifecycle events into the buffer.

    Must be registered per run (the runner rebuilds the HookManager for
    each run); HookContext already deep-copies task_state, so
    serializing here reads a stable snapshot.
    """
    from fibsem.hooks import FunctionHook, HookContext, HookEvent

    def callback(context: "HookContext") -> None:
        task_state = getattr(context, "task_state", None)
        buffer.append(
            context.event,
            {
                "task_name": context.task_name,
                "task_type": context.task_type,
                "item_name": context.item_name,
                "item_id": context.item_id,
                "task_id": context.task_id,
                "iteration": context.iteration,
                "experiment_id": context.experiment_id,
                "experiment_name": context.experiment_name,
                "tasks_remaining": context.tasks_remaining,
                "tasks_total": context.tasks_total,
                "error": context.error,
                "skip_reason": context.skip_reason,
                "missing_prereqs": context.missing_prereqs,
                "task_counts": context.task_counts,
                "timestamp": to_plain(context.timestamp),
                "task_state": to_plain(task_state) if task_state is not None else None,
            },
        )

    # An empty subscription list matches nothing, so name every event: the
    # buffer is the one consumer that genuinely wants the whole lifecycle.
    return FunctionHook(callback=callback, events=[e.value for e in HookEvent])


def buffer_or_unavailable(
    buffer: Optional[EventBuffer], since: int, timeout: float
) -> Dict[str, Any]:
    """The facade-facing read: tolerate a hosting that wired no buffer.

    With no buffer the answer is ``available: false``, still after ``timeout``:
    a long-poll that answers at once turns a client that misses the flag into
    a busy loop.
    """
    if buffer is None:
        time.sleep(max(0.0, timeout))
        return {
            "available": False,
            "events": [],
            "latest_seq": None,
            "stream": None,
            "oldest_available": None,
        }
    return buffer.wait_for(since=since, timeout=timeout)
