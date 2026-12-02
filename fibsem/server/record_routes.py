"""The record, as routes: the event long-poll, one event by its id, and the
notes and messages put on the record.

One router over a *source*: the App Server's app context
(`fibsem.server.app_context.AppContext`), or the Agent Server's
(`fibsem.server.agent.host.AgentHost`). Each source answers

- ``events(since, timeout, after=None)``: the long-poll's answer;
- ``event(event_id)``: one record, held or from the record's files; None when
  neither has it;
- ``add_note(text, item_name=None, evidence=None)`` and
  ``add_message(text, item_name=None, reply_to=None, evidence=None, waits=False)``:
  the record, or a `Refusal`;
- ``experiment_path``: where evidence is read from; None for none;
- ``notes(tags, each)``: the newest notes of each tag (`fibsem.server.notes`).

The evidence a note or a message cites is the agent's
(`fibsem.server.agent.record`): the router is handed how to read it.
"""

import functools
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Type

import anyio
from fastapi import APIRouter, Query, Request
from fastapi.routing import APIRoute

from fibsem.api.responses import Events, OneEvent, Recorded, Refusal, TaggedNotes
from fibsem.server.auth import refusal_error
from fibsem.server.bodies import NoteBody, OperatorMessageBody
from fibsem.server.notes import MAX_EACH, NotesRefused
from fibsem.workflows.events.query import EventFilter, FilterRefused, select
from fibsem.workflows.events.text import line, note_asked, with_text

# The long-poll's ceiling: a parked poll holds a thread while it waits.
MAX_POLL_S = 30.0
# The most events one answer gives when the reader sets a limit.
MAX_LIMIT = 1000
# The threads parked polls wait on: their own, so polls that wait can never
# take the threads every other route (a Stop among them) runs on.
_POLLS = anyio.CapacityLimiter(64)
# The forms an answer takes: the records, or one line each.
FORMATS = ("records", "lines")
# A note's or a message's longest text.
MAX_NOTE = 4000


class RecordSource(Protocol):
    @property
    def experiment_path(self) -> Optional[str]: ...

    def events(
        self, since: int = 0, timeout: float = 0.0, after: Optional[str] = None
    ) -> Dict[str, Any]: ...

    def event(self, event_id: str) -> Optional[Dict[str, Any]]: ...

    def add_note(
        self,
        text: str,
        item_name: Optional[str] = None,
        evidence: Optional[str] = None,
    ) -> Any: ...

    def add_message(
        self,
        text: str,
        item_name: Optional[str] = None,
        reply_to: Optional[str] = None,
        evidence: Optional[str] = None,
        waits: bool = False,
    ) -> Any: ...

    def notes(self, tags: List[str], each: int = 1) -> Dict[str, Any]: ...


def described(answer: Dict[str, Any]) -> Dict[str, Any]:
    """*answer* with each record's ``text`` and ``group`` (`events.text`)."""
    events = answer.get("events")
    if not isinstance(events, list):
        return answer
    asked: Dict[str, Any] = {}
    rows = []
    for record in events:
        note_asked(asked, record)
        rows.append(with_text(record, asked))
    return {**answer, "events": rows}


def as_lines(answer: Dict[str, Any]) -> Dict[str, Any]:
    """*answer* with each record as one line (`events.text.line`) in place of
    the records."""
    asked: Dict[str, Any] = {}
    lines = []
    for record in answer.get("events") or []:
        note_asked(asked, record)
        lines.append(line(record, asked))
    return {**answer, "events": [], "lines": lines}


async def _read(
    source: "RecordSource",
    since: int,
    timeout: float,
    after: Optional[str],
    chosen: EventFilter,
) -> Dict[str, Any]:
    """The long-poll's answer, with only the events *chosen* lets through. A
    filter that leaves nothing of what came keeps waiting, from the latest,
    until something it wants comes or *timeout* runs out: the reader is not
    woken for what it asked to leave out."""
    deadline = time.monotonic() + timeout
    first: Optional[Dict[str, Any]] = None
    while True:
        remaining = max(0.0, deadline - time.monotonic())
        call = (
            functools.partial(
                source.events, since=since, timeout=remaining, after=after
            )
            if after
            else functools.partial(source.events, since=since, timeout=remaining)
        )
        answer = await anyio.to_thread.run_sync(call, limiter=_POLLS)
        if first is None:
            first = answer
        kept = [r for r in answer.get("events") or [] if chosen.matches(r)]
        latest = answer.get("latest_seq")
        oldest = answer.get("oldest_available")
        gap = isinstance(oldest, int) and since < oldest - 1 and not after
        if kept or remaining <= 0 or chosen.everything or gap:
            break
        if not isinstance(latest, int) or (latest <= since and not after):
            break  # nothing new came: no stream, or no wait left in it
        since, after = latest, None
    out = {**answer, "events": kept}
    # Whether the reader's `after` was found is the first answer's to say.
    if first is not None and "resumed" in first:
        out["resumed"] = first["resumed"]
    return out


# How a route reads the evidence its call cites: the record, or None for none.
Cited = Callable[[Any, Optional[Request]], Optional[Dict[str, Any]]]


def cites_nothing(source: Any, request: Optional[Request] = None) -> None:
    """With no agent served, nothing is cited."""
    return None


def _note_body(body: NoteBody) -> Tuple[str, Optional[str]]:
    """A note's or a message's text and item name, or the 422 when the text
    is blank or too long."""
    if not body.text.strip() or len(body.text) > MAX_NOTE:
        raise refusal_error(
            422,
            "missing_field",
            f"Pass text (a non-empty string, at most {MAX_NOTE} characters).",
        )
    return body.text, body.item_name


def answered(result: Any) -> Any:
    """*result*, or the HTTP error its `Refusal` is."""
    if isinstance(result, Refusal):
        raise refusal_error(
            result.status, result.error_type, result.message, **result.names
        )
    return result


def _add_event_routes(router: APIRouter, source: RecordSource) -> None:
    """``/events``, the long-poll, and ``/events/record/{event_id}`` over
    *source*."""

    @router.get("/events", response_model=Events)
    async def events(
        since: int = 0,
        timeout: float = 0.0,
        after: Optional[str] = None,
        text: bool = False,
        kinds: Optional[List[str]] = Query(None),
        groups: Optional[List[str]] = Query(None),
        item: Optional[str] = None,
        exclude_actor: Optional[str] = None,
        include_live: bool = True,
        fold: bool = False,
        limit: Optional[int] = Query(None, ge=1, le=MAX_LIMIT),
        format: str = "records",
    ):
        # A long-poll: parks up to `timeout` seconds waiting for news.
        # `after` is an event id, in place of `since`, and reaches back past
        # a restart. `text` adds what each record says, in words, for a page.
        # The filters keep only the events a reader wants (`EventFilter`),
        # and it waits on until one comes; `limit` keeps the newest that
        # many; `fold` leaves out a proposal's hold and release beside its
        # ask and decision; `format=lines` answers one line each.
        if format not in FORMATS:
            raise refusal_error(
                422, "invalid", f"format is one of {', '.join(FORMATS)}."
            )
        try:
            chosen = EventFilter.of(kinds, groups, item, exclude_actor, include_live)
        except FilterRefused as refused:
            raise refusal_error(422, "invalid", str(refused)) from None
        timeout = min(max(timeout, 0.0), MAX_POLL_S)
        answer = await _read(source, since, timeout, after, chosen)
        kept, cut = select(answer["events"], EventFilter(fold=fold), limit)
        answer = {**answer, "events": kept}
        if cut:
            answer["cut"] = cut
        if format == "lines":
            return as_lines(answer)
        return described(answer) if text else answer

    @router.get("/events/record/{event_id}", response_model=OneEvent)
    def event(event_id: str):
        # One record in full, by its id: the detail a line leaves out.
        record = source.event(event_id)
        if record is None:
            raise refusal_error(
                404, "not_found", f"No event {event_id} on this record."
            )
        return {"event": record}


def build_record_router(
    source: RecordSource,
    route_class: Type[APIRoute] = APIRoute,
    cited: Cited = cites_nothing,
) -> APIRouter:
    """``/events``, ``/events/record/{event_id}``, ``/experiment/notes`` and
    ``/experiment/messages`` over *source*, for the including router's prefix
    (``/app``) and gate. *cited* reads the evidence a note or a message
    cites."""
    router = APIRouter(route_class=route_class)

    _add_event_routes(router, source)

    @router.get("/experiment/notes", response_model=TaggedNotes)
    def latest_notes(
        tags: List[str] = Query(...),
        each: int = Query(1, ge=1, le=MAX_EACH),
    ):
        # The newest notes of each tag, from the whole record: the long-poll
        # holds only the live buffer, which a long run's progress fills.
        try:
            return source.notes(tags, each)
        except NotesRefused as refused:
            raise refusal_error(422, "invalid", str(refused)) from None

    @router.post("/experiment/notes", response_model=Recorded)
    def add_note(request: Request, body: NoteBody):
        # Observations for the record: a watching agent notes what it sees,
        # and a note changes nothing.
        text, item_name = _note_body(body)
        found = cited(source, request)
        result = source.add_note(
            text,
            item_name,
            **({"evidence": found["evidence_id"]} if found else {}),
        )
        return answered(result)

    @router.post("/experiment/messages", response_model=Recorded)
    def add_message(request: Request, body: OperatorMessageBody):
        # The agent's message to the operator, on the record as a note to
        # them. Like a note, it changes nothing.
        text, item_name = _note_body(body)
        found = cited(source, request)
        result = source.add_message(
            text,
            item_name,
            body.reply_to,
            **({"evidence": found["evidence_id"]} if found else {}),  # pyright: ignore[reportArgumentType]
            **({"waits": True} if body.waits else {}),
        )
        return answered(result)

    return router
