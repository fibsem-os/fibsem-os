"""The agent's record, as routes: the event long-poll it wakes on, and the
notes and messages it puts on the record.

One router over a *source*: the App Server's app context
(`fibsem.server.app_context.AppContext`), or the agent host's
(`fibsem.server.agent.host.AgentHost`). Each source answers

- ``events(since, timeout, after=None)``: the long-poll's answer;
- ``event(event_id)``: one record, held or from the record's files; None when
  neither has it;
- ``add_note(text, item_name=None, evidence=None)``,
  ``add_message(text, item_name=None, reply_to=None, evidence=None, waits=False)`` and
  ``add_evidence(item_name, save)``: the record, or a `Refusal`;
- ``experiment_path``: where evidence is kept and read from; None for none;
- ``notes(tags, each)``: the newest notes of each tag (`notes.latest_notes`).
"""

import functools
import time
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Type

import anyio
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.routing import APIRoute

from fibsem.api.responses import Events, OneEvent, Recorded, Refusal, TaggedNotes
from fibsem.imaging import evidence
from fibsem.server.access.calls import current_call, from_headers
from fibsem.server.agent.notes import MAX_EACH, NotesRefused
from fibsem.server.auth import refusal_error
from fibsem.server.bodies import EvidenceBody, NoteBody, OperatorMessageBody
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

    def add_evidence(
        self, item_name: Optional[str], save: Callable[[], Dict[str, Any]]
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


def evidence_refused(refusal: evidence.EvidenceRefused) -> HTTPException:
    return HTTPException(status_code=refusal.status_code, detail=refusal.detail)


def cited_evidence(
    source: Any, request: Optional[Request] = None
) -> Optional[Dict[str, Any]]:
    """The record of the evidence the agent's call cites
    (`fibsem.api.headers.EVIDENCE_HEADER`); None when it cites none. The App Server names
    the call for every route; a server that doesn't (the agent host) passes
    the *request*, whose headers name it."""
    call = current_call()
    if call is None and request is not None:
        call = from_headers(request.headers)
    if call is None or not call.evidence:
        return None
    try:
        return evidence.load(lambda: source.experiment_path, call.evidence)
    except evidence.EvidenceRefused as refusal:
        raise evidence_refused(refusal) from refusal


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


def _answered(result: Any) -> Any:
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
    source: RecordSource, route_class: Type[APIRoute] = APIRoute
) -> APIRouter:
    """``/events``, ``/experiment/notes``, ``/experiment/messages`` and
    ``/experiment/evidence`` over
    *source*, for the including router's prefix (``/app``) and gate."""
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
        cited = cited_evidence(source, request)
        result = source.add_note(
            text,
            item_name,
            **({"evidence": cited["evidence_id"]} if cited else {}),
        )
        return _answered(result)

    @router.post("/experiment/messages", response_model=Recorded)
    def add_message(request: Request, body: OperatorMessageBody):
        # The agent's message to the operator, on the record as a note to
        # them. Like a note, it changes nothing.
        text, item_name = _note_body(body)
        cited = cited_evidence(source, request)
        result = source.add_message(
            text,
            item_name,
            body.reply_to,
            **({"evidence": cited["evidence_id"]} if cited else {}),  # pyright: ignore[reportArgumentType]
            **({"waits": True} if body.waits else {}),
        )
        return _answered(result)

    @router.post("/experiment/evidence", response_model=Recorded)
    def add_evidence(body: EvidenceBody):
        # What the agent judged from, kept where the source keeps its record:
        # an image of the experiment's or one it made (uploaded, saved
        # there), with marks on it. Changes nothing, like a note.
        item_name = body.item_name

        def save() -> Dict[str, Any]:
            return evidence.save(
                lambda: source.experiment_path,
                image=body.image,
                upload=body.upload,
                marks=body.marks,
                source=body.source,
                item_name=item_name,
            )

        try:
            result = source.add_evidence(item_name, save)
        except evidence.EvidenceRefused as refusal:
            raise evidence_refused(refusal) from refusal
        return _answered(result)

    return router
