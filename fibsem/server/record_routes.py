"""The record, as routes: the event long-poll, and the notes and messages put
on the record.

One router over a *source*: the App Server's app context
(`fibsem.server.app_context.AppContext`), or the Agent Server's
(`fibsem.server.agent.host.AgentHost`). Each source answers

- ``events(since, timeout, after=None)``: the long-poll's answer;
- ``add_note(text, item_name=None, evidence=None)`` and
  ``add_message(text, item_name=None, reply_to=None, evidence=None, waits=False)``:
  the record, or a `Refusal`;
- ``experiment_path``: where evidence is read from; None for none;
- ``notes(tags, each)``: the newest notes of each tag (`fibsem.server.notes`).

The evidence a note or a message cites is the agent's
(`fibsem.server.agent.record`): the router is handed how to read it.
"""

from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Type

from fastapi import APIRouter, Query, Request
from fastapi.routing import APIRoute

from fibsem.api.responses import Events, Recorded, Refusal, TaggedNotes
from fibsem.server.auth import refusal_error
from fibsem.server.bodies import NoteBody, OperatorMessageBody
from fibsem.server.notes import MAX_EACH, NotesRefused
from fibsem.workflows.events.text import note_asked, with_text

# The long-poll's ceiling: a parked poll holds a threadpool worker, so the
# transport owns it.
MAX_POLL_S = 30.0
# A note's or a message's longest text.
MAX_NOTE = 4000


class RecordSource(Protocol):
    @property
    def experiment_path(self) -> Optional[str]: ...

    def events(
        self, since: int = 0, timeout: float = 0.0, after: Optional[str] = None
    ) -> Dict[str, Any]: ...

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


def build_record_router(
    source: RecordSource,
    route_class: Type[APIRoute] = APIRoute,
    cited: Cited = cites_nothing,
) -> APIRouter:
    """``/events``, ``/experiment/notes`` and ``/experiment/messages`` over
    *source*, for the including router's prefix (``/app``) and gate. *cited*
    reads the evidence a note or a message cites."""
    router = APIRouter(route_class=route_class)

    @router.get("/events", response_model=Events)
    def events(
        since: int = 0,
        timeout: float = 0.0,
        after: Optional[str] = None,
        text: bool = False,
    ):
        # A long-poll: parks up to `timeout` seconds waiting for news.
        # `after` is an event id, in place of `since`, and reaches back past
        # a restart. `text` adds what each record says, in words, for a page.
        timeout = min(max(timeout, 0.0), MAX_POLL_S)
        if after:
            answer = source.events(since=since, timeout=timeout, after=after)
        else:
            answer = source.events(since=since, timeout=timeout)
        return described(answer) if text else answer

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
