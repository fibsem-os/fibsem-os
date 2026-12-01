"""The operator's routes: what the agent chip and card do, from outside the window.

The web page (or the operator's own script) messages the agent, sets its level,
stops it, allows or denies an agent asking to connect, and approves or rejects
its request. Each route calls the
:class:`~fibsem.ai.agent.session.AgentControl` function the window's control
calls, so both record the same thing. Behind the operator token only
(``require_operator``): the agent's token is refused, so the agent can't
approve its own request or raise its own level.
"""

import base64
import logging
import os
from dataclasses import asdict
from typing import Any, Dict, Optional, Tuple, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from fibsem import knowledge
from fibsem.ai.agent.catalog import tools_for_capabilities
from fibsem.ai.agent.levels import (
    LEVEL_NAMES,
    LEVEL_TIPS,
    LEVEL_WORDS,
    AgentLevel,
    chip_text,
)
from fibsem.ai.agent.recent import MAX_SIZE as RECENT_MAX
from fibsem.ai.agent.recent import SIZE as RECENT_SIZE
from fibsem.ai.agent.session import MESSAGE_LIMIT, AgentControl
from fibsem.codec import encode
from fibsem.imaging import evidence
from fibsem.imaging.marks import plane_shown
from fibsem.server import files
from fibsem.server.agent import plan as agent_plan
from fibsem.server.agent import review as agent_review
from fibsem.server.agent.customisation import customisation
from fibsem.server.agent.requests import RequestRefused
from fibsem.server.agent.setup import setup_text
from fibsem.server.auth import refusal_error, require_operator
from fibsem.server.bodies import LevelBody, MessageBody, ReasonBody, ReviewAnswerBody
from fibsem.server.knowledge_routes import entry_source, request_instrument
from fibsem.server.parts import served_parts
from fibsem.server.responses import (
    AgentCustomisation,
    AgentStopped,
    AgentView,
    ConnectAskView,
    ConnectionDecided,
    ConnectText,
    EvidenceView,
    LevelOption,
    LevelSet,
    MessageInterrupted,
    MessageSent,
    Picture,
    PictureInfo,
    RecentRows,
    RequestDecided,
    SuggestionCard,
    SuggestionDecided,
    Waiting,
    answer,
)
from fibsem.workflows import examples

logger = logging.getLogger(__name__)


def _text(value: str, key: str, required: bool = True) -> str:
    if required and not value.strip():
        raise refusal_error(422, "missing_field", f"Pass {key!r} as text.")
    return value.strip()


def build_operator_router(agent: AgentControl) -> APIRouter:
    """The operator's side of the agent, under ``/app/agent``."""
    router = APIRouter(prefix="/app/agent", dependencies=[Depends(require_operator())])

    @router.get("", response_model=AgentView)
    def get_agent():
        """The agent as the chip shows it: level, stopped, last heard, the
        client its MCP server named, and the request waiting, if any."""
        auth = agent.host.auth if agent.host is not None else None
        request = agent.current()
        suggestion = agent.suggestion()
        waiting = agent.waiting()
        asking = agent.asking()
        request_view = request.view() if request is not None else None
        return answer(
            AgentView(
                experiment=agent.experiment_name(),
                level=agent.level.value if agent.level is not None else None,
                stopped=bool(auth.stopped) if auth is not None else False,
                last_heard_s=agent.seconds_since_seen(),
                client=agent.client(),
                session=agent.session_line(),
                budget_low=agent.budget_low(),
                request=request_view,
                chip=chip_text(
                    agent.level,
                    encode(request_view) if request_view is not None else None,
                    bool(suggestion),
                ),
                suggestion=SuggestionCard(**suggestion) if suggestion else None,
                now=agent.now(),
                waiting=Waiting(**waiting) if waiting else None,
                # The card's pictures: what each is, and its version to fetch.
                pictures={
                    kind: PictureInfo(
                        picture["caption"],
                        picture["png"] is not None,
                        picture["version"],
                    )
                    for kind in ("request", "suggestion")
                    if (picture := agent.picture(kind)) is not None
                },
                levels=[
                    LevelOption(
                        level.value,
                        LEVEL_NAMES[level],
                        LEVEL_WORDS[level],
                        LEVEL_TIPS[level],
                    )
                    for level in AgentLevel
                ],
                asking=ConnectAskView(**asking) if asking else None,
                facts=[list(fact) for fact in agent.session_facts()],
            )
        )

    @router.get("/connect", response_model=ConnectText)
    def connect():
        """The text the card's "Connect an agent…" copies: pasted into an agent
        on this machine, it registers the MCP server and checks the connection.
        None when the MCP server isn't installed."""
        host = agent.host
        # where an agent connects: the gateway's, for the App Server
        url = getattr(host, "connect_url", host.url) if host is not None else None
        return answer(ConnectText(setup_text(url)))

    @router.get("/customisation", response_model=AgentCustomisation)
    def get_customisation(request: Request):
        """What the agent runs with: the tools this server offers, its skills,
        and subagents, and what it may never touch."""
        app_context = getattr(request.app.state, "app_context", None)
        tools = tools_for_capabilities(
            {
                "routers": {"services": True, "app": app_context is not None},
                "parts": served_parts(app_context),
            }
        )
        return answer(customisation(tools))

    @router.get("/recent", response_model=RecentRows)
    def recent(rows: int = Query(RECENT_SIZE, ge=1, le=RECENT_MAX)):
        """The card's last *rows* rows: the conversation and the agent's
        actions, oldest first, as the card reads them from the record, back
        past an app restart; ``more`` when there are earlier ones."""
        found, more = agent.recent_page(rows)
        return answer(RecentRows(found, more))

    @router.get("/pictures/{kind}", response_model=Picture)
    def get_picture(kind: str):
        """The card's picture of the waiting request or the suggestion, as
        the window drew it: a PNG with its legend, and what it is."""
        picture = agent.picture(kind)
        if picture is None or picture["png"] is None:
            raise refusal_error(404, "not_found", f"No {kind} picture is drawn.")
        return answer(
            Picture(
                base64.b64encode(picture["png"]).decode("ascii"),
                picture["caption"],
                picture["version"],
            )
        )

    @router.get("/evidence/{evidence_id:path}", response_model=EvidenceView)
    def get_evidence(evidence_id: str):
        """A piece of evidence: its image as a preview, and its marks in the
        image's pixels."""
        root = agent.experiment_path()
        try:
            record = evidence.load(lambda: root, evidence_id)
        except evidence.EvidenceRefused as refusal:
            raise HTTPException(
                status_code=refusal.status_code, detail=refusal.detail
            ) from refusal
        image = record.get("image")
        # A fluorescence stack shows the channels it was marked on, and the
        # plane its marks are on.
        plane, marks = plane_shown(record.get("marks"))
        try:
            # No image or no folder is the TypeError answered just below.
            folder, shown = cast(str, root), cast(str, image)
            relative = os.path.relpath(shown, os.path.realpath(folder))
            read = files.read(root, relative, channels=record.get("channels"), z=plane)
        except (TypeError, ValueError, files.FileRefusal) as exc:
            raise refusal_error(
                404, "not_found", f"The evidence image is missing: {exc}"
            ) from exc
        return answer(
            EvidenceView(
                read.get("preview"),
                marks,
                relative.replace(os.sep, "/"),
                record.get("by") or evidence.AGENT,
                record.get("channels"),
                plane,
                _markable(folder, record.get("source") or image),
                evidence.marked_on(record)[1] if record.get("source") else None,
                record.get("answers"),
                record.get("verdict"),
                record.get("judged"),
                evidence.said_of(root, evidence_id)
                if record.get("by") != evidence.OPERATOR
                else None,
            )
        )

    @router.post("/messages", status_code=201, response_model=MessageSent)
    def send_message(request: Request, body: MessageBody):
        # A message with marks may say nothing more.
        text = _text(body.text, "text", required=body.evidence is None)
        if len(text) > MESSAGE_LIMIT:
            raise refusal_error(
                422,
                "too_long",
                f"A message is at most {MESSAGE_LIMIT} characters.",
            )
        marked = asdict(body.evidence) if body.evidence is not None else None
        record = None
        if marked is not None:
            # The image the operator marked for the agent, kept in the
            # experiment as the agent's own evidence is.
            # Kept as an example in the knowledge base: of the session's
            # sample, its playbook or this microscope.
            if marked.get("keep") and not examples.said(marked):
                raise refusal_error(
                    422,
                    "invalid",
                    "An example says good or bad of something: the picture, a "
                    "pick or a mark.",
                )
            under = (
                _kept_under(request, marked.get("keep"), marked.get("sample"))
                if marked.get("keep")
                else None
            )
            try:
                record = evidence.save(
                    agent.experiment_path,
                    image=marked.get("image"),
                    marks=marked.get("marks"),
                    channels=marked.get("channels"),
                    by=evidence.OPERATOR,
                    answers=marked.get("answers"),
                    verdict=marked.get("verdict"),
                    judged=marked.get("judged"),
                )
            except evidence.EvidenceRefused as refusal:
                raise HTTPException(
                    status_code=refusal.status_code, detail=refusal.detail
                ) from refusal
            if under is not None:
                _keep_example(request, record, under, text)
        message_id = agent.message(text, evidence=record, run=body.run)
        if message_id is None:
            raise refusal_error(
                409,
                "not_recording",
                "Nothing is recording, so the agent can't hear a message.",
            )
        evidence_id = record["evidence_id"] if record is not None else None
        return answer(MessageSent(message_id, evidence_id), status_code=201)

    @router.post("/review/{item_id}/answer")
    def answer_review(request: Request, item_id: str, body: ReviewAnswerBody):
        """The operator's answer to a review item: one of its options, a note
        and marks on one of its pictures. It reaches the agent as a message
        naming the item."""
        session = request.app.state.auth.agent_session or {}
        session_id = session.get("session_id")
        store = agent_review.store_of(request, agent.experiment_path)
        # An answer given already may be changed: the new one counts.
        item = agent_review.answerable_item(store, session_id, item_id)
        if body.choice not in item["options"]:
            raise refusal_error(422, "invalid", f"choice is one of {item['options']}.")
        note = body.note.strip()
        if len(note) > agent_review.MAX_NOTE:
            raise refusal_error(
                422,
                "too_long",
                f"A note is at most {agent_review.MAX_NOTE} characters.",
            )
        record = None
        if body.evidence is not None:
            marked = asdict(body.evidence)
            try:
                record = evidence.save(
                    agent.experiment_path,
                    image=marked.get("image"),
                    marks=marked.get("marks"),
                    channels=marked.get("channels"),
                    by=evidence.OPERATOR,
                )
            except evidence.EvidenceRefused as refusal:
                raise HTTPException(
                    status_code=refusal.status_code, detail=refusal.detail
                ) from refusal
        # Accepting finished work, with nothing to add, is kept on the list
        # but not told: the agent has nothing to do with it. A change of an
        # answer the agent was told is always told.
        before = dict(item["answer"]) if item.get("answer") else None
        quiet = (
            item["level"] == "done"
            and body.choice == "Accept"
            and not note
            and record is None
            and not (before and before.get("message_id"))
        )
        # Saved first: an answer the list can't keep is refused, not told.
        answered = store.answer(
            session_id,
            item_id,
            {
                "choice": body.choice,
                "note": note,
                "evidence": record["evidence_id"] if record else None,
                "message_id": None,
                "at": agent_review.now(),
            },
        )
        message_id = None
        if not quiet:
            text = agent_review.answered_text(item, body.choice, note, before)
            try:
                message_id = agent.message(text, evidence=record)
            except Exception:  # noqa: BLE001 - the answer is kept: say it wasn't told
                logger.warning(
                    "could not tell the agent of review %s", item_id, exc_info=True
                )
            if message_id is not None:
                try:
                    store.told(session_id, item_id, message_id)
                except HTTPException:  # the answer is kept; only its link is not
                    logger.warning("could not note the message of review %s", item_id)
        return {**store.view(answered), "told": message_id is not None}

    @router.post("/messages/{message_id}/interrupt", response_model=MessageInterrupted)
    def interrupt_for_message(message_id: str):
        """Interrupt now: cut the agent's turn short so it reads the message
        *message_id* now instead of when the turn ends."""
        if not agent.interrupt(message_id):
            raise refusal_error(
                409,
                "not_recording",
                "Nothing is recording, so the agent can't hear it.",
            )
        return answer(MessageInterrupted(message_id))

    @router.put("/level", response_model=LevelSet)
    def set_level(body: LevelBody):
        try:
            level = AgentLevel(_text(body.level, "level").lower())
        except ValueError as exc:
            names = ", ".join(level.value for level in AgentLevel)
            raise refusal_error(
                422, "bad_level", f"The level is one of {names}."
            ) from exc
        why_not = agent.set_level(level)
        if why_not is not None:
            raise refusal_error(409, "level_refused", why_not)
        return answer(LevelSet(level.value))

    @router.post("/stop", response_model=AgentStopped)
    def stop_agent():
        """Stop agent: down to Watch, and stop what it is doing on the microscope."""
        stopped = agent.stop()
        level = agent.level.value if agent.level is not None else None
        return answer(AgentStopped(stopped, level))

    @router.post("/connections/{ask_id}/allow", response_model=ConnectionDecided)
    def allow_connection(ask_id: str):
        """Allow the agent asking to connect, as the card's Allow: a token of
        its own, listed with Unpair."""
        try:
            name = agent.allow_connection(ask_id)
        except LookupError as exc:
            raise refusal_error(404, "not_found", str(exc)) from exc
        return answer(ConnectionDecided(ask_id, True, name))

    @router.post("/connections/{ask_id}/deny", response_model=ConnectionDecided)
    def deny_connection(ask_id: str, body: Optional[ReasonBody] = None):
        """Refuse the agent asking to connect, with the operator's reason."""
        reason = _text(body.reason if body else "", "reason", required=False)
        try:
            agent.deny_connection(ask_id, reason)
        except LookupError as exc:
            raise refusal_error(404, "not_found", str(exc)) from exc
        return answer(ConnectionDecided(ask_id, False))

    def _keep_example(
        request: Request,
        record: Dict[str, Any],
        under: Tuple[str, Optional[str]],
        text: str,
    ) -> None:
        root = agent.experiment_path()
        answered = (
            evidence.find(root, record["answers"]) if record.get("answers") else None
        )
        try:
            examples.keep(
                record,
                answered,
                under,
                message=text,
                task=agent.citing(record["answers"]) if answered else None,
                root=root,
                instrument=request_instrument(request),
                source=entry_source(request, root, None),
            )
        except (knowledge.KnowledgeError, ValueError) as error:
            raise refusal_error(
                422, "invalid", f"Couldn't keep it as an example: {error}"
            ) from error

    def _store() -> None:
        if agent.requests is None:
            raise refusal_error(
                409, "no_server", "The App Server isn't serving the agent."
            )

    @router.post("/requests/{request_id}/approve", response_model=RequestDecided)
    def approve_request(request_id: str):
        _store()
        try:
            agent.approve(request_id)
        except RequestRefused as refusal:
            raise HTTPException(
                status_code=refusal.status_code, detail=refusal.detail
            ) from refusal
        return answer(RequestDecided(request_id, True))

    @router.post("/requests/{request_id}/reject", response_model=RequestDecided)
    def reject_request(request_id: str, body: Optional[ReasonBody] = None):
        _store()
        reason = _text(body.reason if body else "", "reason", required=False)
        try:
            agent.reject(request_id, reason)
        except RequestRefused as refusal:
            raise HTTPException(
                status_code=refusal.status_code, detail=refusal.detail
            ) from refusal
        return answer(RequestDecided(request_id, False))

    @router.post("/suggestions/{proposal_id}/approve", response_model=SuggestionDecided)
    def approve_suggestion(proposal_id: str):
        """Decide the proposal as the agent suggested, as the card's Approve."""
        return _decided(agent.approve_suggestion(proposal_id), proposal_id)

    @router.post("/suggestions/{proposal_id}/decline", response_model=SuggestionDecided)
    def decline_suggestion(proposal_id: str, body: Optional[ReasonBody] = None):
        """Drop the suggestion with the operator's reason, as the card's
        Decline; the proposal stays pending."""
        reason = _text(body.reason if body else "", "reason", required=False)
        return _decided(agent.decline_suggestion(proposal_id, reason), proposal_id)

    return router


def _decided(result: Any, proposal_id: str) -> Any:
    if not result.applied:
        status = 422 if result.error_type == "invalid_value" else 409
        raise refusal_error(status, result.error_type or "not_decided", result.reason)
    return answer(SuggestionDecided(proposal_id, True))


# The images the operator can mark: saved beam images and stacks, and pictures.
_MARKABLE = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


def _sample(request: Request, named: Any = None) -> Optional[str]:
    """The session's sample as the plan answers it: the one its Brief names,
    else the open experiment's. With none, *named*, the one the operator
    names with Keep as example, becomes the experiment's."""
    store = getattr(request.app.state, "agent_plan", None)
    if store is None:
        return None
    found = (request.app.state.auth.agent_session or {}).get("session_id")
    sections = store.current(found if isinstance(found, str) else None)
    sample = agent_plan.sample(sections) or store.experiment_sample()
    if sample is None and isinstance(named, str) and named.strip():
        sample = " ".join(named.split())[:200]
        store.set_experiment_sample(sample)
    return sample


def _playbook(request: Request) -> Optional[str]:
    """The playbook the running agent session said it runs, or None."""
    playbook = (request.app.state.auth.agent_session or {}).get("playbook")
    name = playbook.get("name") if isinstance(playbook, dict) else None
    return name if isinstance(name, str) and name else None


def _kept_under(request: Request, keep: Any, named: Any) -> Tuple[str, Optional[str]]:
    """Where *keep* keeps an example: ``sample``, ``playbook`` or
    ``instrument`` as the knowledge sections, or True for the session's
    sample when there is one, else this microscope. *named* names the sample
    when none is (`_sample`)."""
    if keep is True:
        sample = _sample(request, named)
        return (knowledge.SAMPLE, sample) if sample else (knowledge.INSTRUMENT, None)
    if keep == knowledge.SAMPLE:
        sample = _sample(request, named)
        if sample is None:
            raise refusal_error(
                409,
                "no_sample",
                "No sample is named yet, so there is nothing to keep it under: "
                "name the sample, or keep it under the instrument.",
            )
        return knowledge.SAMPLE, sample
    if keep == knowledge.PLAYBOOK:
        playbook = _playbook(request)
        if playbook is None:
            raise refusal_error(
                409,
                "no_playbook",
                "The agent runs no playbook, so there is nothing to keep it under.",
            )
        return knowledge.PLAYBOOK, playbook
    if keep == knowledge.INSTRUMENT:
        return knowledge.INSTRUMENT, None
    raise refusal_error(
        422, "invalid", "keep is true, or one of sample, playbook, instrument."
    )


def _markable(root: str, image: Optional[str]) -> Optional[str]:
    """*image* inside the experiment at *root*, when it is one the operator
    can mark: a beam image, a fluorescence stack, or a picture (PNG, JPEG);
    None otherwise."""
    if not image or not image.lower().endswith(_MARKABLE):
        return None
    if not os.path.isfile(image):
        return None
    relative = os.path.relpath(image, os.path.realpath(root))
    return None if relative.startswith("..") else relative.replace(os.sep, "/")
