"""One agent the Hub runs asking another a question, and reading its answer.

An agent whose playbook names ``hub`` may ask a running agent with no
instrument on this Hub a question: the line reaches that agent at its next
turn as from the asker, never as the operator's word, so it approves nothing
and changes no level. The asked agent answers in its own chat, as a message,
and the asker reads that answer here. Both chats show the question and the
answer. Questions only, one at a time: a question ends with ``?``, and an
agent asks the same agent at most once every `ASK_EVERY_S`.

An instrument's agent is not asked here yet: its messages go through its
App Server, which takes only the operator's.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException
from starlette.requests import HTTPConnection

from fibsem.acting import ActorKind
from fibsem.hub.agents import HubAgents
from fibsem.hub.history import AGENT as HISTORY_AGENT
from fibsem.hub.history import HubHistory
from fibsem.server.auth import _bearer_token
from fibsem.workflows.actions import NOTE, is_message

__all__ = ["ASK_EVERY_S", "QUESTION_MAX", "Asking", "build_ask_router"]

# One question to the same agent at most this often.
ASK_EVERY_S = 30 * 60
QUESTION_MAX = 500
ANSWER_MAX = 4000


def _refused(status: int, error_type: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"error_type": error_type, "message": message})


class Asking:
    """The questions agents here ask each other. *tell(session_id, text,
    sender)* gives a running session a line and answers its id
    (`fibsem.hub.persistent.PersistentAgents.tell`); *name_of(session_id)*
    names a persistent agent's session."""

    def __init__(
        self,
        agents: HubAgents,
        tell: Callable[[str, str, str], Optional[str]],
        history: Optional[HubHistory] = None,
        name_of: Callable[[str], Optional[str]] = lambda session_id: None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._agents = agents
        self._tell = tell
        self._history = history
        self._name_of = name_of
        self._clock = clock
        self._lock = threading.Lock()
        # (asker, asked): when, and the question's line id.
        self._asked: Dict[Tuple[str, str], Tuple[float, str]] = {}

    def _host(self, session_id: str) -> Any:
        servers = self._agents.servers
        server = servers.get(session_id) if servers is not None else None
        return server.state.host if server is not None else None

    def ask(self, asker: str, session_id: str, question: str) -> Dict[str, Any]:
        """Ask *session_id* *question* for *asker*: ``{asked, id}``."""
        question = str(question or "").strip()
        if not question.endswith("?") or len(question) > QUESTION_MAX:
            raise _refused(
                422,
                "not_a_question",
                f"Ask one question, ending with ?, of at most {QUESTION_MAX} "
                "characters: no instructions.",
            )
        if session_id == asker:
            raise _refused(422, "own_session", "That is your own session.")
        if self._host(session_id) is None:
            raise _refused(
                409,
                "not_here",
                f"{session_id} isn't an agent with no instrument running on "
                "this Hub: only those can be asked, for now. Read its "
                "session instead.",
            )
        with self._lock:
            last = self._asked.get((asker, session_id))
            now = self._clock()
            if last is not None and now - last[0] < ASK_EVERY_S:
                wait = int((ASK_EVERY_S - (now - last[0])) // 60) + 1
                raise _refused(
                    429,
                    "asked_lately",
                    f"You asked it {int((now - last[0]) // 60)} min ago: read its "
                    f"answer, or ask again in {wait} min.",
                )
            name = self._name_of(asker)
            sender = f"the agent {name}" if name else f"the agent of session {asker}"
            line = (
                f"{question} (A question for you: answer it in one message to "
                "the operator, which it reads there.)"
            )
            line_id = self._tell(session_id, line, sender)
            if line_id is None:
                raise _refused(409, "not_here", f"{session_id} can't be told now.")
            self._asked[(asker, session_id)] = (now, line_id)
        if self._history is not None:
            self._history.write(
                HISTORY_AGENT, f"Asked {session_id}: {question}", sender, None, True
            )
        return {"asked": session_id, "id": line_id}

    def answer(self, asker: str, session_id: str) -> Dict[str, Any]:
        """``{asked, question_id, answers}``: what *session_id* said to the
        operator after *asker*'s last question; empty while it hasn't."""
        with self._lock:
            last = self._asked.get((asker, session_id))
        if last is None:
            raise _refused(
                404, "not_asked", f"You haven't asked {session_id} anything."
            )
        host = self._host(session_id)
        answers: List[str] = []
        if host is not None:
            events = host.buffer.events_since(0)["events"]
            seq = next(
                (
                    e["seq"]
                    for e in events
                    if (e.get("payload") or {}).get("id") == last[1]
                ),
                None,
            )
            for event in events:
                if (
                    seq is not None
                    and event["seq"] > seq
                    and event.get("kind") == NOTE
                    and event.get("actor") == ActorKind.agent.value
                    and is_message(event)
                ):
                    answers.append(str(event["payload"].get("text") or "")[:ANSWER_MAX])
        return {"asked": session_id, "question_id": last[1], "answers": answers[:3]}


def build_ask_router(
    asking: Asking,
    caller: Callable[[Optional[str]], Optional[Tuple[str, bool]]],
) -> APIRouter:
    """``POST /hub/agent-sessions/{id}/ask`` and ``GET .../answer``, for an
    agent this Hub runs whose playbook names ``hub`` (`fibsem.hub.see`)."""
    router = APIRouter()

    def agent(request: HTTPConnection) -> str:
        known = caller(_bearer_token(request))
        if known is None or not known[1]:
            raise _refused(
                403,
                "not_granted",
                "Only an agent this Hub runs, whose playbook names hub, asks here.",
            )
        return known[0]

    @router.post("/hub/agent-sessions/{session_id}/ask")
    def agent_session_ask(
        session_id: str, body: Dict[str, Any], who: str = Depends(agent)
    ) -> dict:
        return asking.ask(who, session_id, str((body or {}).get("question") or ""))

    @router.get("/hub/agent-sessions/{session_id}/answer")
    def agent_session_answer(session_id: str, who: str = Depends(agent)) -> dict:
        return asking.answer(who, session_id)

    return router
