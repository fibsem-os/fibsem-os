"""What an agent the Hub runs may read of the other agent sessions.

Two reads, the same the Sessions page shows: the list of sessions on this hub
computer and on every paired instrument, and one session with its plan. An
agent signs in with the token the Hub already gave it (its gateway's for an
instrument, its own Agent Server's with none): no other key is made. Only an
agent whose playbook names ``hub`` in its ``mcp`` is let in, and only while
it runs here; an agent a microscope computer's gateway runs has no way in.

No transcripts, no files beyond a session's plan, no tokens and no settings:
what a session was given (data folders, connectors) stays on the page. The
reads change nothing, and nothing an agent reads here is an operator's word.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from fastapi import Depends, FastAPI, HTTPException
from starlette.requests import HTTPConnection

from fibsem.ai.agent.manager import find_folder
from fibsem.hub import sessions as hub_sessions
from fibsem.hub.hub import Hub
from fibsem.hub.marks import Marks
from fibsem.server.auth import _bearer_token

__all__ = ["FIELDS", "PLAN_MAX", "see_routes", "session_get", "session_list"]

# What a row says: enough to know who is doing what, where and how it went.
FIELDS = (
    "session_id",
    "title",
    "instrument",
    "runs_on",
    "status",
    "status_reason",
    "started",
    "ended",
    "last_active",
    "playbook",
    "goal",
    "who",
    "spent_usd",
)
# A plan longer than this is cut, and says so.
PLAN_MAX = 20_000
CUT = "\n\n[cut: the plan is longer than this]"


def _row(row: Dict[str, Any]) -> Dict[str, Any]:
    return {name: row.get(name) for name in FIELDS}


def session_list(
    hub: Hub, root: Path, marks: Optional[Marks], limit: int
) -> Dict[str, Any]:
    """``{sessions, unread, more}``: the newest *limit* sessions, here and on
    each paired instrument, each with `FIELDS` only."""
    found = hub_sessions.list_sessions(hub, root, limit, marks)
    return {
        "sessions": [_row(row) for row in found["sessions"]],
        "unread": found["unread"],
        "more": found["more"],
    }


def _plan(root: Path, session_id: str) -> Optional[str]:
    folder = find_folder(session_id, root)
    path = folder / "agent" / f"plan-{session_id}.md" if folder else None
    if path is None or not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    return text if len(text) <= PLAN_MAX else text[:PLAN_MAX] + CUT


def session_get(
    hub: Hub, root: Path, marks: Optional[Marks], session_id: str
) -> Optional[Dict[str, Any]]:
    """Session *session_id*, as `session_list` has it, with its ``plan``:
    the plan's text for a session on this hub computer, else None and
    ``plan_why``. None when no list has it."""
    found = hub_sessions.list_sessions(hub, root, hub_sessions.SESSIONS_MAX, marks)
    row = next(
        (r for r in found["sessions"] if r.get("session_id") == session_id), None
    )
    if row is None:
        return None
    answer = _row(row)
    if row.get("runs_on") == hub_sessions.HUB_PC:
        answer["plan"] = _plan(root, session_id)
        if answer["plan"] is None:
            answer["plan_why"] = "It has written no plan."
    else:
        answer["plan"] = None
        answer["plan_why"] = (
            f"Its plan is kept on {row.get('instrument')}'s computer, "
            "which the Hub doesn't read."
        )
    return answer


def _refused(status: int, error_type: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"error_type": error_type, "message": message})


def see_routes(
    app: FastAPI,
    hub: Hub,
    root: Path,
    marks: Optional[Marks],
    caller: Callable[[Optional[str]], Optional[Tuple[str, bool]]],
) -> None:
    """``GET /hub/agent-sessions`` and ``GET /hub/agent-sessions/{id}``, for
    an agent this Hub runs. *caller* answers, for a token, the session it
    belongs to and whether that session's playbook names ``hub``; None for a
    token no running agent here holds."""

    def agent(request: HTTPConnection) -> str:
        known = caller(_bearer_token(request))
        if known is None:
            raise _refused(
                401,
                "unauthorized",
                "Only an agent this Hub runs reads the sessions here.",
            )
        session_id, sees = known
        if not sees:
            raise _refused(
                403,
                "not_granted",
                "This agent's playbook doesn't name hub in its mcp.",
            )
        return session_id

    @app.get("/hub/agent-sessions")
    def agent_session_list(limit: int = 20, who: str = Depends(agent)) -> dict:
        return session_list(hub, root, marks, max(1, min(int(limit), 50)))

    @app.get("/hub/agent-sessions/{session_id}")
    def agent_session_get(session_id: str, who: str = Depends(agent)) -> dict:
        answer = session_get(hub, root, marks, session_id)
        if answer is None:
            raise _refused(
                404, "no_session", f"No session {session_id} on the Hub's list."
            )
        return answer
