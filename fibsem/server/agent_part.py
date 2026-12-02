"""The agent's part of the App Server, handed to it when it starts.

The App Server answers for the instrument and its experiment; what it serves
for an agent (the agent's requests, session, plan, review list, transcript,
evidence, the operator's Agent page, and the second look a playbook asks for)
is written in the agent's layer (`fibsem.server.agent.part`) and handed to
`fibsem.server.server.build_server` by whoever starts the server: the app's
session, a test or an eval run. The App Server never imports it.

Handed nothing, the App Server serves no agent: `NO_AGENT` mounts nothing,
cites no evidence and asks for no second look. The level, Stop and the
blocklist stay the App Server's own (`fibsem.server.auth`): they gate every
call, an agent's or not.
"""

from __future__ import annotations

from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Mapping,
    Optional,
    Protocol,
    Type,
)

from fastapi import APIRouter, FastAPI, Request
from fastapi.routing import APIRoute

if TYPE_CHECKING:
    from fibsem.server.app_context import AppContext

__all__ = ["NO_AGENT", "AgentPart", "NoAgent"]

EVENTS = "events.jsonl"


class AgentPart(Protocol):
    """What the App Server serves for an agent."""

    def mount(
        self,
        app: FastAPI,
        app_context: "AppContext",
        auth: Any,
        mounted: FrozenSet[str],
        refused_path: Callable[[Mapping[str, Any]], Optional[str]],
    ) -> None:
        """Mount the agent's routes on *app*, over *app_context*: its
        requests (run through the server's *mounted* parts, a path argument
        refused as *refused_path* says), session, plan, review list,
        transcript and handoff."""
        ...

    def operator_router(self, operator: Any) -> Optional[APIRouter]:
        """The operator's routes for the agent, over the session's
        *operator* (an ``AgentControl``); None for none."""
        ...

    def evidence_router(
        self, source: Any, route_class: Type[APIRoute]
    ) -> Optional[APIRouter]:
        """``/experiment/evidence`` over *source*; None for none."""
        ...

    def cited_evidence(
        self, source: Any, request: Optional[Request] = None
    ) -> Optional[Dict[str, Any]]:
        """The record of the evidence the agent's call cites; None for none."""
        ...

    def second_looks(self, auth: Any) -> list:
        """The running session's playbook's second looks; none for none."""
        ...

    def flag_unchecked_decision(
        self,
        request: Request,
        experiment_path: Callable[[], Optional[str]],
        item_name: str,
        task_name: str,
        asked_at: Any,
    ) -> None:
        """Put a decision made without the second look it asks for on the
        review list. Never raises."""
        ...

    def record_files(
        self, session_id: Optional[str], experiment: Optional[str]
    ) -> List[Path]:
        """The files the chat and notes are read from, oldest first."""
        ...

    def session_record_file(self, session_id: str) -> Optional[Path]:
        """Where session *session_id*'s own record is written; None for
        nowhere of its own."""
        ...


class NoAgent:
    """The App Server with no agent: nothing mounted, cited or flagged, and
    the experiment's own record the only one."""

    def mount(self, app, app_context, auth, mounted, refused_path) -> None:
        return None

    def operator_router(self, operator) -> None:
        return None

    def evidence_router(self, source, route_class) -> None:
        return None

    def cited_evidence(self, source, request=None) -> None:
        return None

    def second_looks(self, auth) -> list:
        return []

    def flag_unchecked_decision(
        self, request, experiment_path, item_name, task_name, asked_at
    ) -> None:
        return None

    def record_files(
        self, session_id: Optional[str], experiment: Optional[str]
    ) -> List[Path]:
        found = Path(experiment) / EVENTS if experiment else None
        return [found] if found is not None and found.is_file() else []

    def session_record_file(self, session_id: str) -> None:
        return None


NO_AGENT: AgentPart = NoAgent()
