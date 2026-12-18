"""The agent's part of the App Server, handed to it when it starts.

The App Server answers for the instrument and its experiment; what it serves
for an agent (the agent's requests, session, plan, review list, transcript,
evidence and the operator's Agent page) is written in the agent's layer (`fibsem.server.agent.part`) and handed to
`fibsem.server.server.build_server` by whoever starts the server: the app's
session, a test or an eval run. The App Server never imports it.

Handed nothing, the App Server serves no agent: `NO_AGENT` mounts nothing
and cites no evidence. The level, Stop and the
blocklist stay the App Server's own (`fibsem.server.auth`): they gate every
call, an agent's or not.
"""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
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


class AgentPart(Protocol):
    """What the App Server serves for an agent: the routes it mounts, and
    what the App Server's own routes ask of it."""

    # The routes.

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

    # What the App Server's own routes (a decision, a note) ask of the agent.

    def cited_evidence(
        self, source: Any, request: Optional[Request] = None
    ) -> Optional[Dict[str, Any]]:
        """The record of the evidence the agent's call cites; None for none."""
        ...


class NoAgent:
    """The App Server with no agent: nothing mounted or cited."""

    def mount(self, app, app_context, auth, mounted, refused_path) -> None:
        return None

    def operator_router(self, operator) -> None:
        return None

    def evidence_router(self, source, route_class) -> None:
        return None

    def cited_evidence(self, source, request=None) -> None:
        return None


NO_AGENT: AgentPart = NoAgent()
