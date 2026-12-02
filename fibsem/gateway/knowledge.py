"""``/app/knowledge``: the knowledge base (`fibsem.knowledge`) over HTTP, on the
gateway. What was learned on this microscope outlives every session and every
app, so the gateway serves it, up with no app and no agent running.

Reads and writes at Watch, the agent's and the operator's alike; a write says
which of them made it, from the caller's token. The gateway takes the agent's
token here only, and checks it as the server it belongs to does: the App
Server, or the Agent Server while no app runs, must accept it at Watch
(``GET /capabilities``), and its refusal is answered as it made it. A paired Hub reads, as it did through the app.
Keeping, resolving and removing an entry are the operator's only.

Images a write cites are paths in the open experiment, copied in as it is
written; the entry keeps the experiment's name as its session tag and the
microscope's as its instrument tag, never a path. Those come from the running
app (``GET /app/context``); with no app, an entry has none of them.
"""

from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.requests import HTTPConnection

from fibsem.server.auth import _bearer_token, refusal_error
from fibsem.server.knowledge_routes import build_knowledge_router

CONTEXT = "/app/context"

# None when the server the agent's token belongs to takes it at Watch, else
# its refusal's status and detail (`fibsem.gateway.passthrough.PassThrough.refusal`).
Accepts = Callable[[str], Awaitable[Optional[Tuple[int, dict]]]]
# The running app's answer to GET *path*: None with no app, {} when it didn't
# answer (`fibsem.gateway.passthrough.PassThrough.ask_app`).
AskApp = Callable[[str, str], Awaitable[Optional[dict]]]


def _caller(accepts: Optional[Accepts], hub_reads: bool):
    """The dependency: the operator; a paired Hub when *hub_reads*; or an
    agent whose server accepts its token at Watch."""

    async def dependency(request: HTTPConnection) -> None:
        auth = request.app.state.auth
        token = _bearer_token(request)
        if auth.is_operator(token):
            return
        if token is None:
            raise refusal_error(401, "unauthorized", "Pair with the gateway first.")
        if auth.hub(token) is not None:
            if hub_reads:
                return
            raise refusal_error(403, "not_from_a_hub", "A Hub only reads knowledge.")
        if accepts is None:
            raise refusal_error(401, "unauthorized", "Pair with the gateway first.")
        refused = await accepts(f"Bearer {token}")
        if refused is not None:
            raise HTTPException(refused[0], detail=refused[1])

    return dependency


def _operator_only(accepts: Optional[Accepts]):
    """The dependency: the operator's token; an agent's is refused 403, as the
    App Server refuses it."""

    async def dependency(request: HTTPConnection) -> None:
        auth = request.app.state.auth
        token = _bearer_token(request)
        if auth.is_operator(token):
            return
        if token is not None and accepts is not None:
            if await accepts(f"Bearer {token}") is None:
                raise refusal_error(
                    403, "operator_only", "Only the operator keeps or removes entries."
                )
        raise refusal_error(401, "unauthorized", "Pair with the gateway first.")

    return dependency


def gateway_knowledge_router(
    accepts: Optional[Accepts] = None, ask_app: Optional[AskApp] = None
) -> APIRouter:
    """*accepts* checks an agent's token with its server; *ask_app* asks the
    running app for the open experiment, its sample and the microscope."""

    async def app_said(request: Request) -> Dict[str, Any]:
        if ask_app is None:
            return {}
        said = await ask_app(CONTEXT, request.headers.get("authorization") or "")
        if said == {}:
            # A running app that doesn't answer: never a write saved untagged.
            raise refusal_error(
                503,
                "app_not_answering",
                "The app is running but didn't answer for the open experiment: "
                "try again.",
            )
        return said or {}

    return build_knowledge_router(
        [Depends(_caller(accepts, hub_reads=True))],
        [Depends(_caller(accepts, hub_reads=False))],
        [Depends(_operator_only(accepts))],
        app_said,
    )
