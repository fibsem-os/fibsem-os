"""A microscope computer asks a Device Server to pair (``POST /pair/ask``).

The ask is passed on to the gateway on this computer, where the operator
allows or denies it under Waiting for you (`fibsem.gateway.peers`); the
answer comes back the same way. So pairing reaches the Device Server the way
its devices do, through its SSH tunnel or on the lab network, and nothing new
listens. The Device Server proves the ask is its own with its token, so the
gateway can trust the address it says the ask came from.

``--pair`` and its code stay the way to pair when no gateway runs here.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional, Tuple

from fastapi import APIRouter, Depends, Request

from fibsem.api.discovery import GATEWAY_PORT, read_gateway_file
from fibsem.server.auth import refusal_error
from fibsem.server.pairing_routes import _same_origin

logger = logging.getLogger(__name__)

__all__ = ["ASK_ROUTE", "build_pair_ask_router"]

ASK_ROUTE = "/pair/ask"
# The gateway's route the ask goes on to, and the longest one call waits.
GATEWAY_ROUTE = "/gateway/peers/ask"
WAIT_S = 20.0


def _gateway_url() -> str:
    running = read_gateway_file()
    if running is not None:
        return str(running["url"]).rstrip("/")
    return f"http://127.0.0.1:{GATEWAY_PORT}"


def _post(url: str, body: dict, token: str, timeout: float) -> Tuple[int, Any]:
    import httpx

    r = httpx.post(
        url,
        json=body,
        headers={"Authorization": f"Bearer {token}"},
        timeout=timeout,
    )
    try:
        answer = r.json()
    except ValueError:
        answer = None
    return r.status_code, answer


def build_pair_ask_router(
    token: str,
    gateway_url: Callable[[], str] = _gateway_url,
    post: Callable[[str, dict, str, float], Tuple[int, Any]] = _post,
) -> APIRouter:
    """``POST /pair/ask``, passed on to this computer's gateway with the
    Device Server's own *token*."""
    router = APIRouter()

    @router.post(ASK_ROUTE, dependencies=[Depends(_same_origin)])
    def ask(request: Request, body: Optional[Dict[str, Any]] = None) -> Any:
        """Unauthenticated: ask to pair, ``{name, id?, wait_s?}``. Nothing
        comes back until the operator at this computer allows it:
        ``{state: waiting, id}`` to ask again with, then ``allowed`` with
        the tokens, to that id only, or ``denied``."""
        body = body or {}
        try:
            wait_s = min(WAIT_S, max(0.0, float(body.get("wait_s", WAIT_S))))
        except (TypeError, ValueError):
            wait_s = WAIT_S
        forward = {
            "name": str(body.get("name") or ""),
            "id": str(body.get("id") or "") or None,
            "wait_s": wait_s,
            "origin": request.client.host if request.client else "unknown",
        }
        try:
            status, answer = post(
                gateway_url() + GATEWAY_ROUTE, forward, token, wait_s + 10.0
            )
        except Exception as error:  # noqa: BLE001 - said to the asker
            logger.info("No gateway here to take a pairing ask: %s", error)
            raise refusal_error(
                503,
                "no_gateway",
                "No gateway runs at the device computer to allow it: start "
                "it there, or pair with the code --pair shows.",
            ) from None
        if status != 200 or not isinstance(answer, dict):
            detail = answer.get("detail") if isinstance(answer, dict) else None
            message = detail.get("message") if isinstance(detail, dict) else None
            raise refusal_error(
                status if status >= 400 else 502,
                (detail or {}).get("error_type", "not_asked")
                if isinstance(detail, dict)
                else "not_asked",
                message or f"The gateway at the device computer answered {status}.",
            )
        return answer

    return router
