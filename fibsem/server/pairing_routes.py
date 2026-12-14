"""Pairing's routes: a computer pairs with the code (``/pair``), an agent on
this PC asks to connect with the discovery file's token (``/connect``), and the
operator opens pairing, sees the paired computers and unpairs one
(``/pairing``). See `fibsem.server.pairing` and `fibsem.server.connections`."""

from ipaddress import ip_address
from typing import Callable, List, Optional, Tuple
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, Request
from starlette.requests import HTTPConnection

from fibsem.server.auth import (
    AuthConfig,
    client_from_user_agent,
    refusal_error,
    require_operator,
)
from fibsem.server.bodies import (
    ConnectBody,
    GrantsBody,
    OpenPairingBody,
    PairBody,
    SwitchBody,
)
from fibsem.server.connections import ASK_WAIT_S
from fibsem.server.pairing import SWITCH_MODES, Pairing, PairingRefused

__all__ = ["build_pairing_router"]

# What a paired computer may be granted beyond its role, unless the server
# names its own.
GRANTS = (SWITCH_MODES,)
# Refuses (raises) a caller who may not give these grants.
MayGrant = Callable[[HTTPConnection, Tuple[str, ...]], None]


def _same_origin(request: Request) -> None:
    """Refuse a page from another site: pairing answers a token, and a browser
    sends no CORS check for a simple POST."""
    origin = request.headers.get("origin")
    if origin is None:
        return
    if urlsplit(origin).netloc != request.headers.get("host"):
        raise refusal_error(
            403, "browser_refused", "Pairing refuses another site's page."
        )


def _loopback(request: Request) -> bool:
    """Whether the request came from this PC's loopback address: the peer's,
    never what the body says."""
    try:
        # No peer is the AttributeError caught below.
        return ip_address(request.client.host).is_loopback  # pyright: ignore[reportOptionalMemberAccess]
    except (AttributeError, ValueError):
        return False


def _pairing(auth: AuthConfig) -> Pairing:
    if auth.pairing is None:
        raise refusal_error(404, "pairing_off", "This server doesn't pair computers.")
    return auth.pairing


def _grants(
    request: HTTPConnection,
    asked: List[str],
    grants: Tuple[str, ...],
    may_grant: Optional[MayGrant],
) -> Tuple[str, ...]:
    if not all(g in grants for g in asked):
        raise refusal_error(422, "bad_grants", f"Grants are from {list(grants)}.")
    given = tuple(dict.fromkeys(asked))
    if given and may_grant is not None:
        may_grant(request, given)
    return given


def _listing(auth: AuthConfig, pairing: Pairing) -> dict:
    connections = auth.connections
    return {
        **pairing.state(),
        "computers": [
            {**c.to_dict(), "seen_at": pairing.tokens.seen(c.id)}
            for c in pairing.tokens.computers()
        ],
        "always_allow_local": bool(connections and connections.always_allow),
    }


def build_pairing_router(
    auth: AuthConfig,
    grants: Tuple[str, ...] = GRANTS,
    may_grant: Optional[MayGrant] = None,
) -> APIRouter:
    """*grants* are the ones this server gives; *may_grant* refuses a caller
    who may not give them."""
    router = APIRouter()

    @router.get("/pair")
    def can_pair():
        """Unauthenticated: whether pairing is open, and whether a browser may
        ask for a code shown where the server runs (the headless server)."""
        pairing = _pairing(auth)
        return {
            "open": pairing.state()["open"],
            "request": pairing.announce is not None,
        }

    @router.post("/pair", dependencies=[Depends(_same_origin)])
    def pair(body: PairBody):
        """Unauthenticated: pair with the code, answering this computer's
        token, with the role pairing was opened for."""
        try:
            computer, token = _pairing(auth).pair(
                body.code,
                body.name,
                body.browser,
            )
        except PairingRefused as refusal:
            raise refusal_error(403, refusal.error_type, str(refusal)) from None
        return {
            "token": token,
            "id": computer.id,
            "name": computer.name,
            "role": computer.role,
            "grants": list(computer.grants),
        }

    @router.post("/pair/request", dependencies=[Depends(_same_origin)])
    def request_code():
        """Unauthenticated: ask for a code, shown only where the server runs."""
        pairing = _pairing(auth)
        if pairing.announce is None:
            raise refusal_error(
                404,
                "pairing_off",
                "Open pairing at the microscope PC: Tools → App Server → Pair a computer.",
            )
        return {"opened": pairing.request()}

    @router.post("/connect")
    def connect(request: Request, body: Optional[ConnectBody] = None):
        """With the discovery file's connect token: ask the operator to allow
        this agent, waiting up to ``wait_s`` (at most 25 s) for an answer.
        ``{"state": "allowed", "token", "name"}``, ``{"state": "denied",
        "message", "retry_in_s"}``, or ``{"state": "waiting", "id"}`` to ask
        again."""
        header = request.headers.get("Authorization", "")
        if not auth.is_connect(header.removeprefix("Bearer ")):
            raise refusal_error(
                401, "unauthorized", "Ask with the token in the discovery file."
            )
        if auth.connections is None:
            raise refusal_error(404, "connect_off", "This server doesn't take asks.")
        body = body or ConnectBody()
        asked = ASK_WAIT_S if body.wait_s is None else body.wait_s
        wait_s = min(ASK_WAIT_S, max(0.0, asked))
        client = client_from_user_agent(request.headers.get("User-Agent"))
        return auth.connections.ask(
            client.replace("/", " ") if client else body.client,
            body.origin,
            body.user,
            wait_s=wait_s,
            loopback=_loopback(request),
        )

    operator = APIRouter(prefix="/pairing", dependencies=[Depends(require_operator())])

    @operator.get("")
    def get_pairing():
        """Pairing as the dialog shows it: open, its code and time left, and
        the paired computers."""
        return _listing(auth, _pairing(auth))

    @operator.post("")
    def open_pairing(request: Request, body: Optional[OpenPairingBody] = None):
        """Open pairing with a new code: for the operator's app, or with
        ``{"role": "agent"}`` for an agent (``"hub"`` on a gateway, with
        ``"grants"``)."""
        pairing = _pairing(auth)
        body = body or OpenPairingBody()
        role = body.role
        if role not in pairing.roles:
            raise refusal_error(
                422, "bad_role", f"Pairing is for one of {list(pairing.roles)}."
            )
        pairing.open(role, _grants(request, body.grants, grants, may_grant))
        return _listing(auth, pairing)

    @operator.delete("")
    def close_pairing():
        pairing = _pairing(auth)
        pairing.close()
        return _listing(auth, pairing)

    @operator.put("/always_allow_local")
    def always_allow_local(body: SwitchBody):
        """``{"on": true}``: allow an agent logged in to this PC that asks to
        connect without the operator's click; saved for the next launch."""
        if auth.connections is None:
            raise refusal_error(404, "connect_off", "This server doesn't take asks.")
        auth.connections.set_always_allow(body.on)
        return _listing(auth, _pairing(auth))

    @operator.patch("/computers/{computer_id}")
    def set_grants(computer_id: str, request: Request, body: GrantsBody):
        """Replace one paired computer's grants: ``{"grants": [...]}``."""
        pairing = _pairing(auth)
        if (
            pairing.tokens.set_grants(
                computer_id, _grants(request, body.grants, grants, may_grant)
            )
            is None
        ):
            raise refusal_error(404, "not_found", "No paired computer has that id.")
        return _listing(auth, pairing)

    @operator.delete("/computers/{computer_id}")
    def unpair(computer_id: str):
        """Unpair one computer: its token stops working at once."""
        pairing = _pairing(auth)
        if not pairing.tokens.remove(computer_id):
            raise refusal_error(404, "not_found", "No paired computer has that id.")
        return _listing(auth, pairing)

    router.include_router(operator)
    return router
