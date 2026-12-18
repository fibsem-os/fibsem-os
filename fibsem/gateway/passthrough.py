"""The gateway's one port: the App Server's routes, passed through.

A call to ``/app/...``, ``/microscope/...``, ``/services/...`` or
``/capabilities`` on the gateway goes to the App Server running on this computer and
its answer comes back unchanged: the status, the headers and the body,
streamed both ways, so a long-poll, an image or a file read arrives as it
would from the App Server itself. The caller's token goes on as it came, and
the App Server checks it as ever (the gateway reads the same paired file, so
nobody pairs again). A call with ``gateway.json``'s connect token is answered here, 403
``connect_first``, as the App Server answers its own: the client asks to
connect (``POST /connect``, the gateway's), and the operator allows it. With
no App Server running, or one that refuses the
connection, the gateway answers 503 or 502 ``no_app``; with one that stops
answering mid-call, 504 ``app_lost``. A client reads both as the App Server
not answering (`fibsem.client.transport`), as it would reading it directly.

A paired Hub's token is neither the operator's nor an agent's. What a Hub may
ask (`fibsem.gateway.hub_remote`: reads, a message, an answer, Stop agent, and
the level within this computer's limit) is passed on as the operator with the Hub's
name beside it; anything else of a Hub's is refused here, 403.

The agent's library (``/app/library``) always goes to the Agent Server, its
one server. While no App Server runs, other calls go to the Agent Server the gateway runs
(`fibsem.gateway.agent_process`), which serves the agent's own routes: its
events, session, plan, transcript, messages, level and Stop. A route only the
app serves (the microscope's, a workflow's) is answered 503 ``no_app`` then,
as with nothing running, not the host's 404.

The routes are the gateway's own async handlers: a parked long-poll holds no
thread of the gateway's. A stop (the workflow's, a task's, the agent's, or a
device's stop or halt command) goes through a client of its own, so it never
waits behind the other traffic for a connection.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Callable, Iterable, Optional, Tuple, cast

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from fibsem.api import discovery
from fibsem.gateway import child_secrets
from fibsem.gateway.gateway import asked_from
from fibsem.gateway.hub_remote import HEADER as HUB_HEADER
from fibsem.gateway.hub_remote import HubRefused, HubRemote
from fibsem.server.gateway_secret import HEADER, is_stop
from fibsem.server.gateway_secret import REFUSED as THROUGH_GATEWAY

logger = logging.getLogger(__name__)

__all__ = [
    "APP_LOST",
    "CONNECT_FIRST",
    "NO_APP",
    "NO_SECRET",
    "PASSED",
    "ROOT_PASSED",
    "HOST_PREFIX",
    "PassThrough",
    "call_timeout",
    "host_path",
    "is_stop",
    "passed_headers",
    "streamed",
]

# The App Server's routes the gateway serves on its own port. Its /health stays
# its own; pairing and the web app are the gateway's alone.
PASSED = ("app", "microscope", "services")
ROOT_PASSED = ("capabilities",)
# Served by the Agent Server alone, whether or not an app runs: the agent's
# playbooks, skills and subagents.
HOST_ONLY = ("/app/library",)


def host_only(path: str) -> bool:
    return any(path == prefix or path.startswith(prefix + "/") for prefix in HOST_ONLY)


# The Agent Server's own routes on the gateway's port, whether or not an app
# runs: ``/agent-server/app/agent/plan`` is its ``/app/agent/plan``. An agent
# the gateway starts keeps its record there (``fibsem-agent --host``), and its
# page reads it there.
HOST_PREFIX = "/agent-server"


def host_path(path: str) -> Optional[str]:
    """*path* as the Agent Server serves it, for a path under `HOST_PREFIX`;
    None for any other."""
    if path == HOST_PREFIX or path.startswith(HOST_PREFIX + "/"):
        return path[len(HOST_PREFIX) :] or "/"
    return None


# Under `HOST_PREFIX`, refused: what the App Server decides, whoever keeps
# the record (as web/src/lib/api.ts sends them).
_INSTRUMENTS = re.compile(r"^/app/agent/(requests|connect)(/|$)")
_LEVEL = re.compile(r"^/app/agent/level(/|$)")


def _instruments(method: str, path: str) -> bool:
    return bool(_INSTRUMENTS.match(path)) or (
        method.upper() not in ("GET", "HEAD") and bool(_LEVEL.match(path))
    )


# Not passed on either way: they describe one hop, not the call (RFC 9110).
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        # The gateway's own, added below: never a caller's.
        "x-fibsem-gateway",
        "x-fibsem-hub",
    }
)

# The longest an App Server answer may take when the call doesn't say: a long
# command answers at once with a run id, so a 120 s move or acquisition, or a
# parked long-poll (30 s), is the most such a call waits.
READ_TIMEOUT_S = 300.0
CONNECT_TIMEOUT_S = 5.0
# A call that says how long it waits (`fibsem.client.transport.WAIT_HEADER`),
# such as a long acquisition, is waited for that long and this much more, up
# to `WAIT_MAX_S`.
WAIT_HEADER = "x-fibsem-wait-s"
WAIT_MARGIN_S = 30.0
WAIT_MAX_S = 3 * 3600.0

# The error types a client reads as the App Server not answering
# (`fibsem.client.transport`): nothing reached it, or a call may have.
NO_APP = "no_app"
APP_LOST = "app_lost"
# What the App Server answers a connect token with (`fibsem.server.auth`): the
# client asks to connect, then carries on with the token an Allow gives.
CONNECT_FIRST = "connect_first"


# The server behind refused the gateway's call for want of its secret: one an
# earlier gateway started, its secret gone with that gateway
# (`fibsem.gateway.agent_process`).
NO_SECRET = "server_from_earlier_gateway"
NO_SECRET_MESSAGE = (
    "The {server} was started by an earlier gateway and refuses this one's calls. {fix}"
)
NO_SECRET_FIX = {
    True: "Restart it from the gateway's page, or end it and the gateway starts "
    "a new one.",
    False: "Stop the app and start it again from the gateway's page.",
}


def _wants_the_secret(body: bytes) -> bool:
    try:
        detail = json.loads(body).get("detail")
    except (ValueError, AttributeError):
        return False
    return isinstance(detail, dict) and detail.get("error_type") == THROUGH_GATEWAY


async def _refused_answer(answer: httpx.Response, to_host: bool) -> Response:
    """A server's 401, as the caller gets it: a refusal for the gateway's
    secret is the gateway's problem, not the caller's token, so a 502 saying
    so and never the 401 a page reads as unpaired; any other as it came."""
    body = await answer.aread()
    await answer.aclose()
    if _wants_the_secret(body):
        server = "Agent Server" if to_host else "App Server"
        return JSONResponse(
            {
                "detail": {
                    "error_type": NO_SECRET,
                    "message": NO_SECRET_MESSAGE.format(
                        server=server, fix=NO_SECRET_FIX[to_host]
                    ),
                }
            },
            status_code=502,
        )
    return Response(
        body, status_code=401, headers=dict(_headers(answer.headers.multi_items()))
    )


def _connect_first() -> JSONResponse:
    return JSONResponse(
        {
            "detail": {
                "error_type": CONNECT_FIRST,
                "message": "This token only asks to connect (POST /connect): the "
                "operator allows the agent on the gateway's page.",
            }
        },
        status_code=403,
    )


def _not_the_hosts(path: str) -> JSONResponse:
    """The level and a request are the App Server's, which gates every call
    by them: never asked of the Agent Server under `HOST_PREFIX`."""
    return JSONResponse(
        {
            "detail": {
                "error_type": "not_the_agent_servers",
                "message": f"The app answers {path}: ask it without {HOST_PREFIX}.",
            }
        },
        status_code=404,
    )


def _no_app(status: int, message: str) -> JSONResponse:
    return JSONResponse(
        {"detail": {"error_type": NO_APP, "message": message}}, status_code=status
    )


def _hub_refused(refusal: HubRefused) -> JSONResponse:
    return JSONResponse(
        {"detail": {"error_type": refusal.error_type, "message": str(refusal)}},
        status_code=refusal.status,
    )


def call_timeout(said: Optional[str]):
    """The pass-through's timeout for a call that said it waits *said*
    seconds: that and `WAIT_MARGIN_S`, at least `READ_TIMEOUT_S` and at most
    `WAIT_MAX_S`; the usual for a call that said nothing readable."""
    try:
        wait = float(said) if said else None
    except ValueError:
        wait = None
    if wait is None or not wait > 0:
        return httpx.USE_CLIENT_DEFAULT
    read = min(max(wait + WAIT_MARGIN_S, READ_TIMEOUT_S), WAIT_MAX_S)
    return httpx.Timeout(read, connect=CONNECT_TIMEOUT_S)


def _headers(items: Iterable) -> list:
    return [(k, v) for k, v in items if k.lower() not in HOP_BY_HOP]


def passed_headers(request: Request) -> list:
    """*request*'s headers as they are passed on: all but the hop's own."""
    return _headers(
        (k.decode("latin-1"), v.decode("latin-1")) for k, v in request.headers.raw
    )


def streamed(answer: httpx.Response) -> StreamingResponse:
    """*answer* (sent with ``stream=True``) passed back unchanged: its status,
    its body as it arrives, and every header as sent, repeated ones too, none
    of the hop's."""
    response = StreamingResponse(
        answer.aiter_raw(),
        status_code=answer.status_code,
        background=BackgroundTask(answer.aclose),
    )
    response.raw_headers = [
        (k.encode("latin-1"), v.encode("latin-1"))
        for k, v in _headers(answer.headers.multi_items())
    ]
    return response


_kept_files: dict = {}


def _found(path) -> Optional[dict]:
    """A discovery file's contents, read again only when it changes: it is
    asked on every call passed on."""
    try:
        changed = path.stat().st_mtime
    except OSError:
        changed = None
    kept = _kept_files.get(path)
    if changed is not None and kept is not None and kept[0] == changed:
        return kept[1]
    found = discovery.read_discovery_file(path)
    _kept_files[path] = (changed, found)
    return found


def app_server_secret() -> Optional[str]:
    """This computer's App Server's secret: the one the gateway started it with,
    else the one in its discovery file (`fibsem.server.auth`); None while
    none runs or it has none."""
    return child_secrets.for_server(_found(discovery.DISCOVERY_FILE))


def host_secret() -> Optional[str]:
    """The Agent Server's secret, when the gateway started it; else None."""
    return child_secrets.for_server(_found(discovery.HOST_DISCOVERY_FILE))


# What a FastAPI server answers for a route it doesn't have.
NOT_FOUND = {"detail": "Not Found"}
NOT_THE_HOSTS = (
    "The app isn't running, and this needs it: start it on the gateway's page."
)


class PassThrough:
    """Calls on the gateway passed to the App Server at *upstream* (its url,
    or None while none runs), else to the Agent Server at *host*."""

    def __init__(
        self,
        upstream: Callable[[], Optional[str]],
        transport: Optional[httpx.AsyncBaseTransport] = None,
        is_connect: Callable[[Optional[str]], bool] = lambda token: False,
        secret: Optional[Callable[[], Optional[str]]] = None,
        host: Optional[Callable[[], Optional[str]]] = None,
        host_secret: Optional[Callable[[], Optional[str]]] = None,
        read_timeout_s: Optional[float] = READ_TIMEOUT_S,
        hub_remote: Optional[HubRemote] = None,
        app_only: Callable[[Optional[str]], bool] = lambda token: False,
    ) -> None:
        self._upstream = upstream
        # The gateway's Agent Server following the app (`fibsem.gateway.agent_link`):
        # its calls go to the App Server alone, never back to itself.
        self._app_only = app_only
        # What a paired Hub may ask; None passes its token on as it came,
        # which the servers refuse.
        self._hub_remote = hub_remote
        # Told of each call answered (method, path, status, bearer token, and
        # where it came from, `asked_from`): the gateway's History records the
        # changes it cares about.
        self.on_answered: Optional[Callable[[str, str, int, str, str], None]] = None
        self._host = host
        # Each server's own secret (`fibsem.gateway.child_secrets`): every
        # call passed on carries the one for where it goes, so that server
        # knows it came through the gateway.
        self._secret = secret or app_server_secret
        self._host_secret = host_secret or globals()["host_secret"]
        # gateway.json's token only asks to connect: answered here, never sent on
        self._is_connect = is_connect
        # None for the gateway's MCP (`fibsem.gateway.mcp`): a watch, or a
        # tool's answer stream, may say nothing for longer than any call.
        timeout = httpx.Timeout(read_timeout_s, connect=CONNECT_TIMEOUT_S)
        self._client = httpx.AsyncClient(timeout=timeout, transport=transport)
        # Stops have their own connections, never queued behind other calls.
        self._stops = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=CONNECT_TIMEOUT_S),
            transport=transport,
        )

    async def close(self) -> None:
        await self._client.aclose()
        await self._stops.aclose()

    def _url(
        self, path: str = "", host: bool = False, app: bool = False
    ) -> Tuple[Optional[str], bool]:
        """Where a call to *path* goes, and whether that is the Agent Server:
        always there with *host*, never with *app*."""
        servers = ((self._upstream, False), (self._host, True))
        if host or host_only(path):
            servers = ((self._host, True),)
        if app:
            servers = ((self._upstream, False),)
        for find, is_host in servers:
            if find is None:
                continue
            try:
                url = find()
            except Exception:  # noqa: BLE001 - no file is no server
                logger.debug("could not find the server", exc_info=True)
                url = None
            if url is not None:
                return url, is_host
        return None, False

    async def forward(self, request: Request):
        bearer = request.headers.get("authorization", "")
        if bearer.lower().startswith("bearer ") and self._is_connect(bearer[7:]):
            return _connect_first()
        path = request.url.path
        hosts = host_path(path)
        path = hosts if hosts is not None else path
        if hosts is not None and _instruments(request.method, path):
            return _not_the_hosts(path)
        hub = (
            self._hub_remote.found(bearer[7:].strip())
            if self._hub_remote is not None and bearer.lower().startswith("bearer ")
            else None
        )
        # A Hub was found only by asking the remote, so the remote is there.
        remote = cast(HubRemote, self._hub_remote)
        sets_level = False
        if hub is not None:
            try:
                sets_level = remote.check(hub, request.method, path)
            except HubRefused as refusal:
                return _hub_refused(refusal)
        link = self._app_only(bearer[7:].strip() if bearer else None)
        url, to_host = self._url(path, host=hosts is not None and not link, app=link)
        if url is None and (hosts is not None or host_only(path)):
            return _no_app(503, "The Agent Server isn't running on this computer.")
        if url is None:
            return _no_app(
                503, "The app isn't running: start it on the gateway's page."
            )
        client = self._stops if is_stop(path) else self._client
        target = httpx.URL(f"{url.rstrip('/')}{path}").copy_with(
            query=request.url.query.encode("utf-8") or None
        )
        # A stop keeps its short client; any other call may say how long it waits.
        wait = (
            httpx.USE_CLIENT_DEFAULT
            if client is self._stops
            else call_timeout(request.headers.get(WAIT_HEADER))
        )
        headers = passed_headers(request)
        try:
            # Each its own: the App Server's never goes to the host.
            secret = self._host_secret() if to_host else self._secret()
        except Exception:  # noqa: BLE001 - no secret: the server says so
            logger.debug("could not read the server's secret", exc_info=True)
            secret = None
        if secret:
            headers.append((HEADER, secret))
        content = request.stream()
        if hub is not None:
            # Passed on as the operator, with the Hub's name beside it.
            operator = remote.operator_token()
            headers = [(k, v) for k, v in headers if k.lower() != "authorization"]
            headers.append(("authorization", f"Bearer {operator}"))
            headers.append((HUB_HEADER, hub.name))
            if sets_level:
                content = await request.body()
                try:
                    level = json.loads(content or b"{}").get("level")
                except (ValueError, AttributeError):
                    level = None
                try:
                    remote.may_set(level, await self._level_now(url, operator, secret))
                except HubRefused as refusal:
                    return _hub_refused(refusal)
        sent = client.build_request(
            request.method,
            target,
            headers=headers,
            content=content,
            timeout=wait,
        )
        try:
            answer = await client.send(sent, stream=True)
        except httpx.ConnectError as error:
            # Nothing reached the App Server: as if it weren't running.
            return _no_app(502, f"The app didn't answer: {error}")
        except httpx.HTTPError as error:
            # It may have been reached and acted: a client must not resend.
            logger.warning(
                {"msg": "pass-through failed", "path": path, "error": repr(error)}
            )
            return JSONResponse(
                {
                    "detail": {
                        "error_type": APP_LOST,
                        "message": f"The app stopped answering mid-call: {error!r}",
                    }
                },
                status_code=504,
            )
        if to_host and hosts is None and answer.status_code == 404:
            # A route the host doesn't have is the app's.
            body = await answer.aread()
            await answer.aclose()
            try:
                not_found = json.loads(body) == NOT_FOUND
            except ValueError:
                not_found = False
            if not_found:
                return _no_app(503, NOT_THE_HOSTS)
            return Response(
                body,
                status_code=404,
                headers=dict(_headers(answer.headers.multi_items())),
            )
        if self.on_answered is not None:
            try:
                self.on_answered(
                    request.method,
                    path,
                    answer.status_code,
                    bearer[7:].strip(),
                    asked_from(request.headers),
                )
            except Exception:  # noqa: BLE001 - a record never fails the call
                logger.warning("could not record a passed call", exc_info=True)
        if answer.status_code == 401:
            return await _refused_answer(answer, to_host)
        return streamed(answer)

    async def ask_app(
        self, path: str, authorization: str, timeout_s: float = 5.0
    ) -> Optional[dict]:
        """GET *path* from the App Server with the caller's *authorization*:
        its JSON answer; None when no app runs, and ``{}`` when one runs but
        doesn't answer it within *timeout_s*."""
        try:
            url = self._upstream()
            secret = self._secret()
        except Exception:  # noqa: BLE001 - no file is no server
            logger.debug("could not find the App Server", exc_info=True)
            return None
        if url is None:
            return None
        headers = {"authorization": authorization}
        if secret:
            headers[HEADER] = secret
        try:
            answer = await self._client.get(
                f"{url.rstrip('/')}{path}",
                headers=headers,
                timeout=httpx.Timeout(timeout_s, connect=CONNECT_TIMEOUT_S),
            )
            found = answer.json() if answer.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            logger.warning("the App Server didn't answer %s", path, exc_info=True)
            return {}
        return found if isinstance(found, dict) and found else {}

    async def refusal(self, authorization: str) -> Optional[Tuple[int, dict]]:
        """None when the server a call would go to (the App Server, else the
        Agent Server) takes *authorization* at Watch (its ``GET
        /capabilities`` answers 200); else the status and detail it refused
        with. The gateway's own knowledge routes check an agent's token this
        way, so the token stays the servers' to judge."""
        url, to_host = self._url()
        if url is None:
            return 503, {
                "error_type": NO_APP,
                "message": "Neither the app nor the Agent Server is running.",
            }
        headers = {"authorization": authorization}
        try:
            secret = self._host_secret() if to_host else self._secret()
        except Exception:  # noqa: BLE001 - no secret: the server says so
            secret = None
        if secret:
            headers[HEADER] = secret
        try:
            answer = await self._client.get(
                f"{url.rstrip('/')}/capabilities",
                headers=headers,
                timeout=httpx.Timeout(10.0, connect=CONNECT_TIMEOUT_S),
            )
        except httpx.HTTPError as error:
            return 502, {"error_type": NO_APP, "message": f"No answer: {error!r}"}
        if answer.status_code == 200:
            return None
        try:
            detail = answer.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        if not isinstance(detail, dict):
            detail = {"error_type": "unauthorized", "message": "Token refused."}
        if detail.get("error_type") == THROUGH_GATEWAY:
            server = "Agent Server" if to_host else "App Server"
            return 502, {
                "error_type": NO_SECRET,
                "message": NO_SECRET_MESSAGE.format(
                    server=server, fix=NO_SECRET_FIX[to_host]
                ),
            }
        return answer.status_code, detail

    async def _level_now(
        self, url: str, operator: Optional[str], secret: Optional[str]
    ) -> Optional[str]:
        """The agent's level now, as the server at *url* says; None when it
        doesn't say, and a Hub's raise is then held to this computer's limit."""
        headers = {"authorization": f"Bearer {operator}"}
        if secret:
            headers[HEADER] = secret
        try:
            answer = await self._client.get(
                f"{url.rstrip('/')}/capabilities",
                headers=headers,
                timeout=httpx.Timeout(10.0, connect=CONNECT_TIMEOUT_S),
            )
            level = answer.json().get("level")
        except (httpx.HTTPError, ValueError, AttributeError):
            return None
        return level if isinstance(level, str) else None

    def router(self) -> APIRouter:
        router = APIRouter()
        methods = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]
        for prefix in PASSED:
            router.add_api_route(
                f"/{prefix}/{{rest:path}}",
                self.forward,
                methods=methods,
                include_in_schema=False,
            )
        router.add_api_route(
            f"{HOST_PREFIX}/{{rest:path}}",
            self.forward,
            methods=methods,
            include_in_schema=False,
        )
        # the prefix itself too (``GET /microscope``): else a redirect to
        # its slashed form, which the App Server redirects back
        for name in PASSED + ROOT_PASSED:
            router.add_api_route(
                f"/{name}", self.forward, methods=methods, include_in_schema=False
            )
        return router
