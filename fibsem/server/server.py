"""The App Server: the fibsem server, embedded in an app.

``build_server`` constructs the FastAPI app around a ``FibsemMicroscope``, or
around an app's session, whose microscope each route reads when it is called
(connected or not), with an ``app_context`` that additionally mounts the
app-level router.

Every route requires a bearer token, and an agent level (``auth``): reads at
Watch, acting at Drive. The agent stops its own action at Assist or Drive,
anything else only at Drive, and never at Watch; every stop carries a reason. A hardware command also takes control
of the microscope for as long as it runs; when a run, a script or
another command is in control it is refused with a structured ``409
microscope_busy`` naming who, rather than interleaved or queued.
"""

import hmac
import json
import logging
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Mapping,
    Optional,
    Sequence,
    cast,
)

from fastapi import APIRouter, Depends, FastAPI, Request, WebSocket
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.exceptions import HTTPException as StarletteHTTPException

from fibsem import __version__
from fibsem.acting import AGENT, OPERATOR, acting, current_actor, tagged
from fibsem.api.discovery import API_VERSION, fibsem_folder, health_answer
from fibsem.api.parts import served_parts
from fibsem.api.responses import (
    ControlView,
    Fitted,
    LeaseTaken,
    LendEnded,
    MicroscopeInfo,
    Released,
    StateAnswer,
    Status,
    answer,
)
from fibsem.control import HOLD_COMMANDS, STOP_COMMANDS, MicroscopeBusy
from fibsem.devices.wire import type_path
from fibsem.instrument import Instrument
from fibsem.microscope import FibsemMicroscope
from fibsem.server.access import blocklist
from fibsem.server.access.calls import (
    agent_fields,
    agent_of,
    calling,
    current_call,
    from_headers,
    turned_away,
)
from fibsem.server.agent_part import NO_AGENT, AgentPart
from fibsem.server.app_routes import (
    build_app_config_router,
    build_app_control_router,
    build_app_router,
    build_app_stop_router,
)
from fibsem.server.auth import (
    AgentLevel,
    AuthConfig,
    action_name,
    adopt_control,
    busy_refusal,
    caller_lease,
    drive_is_lent,
    is_operator_token,
    refusal_error,
    require_level,
    require_monitoring,
    require_token,
    take_control,
)
from fibsem.server.bodies import refuse_invalid_requests
from fibsem.server.connection import ServedInstrument, build_connection_router
from fibsem.server.devices import (
    ERROR_STATUS,
    build_device_router,
    live_source,
    never_allowed,
    refusal,
    stream_events,
    stream_live,
)
from fibsem.server.gateway_secret import GatewayOnly
from fibsem.server.kept_reads import KeptReads, read_wait, with_age
from fibsem.server.knowledge_routes import app_server_knowledge_router
from fibsem.server.leases import LEASE_HEADER
from fibsem.server.models import ControlRequest, MicroscopeStateRequest
from fibsem.server.simple_routes import (
    build_simple_act_router,
    build_simple_read_router,
)
from fibsem.services.stage_movement import fm_camera_tilt
from fibsem.structures.settings import BeamType, MicroscopeState
from fibsem.util import log_fields
from fibsem.workflows.actions import ACTION, action_record

if TYPE_CHECKING:
    from fibsem.server.app_context import AppContext

logger = logging.getLogger(__name__)


def _show_in_app(microscope: Optional[FibsemMicroscope], image) -> None:
    """Show an image a route acquired in the app's SEM/FIB views, as the
    workflow's one-shots do.

    Before this, an agent's image went back to the agent only: the app kept the
    frame from before the agent's move, and a question raised next showed that.
    """
    metadata = getattr(image, "metadata", None)
    beam_type = getattr(metadata, "beam_type", None) if metadata is not None else None
    imaging = getattr(microscope, "imaging", None)
    if beam_type in (BeamType.ELECTRON, BeamType.ION) and imaging is not None:
        imaging.show(image)


class _RefusingRoute(APIRoute):
    """A microscope route whose expected errors (a stage limit, a bad value, a
    stopped mill) are refusals, as on the device routes: a 4xx in the one refusal
    shape, logged as one line, not a 500 with a traceback."""

    def get_route_handler(self):
        handler = super().get_route_handler()

        async def refusing(request: Request) -> Response:
            try:
                return await handler(request)
            except tuple(ERROR_STATUS) as error:
                raise refusal(error, action_name(request)) from None

        return refusing


# The instrument half of the API; /app is the application's.
MICROSCOPE = "/microscope"
# The analysis services, which need no microscope (`fibsem.services.analysis`).
SERVICES = "/services"

_watch = require_level(AgentLevel.WATCH)
_assist = require_level(AgentLevel.ASSIST)
_drive = require_level(AgentLevel.DRIVE)


def _refuse(
    app_context: Optional["AppContext"],
) -> Callable[[Any, str, str, Mapping[str, Any]], Optional[str]]:
    """The App Server's blocklist (`fibsem.server.access.blocklist`): what the agent may
    never touch, and a path it may only give inside the open experiment, to a
    command or a query."""

    def experiment_path() -> Optional[str]:
        return app_context.experiment_path if app_context is not None else None

    def refuse(device, kind: str, name: str, kwargs: Mapping[str, Any]):
        return blocklist.blocked(device, kind, name) or (
            blocklist.path_outside(kwargs, experiment_path)
            if kind in ("command", "query")
            else None
        )

    return refuse


def _in_experiment(
    app_context: Optional["AppContext"],
) -> Callable[[Mapping[str, Any]], Dict[str, Any]]:
    """A command's or query's relative paths, read inside the open experiment."""
    return lambda kwargs: blocklist.in_experiment(
        kwargs,
        lambda: app_context.experiment_path if app_context is not None else None,
    )


def _blocked_route(served: ServedInstrument) -> Callable[[str, str], Optional[str]]:
    """Why the agent may never make a route call (a device or service write or
    command on the blocklist), or None: for a request, before it is filed, and
    before the level gate, so it says so at every level. Its arguments are
    checked when it runs, as for any call."""

    def why(method: str, path: str) -> Optional[str]:
        parts = path.strip("/").split("/")
        if len(parts) < 4 or "/" + parts[0] != MICROSCOPE:
            return None
        if method == "PUT" and len(parts) == 4:
            kind, name = "write", parts[3]
        elif method == "POST" and len(parts) == 5 and parts[3] == "commands":
            kind, name = "command", parts[4]
        else:
            return None
        if parts[1] not in ("devices", "services"):
            return None
        device = served.find(parts[1], parts[2])
        reason = None if device is None else blocklist.blocked(device, kind, name)
        # A reason means there is a device.
        return None if reason is None else never_allowed(device, kind, name, reason)  # pyright: ignore[reportArgumentType]

    return why


def _safety_action(request: Request, command: str) -> bool:
    """Whether *command* on the route's device or service makes the instrument
    safe (``command(safety=True)``)."""
    part = "services" if f"{MICROSCOPE}/services/" in request.url.path else "devices"
    found = request.app.state.served.find(part, request.path_params.get("device", ""))
    info = getattr(found, "commands", {}).get(command) if found is not None else None
    return bool(info is not None and info.safety)


def _device_command_gate(request: Request, command: str):
    """A device command's gate: a stop, a pause or a resume by the stop rule
    (:func:`_stop_gate`); a safety action at Drive with no control, so it runs
    while a mill or a move holds it; anything else Drive and control of the
    microscope."""
    if command in STOP_COMMANDS or command in HOLD_COMMANDS:
        _stop_gate(request)
        yield
        return
    if _safety_action(request, command):
        _drive(request)
        yield
        return
    _drive(request)
    yield from take_control(request)


def _agents_own_action(request: Request) -> bool:
    """Whether what is running now is the agent's own: its command holds control
    of the microscope. Control is one at a time, so while the agent
    holds it, nothing anyone else started is running through it."""
    control = request.app.state.served.control_now
    in_control = control.current if control is not None else None
    return in_control is not None and in_control.by == AGENT


def _stop_gate(request: Request) -> None:
    """The stop rule: the agent stops its own action at the
    levels it acts at, Assist and Drive, and anything else (a workflow, the
    operator's mill) only at Drive, or in a request the operator approved. Watch
    never stops. A wrong stop isn't free: a mill stopped partway can spoil a
    lamella, and a stopped run loses hours."""
    if _agents_own_action(request):
        _assist(request)
    else:
        _drive(request)


# The app's stop routes and what each stops, as the operator's own stops record it.
_APP_STOPS = {"/app/workflow/stop": "workflow", "/app/workflow/stop_task": "task"}


async def _stop_reason(request: Request):
    """Every agent stop carries a reason: refused without one, and recorded as
    ``agent_stop`` (what was stopped, why, whether it was the agent's own) once
    it has stopped, for the operator to read. The operator's stop needs none and
    is recorded as theirs. Depend on it with ``scope="function"`` so the record
    is written before the answer goes back."""
    command = request.path_params.get("command")
    if command is not None and command not in STOP_COMMANDS:
        yield
        return
    try:
        body = await request.json()
    except ValueError:
        body = None
    reason = body.get("reason") if isinstance(body, dict) else None
    operator = current_actor() is OPERATOR
    if operator and not isinstance(reason, str):
        reason = ""
    if not operator and (not isinstance(reason, str) or not reason.strip()):
        kwargs = body.get("kwargs") if isinstance(body, dict) else None
        misplaced = isinstance(kwargs, dict) and "reason" in kwargs
        raise refusal_error(
            422,
            "missing_reason",
            "Pass a reason with a stop: the operator reads why "
            "the agent stopped it."
            + (
                ' It goes beside kwargs, not inside them: {"kwargs": {}, '
                '"reason": "..."}.'
                if misplaced
                else ""
            ),
        )
    # Text by now, for either caller.
    reason = cast(str, reason)
    own = _agents_own_action(request)
    yield
    if command is not None:
        action = action_name(request)
    else:
        action = _APP_STOPS.get(request.url.path, "workflow")
    call = current_call()
    if call is not None:
        call.recorded = True
    owner = request.path_params.get("service") or request.path_params.get("device")
    target = _STOPPED.get(owner or "workflow", f"the {_words(owner)}")
    verb = "Stop"
    if command == "end":
        target, verb = "the milling stage", "End"
    if operator:
        header = request.headers.get("Authorization", "")
        computer = request.app.state.auth.paired(header.removeprefix("Bearer "))
        record = action_record(
            f"{verb} {target}",
            reason=reason.strip(),
            stops=action,
            via="remote",
            computer=computer.name if computer is not None else None,
        )
    else:
        record = action_record(
            f"{verb} {target}",
            reason=reason.strip(),
            stops=action,
            target=target,
            own=own,
            level=request.app.state.auth.level.value,
            evidence=call.evidence if call is not None else None,
        )
    request.app.state.served.record_event(ACTION, record)


# What a stop stops, as the operator says it: "Stopped the mill: <why>".
_STOPPED = {
    "workflow": "the run",
    "milling": "the mill",
    "imaging": "imaging",
    "fluorescence": "the fluorescence acquisition",
}


def _words(name) -> str:
    return str(name or "").replace("_", " ")


# What an app route refused at Watch was for, where its last word says too
# little ("Tried to requests").
_REFUSED_ACTIONS = {
    "/app/agent/requests": "file a request",
}


# The refusals of the agent's permissions: its level, Assist's ask-first, Off,
# a stop, and the blocklist. The 409s and 422s are the call's own trouble, and
# the routes log those (``devices.refusal``).
AGENT_REFUSALS = ("level", "ask_first", "agent_off", "agent_stopped", "not_allowed")


def _record_refusal(request: Request, exc: StarletteHTTPException) -> None:
    """An agent's action refused for its permissions, as ``agent_refused`` on the
    record and one log line: an agent trying to act without asking is
    what the operator should be able to see. Reads stay out of the record, as do
    the calls an approved request makes. Never raises."""
    try:
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        error_type = detail.get("error_type")
        if (
            exc.status_code != 403
            or error_type not in AGENT_REFUSALS
            or request.method == "GET"
            or drive_is_lent()
        ):
            return
        auth: AuthConfig = request.app.state.auth
        call = current_call()
        payload = action_record(
            # a request refused at filing names the call it carried
            detail.get("call")
            or _REFUSED_ACTIONS.get(request.url.path.rstrip("/"))
            or action_name(request),
            ok=False,
            refused=True,
            route=f"{request.method} {request.url.path}",
            error_type=error_type,
            level=auth.level.value,
            evidence=call.evidence if call is not None else None,
        )
        if call is not None and call.action and not detail.get("call"):
            # The call as the card says it, when the MCP server named it.
            payload["line"] = call.action
        logger.info(
            f"agent refused: {payload['what']} ({payload['route']}): "
            f"403 {error_type} at {payload['level']}"
        )
        request.app.state.served.record_event(ACTION, payload)
    except Exception:  # noqa: BLE001 - recording must not change the answer
        logger.debug("could not record an agent refusal", exc_info=True)


# Routes that put the agent's call on the record themselves: its requests, its
# notes. A stop says so as it stops (`_stop_reason`).
_RECORDS_ITSELF = (
    "/app/agent/",
    "/app/experiment/notes",
    "/app/experiment/messages",
    "/app/experiment/evidence",
)
# POST routes that only read: a query, the grid run's plan, the experiment
# image routes (points on an image, the items drawn on one) and an item's
# milling drawn. Not the agent acting.
_POSTED_READS = (
    "/queries/",
    "/app/workflow/grids/plan",
    "/app/experiment/images/",
    "/milling/drawn",
)


class _AgentActs:
    """Every request is the agent acting, for the experiment's record.

    Pure ASGI middleware. The mark is a context variable, and a route handler --
    a sync function, which FastAPI runs in a worker thread -- runs with a copy
    of the request's context, so the mark reaches whatever the handler calls.

    An acting call is also the agent's call (`fibsem.server.access.calls`), named by
    the MCP server's headers, and once answered is recorded as ``agent_called``:
    what it did in the operator's words, how it ended, and at which
    level, how long it took, which agent made it (the lead or a subagent, as
    its harness names it) and the agent's own id for the call, which every
    event the call causes carries too (`fibsem.acting.tagged`). Not a read
    that was answered, an approved request's call (the request's own events
    say those), a refusal for the agent's permissions (``agent_refused``), a
    long command (its run's events), a POST that only reads (a query), or a
    route that records itself. A read the MCP server named that was refused or
    failed is recorded, so the record shows every call that went wrong.
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        auth = getattr(getattr(scope.get("app"), "state", None), "auth", None)
        if auth is not None and is_operator_token(
            auth, Headers(scope=scope).get("authorization")
        ):
            # The operator from outside the window: their own record, not the
            # agent's call.
            with acting(OPERATOR):
                await self.app(scope, receive, send)
            return
        lent = current_call() if drive_is_lent() else None
        if scope["type"] != "http" or lent:
            with acting(AGENT):
                await self.app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers") or []
        }
        call = from_headers(headers)
        read = scope.get("method") == "GET"
        if read and not call.tool:
            # A page's read, or a plain HTTP agent's: never recorded.
            with acting(AGENT):
                await self.app(scope, receive, send)
            return
        answer: dict = {"status": 500, "body": b""}

        async def sending(message) -> None:
            if message["type"] == "http.response.start":
                answer["status"] = message["status"]
            elif message["type"] == "http.response.body" and (
                not read or answer["status"] >= 400
            ):
                # read for a refusal, a 2xx that did nothing too; a long
                # answer is cut and read as none
                answer["body"] = (answer["body"] + message.get("body", b""))[:65536]
            await send(message)

        if not read:
            call.action = await self._described(scope, call) or call.action
        started = time.monotonic()
        with acting(AGENT), calling(call), tagged(call.call_id):
            call.level = self._level(scope)
            try:
                await self.app(scope, receive, sending)
            finally:
                if not read or answer["status"] >= 400:
                    took = round((time.monotonic() - started) * 1000)
                    self._record(scope, call, answer["status"], answer["body"], took)

    @staticmethod
    async def _described(scope, call) -> Optional[str]:
        """*call* in the card's words, read from the state it changes; None
        without a named tool or a request store, or when describing fails."""
        requests = getattr(getattr(scope.get("app"), "state", None), "requests", None)
        if not call.tool or requests is None:
            return None
        try:
            return await run_in_threadpool(
                requests.describe_call, call.tool, call.arguments, scope.get("path", "")
            )
        except Exception:  # noqa: BLE001 - the plain line stands in
            logger.debug("could not describe an agent call", exc_info=True)
            return None

    @staticmethod
    def _level(scope) -> Optional[str]:
        auth = getattr(getattr(scope.get("app"), "state", None), "auth", None)
        return auth.level.value if auth is not None else None

    @staticmethod
    def _record(
        scope, call, status: int, body: bytes, duration_ms: Optional[int] = None
    ) -> None:
        """Put *call* on the record as ``agent_called``. Never raises."""
        try:
            path = scope.get("path", "")
            auth = scope["app"].state.auth
            token = Headers(scope=scope).get("authorization", "")
            token = token.removeprefix("Bearer ")
            if (
                not auth.is_agent(token)
                or status in (401, 403)
                or call.run_id is not None
                or call.recorded
                or path.startswith(_RECORDS_ITSELF)
                or any(read in path for read in _POSTED_READS)
            ):
                return
            request = Request(scope)
            try:
                answer = json.loads(body or b"{}")
            except ValueError:
                answer = None
            # 2xx, but it did nothing (a run not started): failed, with why
            refused = turned_away(answer) if status < 400 else None
            payload = action_record(
                call.action or action_name(request),
                ok=status < 400 and refused is None,
                route=f"{scope.get('method')} {path}",
                status=status,
                level=call.level,
                evidence=call.evidence,
            )
            computer = auth.paired(token)
            if computer is not None:
                payload["computer"] = computer.name
            if call.tool:
                payload["tool"] = call.tool
            if call.call_id:
                payload["call_id"] = call.call_id
                agent = agent_of(call.call_id)
                if agent is not None:
                    payload["agent"] = agent
            if duration_ms is not None:
                payload["duration_ms"] = duration_ms
            if call.arguments:
                payload["arguments"] = call.arguments
            if refused is not None:
                payload.update(refused)
            if status >= 400:
                detail = answer.get("detail") if isinstance(answer, dict) else None
                if isinstance(detail, dict) and detail.get("error_type"):
                    payload["error_type"] = detail["error_type"]
                # Why, in the route's words: an exception's name is not a reason.
                message = detail.get("message") if isinstance(detail, dict) else detail
                if isinstance(message, str) and message.strip():
                    payload["message"] = message.strip()
            scope["app"].state.served.record_event(ACTION, payload)
        except Exception:  # noqa: BLE001 - recording must not change the answer
            logger.debug("could not record an agent call", exc_info=True)


def _fm_camera_tilt(microscope: Any) -> Optional[Dict[str, Any]]:
    """The FM camera's tilt and where it comes from; None without an FM."""
    if getattr(microscope, "fm", None) is None:
        return None
    stated = microscope.system.fm.camera_tilt is not None
    return {
        "value": fm_camera_tilt(microscope),
        "source": "file" if stated else "derived",
    }


def _gateway_url() -> Optional[str]:
    """The running gateway's address on this PC, or None."""
    from fibsem.api.discovery import read_gateway_file

    found = read_gateway_file()
    return found["url"] if found else None


def _include_app_routers(app: FastAPI, app_context: "AppContext", agent) -> None:
    """The ``/app`` routes. The gate applied here so auth stays in one place;
    each router is a thin pass-through over the context's JSON-able snapshots."""
    read = [Depends(require_monitoring())]
    # Acting on the session (answering prompts, editing configuration, simple
    # mode's steps): Drive, or an approved request at Assist.
    act = [Depends(_drive)]
    app.include_router(build_app_router(app_context, agent), dependencies=read)
    app.include_router(build_simple_read_router(app_context), dependencies=read)
    app.include_router(build_app_control_router(app_context, agent), dependencies=act)
    app.include_router(build_app_config_router(app_context, agent), dependencies=act)
    app.include_router(build_simple_act_router(app_context), dependencies=act)
    # Stopping the workflow: never the agent's own, so Drive, or a request
    # the operator approved at Assist; with a reason.
    app.include_router(
        build_app_stop_router(app_context),
        dependencies=[Depends(_drive), Depends(_stop_reason, scope="function")],
    )


def build_server(
    microscope: Optional[FibsemMicroscope] = None,
    app_context: Optional["AppContext"] = None,
    auth: Optional[AuthConfig] = None,
    serve_microscope: bool = True,
    services: Optional[Mapping[str, Any]] = None,
    operator=None,
    session=None,
    instruments: Sequence[Instrument] = (),
    agent: Optional[AgentPart] = None,
) -> FastAPI:
    """Build the server app around a connected microscope, or around
    ``session`` (an ``AppSession``), whose microscope every route reads when it
    is called: ``/microscope`` answers 409 ``not_connected`` without one, and
    the operator connects one through ``/microscope/connect``.

    ``instruments`` are served beside the microscope, with or without one: such
    as a `DeviceInstrument` built from a Device Server file. Their devices list
    under ``/microscope/devices``; the state routes still need a microscope.

    ``auth`` defaults to a generated token at Watch.
    ``app_context`` is the application's view (its ``AppContext`` subclass);
    passing one mounts the ``/app`` routes and flips ``routers.app`` in /capabilities.

    ``serve_microscope`` is the App Server's microscope setting:
    every route under ``/microscope``, reads included, since a read reaches the
    instrument too. False leaves each answering 404 ``microscope_off``, and
    /capabilities reports ``routers.microscope`` off. The App Server passes its
    preference, which is on by default.

    ``services`` are the analysis services (`fibsem.services.analysis`), served
    under ``/services`` whatever ``serve_microscope`` is, since they use no
    device: by default a new copy of each.

    ``agent`` is what the server serves for an agent
    (`fibsem.server.agent_part`): with an ``app_context``, the agent's
    requests, session, plan, review list, transcript and evidence. None serves
    no agent. ``operator`` is the session's ``AgentControl``: passing one with
    an ``agent`` mounts the operator's routes, behind the operator token.

    The App Server pairs nothing and serves no pages: the gateway pairs every
    computer and agent into the ``paired.json`` the App Server checks tokens
    against, and serves the web app on its own port (`fibsem.gateway`).
    """
    if auth is None:
        auth = AuthConfig.generate()

    app = FastAPI(title="fibsem server", version=API_VERSION)
    # Each log line written for an agent's call names the agent that made it.
    log_fields.provide("agent", agent_fields)
    app.add_middleware(_AgentActs)
    # Outermost: a call that skipped the gateway that started this server
    # reaches nothing.
    app.add_middleware(GatewayOnly)
    app.state.auth = auth
    served = ServedInstrument(microscope, session, instruments)
    app.state.served = served
    # The last value of each instrument read, for a caller that won't wait
    # while the instrument is busy.
    kept = KeptReads()
    app.state.session = session
    # The app the operator works in, as the agent's refusals name it.
    app.state.app_name = app_context.app_name if app_context else "fibsemOS"
    app.state.app_context = app_context
    if operator is not None and agent is None:
        logger.warning("operator given with no agent part: no operator routes")
    agent = app.state.agent = agent or NO_AGENT
    if services is None:
        from fibsem.services.analysis import analysis_services

        services = analysis_services()
    app.state.services = services
    # What the agent may never do here, answered before its level (auth.py).
    app.state.blocked_route = _blocked_route(served) if serve_microscope else None

    @app.exception_handler(StarletteHTTPException)
    async def _refused(request: Request, exc: StarletteHTTPException) -> Response:
        _record_refusal(request, exc)
        return await http_exception_handler(request, exc)

    refuse_invalid_requests(app)

    @app.exception_handler(Exception)
    def _unhandled(request: Request, exc: Exception) -> JSONResponse:
        # The remote caller must be able to tell a bad request from a fallen-over
        # microscope; FastAPI's default 500 hides everything.
        return JSONResponse(
            status_code=500,
            content={"detail": {"error_type": type(exc).__name__, "message": str(exc)}},
        )

    # /capabilities, which every client reads first, whatever is mounted.
    base = APIRouter(dependencies=[Depends(require_monitoring())])
    # The whole instrument: who it is, and its state across stage and beams.
    whole = APIRouter(prefix=MICROSCOPE, route_class=_RefusingRoute)

    # --- Health / capabilities ---

    @app.get("/health")
    def health():
        # Open to anyone, the same shape as every fibsem program's; everything
        # else about this server lives in /capabilities.
        return health_answer("fibsem-app-server", API_VERSION)

    @base.get("/capabilities")
    def capabilities(request: Request):
        # this PC's operator only: a paired computer can't reach 127.0.0.1
        operator = auth.operator_token is not None and hmac.compare_digest(
            request.headers.get("Authorization", ""), f"Bearer {auth.operator_token}"
        )
        return {
            "api_version": API_VERSION,
            "routers": {
                "microscope": serve_microscope,
                "services": True,
                "app": app_context is not None,
                # The image tools and file reads, over the open experiment.
                "analysis": app_context is not None,
                "files": app_context is not None,
            },
            # The app the operator works in: where they set the level and
            # decide requests.
            "app_name": app.state.app_name,
            # The optional /app parts this app serves (fibsem.api.parts).
            "parts": served_parts(app_context),
            # The app's own answer classes, by the base class each stands for
            # (`AppContext.answer_types`), so a client decodes the app's facts.
            "answer_types": {
                type_path(base): type_path(own)
                for base, own in (
                    app_context.answer_types if app_context else {}
                ).items()
            },
            # The agent level: what the agent may do right now.
            "level": auth.level.value,
            # Whether this install serves an agent at all (fibsem.unreleased).
            "agent": auth.agent_allowed,
            # Whether a microscope is connected now.
            "connected": served.current is not None,
            # The kind of each instrument served now, the microscope's first
            # (``fibsem``), as a playbook's ``instrument:`` names it.
            "instruments": served.kinds,
            # The code the server runs, so an MCP server can tell it imports
            # other code (a worktree on the app's PYTHONPATH).
            "fibsem": {"version": __version__, "path": fibsem_folder()},
            # The gateway on this PC, for the operator's link to its page.
            "gateway": _gateway_url() if operator and auth.agent_allowed else None,
        }

    # --- The microscope as a whole ---

    # What it is and its state: the operator's page reads these too.
    @whole.get(
        "",
        dependencies=[Depends(require_monitoring())],
        response_model=MicroscopeInfo,
    )
    def get_microscope():
        microscope = served.require()
        info = microscope.system.info
        return answer(
            MicroscopeInfo(
                manufacturer=microscope.manufacturer,
                model=info.model,
                serial_number=info.serial_number,
                software_version=info.software_version,
                # What is fitted is not in the configuration dict -- the instrument
                # answered it at connect -- so it travels beside it.
                fitted=Fitted(manipulator=microscope.is_available("manipulator")),
                system=microscope.system.to_dict(),
                fm_camera_tilt=_fm_camera_tilt(microscope),
            )
        )

    @whole.get(
        "/state",
        dependencies=[Depends(require_monitoring())],
        response_model=StateAnswer,
    )
    def get_microscope_state(request: Request):
        microscope = served.require()
        state, age = kept.read(
            microscope,
            "state",
            lambda: StateAnswer(microscope.get_state()),
            read_wait(request),
        )
        return with_age(answer(state), age)

    def _still_allowed(websocket: WebSocket) -> Callable[[], bool]:
        """Whether a stream's caller may still read it: the operator (a paired
        computer too) at any level, the agent at Watch or above."""
        operator = is_operator_token(auth, websocket.headers.get("Authorization"))
        return lambda: operator or auth.reaches(AgentLevel.WATCH)

    # Every device's and service's changes as they happen, in the Device Server's
    # shape: a read, at Watch, until the level drops below it (the operator's
    # stays open at any level). A browser page is
    # refused, since a websocket gets no CORS.
    @whole.websocket("/events", dependencies=[Depends(_watch)])
    async def microscope_events(websocket: WebSocket):
        if "origin" in websocket.headers:
            raise refusal_error(
                403, "browser_refused", "The events socket refuses a browser page."
            )
        await stream_events(
            websocket,
            {"device": served.devices, "service": served.services},
            allowed=_still_allowed(websocket),
        )

    # A beam's live frames, opened by a client that shows them: a read, at Watch.
    @whole.websocket("/devices/{device}/live", dependencies=[Depends(_watch)])
    async def microscope_live(websocket: WebSocket, device: str):
        if "origin" in websocket.headers:
            raise refusal_error(
                403, "browser_refused", "The live socket refuses a browser page."
            )
        await stream_live(
            websocket,
            live_source(served.devices, device),
            allowed=_still_allowed(websocket),
        )

    # Who is in control, and a lease on it for calls that must not interleave
    # with anyone's (`fibsem.server.leases`): taken and renewed at Drive, given
    # up at any level, like a stop.
    @whole.get(
        "/control",
        dependencies=[Depends(require_monitoring())],
        response_model=ControlView,
    )
    def get_control(request: Request):
        current = served.control.current
        lease = served.leases.get(request.headers.get(LEASE_HEADER))
        return answer(
            ControlView(current, lease is not None and lease.entry is current)
        )

    @whole.post("/control", dependencies=[Depends(_drive)], response_model=LeaseTaken)
    def take_lease(body: ControlRequest):
        try:
            lease = served.leases.take(current_actor() or AGENT, body.action)
        except MicroscopeBusy as busy:
            raise busy_refusal(busy) from None
        return answer(LeaseTaken(lease.id, served.leases.idle_s))

    @whole.put(
        "/control/{lease}", dependencies=[Depends(_drive)], response_model=Status
    )
    def renew_lease(request: Request, lease: str):
        caller_lease(request, lease)
        return answer(Status())

    @whole.delete(
        "/control/{lease}",
        dependencies=[Depends(require_token())],
        response_model=Released,
    )
    def release_lease(lease: str):
        return answer(Released(served.leases.release(lease)))

    # A run waiting on a question lends its lease, as a local run lends.
    @whole.post(
        "/control/{lease}/lend", dependencies=[Depends(_drive)], response_model=Status
    )
    def lend_lease(request: Request, lease: str):
        served.leases.lend(caller_lease(request, lease).id)
        return answer(Status())

    @whole.delete(
        "/control/{lease}/lend",
        dependencies=[Depends(require_token())],
        response_model=LendEnded,
    )
    def end_lend(lease: str):
        return answer(LendEnded(served.leases.end_lend(lease)))

    # Restores beams and stage in their set order: Drive, and control of the
    # microscope, like any command.
    @whole.put(
        "/state",
        dependencies=[Depends(_drive), Depends(take_control, scope="function")],
        response_model=Status,
    )
    def set_microscope_state(body: MicroscopeStateRequest):
        served.require().set_state(MicroscopeState.from_dict(body.microscope_state))
        return answer(Status())

    app.include_router(base)
    if session is not None:
        # Before the /microscope routes: connecting is the operator's whether
        # or not the microscope is served.
        app.include_router(build_connection_router(session))
    refuse = _refuse(app_context)
    paths = _in_experiment(app_context)
    # The analysis services read saved data and use no device, so they are
    # served with or without the microscope: reads and queries at Watch, a
    # command at Drive with no control taken, and the same blocklist.
    app.include_router(
        build_device_router(
            lambda: services,
            read=[Depends(_watch)],
            write=[Depends(_drive)],
            command=[Depends(_drive)],
            prefix=SERVICES,
            refuse=refuse,
            paths=paths,
            noun="service",
        )
    )
    if serve_microscope:
        app.include_router(whole)
        # Every device's parameters and commands, as the device server serves
        # them: the listing for the operator's page too, other reads at Watch, writes and commands at Drive with control of the
        # microscope. The chamber's state and pressure are read here; pumping
        # and venting are the operator's, so the blocklist refuses them.
        app.include_router(
            build_device_router(
                lambda: served.devices,
                read=[Depends(_watch)],
                write=[Depends(_drive), Depends(take_control, scope="function")],
                command=[
                    Depends(_device_command_gate, scope="function"),
                    Depends(_stop_reason, scope="function"),
                ],
                prefix=MICROSCOPE + "/devices",
                listing=[Depends(require_monitoring())],
                refuse=refuse,
                paths=paths,
                on_image=lambda image: _show_in_app(served.current, image),
                kept=kept,
            )
        )
        # The microscope's services (milling, stage movement, ...) have the
        # device shape, so the same routes serve them, under /services, with the
        # same gates: a service's stop is a stop like a device's.
        app.include_router(
            build_device_router(
                lambda: served.services,
                read=[Depends(_watch)],
                write=[Depends(_drive), Depends(take_control, scope="function")],
                command=[
                    Depends(_device_command_gate, scope="function"),
                    Depends(_stop_reason, scope="function"),
                ],
                prefix=MICROSCOPE + "/services",
                listing=[Depends(require_monitoring())],
                refuse=refuse,
                paths=paths,
                noun="service",
                on_image=lambda image: _show_in_app(served.current, image),
                long_commands=True,
                adopt_control=adopt_control,
                kept=kept,
            )
        )
    else:
        # Off, the same paths answer why they are missing: a bare
        # "Not Found" reads as a wrong path, not as the operator's choice.
        app.include_router(_microscope_off_router())
    if app_context is not None:
        _include_app_routers(app, app_context, agent)
        # The agent's requests (run through the routes above), session,
        # plan and transcript. The library is the Agent Server's alone.
        mounted = (
            {"base", "app", "services"}
            | ({"microscope"} if serve_microscope else set())
            | set(served_parts(app_context))
        )
        agent.mount(
            app,
            app_context,
            auth,
            frozenset(mounted),
            refused_path=lambda kwargs: blocklist.path_outside(
                paths(kwargs), lambda: app_context.experiment_path
            ),
        )
        # What was learned on this microscope. Through the gateway its own
        # routes answer first (`fibsem.gateway.knowledge`); these answer an
        # App Server run alone, an eval run or a script.
        app.include_router(
            app_server_knowledge_router(
                lambda: app_context.experiment_path,
                lambda: app_context.experiment_sample,
            )
        )
    operator_routes = agent.operator_router(operator) if operator is not None else None
    if operator_routes is not None:
        app.include_router(operator_routes)
    return app


MICROSCOPE_OFF_MESSAGE = (
    "The microscope isn't served: the operator turns it on in Tools → App Server."
)


def _microscope_off(request: Request) -> None:
    raise refusal_error(404, "microscope_off", MICROSCOPE_OFF_MESSAGE)


def _microscope_off_router() -> APIRouter:
    """Every path under /microscope, answering a 404 that says the microscope
    is not served. Behind the token like the routes they stand in for; the
    operator's page reads why too."""
    off = APIRouter(dependencies=[Depends(require_monitoring())])
    for path in (MICROSCOPE, MICROSCOPE + "/{rest:path}"):
        off.add_api_route(
            path,
            _microscope_off,
            methods=["GET", "POST", "PUT", "DELETE"],
            include_in_schema=False,
        )
    return off
