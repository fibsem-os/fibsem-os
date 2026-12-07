"""A device server: devices on this computer, reachable from a coordinator on another.

The far side of a remote device (the METEOR PC, say). It wraps any
``fibsem.devices.Device`` and exposes what the device already describes about itself:

    GET  /health                               up, and each device's hardware reachable
    GET  /devices                              every device: parameters and commands
    GET  /devices/{device}                     one device
    GET  /devices/{device}/{parameter}         a live read       -> {"value": ...}
    PUT  /devices/{device}/{parameter}         {"value": ...}    -> {"value": written}
    GET  /devices/{device}/{parameter}/metadata                  -> limits, choices, settable
    POST /devices/{device}/commands/{command}  {"kwargs": {...}} -> {"result": ...},
                                               TIFF for a beam's FibsemImage,
                                               or np.save bytes for an array, with a
                                               frame's metadata as JSON in the
                                               X-Frame-Metadata header; with
                                               "answer": "preview", any image as
                                               {"result": {summary, path, preview}}
    POST /devices/{device}/queries/{query}     {"kwargs": {...}} -> {"result": ...},
                                               a read that moves nothing
    GET  /services, /services/{service}/...    the services the devices' drivers
                                               build over them (a scan, an approach),
                                               with the same routes as a device
    WS   /events                               {"device", "parameter", "kind", "value"}
                                               ({"service", ...} for a service's),
                                               with pings as a heartbeat
    WS   /devices/{beam}/live                  each live frame the beam acquires, as
                                               ``frames_to_bytes`` writes one: the
                                               latest, a slow client skipping frames

The coordinator side is ``fibsem.drivers.remote.devices``. A write runs the device's
``set_value``, so the server checks every value itself, whatever the client did.
Errors keep their meaning across the wire: the client raises the same exception
types a local device would.

The same routes are mounted in the App Server (``fibsem.server.server``) under
``/microscope/devices`` over ``microscope.devices``, behind its bearer token and level,
with the events at ``WS /microscope/events``. Served here on their own, every
route and stream needs this install's token or a paired computer's
(`fibsem.server.device_auth`); there is no one-commander lease.

Try it on one computer:

    python -m fibsem.server.devices --port 8765        # terminal 1: Demo beams
    python -m fibsem.server.devices --serve stage chamber manipulator  # or the rest
    python -m fibsem.server.devices --serve fm         # or a simulated FM's parts
    python -m fibsem.server.devices --config devices.yaml  # or what a file lists

On a METEOR's Linux PC, serving its real FM to the PC that drives the beams (see
INSTALLATION.md, "Delmic METEOR"), from a file naming the FM and where to serve it:

    # ~/.fibsem/device-server.yaml
    info: {manufacturer: Odemis, name: METEOR computer}   # name: what the gateway shows
    server: {host: 127.0.0.1, port: 8765}
    hardware:
      devices:
        - {name: fm, type: fm, mount_transform: none}

    python -m fibsem.server.devices --config ~/.fibsem/device-server.yaml --pair

    from fibsem.drivers.remote.devices import connect_remote_beams   # terminal 2
    beams = connect_remote_beams("127.0.0.1", 8765)
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import shutil
import socket
import sys
import threading
from functools import partial
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
    cast,
)

import numpy as np
import uvicorn
from fastapi import (
    APIRouter,
    Body,
    Depends,
    FastAPI,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.encoders import jsonable_encoder
from fastapi.responses import Response
from starlette.datastructures import Headers

import fibsem
from fibsem import config as fcfg
from fibsem import diagnostics, paths
from fibsem.acting import tagged
from fibsem.api import operator_token
from fibsem.api.headers import CALL_HEADER
from fibsem.api.images import (
    IMAGES_MEDIA_TYPE,
    TIFF_MEDIA_TYPE,
    image_answer,
    image_list_bytes,
    is_image_list,
    is_image_result,
    own_summary,
    tiff_bytes,
)
from fibsem.api.operator_token import read_device_token
from fibsem.api.responses import (
    CommandDescription,
    DeviceDescription,
    DeviceHealth,
    Health,
    MetadataAnswer,
    ParameterDescription,
    QueryDescription,
    ResultAnswer,
    RunAnswer,
    RunEnvelope,
    ValueAnswer,
    Values,
    answer,
)
from fibsem.cancellation import NothingToStop, OperationCancelledError
from fibsem.codec import decode, encode
from fibsem.devices.core import (
    CommandUnavailable,
    Device,
    DeviceFault,
    ParameterMetadata,
    ParameterOutOfRange,
    ParameterReadOnly,
    ParameterUnavailable,
    ResourceBusy,
    SafetyHalted,
)
from fibsem.devices.entries import (
    build_device_entries,
    disconnect_devices,
    resolve_device_entries,
)
from fibsem.devices.fm import FM
from fibsem.devices.runs import RUNNING, Run
from fibsem.devices.sample_loader import GridExchangeError
from fibsem.devices.wire import (
    DEVICE_API_VERSION,
    FRAME_METADATA_HEADER,
    FRAMES_MEDIA_TYPE,
    NPY_MEDIA_TYPE,
    Frame,
    command_kwargs,
    decode_argument,
    decode_kwargs,
    frames_to_bytes,
    to_wire,
    type_hints,
    type_path,
)
from fibsem.drivers.registry import REMOTE_SERVICES, service_builders
from fibsem.fm.microscope import FluorescenceMicroscope
from fibsem.instrument import DeviceInstrument
from fibsem.schema import arguments_schema
from fibsem.server.access.calls import current_call
from fibsem.server.auth import AuthConfig, refusal_error, require_operator
from fibsem.server.bodies import refuse_invalid_requests
from fibsem.server.device_auth import DeviceAuth
from fibsem.server.device_contact import (
    CONTACT_TIMEOUT_S,
    Contact,
    build_contact_router,
    contact_timeout,
)
from fibsem.server.device_pair_ask import build_pair_ask_router
from fibsem.server.kept_reads import KeptReads, read_wait, with_age
from fibsem.server.pairing import Pairing
from fibsem.server.pairing_routes import build_pairing_router
from fibsem.server.uvicorn_server import Server
from fibsem.structures.image import FibsemImage
from fibsem.structures.params import Limits, band_maxes_to_wire
from fibsem.structures.system import read_device_entries

logger = logging.getLogger(__name__)

# Before uvicorn 0.54 its default websockets implementation imports websockets.legacy,
# which websockets 14+ deprecates on import; under the test suite's warnings-as-errors
# that kills the server thread. The sans-I/O one serves /events without it.
WS_PROTOCOL = "websockets-sansio"

PROGRAM = "fibsem-device-server"
DEFAULT_CONFIG = paths.state_root() / "device-server.yaml"
"""The file served when neither --config nor --serve is given and it exists."""

"""A command that returns an array (an image) answers with ``np.save`` bytes."""

# An error keeps its type across the wire; anything else is a plain failure. These
# are refusals and outcomes, not faults: each is logged as one line, no traceback.
ERROR_STATUS = {
    ParameterUnavailable: 404,
    ParameterReadOnly: 409,
    CommandUnavailable: 409,  # not available now; the message says why
    SafetyHalted: 409,  # the instrument's Safety Halt: the operator clears it
    ParameterOutOfRange: 422,  # outside the limits of a parameter that refuses
    OperationCancelledError: 409,  # stopped: a sweep, a mill
    ResourceBusy: 409,  # held by someone else: a scanner live on the other beam
    NothingToStop: 409,  # a stop with nothing running
    GridExchangeError: 409,  # a grid not in the inventory, or the loader refused
    TypeError: 422,
    ValueError: 422,  # an argument that does not decode names its parameter
    NotImplementedError: 501,  # a command this driver has no hook for (a needle's stop)
    DeviceFault: 502,  # the hardware or its controller refused
}


def refusal(error: BaseException, what: str) -> HTTPException:
    """The answer to an expected error (one of ``ERROR_STATUS``), in the shape every
    App Server refusal has: ``error_type`` and ``message``, with ``parameter`` for
    an argument that did not decode and ``status: cancelled`` for a stop.
    Logged as one line, no traceback."""
    status = next(s for t, s in ERROR_STATUS.items() if isinstance(error, t))
    detail = {"error_type": type(error).__name__, "message": str(error)}
    if isinstance(error, OperationCancelledError):
        detail["status"] = "cancelled"
    parameter = getattr(error, "parameter", None)
    if parameter is not None:
        detail["parameter"] = parameter
    device = getattr(error, "device", None) if isinstance(error, DeviceFault) else None
    if device is not None:
        detail["device"] = device
    if isinstance(error, ResourceBusy):
        detail.update(resource=error.resource, holder=error.holder)
    logger.info(f"{what}: {status} {detail['error_type']}: {error}")
    return refusal_error(status, **detail)


def unexpected(error: BaseException, what: str) -> HTTPException:
    """The answer to any other error: 500, in the same shape as a refusal, so a
    client reads every failure one way. The traceback goes to the server's log,
    not the answer."""
    logger.error(f"{what}: {type(error).__name__}: {error}", exc_info=error)
    return refusal_error(500, type(error).__name__, str(error))


def answer_for_error(error: BaseException, what: str) -> HTTPException:
    """The answer to any error: a refusal for an expected one, else unexpected."""
    if isinstance(error, tuple(ERROR_STATUS)):
        return refusal(error, what)
    return unexpected(error, what)


def _choices_to_wire(choices: Any) -> Any:
    return None if choices is None else [to_wire(choice) for choice in choices]


def _limits(limits: Any) -> Optional[Limits]:
    """``_limits_to_dict``'s output as the limits it describes."""
    # Limits is a union, which decode reads but its signature can't say.
    return None if limits is None else decode(cast(Any, Limits), limits)


def _facts(device: Device) -> Dict[str, Any]:
    facts = getattr(device, "facts", None)  # a service has none
    if facts is None:
        return {}
    try:
        return jsonable_encoder(facts())
    except Exception as error:  # a description without facts beats none at all
        logger.warning(f"{device.name}: facts: {type(error).__name__}: {error}")
        return {}


# Why the server refuses a write or a command on a device, or None when it
# doesn't: (device, "write" or "command", name, the command's arguments).
Refuse = Callable[[Device, str, str, Mapping[str, Any]], Optional[str]]


def not_allowed(message: str) -> HTTPException:
    return refusal_error(403, "not_allowed", message)


def never_allowed(device: Device, kind: str, name: str, why: str) -> str:
    """Why the agent may not use a write or a command the blocklist names: at
    any level, so the App Server says it before the level does."""
    if kind == "write":
        return (
            f"The agent may not set {device.name}.{name}, at any level: {why}. "
            "Its value stays readable."
        )
    return f"The agent may not run {device.name}.{name}, at any level: {why}."


def describe_device(
    device: Device, refuse: Optional[Refuse] = None
) -> DeviceDescription:
    """A device's parameters, commands, queries and facts. With *refuse*, each
    parameter and command also says whether the agent may use it (``agent``):
    a parameter it may read but never set is ``settable`` and ``agent: false``."""

    def agent(kind: str, name: str, settable: bool = True) -> Optional[bool]:
        if refuse is None:
            return None
        # A parameter nobody can set is only read, and reads are never refused.
        return not settable or refuse(device, kind, name, {}) is None

    return DeviceDescription(
        name=device.name,
        class_=type(device).__name__,
        driver=getattr(device, "driver", None),
        type=getattr(device, "entry_type", None),
        parameters={
            name: ParameterDescription(
                **{
                    **info,
                    "limits": _limits(info["limits"]),
                    "choices": _choices_to_wire(info["choices"]),
                },
                type_path=_type_path(device, name),
                agent=agent("write", name, info["settable"]),
            )
            for name, info in device.describe().items()
        },
        commands={
            name: CommandDescription(
                signature=info.signature,
                arguments=_arguments(device, name),
                returns=_returns(device, name),
                available=info.available,
                reason=info.reason,
                agent=agent("command", name),
                long=info.long,
                safety=info.safety,
                label=info.label,
            )
            for name, info in device.commands.items()
        },
        queries={
            name: QueryDescription(
                signature=info.signature,
                arguments=_arguments(device, name),
                returns=_returns(device, name),
                available=info.available,
                reason=info.reason,
            )
            for name, info in getattr(device, "queries", {}).items()
        },
        facts=_facts(device),
    )


def _arguments(device: Device, name: str) -> Dict[str, Any]:
    """A command's or query's arguments as JSON Schema (``fibsem.schema``): what an
    agent sends, with the units, SI limits and choices the GUI reads."""
    try:
        return arguments_schema(getattr(type(device), name))
    except Exception as error:  # a schema is a help, never a reason to fail a listing
        logger.warning(f"{device.name}.{name}: no argument schema: {error!r}")
        return {}


def _type_path(device: Device, parameter: str) -> Optional[str]:
    """A parameter's type as its path (`type_path`), so a client reads its value
    as that type."""
    try:
        return type_path(device.declared_parameters()[parameter].type)
    except Exception as error:  # a type is a help, never a reason to fail a listing
        logger.warning(f"{device.name}.{parameter}: no type path: {error!r}")
        return None


def _returns(device: Device, name: str) -> Optional[str]:
    """What a command or query returns, as its type's path (`type_path`), so a
    client reads its result as that type. None when it declares nothing."""
    hint = type_hints(getattr(type(device), name)).get("return")
    try:
        return None if hint is None else type_path(hint)
    except Exception as error:  # a type is a help, never a reason to fail a listing
        logger.warning(f"{device.name}.{name}: no return type: {error!r}")
        return None


def metadata_payload(metadata: ParameterMetadata) -> MetadataAnswer:
    return MetadataAnswer(
        limits=metadata.limits,
        choices=_choices_to_wire(metadata.choices),
        settable=metadata.settable,
        native_max=metadata.native_max,
        native_unit=metadata.native_unit,
        reason=metadata.reason,
        native_max_by_band=band_maxes_to_wire(metadata.native_max_by_band),
    )


def device_health(device: Device) -> DeviceHealth:
    """A driver that can tell whether its hardware answers defines ``check_health()``,
    returning None when fine or a reason when not. Without one, a device is as healthy
    as the server serving it."""
    check = getattr(device, "check_health", None)
    if check is None:
        return DeviceHealth(ok=True)
    try:
        problem = check()
    except Exception as error:
        problem = f"{type(error).__name__}: {error}"
    return DeviceHealth(ok=problem is None, detail=problem)


# How many events may wait for one client before its stream is closed.
STREAM_BACKLOG = 1000


async def stream_events(
    websocket: WebSocket,
    sources: Mapping[str, Mapping[str, Any]],
    allowed: Callable[[], bool] = lambda: True,
    backlog: int = STREAM_BACKLOG,
) -> None:
    """Send *websocket* the signals of every device and service in *sources* until
    it closes, each as ``{noun: name, "parameter", "kind", "value"}``.

    *sources* maps a noun (``"device"``, ``"service"``) to its map by name, read as
    the stream opens. Kinds ``changed`` and ``metadata`` are a parameter's;
    ``signal`` is one of the source's ``remote_signals``, named in ``parameter``,
    its value the signal's argument (a list when it has several). Signals are
    emitted on any thread. The stream closes once *allowed* answers False, or
    once more than *backlog* events wait for a client that isn't reading.
    """
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue(maxsize=backlog)
    behind = asyncio.Event()
    connected: List[Tuple[Any, Callable[..., None]]] = []

    def offer(event: Dict[str, Any]) -> None:
        if queue.full():
            behind.set()
        else:
            queue.put_nowait(event)

    def follow(noun, source, signal, kind, as_wire, name=None) -> None:
        def publish(parameter: str, *args: Any) -> None:
            try:
                event = {
                    noun: source.name,
                    "parameter": parameter,
                    "kind": kind,
                    "value": jsonable_encoder(as_wire(*args)),
                }
                loop.call_soon_threadsafe(offer, event)
            except Exception:  # noqa: BLE001 - the emitter must not pay for it
                logger.debug(f"could not send {source.name}.{parameter}", exc_info=True)

        # A parameter's signals carry its name; a remote signal is named here.
        callback = publish if name is None else partial(publish, name)
        signal.connect(callback)
        connected.append((signal, callback))

    for noun, by_name in sources.items():
        for source in list(by_name.values()):
            follow(noun, source, source.changed, "changed", to_wire)
            follow(
                noun,
                source,
                source.metadata_changed,
                "metadata",
                lambda metadata: encode(metadata_payload(metadata)),
            )
            for name in getattr(source, "remote_signals", ()):
                follow(
                    noun, source, getattr(source, name), "signal", _signal_value, name
                )
    await websocket.accept()
    closed = asyncio.ensure_future(_until_closed(websocket))
    # A send to a client that isn't reading never finishes, so falling behind
    # interrupts it.
    stop = {closed, asyncio.ensure_future(behind.wait())}
    try:
        while allowed() and not behind.is_set():
            event = asyncio.ensure_future(queue.get())
            await asyncio.wait(
                {event, *stop}, timeout=1.0, return_when=asyncio.FIRST_COMPLETED
            )
            if closed.done():
                event.cancel()
                return
            if not event.done():
                event.cancel()
                continue
            sending = asyncio.ensure_future(
                websocket.send_text(json.dumps(event.result()))
            )
            await asyncio.wait({sending, *stop}, return_when=asyncio.FIRST_COMPLETED)
            if closed.done():
                sending.cancel()
                return
            if sending.done():
                sending.result()  # a disconnect raises here
            else:
                sending.cancel()
        # Too far behind: try again later, and read again on reopening. Otherwise
        # a policy violation: refused from now on.
        await websocket.close(code=1013 if behind.is_set() else 1008)
    except WebSocketDisconnect:
        pass
    finally:
        for task in stop:
            task.cancel()
        for signal, callback in connected:
            signal.disconnect(callback)


async def stream_live(
    websocket: WebSocket, beam: Any, allowed: Callable[[], bool] = lambda: True
) -> None:
    """Send *websocket* each frame *beam*'s live view acquires (``live_frame``),
    raw, with its metadata (`live_frame_bytes`), until it closes. Only the latest
    frame waits: one that arrives while the last is sending replaces any waiting,
    so a slow client gets fewer frames, never older ones. It closes once
    *allowed* answers False."""
    loop = asyncio.get_running_loop()
    latest: List[Any] = [None]
    fresh = asyncio.Event()

    def take(image: Any) -> None:
        latest[0] = image
        loop.call_soon_threadsafe(fresh.set)

    beam.live_frame.connect(take)
    await websocket.accept()
    closed = asyncio.ensure_future(_until_closed(websocket))
    try:
        while allowed():
            waiting = asyncio.ensure_future(fresh.wait())
            await asyncio.wait(
                {waiting, closed}, timeout=1.0, return_when=asyncio.FIRST_COMPLETED
            )
            if closed.done():
                waiting.cancel()
                return
            if not waiting.done():
                waiting.cancel()
                continue
            fresh.clear()
            image, latest[0] = latest[0], None
            if image is None:
                continue
            sending = asyncio.ensure_future(
                websocket.send_bytes(live_frame_bytes(image))
            )
            await asyncio.wait({sending, closed}, return_when=asyncio.FIRST_COMPLETED)
            if closed.done():
                sending.cancel()
                return
            sending.result()  # a disconnect raises here
        await websocket.close(code=1008)
    except WebSocketDisconnect:
        pass
    finally:
        closed.cancel()
        beam.live_frame.disconnect(take)


def live_frame_bytes(image: FibsemImage) -> bytes:
    """A live frame as one ``frames_to_bytes`` frame: its data and its metadata."""
    metadata = image.metadata.to_dict() if image.metadata is not None else {}
    return frames_to_bytes([Frame(image.data, metadata)])


def _signal_value(*args: Any) -> Any:
    return to_wire(args[0] if len(args) == 1 else list(args))


async def _until_closed(websocket: WebSocket) -> None:
    """Clients only listen, so anything received is the close."""
    try:
        while True:
            await websocket.receive_text()
    except (WebSocketDisconnect, RuntimeError):
        return


# How long ``GET .../run`` may wait for a run to end: under the MCP server's 120 s
# timeout, so a wait answers before the call gives up.
RUN_WAIT_CAP_S = 60.0

# A command or query with no arguments may be posted with no body.
_NO_BODY = Body(default={})


# What a command answers that is not JSON: a beam's image, a z-stack, an array.
BINARY_ANSWERS = (
    TIFF_MEDIA_TYPE,
    FRAMES_MEDIA_TYPE,
    NPY_MEDIA_TYPE,
    IMAGES_MEDIA_TYPE,
)


ZIP_MEDIA_TYPE = "application/zip"


def _under(path: str, root: str) -> bool:
    root = os.path.realpath(root)
    return os.path.commonpath([root, os.path.realpath(path)]) == root


def _zipped(folder: Optional[str]) -> bytes:
    """Every file under *folder* in a zip, by its path inside it; empty for None."""
    import zipfile

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        if folder is not None:
            for root, _, files in os.walk(folder):
                for name in files:
                    full = os.path.join(root, name)
                    archive.write(full, os.path.relpath(full, folder))
    return buffer.getvalue()


def build_device_router(
    devices: Callable[[], Mapping[str, Device]],
    read: Sequence[Any] = (),
    write: Sequence[Any] = (),
    command: Sequence[Any] = (),
    prefix: str = "/devices",
    noun: str = "device",
    on_image: Optional[Callable[[FibsemImage], None]] = None,
    refuse: Optional[Refuse] = None,
    long_commands: bool = False,
    adopt_control: Optional[Callable[[Request], Optional[Callable[[], None]]]] = None,
    paths: Optional[Callable[[Mapping[str, Any]], Dict[str, Any]]] = None,
    listing: Optional[Sequence[Any]] = None,
    kept: Optional[KeptReads] = None,
) -> APIRouter:
    """The ``/devices`` routes over whatever *devices* returns, by name.

    *devices* is called per request, so a map that changes (an FM reconnecting) is
    served as it is now. A service has the device shape, so the App Server serves
    the microscope's services with the same routes under ``prefix="/services"``
    (*noun* names them in a 404). *read*, *write* and *command* are FastAPI
    dependencies for the reads, the parameter writes and the commands: the device
    server passes none, the App Server its token, level and hardware lock. A query
    moves nothing, so it takes the *read* dependencies, not the hardware lock.
    *on_image* is given each image a command acquired, before it is answered: the
    App Server shows it in the app's views. *refuse* says why a write
    or a command is never allowed here (403 ``not_allowed``), and the listings
    mark those (``agent: false``): the App Server's blocklist. *paths* reads a
    command's or query's relative paths where they belong (the App Server: in the
    open experiment), before *refuse* checks them. *listing*, when given,
    gates the listing of every device in place of *read*. *kept* answers a
    value read and a parameter read with the last value while the instrument is
    busy, to a caller that asks (`fibsem.server.kept_reads`).

    With *long_commands*, a command marked ``long`` answers at once with its run
    and runs on, and ``GET {prefix}/{name}/run`` reads the service's latest run
    (`fibsem.devices.runs`), whoever started it: this route, a task or the
    operator. *adopt_control* keeps the control of the microscope the request
    took until the run ends. Without, every command answers when it ends: the device
    server, whose client (the remote driver) waits for it.
    """
    router = APIRouter()

    def lookup(name: str) -> Device:
        try:
            return devices()[name]
        except KeyError:
            raise refusal_error(404, "not_found", f"no {noun} '{name}'") from None

    def parameter_of(device: str, name: str) -> Any:
        d = lookup(device)
        if name not in d.declared_parameters():
            raise refusal_error(
                404, "not_found", f"'{device}' declares no parameter '{name}'"
            )
        return getattr(d, name)  # ParameterUnavailable when this backend lacks it

    def check(d: Device, kind: str, name: str, kwargs: Mapping[str, Any]) -> None:
        why = refuse(d, kind, name, kwargs) if refuse is not None else None
        if why is None:
            return
        # A reason came from `refuse`, so there is one.
        if cast(Refuse, refuse)(d, kind, name, {}) is None:
            # Refused for its arguments (a path outside the experiment), not itself.
            raise not_allowed(f"{d.name}.{name} refused: {why}.")
        raise not_allowed(never_allowed(d, kind, name, why))

    def run(call: Any, what: str) -> Any:
        try:
            return call()
        except HTTPException:
            raise
        except Exception as error:
            raise answer_for_error(error, what) from None

    def kept_answer(
        request: Request, d: Device, name: str, read: Callable[[], Any]
    ) -> Response:
        if kept is None:
            return answer(read())
        value, age = kept.read(d, name, read, read_wait(request))
        return with_age(answer(value), age)

    @router.get(
        prefix,
        dependencies=list(read if listing is None else listing),
        response_model=Dict[str, DeviceDescription],
    )
    def list_devices() -> Response:
        return answer(
            {name: describe_device(d, refuse) for name, d in devices().items()},
            Dict[str, DeviceDescription],
        )

    @router.get(
        prefix + "/{device}",
        dependencies=list(read),
        response_model=DeviceDescription,
    )
    def get_device(device: str) -> Response:
        return answer(describe_device(lookup(device), refuse))

    if long_commands:
        # Before /{parameter}, which would otherwise take "run" as a name.
        @router.get(
            prefix + "/{device}/run",
            dependencies=list(read),
            response_model=RunEnvelope,
        )
        def read_run(
            device: str, run_id: Optional[str] = None, wait: float = 0.0
        ) -> Response:
            """The latest run of a long command, whoever started it, waiting up
            to *wait* seconds (at most a minute) for it to end; with *run_id*,
            for that run."""
            runs = lookup(device).runs
            found = runs.wait(run_id, min(max(wait, 0.0), RUN_WAIT_CAP_S))
            if found is None:
                raise refusal_error(
                    404, "not_found", f"{noun} {device} has run no long command"
                )
            return answer(RunEnvelope(run_answer(device, found)))

        @router.get(prefix + "/{device}/run/files", dependencies=list(read))
        def read_run_files(device: str, run_id: str, remove: bool = False) -> Response:
            """The folder an ended run saved into (its result's ``path``), as a
            zip: for a remote microscope, whose task ran here and whose files
            belong on its own computer. Only a folder under this app's data
            folder, where a run given no path saves; *remove* deletes it once
            read, so this computer keeps none of it."""
            found = lookup(device).runs.wait(run_id, 0.0)
            if found is None or found.run_id != run_id or found.state == RUNNING:
                raise refusal_error(
                    404, "not_found", f"{noun} {device} has no ended run {run_id}"
                )
            folder = (
                (found.result or {}).get("path")
                if isinstance(found.result, dict)
                else None
            )
            if folder is None:
                return Response(_zipped(None), media_type=ZIP_MEDIA_TYPE)
            if not _under(folder, fcfg.DATA_CC_PATH) or not os.path.isdir(folder):
                raise refusal_error(
                    403, "not_allowed", f"run {run_id} saved outside the data folder"
                )
            content = _zipped(folder)
            if remove:
                shutil.rmtree(folder, ignore_errors=True)
            return Response(content, media_type=ZIP_MEDIA_TYPE)

    # Before /{parameter}, which would otherwise take "values" as a name.
    @router.get(
        prefix + "/{device}/values", dependencies=list(read), response_model=Values
    )
    def read_values(request: Request, device: str) -> Response:
        """Every parameter's value in one call; those this backend lacks are
        named apart, not failed."""
        d = lookup(device)

        def read() -> Values:
            values, unavailable = {}, []
            for name in d.declared_parameters():
                try:
                    value = getattr(d, name).get_value()
                except ParameterUnavailable:
                    unavailable.append(name)
                    continue
                except Exception as error:
                    raise answer_for_error(error, f"{noun} {device}.{name}") from None
                values[name] = to_wire(value)
            return Values(values, unavailable)

        return kept_answer(request, d, "values", read)

    @router.get(
        prefix + "/{device}/{parameter}",
        dependencies=list(read),
        response_model=ValueAnswer,
    )
    def read_parameter(request: Request, device: str, parameter: str) -> Response:
        param = run(
            lambda: parameter_of(device, parameter), f"{noun} {device}.{parameter}"
        )

        def read() -> ValueAnswer:
            value = run(param.get_value, f"{noun} {device}.{parameter}")
            return ValueAnswer(to_wire(value))

        return kept_answer(request, lookup(device), parameter, read)

    @router.put(
        prefix + "/{device}/{parameter}",
        dependencies=list(write),
        response_model=ValueAnswer,
    )
    def write_parameter(device: str, parameter: str, body: Dict[str, Any]) -> Response:
        what = f"{noun} {device}.{parameter}"
        param = run(lambda: parameter_of(device, parameter), what)
        check(lookup(device), "write", parameter, {})
        value = run(lambda: decode_argument(parameter, param.type, body["value"]), what)
        return answer(ValueAnswer(to_wire(run(lambda: param.set_value(value), what))))

    @router.get(
        prefix + "/{device}/{parameter}/metadata",
        dependencies=list(read),
        response_model=MetadataAnswer,
    )
    def metadata(device: str, parameter: str) -> Response:
        return answer(
            metadata_payload(
                run(
                    lambda: parameter_of(device, parameter).effective_metadata(),
                    f"{noun} {device}.{parameter}",
                )
            )
        )

    def shown(result: Any) -> Any:
        """*result*, each image in it given to *on_image* first."""
        if on_image is not None:
            for image in _images_in(result):
                on_image(image)
        return result

    def json_answer(result: Any, preview: bool) -> Any:
        """A command's result as JSON. An image list, or with *preview* any
        image, answers what an agent reads: a summary, its saved path and a
        small JPEG (image_answer). So does an image under ``image`` in a dict
        (a tiled overview's answer), and another instrument's image always
        (`own_summary`: it has no data form of its own)."""
        if (preview and is_image_result(result)) or is_image_list(result):
            return image_answer(result)
        if own_summary(result) is not None:  # another instrument's: no data form
            return image_answer(result)
        if isinstance(result, dict) and (
            isinstance(result.get("image"), FibsemImage)
            or own_summary(result.get("image")) is not None
        ):
            return json_answer(
                {**result, "image": image_answer(result["image"])}, preview
            )
        # A structure with to_dict answers that (an autofocus result, its summary).
        return jsonable_encoder(to_wire(result))

    @router.post(
        prefix + "/{device}/commands/{command}",
        dependencies=list(command),
        response_model=ResultAnswer,
        responses={200: {"content": {media: {} for media in BINARY_ANSWERS}}},
    )
    def call(
        request: Request, device: str, command: str, body: Dict[str, Any] = _NO_BODY
    ) -> Any:
        d = lookup(device)
        if command not in d.commands:
            raise refusal_error(
                404, "not_found", f"'{device}' has no command '{command}'"
            )
        method = getattr(d, command)
        what = f"{noun} {device}.{command}"
        kwargs = run(lambda: command_kwargs(method, body), what)
        if paths is not None:
            kwargs = paths(kwargs)
        check(d, "command", command, kwargs)
        info = d.commands[command]
        if not info.available:
            why = f": {info.reason}" if info.reason else ""
            raise refusal(
                CommandUnavailable(f"{device}.{command} is not available now{why}"),
                what,
            )
        if long_commands and d.commands[command].long:
            release = adopt_control(request) if adopt_control is not None else None
            agent_call = current_call()
            labels = {}
            if agent_call is not None:
                # What the agent's call was, for the run's events to say.
                labels = {
                    key: value
                    for key, value in (
                        ("action", agent_call.action),
                        ("level", agent_call.level),
                        ("evidence", agent_call.evidence),
                    )
                    if value
                }
            started = d.runs.start(
                command,
                lambda: shown(method(**kwargs)),
                before_end=release,
                labels=labels,
            )
            if agent_call is not None:
                agent_call.run_id = started.run_id  # its run's events say how it went
            return answer(ResultAnswer(started.to_dict()))
        result = shown(run(lambda: method(**kwargs), what))
        headers = {}
        # "answer": "preview" asks for what an agent reads. Otherwise the data
        # itself, for programs.
        preview = body.get("answer") == "preview"
        if body.get("answer") == "data" and is_image_list(result):
            return Response(image_list_bytes(result), media_type=IMAGES_MEDIA_TYPE)
        if (preview and is_image_result(result)) or is_image_list(result):
            return answer(ResultAnswer(json_answer(result, preview)))
        if isinstance(result, FibsemImage):  # a beam's image: TIFF
            return Response(tiff_bytes(result), media_type=TIFF_MEDIA_TYPE)
        if (
            isinstance(result, list)
            and result
            and all(isinstance(item, Frame) for item in result)
        ):  # several images, a z-stack: one archive
            return Response(frames_to_bytes(result), media_type=FRAMES_MEDIA_TYPE)
        if isinstance(result, Frame):  # the image, its metadata in a header
            headers[FRAME_METADATA_HEADER] = json.dumps(
                jsonable_encoder(result.metadata)
            )
            result = result.data
        if isinstance(result, np.ndarray):  # an image: binary, not JSON
            buffer = io.BytesIO()
            np.save(buffer, result, allow_pickle=False)
            return Response(
                buffer.getvalue(), media_type=NPY_MEDIA_TYPE, headers=headers
            )
        return answer(ResultAnswer(json_answer(result, preview)))

    # Each ended run's answer, made once (its images' previews, and its
    # error's answer, which logs it): the latest per device.
    answers: Dict[str, Tuple[str, RunAnswer]] = {}
    answers_lock = threading.Lock()

    def run_answer(device: str, found: Run) -> RunAnswer:
        """*found* as the route answers it: its result as a command's answer
        would carry it, and its error as a refusal does."""
        if found.state == RUNNING:
            return RunAnswer(**found.to_dict())
        with answers_lock:
            made = answers.get(device)
            if made is not None and made[0] == found.run_id:
                return made[1]
            ended = RunAnswer(**found.to_dict())
            ended.result = json_answer(found.result, preview=True)
            if found.exception is not None:
                what = f"{noun} {device}.{found.command}"
                refused = answer_for_error(found.exception, what)
                # A refusal's detail is its error_type and message.
                detail = cast(Dict[str, Any], refused.detail)
                ended.error, ended.status_code = detail, refused.status_code
            answers[device] = (found.run_id, ended)
            return ended

    @router.post(
        prefix + "/{device}/queries/{query}",
        dependencies=list(read),
        response_model=ResultAnswer,
    )
    def ask(device: str, query: str, body: Dict[str, Any] = _NO_BODY) -> Response:
        d = lookup(device)
        if query not in getattr(d, "queries", {}):
            raise refusal_error(404, "not_found", f"'{device}' has no query '{query}'")
        method = getattr(d, query)
        what = f"{noun} {device}.{query}"
        kwargs = run(lambda: decode_kwargs(method, body.get("kwargs", {})), what)
        if paths is not None:
            kwargs = paths(kwargs)
        check(d, "query", query, kwargs)
        result = run(lambda: method(**kwargs), what)
        # A query is asked by an agent: an image (a pattern preview) comes back
        # as one it reads.
        return answer(ResultAnswer(json_answer(result, preview=True)))

    return router


def _images_in(result: Any) -> List[FibsemImage]:
    """Every FibsemImage a command returned: one, or the ones in its lists."""
    if isinstance(result, FibsemImage):
        return [result]
    if isinstance(result, (list, tuple)):
        return [image for item in result for image in _images_in(item)]
    return []


def live_source(devices: Mapping[str, Device], name: str) -> Any:
    """The device *name* names, if it has a live view; else 404."""
    device = devices.get(name)
    if device is None or not hasattr(device, "live_frame"):
        raise refusal_error(404, "not_found", f"no beam '{name}' with a live view")
    return device


class _TagsCall:
    """The agent's call a request serves, as the App Server names it
    (``X-Agent-Call``), on everything the request causes here: this program's
    log lines (`fibsem.util.log_fields`), and a long command's run, which
    starts with the request's context. Pure ASGI middleware, as the App
    Server's: a sync route runs in a worker thread with a copy of the context."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        call_id = None
        if scope["type"] == "http":
            call_id = Headers(scope=scope).get(CALL_HEADER)
        # A tool call's id is short; anything else is not one.
        with tagged(call_id if call_id and len(call_id) <= 128 else None):
            await self.app(scope, receive, send)


def build_device_app(
    devices: Iterable[Device],
    auth: Optional[DeviceAuth] = None,
    services: Iterable[Any] = (),
    contact_timeout: float = CONTACT_TIMEOUT_S,
    computer: Optional[str] = None,
) -> FastAPI:
    """The server's routes over these devices, looked up by ``device.name``,
    behind *auth*: this install's token and paired computers by default.
    *services* (`driver_services`) are served the same way under ``/services``.
    They all share one Safety Halt, linked with the App Server's at ``/contact``
    (`fibsem.server.device_contact`); *contact_timeout* is how long without the
    App Server before work marked for it is stopped. Its health names
    *computer* as where it serves from, else this computer's own name."""
    computer = computer or socket.gethostname()
    by_name: Dict[str, Device] = {device.name: device for device in devices}
    service_by_name: Dict[str, Any] = {service.name: service for service in services}
    contact = Contact(
        [*by_name.values(), *service_by_name.values()], contact_timeout
    ).start()
    auth = auth if auth is not None else DeviceAuth.from_disk()
    app = FastAPI(title="fibsem devices")
    app.add_middleware(_TagsCall)
    refuse_invalid_requests(app)
    app.state.auth = auth
    app.state.contact = contact
    token = Depends(require_operator())
    # DeviceAuth has what the pairing routes read from an AuthConfig.
    app.include_router(build_pairing_router(cast(AuthConfig, auth)))
    # Asking to pair goes on to this computer's gateway, where it is allowed.
    app.include_router(build_pair_ask_router(auth.token))
    app.include_router(build_contact_router(contact), dependencies=[token])

    @app.get("/health", dependencies=[token], response_model=Health)
    def health() -> Response:
        """Up, and for each device whether its driver can reach the hardware."""
        devices = {name: device_health(d) for name, d in by_name.items()}
        return answer(
            Health(
                all(d.ok for d in devices.values()),
                devices,
                program=PROGRAM,
                version=fibsem.__version__,
                api_version=DEVICE_API_VERSION,
                halted=contact.halted,
                lost_contact=contact.lost,
                computer=computer,
            )
        )

    app.include_router(build_device_router(lambda: by_name), dependencies=[token])
    # Listed even when there are none, so a client can tell "none" from a server
    # too old to have them (404).
    app.include_router(
        build_device_router(
            lambda: service_by_name,
            prefix="/services",
            noun="service",
            long_commands=True,
        ),
        dependencies=[token],
    )

    @app.websocket("/events", dependencies=[token])
    async def events(websocket: WebSocket) -> None:
        await stream_events(websocket, {"device": by_name, "service": service_by_name})

    @app.websocket("/devices/{device}/live", dependencies=[token])
    async def live(websocket: WebSocket, device: str) -> None:
        await stream_live(websocket, live_source(by_name, device))

    return app


class DeviceServer:
    """Runs the app with uvicorn on a background thread, for tests and scripts."""

    def __init__(
        self,
        devices: Iterable[Device],
        host: str = "127.0.0.1",
        port: int = 0,
        auth: Optional[DeviceAuth] = None,
        services: Iterable[Any] = (),
        contact_timeout: float = CONTACT_TIMEOUT_S,
    ):
        config = uvicorn.Config(
            build_device_app(devices, auth, services, contact_timeout),
            host=host,
            port=port,
            log_level="warning",
            timeout_graceful_shutdown=1,
            ws=WS_PROTOCOL,
        )
        self.app = config.app
        # The app built just above, which keeps its contact on its state.
        self.contact: Contact = cast(Any, self.app).state.contact
        self._server = Server(config)
        self._thread: Optional[threading.Thread] = None

    @property
    def port(self) -> int:
        """The port actually bound (useful with ``port=0``)."""
        return self._server.servers[0].sockets[0].getsockname()[1]

    def start(self) -> "DeviceServer":
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        while not self._server.started:
            if not self._thread.is_alive():
                raise RuntimeError("device server failed to start")
            threading.Event().wait(0.01)
        return self

    def stop(self) -> None:
        self.contact.close()
        self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5)


DEMO_PARTS = ("beams", "stage", "chamber", "manipulator")
"""What of the Demo microscope a device server can serve."""


def demo_devices(parts: Sequence[str] = ("beams",)) -> List[Device]:
    """The Demo microscope's beams, standing in for real hardware, and its stage,
    chamber and manipulator when *parts* names them."""
    from fibsem import utils

    microscope, _ = utils.setup_session(manufacturer="Demo")
    devices: List[Device] = []
    for part in parts:
        if part == "beams":
            devices += microscope.beams.values()
        else:
            devices.append(microscope.devices[part])
    return devices


SERVED_FM_DRIVERS = {"fm": "Demo"}
"""The FM ``--serve`` names, and the driver whose fm entry each builds."""

HOST_FM_KEYS = (
    "address",
    "port",
    "offset",
    "origin",  # its older name
    "range",
    "available_orientations",
    "orientation",
    "pose",  # the older name of orientation
    "focus_position",
    "limit_position",
    "camera_tilt",
)
"""fm entry keys the host's remote entry owns, refused in a Device Server's file."""


def served_fm_settings(serve: str) -> Dict[str, Any]:
    """The one-entry file that ``--serve fm`` stands for."""
    entry: Dict[str, Any] = {
        "name": "fm",
        "type": "fm",
        "driver": SERVED_FM_DRIVERS[serve],
        "required": True,
    }
    return {"hardware": {"devices": [entry]}}


def read_server_settings(path: str) -> Dict[str, Any]:
    """A Device Server's file: a microscope configuration's ``info`` and
    ``hardware.devices``, and a ``server:`` block with its ``host`` and ``port``."""
    import yaml

    from fibsem.codec.upgrades.configuration import upgrade

    with open(path) as f:
        return upgrade(yaml.safe_load(f) or {})


def _refuse_unservable(entries: Iterable[Any], allow_remote: bool = False) -> None:
    """Refuse an entry a Device Server can't serve, before anything is built. With
    *allow_remote* (the App Server's own devices) a remote entry is built as usual."""
    for entry in entries:
        if entry.is_remote:
            if allow_remote:
                continue
            raise ValueError(
                f"'{entry.name}' is a remote entry: a Device Server serves the devices "
                "it builds itself. Put remote entries in the host's configuration."
            )
        host_keys = [key for key in HOST_FM_KEYS if key in entry.options]
        if entry.type == "fm" and host_keys:
            raise ValueError(
                f"'{entry.name}' sets {', '.join(host_keys)}, which belong on the "
                "host's remote fm entry, not the Device Server's."
            )


def configured_devices(
    source: Union[str, Mapping[str, Any]],
    allow_remote: bool = False,
    shared: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Device], List[Callable[[], None]]]:
    """The devices a configuration's ``hardware.devices`` lists, each built by its own
    driver with no microscope (``BuildContext.microscope`` is None), as a unit's PC
    serves them; and what their builders registered to close
    (`fibsem.devices.entries.disconnect_devices` closes both).

    *source* is a file, or its settings already read. It has the shape of a
    microscope configuration, so entries copy across. An entry names its ``driver``,
    unless ``info.manufacturer`` names one for all of them. An entry that can't be
    built is left out with a warning, unless it is ``required: true``; one the
    server can't serve is refused (`_refuse_unservable`), except a remote entry with
    *allow_remote*, for the App Server's own devices. An ``fm`` entry is served
    as the FM's parts and group, which the host's remote FM mirrors. Roles are not
    bound: each device is served on its own. *shared* starts the builders' scratch
    space (`BuildContext.shared`), where the remote driver leaves the services of
    the Device Servers it reached.
    """
    settings = read_server_settings(source) if isinstance(source, str) else source
    configured = read_device_entries(settings)
    _refuse_unservable(configured.values(), allow_remote=allow_remote)
    manufacturer = (settings.get("info") or {}).get("manufacturer")
    resolved = resolve_device_entries([], configured, manufacturer)
    cleanups: List[Callable[[], None]] = []
    built: Dict[str, Device] = {}
    for name, device in build_device_entries(
        resolved, None, shared=shared, cleanups=cleanups
    ).items():
        if isinstance(device, FluorescenceMicroscope):
            # Every FM a driver builds is given its devices.
            built.update(cast(Dict[str, Device], device.devices))
        else:
            built[name] = device
    return built, cleanups


def driver_services(
    source: Union[str, Mapping[str, Any]], devices: Mapping[str, Device]
) -> Dict[str, Any]:
    """The services the drivers of a configuration's ``hardware.devices`` build
    over *devices* (what `configured_devices` built from it), by name: each
    driver's own (`fibsem.drivers.registry.service_builders`), built once with
    every device. One whose builder fails, or returns None because its devices
    are not there, is left out; so is a second service of the same name."""
    settings = read_server_settings(source) if isinstance(source, str) else source
    manufacturer = (settings.get("info") or {}).get("manufacturer")
    resolved = resolve_device_entries([], read_device_entries(settings), manufacturer)
    services: Dict[str, Any] = {}
    for driver in dict.fromkeys(item.driver for item in resolved if item.driver):
        try:
            builders = service_builders(driver)
        except (ImportError, NotImplementedError):
            continue  # its devices were not built either, and that was said
        for name, builder in builders.items():
            try:
                service = builder.load()(devices)
            except Exception as e:
                logger.warning(f"{driver}: service '{name}' was not built: {e}")
                continue
            if service is None:
                continue
            if service.name in services:
                logger.warning(
                    f"{driver}: a service named '{service.name}' is already "
                    "served; this one is left out"
                )
                continue
            services[service.name] = service
    return services


def device_instrument(
    source: Union[str, Mapping[str, Any]], allow_remote: bool = False
) -> DeviceInstrument:
    """The devices a Device Server file lists (a path, or its settings already
    read) as an instrument with no microscope, with every FM's light off: what
    the App Server serves beside a microscope (`build_server(instruments=...)`),
    or on its own once a devices configuration connects (`AppSession.connect`),
    which builds remote entries too (*allow_remote*)."""
    settings = read_server_settings(source) if isinstance(source, str) else source
    shared: Dict[str, Any] = {}
    devices, cleanups = configured_devices(
        settings, allow_remote=allow_remote, shared=shared
    )
    switch_off_fms(devices.values())
    # Its own drivers' services, then those of the Device Servers it reaches.
    services = driver_services(settings, devices)
    for name, service in shared.get(REMOTE_SERVICES, {}).items():
        services.setdefault(name, service)
    return DeviceInstrument(devices, cleanups, services)


def switch_off_fms(devices: Iterable[Device]) -> None:
    """Every FM group among *devices* idle with its light off (`FM.switch_off`), as
    the server binds them and as it stops. A failure is logged, not raised: the
    server still starts, and still closes the rest."""
    for device in devices:
        if isinstance(device, FM):
            try:
                device.switch_off()
            except Exception as e:
                logger.error(f"{device.name}: could not switch the light off: {e}")


def _serve(app: FastAPI, host: str, port: int, stop: Optional[threading.Event]) -> None:
    """Serve *app* until Ctrl-C or SIGTERM, or until *stop* is set."""
    # On any of them, stop waiting on a running acquisition, so the light goes
    # off when the server ends rather than when the acquisition does.
    options: Dict[str, Any] = dict(ws=WS_PROTOCOL, timeout_graceful_shutdown=5)
    if stop is None:
        uvicorn.run(app, host=host, port=port, **options)
        return
    server = Server(uvicorn.Config(app, host=host, port=port, **options))

    def ending() -> None:
        stop.wait()
        server.should_exit = True

    threading.Thread(target=ending, name="device-server-stop", daemon=True).start()
    server.run()


def _say_why_not(message: str) -> None:
    """Why the server is not starting, in the log and on stderr: nothing sets up
    a log handler this early, and a gateway shows this output's last lines."""
    logger.error(message)
    print(f"{PROGRAM}: {message}", file=sys.stderr, flush=True)


def serve_for_gateway(argv: List[str], stop: threading.Event) -> int:
    """The Device Server as a gateway runs it (through ``fibsem.gateway.child``):
    ``fibsem-device-server`` with *argv*, until *stop* is set."""
    main(argv, stop=stop)
    return 0


def main(
    argv: Optional[List[str]] = None, stop: Optional[threading.Event] = None
) -> None:
    """``fibsem-device-server``: serve this PC's devices until stopped, or until
    *stop* is set."""
    diagnostics.install("fibsem-devices")
    parser = argparse.ArgumentParser(
        prog=PROGRAM, description="Serve this computer's devices over HTTP."
    )
    parser.add_argument(
        "--host", default=None, help="default the file's server.host, else 127.0.0.1"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="default the file's server.port, else 8765",
    )
    parser.add_argument(
        "--serve",
        nargs="+",
        choices=(*DEMO_PARTS, *SERVED_FM_DRIVERS),
        default=None,
        help="beams, stage, chamber, manipulator: the Demo microscope's; fm: a "
        "simulated FM's parts. Default beams, unless --config is given. A real "
        "device, a METEOR's FM included, is served from a file (--config)",
    )
    parser.add_argument(
        "--config",
        help="a Device Server file: its hardware.devices entries, each built and "
        "served with its own driver, and its server host and port. Default "
        "~/.fibsem/device-server.yaml when it exists and --serve is not given",
    )
    parser.add_argument(
        "--token-file",
        default=None,
        help="where this install's token is kept (default "
        "~/.fibsem/device-server-token.json); made on first start",
    )
    parser.add_argument(
        "--pair",
        action="store_true",
        help="show a pairing code for another computer (5 minutes, works once)",
    )
    args = parser.parse_args(argv)
    if args.config is None and args.serve is None and DEFAULT_CONFIG.is_file():
        args.config = str(DEFAULT_CONFIG)
        logger.info(f"serving what {DEFAULT_CONFIG} lists")
    if args.serve is None:
        args.serve = [] if args.config else ["beams"]
    served: List[Device] = []
    built: Dict[str, Device] = {}
    cleanups: List[Callable[[], None]] = []
    sources: List[Union[str, Mapping[str, Any]]] = []
    settings: Mapping[str, Any] = {}
    if args.config:
        try:
            settings = read_server_settings(args.config)
        except Exception as e:
            _say_why_not(f"{args.config}: {e}")
            raise SystemExit(1) from e
        sources.append(settings)
    sources += [
        served_fm_settings(serve) for serve in SERVED_FM_DRIVERS if serve in args.serve
    ]
    for source in sources:
        try:
            more, closes = configured_devices(source)
        except Exception as e:
            _say_why_not(f"{args.config if source is settings else 'FM'}: {e}")
            disconnect_devices(built, cleanups)
            raise SystemExit(1) from e
        built.update(more)
        cleanups += closes
    services: Dict[str, Any] = {}
    for source in sources:
        for name, service in driver_services(source, built).items():
            services.setdefault(name, service)
    served += built.values()
    demo_parts = [part for part in DEMO_PARTS if part in args.serve]
    if demo_parts:
        served += demo_devices(demo_parts)
    if not served:
        _say_why_not("Nothing to serve: no device was built.")
        raise SystemExit(1)
    devices: Mapping[str, Device] = {d.name: d for d in served}
    switch_off_fms(devices.values())
    server = settings.get("server") or {}
    host = args.host or server.get("host") or "127.0.0.1"
    port = args.port or server.get("port") or 8765
    token_file = (
        Path(args.token_file) if args.token_file else operator_token.DEVICE_TOKEN_FILE
    )
    if read_device_token(token_file) is None:
        print(f"Made this Device Server's token, kept in {token_file}.")
    auth = DeviceAuth.from_disk(token_file)
    if args.pair:
        # from_disk always gives a pairing.
        code = cast(Pairing, auth.pairing).open()
        print(
            f"Pairing code: {code} (5 minutes, works once). On the other computer "
            f"run: fibsem-cli pair-device <this computer's address>:{port} {code}",
            # Now, not when the buffer fills: the output may be a log file.
            flush=True,
        )
    logger.info(
        f"{PROGRAM} {fibsem.__version__} (routes {DEVICE_API_VERSION}) serving "
        f"{sorted(devices)} on http://{host}:{port}"
        + (f", with the services {sorted(services)}" if services else "")
    )
    timeout = contact_timeout(settings)
    try:
        app = build_device_app(
            devices.values(),
            auth,
            services.values(),
            timeout,
            computer=(settings.get("info") or {}).get("name"),
        )
        _serve(app, host, port, stop)
    finally:
        switch_off_fms(devices.values())
        disconnect_devices(built, cleanups)


if __name__ == "__main__":
    main()
