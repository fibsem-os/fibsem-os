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

import base64
import os
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple, cast

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.requests import HTTPConnection
from fastapi.responses import FileResponse
from PIL import Image

from fibsem import knowledge
from fibsem.api.images import preview_jpeg_bytes
from fibsem.api.responses import (
    KnowledgeEntry,
    KnowledgeIndex,
    KnowledgePicture,
    KnowledgeRemoved,
    answer,
)
from fibsem.server import files
from fibsem.server.auth import (
    _bearer_token,
    is_operator_token,
    refusal_error,
)
from fibsem.server.bodies import KnowledgeBody
from fibsem.server.knowledge_routes import experiment_id

# The width of a picture knowledge_get answers, as experiment_read_file's.
PICTURE_PX = 768

CONTEXT = "/app/context"

# None when the server the agent's token belongs to takes it at Watch, else
# its refusal's status and detail (`fibsem.gateway.passthrough.PassThrough.refusal`).
Accepts = Callable[[str], Awaitable[Optional[Tuple[int, dict]]]]
# The running app's answer to GET *path*: None with no app, {} when it didn't
# answer (`fibsem.gateway.passthrough.PassThrough.ask_app`).
AskApp = Callable[[str, str], Awaitable[Optional[dict]]]


def _refused(error: knowledge.KnowledgeError) -> HTTPException:
    status = 404 if error.error_type == "not_found" else 422
    return refusal_error(status, error.error_type, error.message)


def _invalid(message: str) -> HTTPException:
    return refusal_error(422, "invalid", message)


def _picture(path: str) -> Dict[str, Any]:
    with Image.open(path) as opened:
        data = np.asarray(opened.convert("RGB"))
    jpeg, width, height = preview_jpeg_bytes(data, max_width=PICTURE_PX)
    return {
        "image_b64_jpeg": base64.b64encode(jpeg).decode("ascii"),
        "width": width,
        "height": height,
    }


def _write(body: KnowledgeBody, by: str, app: Dict[str, Any]):
    """Write *body*'s entry as *by*, tagged with what the running *app* said."""
    section = body.section or None
    sample = body.sample or app.get("sample") or None
    entry_id = body.id or None
    item = body.item or None
    images = body.images
    experiment = app.get("experiment") or None
    if experiment and not os.path.isdir(experiment):
        experiment = None
    name = os.path.basename(os.path.normpath(experiment)) if experiment else None
    if section == knowledge.EXPERIMENT and entry_id is None:
        if name is None:
            raise _invalid("No experiment is open: give the experiment's name as id.")
        entry_id = name
    if images and experiment is None:
        raise refusal_error(
            409,
            "no_experiment",
            "No experiment is open: images are paths in the open experiment.",
        )
    try:
        sources = [files.resolve(experiment, path) for path in images]
    except files.FileRefusal as refusal:
        raise HTTPException(
            status_code=refusal.status, detail=refusal.detail
        ) from refusal
    try:
        entry = knowledge.write(
            # `write` refuses a missing section.
            cast(str, section),
            body.title,
            body.text,
            by,
            sample=sample,
            playbook=body.playbook or None,
            id=entry_id,
            lasts=body.lasts or None,
            remind=body.remind,
            instrument=app.get("instrument"),
            session=name,
            source={
                "experiment_id": experiment_id(experiment),
                "instrument_serial": app.get("instrument_serial"),
                "agent_session": app.get("agent_session"),
                "item": item,
            },
            images=sources,
            image_names=images,
        )
    except knowledge.KnowledgeError as error:
        raise _refused(error) from error
    return answer(KnowledgeEntry(entry))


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


def build_knowledge_router(
    accepts: Optional[Accepts] = None, ask_app: Optional[AskApp] = None
) -> APIRouter:
    """*accepts* checks an agent's token with its server; *ask_app* asks the
    running app for the open experiment, its sample and the microscope."""
    router = APIRouter(prefix="/app/knowledge")
    reads = [Depends(_caller(accepts, hub_reads=True))]
    writes = [Depends(_caller(accepts, hub_reads=False))]
    operator = [Depends(_operator_only(accepts))]
    try:
        knowledge.make_folders()
    except OSError:
        pass  # a read-only state root still serves what it has

    @router.get("", response_model=KnowledgeIndex, dependencies=reads)
    def knowledge_index(
        section: Optional[str] = None,
        sample: Optional[str] = None,
        playbook: Optional[str] = None,
        status: Optional[str] = None,
        lasts: Optional[str] = None,
        resolved: bool = False,
    ):
        try:
            rows = knowledge.entries(section, sample, playbook, status, lasts, resolved)
        except knowledge.KnowledgeError as error:
            raise _refused(error) from error
        return answer(KnowledgeIndex(rows, knowledge.samples(), knowledge.playbooks()))

    @router.get("/{section}/{id}", response_model=KnowledgeEntry, dependencies=reads)
    def knowledge_entry(
        section: str,
        id: str,
        sample: Optional[str] = None,
        playbook: Optional[str] = None,
        pictures: bool = False,
    ):
        try:
            entry = knowledge.read(section, id, sample, playbook)
            shown: Optional[List[KnowledgePicture]] = None
            if pictures:
                folder = os.path.dirname(entry.path)
                shown = [
                    KnowledgePicture(name, _picture(os.path.join(folder, name)))
                    for name in entry.images
                    if os.path.isfile(os.path.join(folder, name))
                ]
        except knowledge.KnowledgeError as error:
            raise _refused(error) from error
        return answer(KnowledgeEntry(entry, shown))

    @router.get("/{section}/{id}/images/{name}", dependencies=reads)
    def knowledge_image(
        section: str,
        id: str,
        name: str,
        sample: Optional[str] = None,
        playbook: Optional[str] = None,
    ):
        try:
            path = knowledge.image(section, id, name, sample, playbook)
        except knowledge.KnowledgeError as error:
            raise _refused(error) from error
        return FileResponse(str(path), media_type="image/png")

    @router.post("", response_model=KnowledgeEntry, dependencies=writes)
    async def knowledge_write(request: Request, body: KnowledgeBody):
        authorization = request.headers.get("authorization")
        by = (
            knowledge.OPERATOR
            if is_operator_token(request.app.state.auth, authorization)
            else knowledge.AGENT
        )
        app = None
        if ask_app is not None:
            app = await ask_app(CONTEXT, authorization or "")
        return await run_in_threadpool(_write, body, by, app or {})

    _operator_routes(router, operator)
    return router


def _operator_routes(router: APIRouter, operator: list) -> None:
    """Keeping, resolving and removing an entry: the operator's only."""

    @router.post(
        "/{section}/{id}/keep", response_model=KnowledgeEntry, dependencies=operator
    )
    def knowledge_keep(
        section: str,
        id: str,
        sample: Optional[str] = None,
        playbook: Optional[str] = None,
    ):
        try:
            entry = knowledge.keep(section, id, sample, playbook)
        except knowledge.KnowledgeError as error:
            raise _refused(error) from error
        return answer(KnowledgeEntry(entry))

    @router.post(
        "/{section}/{id}/resolve", response_model=KnowledgeEntry, dependencies=operator
    )
    def knowledge_resolve(
        section: str,
        id: str,
        sample: Optional[str] = None,
        playbook: Optional[str] = None,
    ):
        try:
            entry = knowledge.resolve(section, id, sample, playbook)
        except knowledge.KnowledgeError as error:
            raise _refused(error) from error
        return answer(KnowledgeEntry(entry))

    @router.delete(
        "/{section}/{id}", response_model=KnowledgeRemoved, dependencies=operator
    )
    def knowledge_delete(
        section: str,
        id: str,
        sample: Optional[str] = None,
        playbook: Optional[str] = None,
    ):
        try:
            entry = knowledge.delete(section, id, sample, playbook)
        except knowledge.KnowledgeError as error:
            raise _refused(error) from error
        return answer(KnowledgeRemoved(True, entry))
