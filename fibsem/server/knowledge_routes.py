"""``/app/knowledge``: the knowledge base (`fibsem.knowledge`) over HTTP.

Reads and writes at Watch, the agent's and the operator's alike; a write says
which of them made it, from the caller's token. Keeping, resolving and removing
an entry are the operator's only. Images a write cites are paths in the open
experiment, copied in as it is written; the entry keeps the experiment's name
as its session tag and the microscope's as its instrument tag, never a path.

The gateway serves these routes on its port (`fibsem.gateway.knowledge`), so
they answer with no app and no agent running; an App Server run alone (an eval
run, a script) serves them itself (`app_server_knowledge_router`). Both build
them here, each with its own checks and its own source for the tags. The
helpers below also say where an entry comes from for the operator's "keep as
an example", which the App Server writes itself.
"""

import base64
import os
from typing import Any, Awaitable, Callable, Dict, List, Optional, cast

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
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
from fibsem.config import peek_experiment
from fibsem.server import files
from fibsem.server.auth import (
    is_operator_token,
    refusal_error,
    require_monitoring,
    require_operator,
)
from fibsem.server.bodies import KnowledgeBody

# The width of a picture knowledge_get answers, as experiment_read_file's.
PICTURE_PX = 768

# What the running app says a write is tagged with: `RunningApp`'s fields
# (experiment, sample, instrument, instrument_serial, agent_session), or {}.
AppSaid = Callable[[Request], Awaitable[Dict[str, Any]]]


def request_instrument(request: Request) -> Optional[str]:
    """The connected microscope's configured name, if it has one."""
    served = getattr(request.app.state, "served", None)
    microscope = served.current if served is not None else None
    try:
        # No microscope is the AttributeError caught here, and below.
        name = microscope.system.info.name  # pyright: ignore[reportOptionalMemberAccess]
    except AttributeError:
        return None
    return name if isinstance(name, str) and name not in ("", "Unknown") else None


def experiment_id(folder: Optional[str]) -> Optional[str]:
    """The experiment's own id, from its experiment.yaml, if it reads."""
    if not folder:
        return None
    return peek_experiment(os.path.join(folder, "experiment.yaml")).id


def entry_source(request: Request, experiment: Optional[str], item: Optional[str]):
    """Where an entry comes from: ids and names, never a path."""
    microscope = getattr(getattr(request.app.state, "served", None), "current", None)
    try:
        serial = microscope.system.info.serial_number  # pyright: ignore[reportOptionalMemberAccess]
    except AttributeError:
        serial = None
    agent = request.app.state.auth.agent_session or {}
    return {
        "experiment_id": experiment_id(experiment),
        "instrument_serial": serial if serial not in ("", "Unknown") else None,
        "agent_session": agent.get("session_id"),
        "item": item,
    }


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


def build_knowledge_router(
    reads: List[Any], writes: List[Any], operator: List[Any], app_said: AppSaid
) -> APIRouter:
    """The routes, behind *reads*, *writes* and *operator* (FastAPI
    dependencies). *app_said* answers what the running app says a write is
    tagged with (`RunningApp`'s fields), or ``{}``."""
    router = APIRouter(prefix="/app/knowledge")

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
        app = await app_said(request)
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


def make_folders() -> None:
    """The lab's own folders, made by the server that mounts the routes."""
    try:
        knowledge.make_folders()
    except OSError:
        pass  # a read-only state root still serves what it has


def app_server_knowledge_router(
    experiment_path: Callable[[], Optional[str]],
    experiment_sample: Callable[[], Optional[str]],
) -> APIRouter:
    """The routes on an App Server run alone: its own token checks, and its
    own open experiment and microscope for the tags."""

    async def app_said(request: Request) -> Dict[str, Any]:
        experiment = experiment_path()
        source = entry_source(request, None, None)
        return {
            "experiment": str(experiment) if experiment else None,
            "sample": experiment_sample(),
            "instrument": request_instrument(request),
            "instrument_serial": source["instrument_serial"],
            "agent_session": source["agent_session"],
        }

    make_folders()
    watch = [Depends(require_monitoring())]
    return build_knowledge_router(watch, watch, [Depends(require_operator())], app_said)
