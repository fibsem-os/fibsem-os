"""The agent's evidence, as routes: what it judged from, kept with marks on it
(`fibsem.ai.agent.evidence`), and the evidence its call cites.

Mounted over a *source* that keeps the record (the App Server's app context,
or the Agent Server's host): it answers ``experiment_path``, where evidence is
kept, and ``add_evidence(item_name, save)``, the record or a `Refusal`.
"""

from typing import Any, Dict, Optional, Type

from fastapi import APIRouter, HTTPException, Request
from fastapi.routing import APIRoute

from fibsem.ai.agent import evidence as evidence_record
from fibsem.api.responses import Recorded
from fibsem.imaging import evidence
from fibsem.server.access.calls import current_call, from_headers
from fibsem.server.bodies import EvidenceBody
from fibsem.server.record_routes import answered


def evidence_refused(refusal: evidence.EvidenceRefused) -> HTTPException:
    return HTTPException(status_code=refusal.status_code, detail=refusal.detail)


def cited_evidence(
    source: Any, request: Optional[Request] = None
) -> Optional[Dict[str, Any]]:
    """The record of the evidence the agent's call cites
    (`fibsem.api.headers.EVIDENCE_HEADER`); None when it cites none. The App Server names
    the call for every route; a server that doesn't (the agent host) passes
    the *request*, whose headers name it."""
    call = current_call()
    if call is None and request is not None:
        call = from_headers(request.headers)
    if call is None or not call.evidence:
        return None
    try:
        return evidence_record.load(lambda: source.experiment_path, call.evidence)
    except evidence.EvidenceRefused as refusal:
        raise evidence_refused(refusal) from refusal


def build_evidence_router(
    source: Any, route_class: Type[APIRoute] = APIRoute
) -> APIRouter:
    """``/experiment/evidence`` over *source*, for the including router's
    prefix (``/app``) and gate."""
    router = APIRouter(route_class=route_class)

    @router.post("/experiment/evidence", response_model=Recorded)
    def add_evidence(body: EvidenceBody):
        # What the agent judged from, kept where the source keeps its record:
        # an image of the experiment's or one it made (uploaded, saved
        # there), with marks on it. Changes nothing, like a note.
        item_name = body.item_name

        def save() -> Dict[str, Any]:
            return evidence_record.save(
                lambda: source.experiment_path,
                image=body.image,
                upload=body.upload,
                marks=body.marks,
                source=body.source,
                item_name=item_name,
            )

        try:
            result = source.add_evidence(item_name, save)
        except evidence.EvidenceRefused as refusal:
            raise evidence_refused(refusal) from refusal
        return answered(result)

    return router
