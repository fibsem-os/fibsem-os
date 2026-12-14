"""The ``/app/simple`` routes: simple mode's reads and its acts.

Served only when the app's context implements the ``simple_mode`` part. The
reads are the monitoring routes' (the settings preview computes and saves nothing);
editing a lamella, approving it and starting a step act on the session, so
they are Drive's, or the operator's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

from pydantic import BaseModel, Field

from fibsem.api.parts import SIMPLE_MODE
from fibsem.api.responses import (
    RunStarted,
    SimpleCorrelation,
    SimpleSite,
    SimpleState,
)
from fibsem.server.app_routes import _router, _served, _typed

if TYPE_CHECKING:
    from fastapi import APIRouter

    from fibsem.server.app_context import AppContext

__all__ = ["build_simple_read_router", "build_simple_act_router"]


class SettingsBody(BaseModel):
    """The lamella settings to change, lengths in metres; *dx*, *dy* move
    the lamella on its image, in metres."""

    values: Dict[str, Any] = Field(default_factory=dict)
    dx: float = 0.0
    dy: float = 0.0


class DecisionBody(BaseModel):
    decision: str


class StepBody(BaseModel):
    step: str


def build_simple_read_router(context: "AppContext") -> "APIRouter":
    simple: Any = context
    router = _router()

    @router.get("/simple", response_model=SimpleState, tags=[SIMPLE_MODE])
    def simple_state():
        """The protocol's lamella settings and steps, and each lamella's place."""
        return _typed(simple.simple_state())

    @router.get(
        "/simple/items/{item_name}", response_model=SimpleSite, tags=[SIMPLE_MODE]
    )
    def simple_site(item_name: str):
        """The lamella's settings, drawn on its last FIB image in that image's
        pixels, with the handles that resize it."""
        return _typed(simple.simple_site(item_name))

    @router.post(
        "/simple/items/{item_name}/preview",
        response_model=SimpleSite,
        tags=[SIMPLE_MODE],
    )
    def simple_preview(item_name: str, body: Optional[SettingsBody] = None):
        # A POST because the settings are a body; it saves nothing.
        return _typed(simple.simple_site(item_name, (body or SettingsBody()).values))

    @router.get(
        "/simple/items/{item_name}/correlation",
        response_model=SimpleCorrelation,
        tags=[SIMPLE_MODE],
    )
    def simple_correlation(item_name: str):
        """The lamella's FIB image and FM stack to correlate, and the points
        its last correlation kept."""
        return _typed(simple.simple_correlation(item_name))

    return _served(router, context)


def build_simple_act_router(context: "AppContext") -> "APIRouter":
    simple: Any = context
    router = _router()

    @router.put(
        "/simple/items/{item_name}/settings",
        response_model=SimpleSite,
        tags=[SIMPLE_MODE],
    )
    def set_settings(item_name: str, body: SettingsBody):
        return _typed(
            simple.set_simple_settings(item_name, body.values, body.dx, body.dy)
        )

    @router.put("/simple/settings", response_model=SimpleState, tags=[SIMPLE_MODE])
    def set_default(body: SettingsBody):
        return _typed(simple.set_simple_default(body.values))

    @router.post(
        "/simple/items/{item_name}/decide",
        response_model=SimpleState,
        tags=[SIMPLE_MODE],
    )
    def decide(item_name: str, body: DecisionBody):
        return _typed(simple.decide_simple(item_name, body.decision))

    @router.post("/simple/start", response_model=RunStarted, tags=[SIMPLE_MODE])
    def start(body: StepBody):
        return _typed(simple.start_simple(body.step))

    return _served(router, context)
