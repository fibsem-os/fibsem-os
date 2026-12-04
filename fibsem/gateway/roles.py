"""What this computer is for, and the gateway's parts it runs.

A role is a starting point: picking one sets the parts, and the operator at
this computer may change each part after. A part that is off isn't started
and its section is hidden; what already runs keeps running until it ends.

- *app*: start and stop the apps, and connect the microscope.
- *agent*: the Agent Server, and agents started on this computer or by a hub.
- *devices*: this computer's own Device Server (``device-server.yaml``).
- *device_computers*: watching, pairing with and starting the Device Servers
  the microscope configuration names on other computers.

Until someone picks a role, every part is on, as a gateway ran before roles,
and the page asks "What is this computer for?" with a role suggested.
Both are kept in the install preferences (``install.gateway``), and only the
operator at this computer changes them.
"""

from __future__ import annotations

import logging
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException

from fibsem import config
from fibsem.gateway import device_server

logger = logging.getLogger(__name__)

__all__ = [
    "PARTS",
    "ROLES",
    "RoleRefused",
    "choose",
    "parts",
    "require",
    "router",
    "set_parts",
    "state",
    "suggested",
]

PARTS = ("app", "agent", "devices", "device_computers")
MICROSCOPE, DEVICE, HUB = "microscope", "device", "hub"
ROLES = (MICROSCOPE, DEVICE, HUB)


class RoleRefused(ValueError):
    def __init__(self, status: int, error_type: str, message: str):
        super().__init__(message)
        self.status = status
        self.error_type = error_type


def _has_devices() -> bool:
    return device_server.CONFIG_FILE.exists()


def preset(role: str) -> Dict[str, bool]:
    """The parts *role* turns on. A microscope computer keeps its own Device
    Server when it has a ``device-server.yaml``; a hub computer runs none of
    them, as the Hub is its own program."""
    if role == MICROSCOPE:
        return {
            "app": True,
            "agent": True,
            "devices": _has_devices(),
            "device_computers": True,
        }
    if role == DEVICE:
        return {
            "app": False,
            "agent": False,
            "devices": True,
            "device_computers": False,
        }
    return dict.fromkeys(PARTS, False)


def suggested(configurations: Callable[[], List[dict]]) -> str:
    """The role the page offers first: a device computer when it has a
    ``device-server.yaml`` and no microscope configuration, else a
    microscope computer."""
    if _has_devices() and not configurations():
        return DEVICE
    return MICROSCOPE


def parts() -> Dict[str, bool]:
    """Which parts are on now."""
    gateway = config.load_user_preferences().install.gateway
    return {name: bool(getattr(gateway, name)) for name in PARTS}


def state(configurations: Callable[[], List[dict]]) -> Dict[str, Any]:
    """``{role, suggested, parts}``: what ``GET /gateway`` and the window show;
    *role* is None until someone picks one."""
    gateway = config.load_user_preferences().install.gateway
    role = gateway.role or None
    return {
        "role": role,
        "suggested": role or suggested(configurations),
        "parts": {name: bool(getattr(gateway, name)) for name in PARTS},
    }


def choose(role: Any) -> Dict[str, bool]:
    """Pick *role*: its parts replace the ones set before. Raises
    `RoleRefused`."""
    if role not in ROLES:
        raise RoleRefused(422, "bad_role", f"The role is one of {', '.join(ROLES)}.")
    turned = preset(role)

    def change(preferences) -> None:
        gateway = preferences.install.gateway
        gateway.role = role
        for name, on in turned.items():
            setattr(gateway, name, on)

    config.update_user_preferences(change)
    return parts()


def set_parts(body: Any) -> Dict[str, bool]:
    """Turn the parts *body* names on or off. Raises `RoleRefused`."""
    if not isinstance(body, dict) or not body:
        raise RoleRefused(422, "no_change", "Nothing to change was given.")
    unknown = sorted(set(body) - set(PARTS))
    if unknown:
        raise RoleRefused(422, "bad_part", f"No part {', '.join(unknown)}.")
    if not all(isinstance(on, bool) for on in body.values()):
        raise RoleRefused(422, "bad_value", "A part is on or off.")

    def change(preferences) -> None:
        for name, on in body.items():
            setattr(preferences.install.gateway, name, on)

    config.update_user_preferences(change)
    return parts()


def open_hub() -> None:
    """Start the Hub's own program (``agent-hub-open``), apart from the
    gateway."""
    flags: Dict[str, Any] = (
        {"creationflags": getattr(subprocess, "DETACHED_PROCESS", 0)}
        if sys.platform == "win32"
        else {"start_new_session": True}
    )
    subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from fibsem.hub.main import open_hub_command as o; o()",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        **flags,
    )


def router(
    caller: Callable[..., Any],
    configurations: Callable[[], List[dict]],
    changed: Callable[[Any, str], None],
    hub: Callable[[], None] = open_hub,
) -> APIRouter:
    """``PUT /gateway/role``, ``PUT /gateway/parts`` and
    ``POST /gateway/hub/open``, for the operator at this computer only.
    *changed* hears the caller and what changed, once saved."""
    routes = APIRouter()

    def here(found) -> None:
        if not found.local:
            raise HTTPException(
                403,
                {
                    "error_type": "at_this_pc_only",
                    "message": "What this computer runs is set only at this "
                    "computer, on the gateway's own page.",
                },
            )

    def refused(error: RoleRefused) -> HTTPException:
        return HTTPException(
            error.status, {"error_type": error.error_type, "message": str(error)}
        )

    @routes.put("/gateway/role")
    def put_role(body: Dict[str, Any], found=Depends(caller)) -> Dict[str, Any]:
        """``{role}``: what this computer is for; its parts follow."""
        here(found)
        try:
            choose(body.get("role"))
        except RoleRefused as error:
            raise refused(error) from None
        changed(found, f"chose the role {body['role']}")
        return state(configurations)

    @routes.put("/gateway/parts")
    def put_parts(body: Dict[str, Any], found=Depends(caller)) -> Dict[str, Any]:
        """``{app?, agent?, devices?, device_computers?}``: turn parts on or
        off."""
        here(found)
        try:
            set_parts(body)
        except RoleRefused as error:
            raise refused(error) from None
        said = ", ".join(f"{k} {'on' if v else 'off'}" for k, v in sorted(body.items()))
        changed(found, f"turned {said}")
        return state(configurations)

    @routes.post("/gateway/hub/open")
    def post_open_hub(found=Depends(caller)) -> Dict[str, Optional[bool]]:
        """Open the Hub on this computer, starting it when it isn't running."""
        here(found)
        try:
            hub()
        except OSError as error:
            raise HTTPException(
                500,
                {
                    "error_type": "hub_failed",
                    "message": f"The Hub didn't start: {error}",
                },
            ) from None
        changed(found, "opened the Hub")
        return {"opened": True}

    return routes


def require(part: str, what: str) -> None:
    """Refuse (409, ``part_off``) when *part* is off on this computer."""
    if not parts()[part]:
        raise HTTPException(
            409,
            {
                "error_type": "part_off",
                "message": f"{what} is off on this computer: turn it on in "
                "Settings → This computer.",
            },
        )
