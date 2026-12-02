"""Where a knowledge entry comes from, as the App Server knows it: the
microscope's name and serial, the open experiment's id and the agent session.
The knowledge routes are the gateway's (`fibsem.gateway.knowledge`); the App
Server answers it these at ``GET /app/context``, and its operator's "keep as an
example" writes an entry here itself.
"""

import os
from typing import Optional

from fastapi import Request

from fibsem.config import peek_experiment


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
