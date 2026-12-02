"""The agent level, importable without the [server] extra.

The App Server's auth (``fibsem.server.auth``) gates each route on a level and
needs FastAPI; the GUI only needs the names, and must run where FastAPI is not
installed.
"""

from enum import Enum
from typing import Any, Dict, Optional


class AgentLevel(str, Enum):
    """How far the agent may act in the App Server: the one knob the
    operator sees, and the server's only gate: each route needs a level.

    - ``off``: every agent-token request is refused, reads included.
    - ``watch``: reads everything and adds notes; acts on nothing, stops nothing.
    - ``assist``: as Drive, but each action is a request the operator approves;
      stopping needs no approval.
    - ``drive``: acts on the session: starts, stops, schedules, answers, edits;
      and on the microscope, when the devices setting is on.
    """

    OFF = "off"
    WATCH = "watch"
    ASSIST = "assist"
    DRIVE = "drive"


# How recently the agent must have been heard to count as listening: someone
# who can answer a run's questions at Drive. A supervising agent long-polls the
# event stream, so a connected one is heard every few seconds; past this it has
# gone, and a held question waits for it to come back.
AGENT_LISTENING_S = 120.0


# Each level as the operator reads it: its name, the chip's word, and what it
# allows. The window's chip and menu and the web app's say the same.
LEVEL_NAMES = {
    AgentLevel.OFF: "Off",
    AgentLevel.WATCH: "Watch",
    AgentLevel.ASSIST: "Assist",
    AgentLevel.DRIVE: "Drive",
}
LEVEL_WORDS = {
    AgentLevel.OFF: "Agent: Off",
    AgentLevel.WATCH: "Agent: Watching",
    AgentLevel.ASSIST: "Agent: Assisting",
    AgentLevel.DRIVE: "Agent: Driving",
}
LEVEL_TIPS = {
    AgentLevel.OFF: "No access",
    AgentLevel.WATCH: "Read only",
    AgentLevel.ASSIST: "Asks first",
    AgentLevel.DRIVE: "Full control",
}


def _doing(tool: Any) -> str:
    """What a request's step is doing, in a word: "applying" read as writing a
    config whatever the step was."""
    tool = str(tool or "")
    if tool.startswith(("milling_", "spot_burn")):
        return "milling"
    if tool.startswith(("stage_", "item_move_", "grid_load", "grid_unload")):
        return "moving"
    if "acquire" in tool or tool.startswith(("fm_auto_focus", "beam_auto_")):
        return "imaging"
    return "running"


# The tool that decides a proposal: a request holding it alone is the agent's
# suggestion, which it may file at Drive too.
DECIDE = "proposal_decide"


def suggests(request: Dict[str, Any]) -> bool:
    """Whether *request* (as it is on the wire) only decides a proposal."""
    actions = request.get("actions") or []
    return (
        len(actions) == 1
        and isinstance(actions[0], dict)
        and actions[0].get("tool") == DECIDE
    )


def chip_request_text(request: Dict[str, Any]) -> str:
    """The chip's word while a request waits or is being applied: a lone
    decision waiting is the agent's suggestion."""
    actions = request.get("actions", [])
    if request.get("status") == "applying":
        total = len(actions)
        step = min(len(request.get("results", [])) + 1, total)
        doing = _doing(actions[step - 1].get("tool")) if actions else "running"
        return f"Agent: {doing} {step}/{total}"
    if suggests(request):
        return "Agent suggests"
    return "Agent asks"


def chip_text(level: Optional[AgentLevel], request: Optional[Dict[str, Any]]) -> str:
    """The chip's word: what the agent asks for, suggests or is applying, or
    else its level."""
    if request is not None:
        return chip_request_text(request)
    return LEVEL_WORDS[level] if level is not None else ""
