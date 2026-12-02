"""The agent's call the server is answering, in the words an operator reads.

The MCP server names the tool it is running and its arguments on each acting call
(`fibsem.api.headers`); an approved request names its action. The
server describes it as a request's card would ("Stage · Move 2 µm in x") for the
Now line, which shows what holds control of the microscope, and for the record's
``agent_called``, from which the card's Recent list reads the agent's direct
calls. A plain HTTP agent names no tool, and its call reads as its route does.

No FastAPI: the runs read it too.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, Mapping, Optional
from urllib.parse import unquote

from fibsem.acting import current_call_id
from fibsem.api.headers import (
    ARGUMENTS_HEADER,
    CALL_HEADER,
    EVIDENCE_HEADER,
    TOOL_HEADER,
)

logger = logging.getLogger(__name__)


@dataclass
class AgentCall:
    """One call of the agent's: its tool and arguments when named, the line
    that describes it, and the level it was made at. ``run_id`` is the long
    command it started, whose own events then say how it went; ``recorded``,
    a route that puts the call on the record itself (a stop); ``evidence``, the
    id of the evidence it cites; ``call_id``, the agent's own id for the tool
    call, as its transcript names it; ``approved``, a call the operator
    approved in the agent's request."""

    tool: Optional[str] = None
    arguments: Dict[str, Any] = field(default_factory=dict)
    action: Optional[str] = None
    level: Optional[str] = None
    run_id: Optional[str] = None
    recorded: bool = False
    evidence: Optional[str] = None
    call_id: Optional[str] = None
    approved: bool = False


_current: "ContextVar[Optional[AgentCall]]" = ContextVar(
    "fibsem_agent_call", default=None
)


@contextmanager
def calling(call: AgentCall) -> Iterator[AgentCall]:
    """Serve the calls made inside this block as *call*."""
    token = _current.set(call)
    try:
        yield call
    finally:
        _current.reset(token)


def current_call() -> Optional[AgentCall]:
    """The agent's call being answered, or None."""
    return _current.get()


def describe(tool: Optional[str], arguments: Mapping[str, Any]) -> Optional[str]:
    """*tool* with *arguments* as one line, ``what · change``; None without a
    tool. Reads nothing: what a request's card adds from the live state (a move's
    from) is left out."""
    if not tool:
        return None
    from fibsem.api.catalog.describe import describe_action

    try:
        line = describe_action(tool, dict(arguments or {}), "")
    except Exception:  # noqa: BLE001 - the route's name stands in
        logger.debug(
            "could not describe the action; the route's name stands in", exc_info=True
        )
        return None
    return join_line(line.get("what"), line.get("change"))


def join_line(what: Any, change: Any) -> Optional[str]:
    """A described action's ``what`` and its ``change`` on one line: every line
    of it, so a config edit of three stages names all three."""
    change = "; ".join(
        line.strip() for line in str(change or "").split("\n") if line.strip()
    )
    what = str(what or "").strip()
    if what and change:
        return f"{what} · {change}"
    return what or change or None


def from_headers(headers: Mapping[str, str]) -> AgentCall:
    """The call the MCP server named in *headers*; an unnamed one if it named none
    or sent arguments that don't parse."""
    tool = headers.get(TOOL_HEADER.lower()) or headers.get(TOOL_HEADER)
    raw = headers.get(ARGUMENTS_HEADER.lower()) or headers.get(ARGUMENTS_HEADER)
    arguments: Dict[str, Any] = {}
    if raw:
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            arguments = parsed
    evidence = headers.get(EVIDENCE_HEADER.lower()) or headers.get(EVIDENCE_HEADER)
    evidence = unquote(evidence) if evidence else None
    call_id = headers.get(CALL_HEADER.lower()) or headers.get(CALL_HEADER)
    return AgentCall(
        tool=tool or None,
        arguments=arguments,
        action=describe(tool, arguments),
        evidence=evidence or None,
        call_id=call_id or None,
    )


# Which agent made each call, by the call's id, as the harness names it
# (``POST /app/agent/calls``) just before the call: the lead, or a subagent and
# its run. The MCP server can't tell; only the harness sees which agent called.
CALLS_KEPT = 2000
_agents: "OrderedDict[str, Dict[str, str]]" = OrderedDict()
_agents_lock = threading.Lock()


def name_agent(call_id: str, agent: Mapping[str, str]) -> None:
    """Keep which *agent* (``name``, and ``id`` for a subagent's run) makes
    call *call_id*; the oldest go past `CALLS_KEPT`."""
    with _agents_lock:
        _agents[call_id] = dict(agent)
        _agents.move_to_end(call_id)
        while len(_agents) > CALLS_KEPT:
            _agents.popitem(last=False)


def agent_fields() -> Optional[Dict[str, Any]]:
    """The agent that made the call this thread serves, for the log line being
    written (a `fibsem.util.log_fields` provider); None outside a named call."""
    found = agent_of(current_call_id())
    return {"agent": found} if found is not None else None


def agent_of(call_id: Optional[str]) -> Optional[Dict[str, str]]:
    """The agent that made call *call_id*, as the harness named it; None
    when it named none."""
    if not call_id:
        return None
    with _agents_lock:
        found = _agents.get(call_id)
    return dict(found) if found is not None else None


# The flags a route answers 2xx with to say whether it did what it was asked:
# an edit that changed nothing ``applied: false``, a stop with nothing to stop
# ``stopped: false``. A refusal is an HTTP error.
_OUTCOME_FLAGS = ("ok", "applied", "stopped")


def turned_away(answer: Any) -> Optional[Dict[str, Any]]:
    """The refusal in an answer that came back 2xx but says the action did
    nothing (one of its outcome flags is False), as a route's error detail;
    None for an answer that did what it was asked. Such a step failed, with
    its reason, rather than reading "applied"."""
    if not isinstance(answer, dict):
        return None
    flag = next((name for name in _OUTCOME_FLAGS if answer.get(name) is False), None)
    if flag is None:
        return None
    reason = next(
        (
            answer[key]
            for key in ("reason", "error", "message")
            if isinstance(answer.get(key), str) and answer[key].strip()
        ),
        f"Answered {flag}: false.",
    )
    return {"error_type": f"not_{flag}", "message": reason}
