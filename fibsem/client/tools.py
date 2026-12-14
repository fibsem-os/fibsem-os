"""The agent's tools as route calls: one tool call, its route as the catalog maps it
(`fibsem.api.catalog`), sent over a transport."""

import os
from typing import Any, Dict, Optional
from urllib.parse import quote

import httpx

from fibsem.api.catalog import CATALOG, route_call
from fibsem.api.headers import headers_for

TOOLS = {spec.name: spec for spec in CATALOG}

# The longest a call waits for its answer, whatever its own estimate says. The
# agent's harness sets it a minute under its limit on one tool call
# (`playbooks.SessionSettings.call_limit_min`), so the agent hears this call's
# own "no answer in time" rather than the CLI's.
LONGEST_WAIT_ENV = "FIBSEM_LONGEST_WAIT_S"
LONGEST_WAIT_S = 19 * 60.0


def longest_wait_s() -> float:
    """The longest a call waits: `LONGEST_WAIT_ENV`'s seconds, else the default."""
    try:
        seconds = float(os.environ.get(LONGEST_WAIT_ENV, ""))
    except ValueError:
        return LONGEST_WAIT_S
    return seconds if seconds > 0 else LONGEST_WAIT_S


def send(
    transport: Any,
    tool: str,
    arguments: Dict[str, Any],
    evidence: Optional[str] = None,
    headers: Optional[Dict[str, str]] = None,
) -> httpx.Response:
    """The server's answer to *tool* with *arguments*, whatever its status.
    An acting call names its tool, and the *evidence* it cites, to the server,
    or sends *headers* in their place; a read sends only the *headers* given,
    so a refused one is the agent's call on the record. Raises ValueError for
    arguments its route cannot take."""
    method, path, body = route(tool, arguments)
    if method == "GET":  # a read's other arguments are its query
        query = {k: v for k, v in (body or {}).items() if v is not None}
        if headers:
            return transport.request(
                method, path, params=query or None, headers=headers
            )
        return transport.request(method, path, params=query or None)
    if headers is None:
        headers = headers_for(tool, arguments, evidence=evidence)
    extra = {}
    seconds = _timeout(TOOLS[tool], arguments, transport)
    if seconds is not None:
        extra["timeout"] = httpx.Timeout(seconds, connect=5.0)
    return transport.request(method, path, json=body, headers=headers, **extra)


def _timeout(spec, arguments: Dict[str, Any], transport: Any) -> Optional[float]:
    """*spec*'s own timeout for this call, or None for the transport's."""
    if spec.timeout is None:
        return None

    def read(path: str) -> Any:
        try:
            response = transport.request("GET", path)
        except Exception:  # an unreachable server: the estimate does without
            return None
        if response.status_code >= 400:
            return None
        try:
            return response.json()
        except ValueError:
            return None

    seconds = spec.timeout(arguments, read)
    return None if seconds is None else min(seconds, longest_wait_s())


def route(tool: str, arguments: Dict[str, Any]):
    """*tool*'s route call (method, path, body), its path parameters quoted."""
    spec = TOOLS.get(tool)
    if spec is None:
        raise AttributeError(f"no tool '{tool}'")
    return route_call(spec, arguments, encode=lambda value: quote(value, safe=""))
