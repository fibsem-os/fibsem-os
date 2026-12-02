"""The headers a call to a fibsem server may carry, beyond its token.

``LEASE_HEADER`` names the lease a remote client holds on the microscope
(`fibsem.server.leases`). The MCP server names the tool it is running, its
arguments and the evidence it rests on (`TOOL_HEADER`, `ARGUMENTS_HEADER`,
`EVIDENCE_HEADER`), which the server reads back as the agent's call
(`fibsem.server.access.calls`).
"""

from __future__ import annotations

import json
from typing import Any, Dict, Mapping, Optional
from urllib.parse import quote

LEASE_HEADER = "X-Fibsem-Control"
TOOL_HEADER = "X-Agent-Tool"
ARGUMENTS_HEADER = "X-Agent-Arguments"
# The evidence the call rests on, by id (`fibsem.ai.agent.evidence`).
EVIDENCE_HEADER = "X-Agent-Evidence"
# The agent's own id for the tool call (its harness's tool use id), so the
# record and the agent's transcript name the same call.
CALL_HEADER = "X-Agent-Call"

# The arguments are sent only while they fit a header comfortably: a list of
# patterns is left out, and the line says what the tool alone says.
ARGUMENTS_LIMIT = 4096


def headers_for(
    tool: str,
    arguments: Mapping[str, Any],
    evidence: Optional[str] = None,
    call_id: Optional[str] = None,
) -> Dict[str, str]:
    """The headers that name *tool*, its *arguments*, the *evidence* it
    cites and the agent's *call_id* for it to the server."""
    headers = {TOOL_HEADER: tool}
    if call_id and call_id.isascii() and call_id.isprintable() and len(call_id) <= 128:
        headers[CALL_HEADER] = call_id
    if evidence:
        # A picture's path, quoted: a header carries no other characters.
        headers[EVIDENCE_HEADER] = quote(str(evidence), safe="/")
    try:
        encoded = json.dumps(dict(arguments), ensure_ascii=True, default=str)
    except (TypeError, ValueError):
        return headers
    if len(encoded) <= ARGUMENTS_LIMIT:
        headers[ARGUMENTS_HEADER] = encoded
    return headers
