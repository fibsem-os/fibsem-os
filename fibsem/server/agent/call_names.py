"""``POST /app/agent/calls``: which agent is about to make a call.

The MCP server names each call by its tool call id, but it can't tell which
agent made it: the lead and every subagent share it. The harness can, in its
hook before each call, and says so here; the record of the call
(``agent_called``) then names the agent (`fibsem.server.access.calls`). It
labels calls and grants nothing.
"""

import re

from fastapi import APIRouter, Depends

from fibsem.api.responses import Recorded
from fibsem.server.access.calls import name_agent
from fibsem.server.access.levels import AgentLevel
from fibsem.server.auth import refusal_error, require_level
from fibsem.server.bodies import CallNameBody

# A tool call's id, and an agent's name or run id: short, plain text.
_ID = re.compile(r"^[A-Za-z0-9_\-:.]{1,128}$")


def build_call_names_router() -> APIRouter:
    router = APIRouter(
        prefix="/app/agent", dependencies=[Depends(require_level(AgentLevel.WATCH))]
    )

    @router.post("/calls", response_model=Recorded)
    def name_call(body: CallNameBody):
        values = (body.call_id, body.agent, body.agent_id or "x")
        if not all(_ID.match(value) for value in values):
            raise refusal_error(
                422,
                "invalid",
                "call_id, agent and agent_id are letters, digits and _-:. "
                "(at most 128).",
            )
        agent = {"name": body.agent}
        if body.agent_id:
            agent["id"] = body.agent_id
        name_agent(body.call_id, agent)
        return {"recorded": True}

    return router
