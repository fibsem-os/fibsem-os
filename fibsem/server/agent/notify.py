"""``POST /app/agent/notify``: the agent tells the operator on Slack, because
the operator isn't at the instrument (``notify_operator``).

The only way the agent's words reach Slack: its messages, waits and requests
stay on the Agent page. Sent at once, so the answer says where it went or why
it didn't (off on this computer, no token or channel, over its limits), and
the agent can fall back to a message and a wait. Sent or not, it goes on the
record as ``agent_notified``, which the Agent page shows as a row of its own.

*notify* is the session's (`fibsem.alerts.Alerts.notify`, through the app
context): it takes the text and what draws the cited picture, and answers a
`Notified`.
"""

from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, Depends, Request

from fibsem.acting import AGENT
from fibsem.ai.agent.drawing import evidence_png
from fibsem.api.responses import Notified
from fibsem.server.access.levels import AgentLevel
from fibsem.server.auth import refusal_error, require_level
from fibsem.server.bodies import NotifyBody
from fibsem.workflows.events import kinds as event_kinds

# The longest notification, as the Slack service takes it.
MAX_TEXT = 500

Notify = Callable[[str, Optional[Callable[[], Optional[bytes]]]], Notified]
Emit = Callable[..., None]
Cited = Callable[[Request], Optional[Dict[str, Any]]]


def build_agent_notify_router(notify: Notify, emit: Emit, cited: Cited) -> APIRouter:
    """``/app/agent/notify`` over *notify*; *emit* puts the record on the
    experiment's stream, and *cited* reads the evidence the call cites."""
    router = APIRouter(
        prefix="/app/agent", dependencies=[Depends(require_level(AgentLevel.WATCH))]
    )

    @router.post("/notify", response_model=Notified)
    def notify_operator(request: Request, body: NotifyBody):
        text = body.text.strip()
        if not text:
            raise refusal_error(422, "invalid", "A notification needs its text.")
        if len(text) > MAX_TEXT:
            raise refusal_error(
                422,
                "invalid",
                f"A notification is at most {MAX_TEXT} characters; this one is "
                f"{len(text)}. Say less, and point to the Agent page for the rest.",
            )
        found = cited(request)
        image = (lambda: evidence_png(found)) if found else None
        answer = notify(text, image)
        payload: Dict[str, Any] = {"text": text, "sent": answer.sent}
        payload.update({"to": answer.to} if answer.sent else {"why": answer.why})
        if found:
            payload["evidence"] = found.get("evidence_id")
        emit(event_kinds.AGENT_NOTIFIED, payload, actor=AGENT)
        return answer

    return router
