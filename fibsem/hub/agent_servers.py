"""The Agent Server of each session with no instrument on this hub computer.

An agent for an instrument keeps its chat, plan and record at its
instrument's own servers. One with no instrument has no such server, so the
Hub gives its session one (`fibsem.server.agent.host`), served under
``/hub/agent-server/<session id>/``: the agent hears from it and keeps its
chat, plan and record through it, and the Hub's page shows the same Agent
page over it. Everything is in the session's folder, so the server of a
session that isn't running is made when its page is opened and let go
again: nothing of an ended session is held in memory.

The agent's token there is made at each start, kept in memory and handed to
the agent through its environment, as a gateway hands a local agent its own:
never in a file, never shown. A server opened for reading has a token nobody
holds. The people who may use the Hub (this computer's operator, and the browsers
paired here) are the operator there.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Optional

from fibsem.server.agent.host import build_agent_host
from fibsem.server.auth import AuthConfig
from fibsem.server.pairing import AGENT, OPERATOR
from fibsem.workflows.actions import NOTE, note_record

__all__ = ["AT", "HOST_FOLDER", "AgentServers"]

log = logging.getLogger(__name__)

# Where each session's Agent Server is served: ``AT/<session id>/...``.
AT = "/hub/agent-server"
# The Agent Server's own folder (its events) in the session's folder.
HOST_FOLDER = "host"
# How many servers of sessions that aren't running stay open for reading.
READING_MAX = 4


class AgentServers:
    """The Agent Servers by session, and the ASGI app that serves each under
    ``AT/<session id>/``.

    *auth* is the Hub's own (its operator token and its paired browsers);
    *root* is where the sessions' folders are; *folder(session_id)* gives the
    folder of a session with no instrument that ran here, None for any other.
    """

    def __init__(
        self,
        auth: Any,
        root: Path,
        folder: Callable[[str], Optional[Path]] = lambda session_id: None,
    ) -> None:
        self._auth = auth
        self._root = root
        self._folder = folder
        self._lock = threading.RLock()
        # The servers of running agents, and the last few opened for reading.
        self._running: dict = {}
        self._reading: "OrderedDict[str, Any]" = OrderedDict()
        # The sessions whose page a person wrote to while their agent wasn't
        # running, until `written` is asked; under a lock of its own, as a
        # buffer adds to it holding its own.
        self._written: set = set()
        self._written_lock = threading.Lock()

    def _build(self, folder: Path, token: str) -> Any:
        auth = AuthConfig(
            token=token,
            operator_token=self._auth.token,
            pairing=self._auth.pairing,
        )
        return build_agent_host(
            auth, folder / HOST_FOLDER, name="Agent Hub", sessions=self._root
        )

    @staticmethod
    def _shut(server: Any) -> None:
        try:
            server.state.host.close()
        except Exception:  # noqa: BLE001 - closing never stops the rest
            log.debug("Closing an Agent Server failed.", exc_info=True)

    def open(self, session_id: str, folder: Path) -> str:
        """A new Agent Server for a running *session_id*, over its *folder*:
        the agent's token there. An earlier one of the session is closed."""
        with self._lock:
            self.close(session_id)
            token = secrets.token_urlsafe(32)
            self._running[session_id] = self._build(folder, token)
            return token

    def close(self, session_id: str) -> None:
        """Let session *session_id*'s server go: its agent has ended, or it
        is being opened again."""
        with self._lock:
            for held in (self._running, self._reading):
                server = held.pop(session_id, None)
                if server is not None:
                    self._shut(server)

    def waits(self, session_id: str) -> bool:
        """Whether the running agent of session *session_id* has stopped
        until a person answers: its newest message to them is marked
        ``waits`` and they have written nothing since. The same rule as the
        Agent page's "Waiting on you"."""
        with self._lock:
            server = self._running.get(session_id)
        if server is None:
            return False
        waits = False
        try:
            events = server.state.host.buffer.events_since(0)["events"]
        except Exception:  # noqa: BLE001 - a row's dot never costs the list
            return False
        for event in events:
            payload = event.get("payload") or {}
            if event.get("kind") != NOTE or payload.get("aside"):
                continue
            if payload.get("to") == AGENT:
                waits = False
            elif payload.get("to") == OPERATOR:
                waits = bool(payload.get("waits"))
        return waits

    def _listen(self, session_id: str, server: Any) -> None:
        """Note a person's message to the agent on a server opened for
        reading: its buffer holds only what came after it opened."""

        def heard(record: dict) -> None:
            # In the buffer's lock: only noted, never acted on here.
            payload = record.get("payload") or {}
            if (
                record.get("kind") == NOTE
                and payload.get("to") == AGENT
                and not payload.get("aside")
            ):
                with self._written_lock:
                    self._written.add(session_id)

        try:
            server.state.host.buffer.subscribe(heard)
        except Exception:  # noqa: BLE001 - the page still reads without it
            log.debug("Could not listen to an Agent Server.", exc_info=True)

    def tell(self, session_id: str, text: str) -> bool:
        """Put *text* to the agent of session *session_id* on its record, as a
        message from the people here: False when its server isn't running."""
        with self._lock:
            server = self._running.get(session_id)
        if server is None:
            return False
        server.state.host.record(
            NOTE,
            note_record(text, to=AGENT, id=uuid.uuid4().hex[:8]),
            actor=OPERATOR,
        )
        return True

    def written(self) -> set:
        """The sessions a person wrote to while their agent wasn't running,
        since the last ask."""
        with self._written_lock:
            written, self._written = self._written, set()
        return written

    def close_all(self) -> None:
        with self._lock:
            for session_id in [*self._running, *self._reading]:
                self.close(session_id)

    def get(self, session_id: str) -> Optional[Any]:
        """Session *session_id*'s Agent Server: its running agent's, else one
        opened now over its folder for reading. None when this hub computer has no
        such session with no instrument."""
        with self._lock:
            server = self._running.get(session_id)
            if server is not None:
                return server
            server = self._reading.get(session_id)
            if server is not None:
                self._reading.move_to_end(session_id)
                return server
            folder = self._folder(session_id)
            if folder is None:
                return None
            # Its agent isn't running: a token nobody holds.
            server = self._build(folder, secrets.token_urlsafe(32))
            self._listen(session_id, server)
            self._reading[session_id] = server
            while len(self._reading) > READING_MAX:
                _, old = self._reading.popitem(last=False)
                self._shut(old)
            return server

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        path = scope.get("path", "")
        # Mounted at AT: the path is whole, or what comes after AT.
        if path.startswith(AT + "/") or path == AT:
            path = path[len(AT) :]
        session_id, _, route = path.lstrip("/").partition("/")
        server = self.get(session_id) if session_id else None
        if server is None:
            start, body = _answer(
                404,
                "no_session",
                "This hub computer has no session with no instrument by that id.",
            )
            await send(start)
            await send(body)
            return
        child = dict(scope)
        child["path"] = "/" + route
        child["raw_path"] = ("/" + route).encode("utf-8")
        child["root_path"] = ""
        await server(child, receive, send)


def _answer(status: int, error_type: str, message: str):
    body = json.dumps(
        {"detail": {"error_type": error_type, "message": message}}
    ).encode("utf-8")
    start = {
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
    }
    return start, {"type": "http.response.body", "body": body}
