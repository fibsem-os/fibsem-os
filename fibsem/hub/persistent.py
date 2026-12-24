"""Persistent agents: an agent with no instrument that lasts longer than one
session, such as the lab's Hub agent. Any agent with no instrument can be
kept: made so here by name, or a running one kept as it runs, with its
playbook and what it was given.

An agent here is a name, a standing goal and its notes; a session is one
conversation of it. The agent lasts and its sessions come and go:

- a wake (a person, a schedule, a Hub event) reaches the agent by its name.
  A running session is told why. A session that ended less than
  `fresh_hours` after it started is carried on. Otherwise a fresh one starts.
- a fresh session gets the agent's notes (``notes.md`` in its own folder),
  copied from the last session's, and is pointed at the last session. It
  never gets the old conversation: the notes are all that carries over, and
  they are in the folder before the agent starts, where anyone can read them.
- people read and change the notes on the Hub.

Nothing a run needs lives here: with no Hub, or no persistent agent, every
instrument and agent carries on as before. Kept in
``~/.fibsem/hub/persistent.json``.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from starlette.requests import HTTPConnection

from fibsem.acting import ActorKind
from fibsem.ai.agent.manager import WORK, find_folder, read_json, write_json
from fibsem.gateway.gateway import GatewayRefused
from fibsem.gateway.server import GatewayAuth
from fibsem.hub.agents import HUB_PLAYBOOK, Given, HubAgents
from fibsem.hub.history import AGENT as HISTORY_AGENT
from fibsem.hub.history import HubHistory
from fibsem.hub.hub import TOKENS_DIR
from fibsem.hub.server import _setup_only
from fibsem.server.auth import _bearer_token
from fibsem.server.pairing import AGENT
from fibsem.workflows.actions import NOTE, SENDER, note_record

__all__ = [
    "FRESH_HOURS",
    "NOTES",
    "PERSISTENT_FILE",
    "PersistentAgents",
    "brief",
    "build_persistent_router",
]

log = logging.getLogger(__name__)

PERSISTENT_FILE = TOKENS_DIR / "persistent.json"
# The agent's notes, in each session's own folder.
NOTES = "notes.md"
# A session this old is not carried on: the next wake starts a fresh one.
FRESH_HOURS = 24.0
FRESH_HOURS_MAX = 24.0 * 7
# The standing goal is part of each session's goal, which has a limit of its own.
GOAL_MAX = 2000
NOTES_MAX = 20_000
WHY_MAX = 500
SENDER_MAX = 80
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _-]{0,39}$")


def brief(
    name: str,
    goal: str,
    last: Optional[str],
    why: Optional[str],
    has_notes: bool,
    hub: bool = True,
) -> str:
    """The goal a fresh session of the persistent agent *name* starts with;
    *hub* for one on the Hub agent's playbook, which reads the lab."""
    lines = [
        f"You are {name}, a persistent agent on this lab's Hub. Your standing "
        f"job: {goal}",
        f"Your notes are {NOTES} in your own folder"
        + (", carried over from your last session" if has_notes else "")
        + ": read them first and keep them up to date as you go (open items, "
        "what you are watching, follow-ups people asked for). They are all "
        "your next session gets, so keep them short.",
    ]
    if hub:
        lines += [
            "Read live state with your hub tools every time; your notes and old "
            "conversations are never facts about now.",
            "You oversee and answer people. You never drive an instrument, "
            "approve anything, or answer another agent's question for its "
            "operator.",
        ]
    if last:
        lines.append(
            f"Your last session was {last}"
            + (
                ": read its plan with agent_session_get if your notes leave "
                "something out."
                if hub
                else "."
            )
        )
    if why:
        lines.append(f"Woken now because: {why}")
    return "\n\n".join(lines)


def _refused(status: int, error_type: str, message: str) -> GatewayRefused:
    return GatewayRefused(status, error_type, message)


class PersistentAgents:
    """The persistent agents of this Hub, run as sessions by *agents*."""

    def __init__(
        self,
        agents: HubAgents,
        history: Optional[HubHistory] = None,
        file: Optional[Path] = None,
        clock: Callable[[], float] = time.time,
        launch: Optional[Callable[[Optional[Dict[str, Any]]], Given]] = None,
    ) -> None:
        """*launch* checks what a fresh session is given against this hub
        computer's settings now (`fibsem.hub.agent_settings.launch`)."""
        self._launch = launch
        self._agents = agents
        self._history = history
        self._file = Path(file or PERSISTENT_FILE)
        self._clock = clock
        # One wake at a time, so two never start two sessions of one agent.
        self._lock = threading.RLock()

    # -- the record ----------------------------------------------------------

    def _read(self) -> Dict[str, Dict[str, Any]]:
        found = read_json(self._file).get("agents")
        return found if isinstance(found, dict) else {}

    def _write(self, agents: Dict[str, Dict[str, Any]]) -> None:
        write_json(self._file, {"agents": agents})

    def _one(self, name: str) -> Dict[str, Any]:
        found = self._read().get(name)
        if not isinstance(found, dict):
            raise _refused(404, "no_agent", f"No persistent agent called {name}.")
        return found

    def _note(self, what: str, who: str, ok: bool = True) -> None:
        if self._history is not None:
            self._history.write(HISTORY_AGENT, what, who, None, ok)

    # -- what a person does --------------------------------------------------

    def make(
        self,
        name: str,
        goal: str,
        who: str,
        budget_usd: Optional[float] = None,
        fresh_hours: Optional[float] = None,
        events: bool = False,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Add the persistent agent *name* with its standing *goal*, on the Hub
        agent's playbook. Nothing starts until it is first woken; with
        *events*, the Hub's own events wake it too (`heard`). With
        *session_id*, a running agent with no instrument is kept instead, as
        it runs: its goal (unless one is given), playbook, budget and what
        it was given carry on to its fresh sessions, and it is told."""
        name, goal = str(name or "").strip(), str(goal or "").strip()
        about: Dict[str, Any] = {}
        if session_id:
            about = self._agents.about(session_id)
            if not about or about.get("instrument") is not None:
                raise _refused(
                    409,
                    "not_running",
                    "Only a running agent with no instrument can be kept: "
                    "resume it first.",
                )
            goal = goal or str(about.get("goal") or "").strip()
            if budget_usd is None:
                budget_usd = about.get("budget_usd")
        if not _NAME.match(name):
            raise _refused(
                422,
                "bad_name",
                "A name is 1 to 40 letters, digits, spaces, - or _, starting "
                "with a letter or digit.",
            )
        if not goal or len(goal) > GOAL_MAX:
            raise _refused(
                422,
                "bad_goal",
                f"Give a standing goal of at most {GOAL_MAX} characters.",
            )
        hours = FRESH_HOURS if fresh_hours is None else float(fresh_hours)
        if not 0 < hours <= FRESH_HOURS_MAX:
            raise _refused(
                422,
                "bad_fresh_hours",
                f"A fresh session every 0 to {FRESH_HOURS_MAX:g} hours.",
            )
        with self._lock:
            agents = self._read()
            if name in agents:
                raise _refused(409, "agent_exists", f"{name} is already an agent here.")
            agents[name] = {
                "goal": goal,
                "budget_usd": budget_usd,
                "fresh_hours": hours,
                "events": bool(events),
                "playbook": about.get("playbook") or HUB_PLAYBOOK,
                "settings": about.get("settings") or {},
                "made_by": who,
                "made_at": self._clock(),
                "sessions": (
                    [{"session_id": session_id, "started_at": self._clock()}]
                    if session_id
                    else []
                ),
            }
            self._write(agents)
        self._note(f"Made the persistent agent {name}", who)
        if session_id:
            self.tell(
                session_id,
                f"You are now kept as {name}, a persistent agent: later "
                f"sessions carry on your job. Keep your notes in {NOTES} in "
                "your own folder (open items, follow-ups people asked for); "
                "they are all your next session gets.",
                f"the Hub, for {who}",
            )
        return self.get(name)

    def set_events(self, name: str, events: bool, who: str) -> Dict[str, Any]:
        """Whether the Hub's own events wake *name* (`heard`)."""
        with self._lock:
            agents = self._read()
            if name not in agents:
                raise _refused(404, "no_agent", f"No persistent agent called {name}.")
            agents[name]["events"] = bool(events)
            self._write(agents)
        on = "on" if events else "off"
        self._note(f"Turned the Hub's events {on} for {name}", who)
        return self.get(name)

    def remove(self, name: str, who: str) -> Dict[str, Any]:
        """Forget *name*. A session of it that runs carries on until it ends;
        its sessions and their notes stay in Sessions."""
        with self._lock:
            agents = self._read()
            if agents.pop(name, None) is None:
                raise _refused(404, "no_agent", f"No persistent agent called {name}.")
            self._write(agents)
        self._note(f"Removed the persistent agent {name}", who)
        return {"removed": name}

    def list(self) -> Dict[str, Any]:
        """``{agents}``: each persistent agent, with its current session."""
        return {"agents": [self._about(n, a) for n, a in sorted(self._read().items())]}

    def get(self, name: str) -> Dict[str, Any]:
        return self._about(name, self._one(name))

    def _about(self, name: str, agent: Dict[str, Any]) -> Dict[str, Any]:
        last = self._last(agent)
        state = None
        if last is not None:
            state = "running" if self._running(last["session_id"]) else "asleep"
        return {
            "name": name,
            "goal": agent.get("goal"),
            "budget_usd": agent.get("budget_usd"),
            "fresh_hours": agent.get("fresh_hours", FRESH_HOURS),
            "events": bool(agent.get("events")),
            "playbook": agent.get("playbook") or HUB_PLAYBOOK,
            "made_by": agent.get("made_by"),
            "session_id": last["session_id"] if last else None,
            "session_started": last["started_at"] if last else None,
            "sessions": len(agent.get("sessions") or []),
            "state": state,
        }

    # -- its notes -----------------------------------------------------------

    def _notes_path(self, agent: Dict[str, Any]) -> Optional[Path]:
        last = self._last(agent)
        folder = find_folder(last["session_id"], self._agents.root) if last else None
        return folder / WORK / NOTES if folder is not None else None

    def notes(self, name: str) -> Dict[str, Any]:
        """``{name, notes}``: the notes of *name*'s current session; empty
        before its first."""
        path = self._notes_path(self._one(name))
        text = ""
        if path is not None and path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
        return {"name": name, "notes": text}

    def set_notes(self, name: str, text: str, who: str) -> Dict[str, Any]:
        """Change the notes of *name*'s current session: the agent reads them
        again when it next looks, and its next fresh session gets them."""
        text = str(text or "")
        if len(text) > NOTES_MAX:
            raise _refused(
                422, "too_long", f"Keep the notes to {NOTES_MAX} characters."
            )
        path = self._notes_path(self._one(name))
        if path is None:
            raise _refused(
                409, "no_session", f"{name} has had no session yet: wake it first."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        self._note(f"Changed {name}'s notes", who)
        return {"name": name, "notes": text}

    # -- waking --------------------------------------------------------------

    @staticmethod
    def _last(agent: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sessions = [s for s in agent.get("sessions") or [] if isinstance(s, dict)]
        return sessions[-1] if sessions else None

    def _running(self, session_id: str) -> bool:
        rows = self._agents.state()["agents"]
        row = next((r for r in rows if r.get("session_id") == session_id), None)
        return row is not None and row.get("state") != "ended"

    def _fresh(self, agent: Dict[str, Any], last: Dict[str, Any]) -> bool:
        """Whether *last* is young enough to carry on."""
        hours = float(agent.get("fresh_hours") or FRESH_HOURS)
        return self._clock() - float(last.get("started_at") or 0) < hours * 3600

    def wake(
        self, name: str, why: Optional[str], who: str, sender: Optional[str] = None
    ) -> Dict[str, Any]:
        """Wake *name* for *why*: ``{name, session_id, how}``, *how* being
        ``told`` (a running session was told why), ``resumed`` or ``fresh``.
        *sender* is who the agent reads the line as from, in words ("the
        schedule Morning summary"); the Hub, for *who*, when none is named.
        Raises `GatewayRefused` as a start does (the limit, no key)."""
        why = str(why or "").strip()[:WHY_MAX] or None
        sender = str(sender or "").strip()[:SENDER_MAX] or f"the Hub, for {who}"
        with self._lock:
            agent = self._one(name)
            last = self._last(agent)
            if last is not None:
                session_id = last["session_id"]
                running = self._running(session_id)
                young = self._fresh(agent, last)
                if running and (young or session_id not in self._agents.waiting()):
                    # A session at work is never cut short to start a fresh one.
                    return self._told(name, session_id, why, sender, "told")
                if running:
                    self._agents.end(session_id, who)
                elif young:
                    self._agents.resume(
                        session_id, "watch", who, agent.get("budget_usd")
                    )
                    return self._told(name, session_id, why, sender, "resumed")
            return self._start(name, agent, last, why and f"{why} (from {sender})", who)

    def heard(self, text: str, session_id: Optional[str] = None) -> None:
        """One of the Hub's events (a gateway quiet or back, an agent ended,
        one waiting on a person), in words: wakes each agent made with
        ``events``, but never for its own sessions, so its own end or wait
        never wakes it. Never raises: an event never waits on a wake."""
        for name, agent in self._read().items():
            if not agent.get("events"):
                continue
            own = {s.get("session_id") for s in agent.get("sessions") or []}
            if session_id is not None and session_id in own:
                continue
            try:
                self.wake(name, text, "the Hub", "the Hub's events")
            except Exception as e:  # noqa: BLE001 - say why, carry on
                log.warning("Couldn't wake %s for %r: %s", name, text, e)

    def _told(
        self, name: str, session_id: str, why: Optional[str], sender: str, how: str
    ) -> Dict[str, Any]:
        if why:
            self.tell(session_id, why, sender)
        return {"name": name, "session_id": session_id, "how": how}

    def _start(
        self,
        name: str,
        agent: Dict[str, Any],
        last: Optional[Dict[str, Any]],
        why: Optional[str],
        who: str,
    ) -> Dict[str, Any]:
        """A fresh session of *name*, its notes carried over from *last*."""
        path = self._notes_path(agent)
        notes = ""
        if path is not None and path.is_file():
            notes = path.read_text(encoding="utf-8", errors="replace")
        playbook = agent.get("playbook") or HUB_PLAYBOOK
        goal = brief(
            name,
            str(agent.get("goal") or ""),
            last["session_id"] if last else None,
            why,
            bool(notes.strip()),
            playbook == HUB_PLAYBOOK,
        )
        settings = agent.get("settings") or None
        row = self._agents.start(
            None,
            playbook,
            goal,
            "watch",
            who,
            agent.get("budget_usd"),
            given=self._launch(settings) if settings and self._launch else None,
            seed={NOTES: notes},
        )
        session_id = row.get("session_id")
        agents = self._read()
        if name in agents and session_id:
            agents[name].setdefault("sessions", []).append(
                {"session_id": session_id, "started_at": self._clock()}
            )
            self._write(agents)
        return {"name": name, "session_id": session_id, "how": "fresh"}

    def tell(self, session_id: str, text: str, sender: str) -> Optional[str]:
        """Give a running session a line from *sender*, read at its agent's
        next turn: it never cuts a turn short, and the agent reads it as
        information from *sender*, never as the operator's word. The line's id;
        None when the session has no server here."""
        servers = self._agents.servers
        server = servers.get(session_id) if servers is not None else None
        if server is None:
            return None
        line_id = uuid.uuid4().hex[:8]
        server.state.host.record(
            NOTE,
            note_record(text, to=AGENT, id=line_id, **{SENDER: sender}),
            actor=ActorKind.script.value,
        )
        return line_id

    def name_of(self, session_id: str) -> Optional[str]:
        """The persistent agent *session_id* is a session of; None for none."""
        for name, agent in self._read().items():
            if any(
                s.get("session_id") == session_id for s in agent.get("sessions") or []
            ):
                return name
        return None


def build_persistent_router(
    persistent: PersistentAgents, auth: GatewayAuth
) -> APIRouter:
    """The persistent agents' routes: anyone signed in lists them, wakes them
    and reads and changes their notes; making and removing one is done at
    this computer, or from an admin browser, as with the agents' other setup."""
    router = APIRouter()

    def operator(request: HTTPConnection) -> str:
        who = auth.operator(_bearer_token(request))
        if who is None:
            raise HTTPException(
                401,
                detail={
                    "error_type": "unauthorized",
                    "message": "Sign in to the hub first.",
                },
            )
        return who

    def sets_up(request: HTTPConnection, who: str = Depends(operator)) -> str:
        _setup_only(auth, request)
        return who

    def act(do: Callable[[], Any]) -> Any:
        try:
            return do()
        except GatewayRefused as refusal:
            raise HTTPException(
                refusal.status,
                detail={"error_type": refusal.error_type, "message": str(refusal)},
            ) from None

    @router.get("/hub/persistent")
    def list_persistent(who: str = Depends(operator)) -> dict:
        return persistent.list()

    @router.post("/hub/persistent")
    def make_persistent(body: Dict[str, Any], who: str = Depends(sets_up)) -> dict:
        body = body or {}
        return act(
            lambda: persistent.make(
                str(body.get("name") or ""),
                str(body.get("goal") or ""),
                who,
                _number(body.get("budget_usd")),
                _number(body.get("fresh_hours")),
                body.get("events") is True,
                str(body.get("session_id") or "") or None,
            )
        )

    @router.put("/hub/persistent/{name}")
    def change_persistent(
        name: str, body: Dict[str, Any], who: str = Depends(sets_up)
    ) -> dict:
        return act(
            lambda: persistent.set_events(name, (body or {}).get("events") is True, who)
        )

    @router.delete("/hub/persistent/{name}")
    def remove_persistent(name: str, who: str = Depends(sets_up)) -> dict:
        return act(lambda: persistent.remove(name, who))

    @router.post("/hub/persistent/{name}/wake")
    def wake_persistent(
        name: str, body: Optional[Dict[str, Any]] = None, who: str = Depends(operator)
    ) -> dict:
        body = body or {}
        return act(
            lambda: persistent.wake(name, body.get("why"), who, body.get("sender"))
        )

    @router.get("/hub/persistent/{name}/notes")
    def get_notes(name: str, who: str = Depends(operator)) -> dict:
        return act(lambda: persistent.notes(name))

    @router.put("/hub/persistent/{name}/notes")
    def put_notes(
        name: str, body: Dict[str, Any], who: str = Depends(operator)
    ) -> dict:
        return act(
            lambda: persistent.set_notes(
                name, str((body or {}).get("notes") or ""), who
            )
        )

    return router


def _number(value: Any) -> Optional[float]:
    try:
        return None if value is None or value == "" else float(value)
    except (TypeError, ValueError):
        return None
