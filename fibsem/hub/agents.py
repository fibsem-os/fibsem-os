"""The agents this hub PC runs: each for an instrument, or for none.

Every agent here is one session in one folder (``~/.fibsem/hub/sessions/``),
started, kept, ended and resumed the same way. Its record says which
instrument it is for, or that it has none (``about.instrument``). Only two
things differ between the two.

**For an instrument**, the agent is the same ``fibsem-agent`` its gateway
starts beside itself, reaching the instrument's servers through its gateway:
only the PC it runs on differs. The gateway still owns
the instrument's one agent slot. The hub asks it for the slot
(``POST /gateway/agent/slot``), and the gateway answers the agent's token,
made as it makes a local agent's, once: it is kept in memory and in the
agent's environment, never in a file. The hub then renews the slot while the
agent runs, joins again as the same session after the connection was away
(the gateway then answers a new token, and the agent carries its session on
with it), and gives the slot back when the agent ends.

An agent outlives a Hub that crashed or was restarted: the next Hub takes it
back (`_adopt`), renews its slot, and where the gateway had freed the slot
meanwhile asks for it again as the same paired Hub, with no token (the
gateway's own checks still decide). A Hub stopped on purpose ends its agents
first. A session that ended is carried on by a person, with `resume`.

The gateway decides everything: a refusal to renew or to join again (the
level was changed at the PC, Stop or End was pressed there, another agent has
the slot) ends the agent here.

**With no instrument**, the agent starts on the ``plain`` playbook
(``instrument: none``) with a goal: a person gives it work and talks to it
on its Agent page. It takes no slot and no level is set for it, so several
run at once, up to a limit kept in the Hub's settings. Its chat, plan and
record are served by an Agent Server of its own that the Hub holds
(`fibsem.hub.agent_servers`). One that outlived a Hub that crashed is
stopped by the next Hub and carries its session on with a new token.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fibsem.ai.agent import playbooks, sources
from fibsem.ai.agent.manager import (
    MANAGED,
    RECORD,
    WORK,
    AgentRunning,
    AgentSessionManager,
    find_folder,
    folder_name,
    folders,
    read_json,
    write_json,
)
from fibsem.ai.agent.report import MAX_GOAL
from fibsem.client.transport import HOST_TOKEN_ENV
from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub.agent_servers import AT as AGENT_SERVERS_AT
from fibsem.hub.agent_servers import AgentServers
from fibsem.hub.history import AGENT, HubHistory
from fibsem.hub.hub import TOKENS_DIR, Hub, crosses_in_clear
from fibsem.keystore import stored_secret
from fibsem.util import timestamps

__all__ = [
    "API_KEY",
    "Given",
    "Launch",
    "LIMIT",
    "LIMIT_MAX",
    "PLAYBOOK",
    "SESSIONS_DIR",
    "HubAgents",
    "default_budget_usd",
    "instrument_of",
    "stored_key",
]

# What a start gives the agent beyond its folder: fibsem-agent's arguments
# for it, and the same in a few words for the session's record.
Given = Tuple[List[str], Dict[str, Any]]
# Checks what a session was given against this PC's settings as they are now.
Launch = Callable[[Optional[Dict[str, Any]]], Given]

log = logging.getLogger(__name__)

API_KEY = "ANTHROPIC_API_KEY"
# Each hub agent's session folder, apart from a gateway's on the same PC.
SESSIONS_DIR = TOKENS_DIR / "sessions"
# Where an earlier version kept the sessions with no instrument.
_OLD_DIR = TOKENS_DIR / "free-sessions"
# The playbook an agent with no instrument starts on: no servers of its own.
PLAYBOOK = "plain"
# How many agents with no instrument run here at once: the Hub's setting by
# this name, this many when it isn't set, and never more than `LIMIT_MAX`.
LIMIT = "agents_with_no_instrument"
LIMIT_DEFAULT = 5
LIMIT_MAX = 20
SLOT = "/gateway/agent/slot"
# A renewal, a release: short, so one instrument's dead connection never holds
# the others' renewals for long.
RENEW_S = 5.0
# The least time between two tries while the connection is away.
RETRY_S = 3.0
POLL_S = 1.0
# The gateway's refusals that mean "the slot was freed while you were away":
# the same session may ask to join again. Every other refusal ends the agent.
_AWAY = ("lost_slot",)
# A gateway that is busy or not ready is asked again, as one that didn't answer.
_LATER = ("busy", "not_ready")


def stored_key() -> Optional[str]:
    """This PC's API key as a gateway reads its own: the environment's, else
    the one in this PC's key store. Read at each start, never kept."""
    return os.environ.get(API_KEY) or stored_secret(API_KEY)


def default_budget_usd() -> Optional[float]:
    """What the `PLAYBOOK` lets one run spend when a start names no budget."""
    checkout = sources.find_root(None, playbooks.DEFAULT)
    if checkout is None:
        return None
    return playbooks.load(PLAYBOOK, checkout).session.max_budget_usd


def instrument_of(managed: Dict[str, Any]) -> Optional[str]:
    """The instrument a session on this hub PC is for, from its
    ``manager.json``; None for a session with no instrument."""
    about = managed.get("about") or {}
    if "instrument" in about:
        return about["instrument"] or None
    # Written before sessions said so: every one was for an instrument.
    return managed.get("microscope") or None


@dataclass
class _Held:
    """One running agent, as this hub holds it: for an instrument, its slot.

    It is kept by the name of its *instrument*, which has one agent at a
    time, or by its session id when it has none."""

    session_id: str
    # The agent's token (at its instrument's gateway, or at its own Agent
    # Server), in memory only; None for an instrument's agent an earlier run
    # of the hub started (it can renew, but never join again).
    token: Optional[str]
    lease_s: float
    renewed: float
    tried: float
    about: Dict[str, Any]
    # "running", or "away" while its gateway doesn't answer or the slot is
    # being asked for again.
    state: str = "running"
    why: Optional[str] = None
    # When its gateway stopped answering, for the log.
    away_since: float = 0.0
    # What the agent was started with, to start it again on its session.
    args: List[str] = field(default_factory=list)
    # When the slot came back with a new token, until the agent runs again
    # with it: how long carrying on took, for the log.
    back_at: Optional[float] = None
    instrument: Optional[str] = None
    # With no instrument, left running by an earlier Hub: stopped and started
    # again with this Hub's token on the next round.
    taken_back: bool = False


class HubAgents:
    """Start, keep and end the agents this PC runs, for an instrument or
    for none.

    *api_key* gives the key the agents use, None when there is none. `poll`
    does the keeping; `start_keeping` runs it in the background. *auth* is
    the Hub's own and *url* gives the Hub's address: an agent with no
    instrument reaches its Agent Server there, and none starts without them.
    """

    def __init__(
        self,
        hub: Hub,
        root: Optional[Path] = None,
        command: Optional[List[str]] = None,
        api_key: Callable[[], Optional[str]] = lambda: None,
        clock: Callable[[], float] = time.monotonic,
        manager: Optional[AgentSessionManager] = None,
        history: Optional[HubHistory] = None,
        auth: Any = None,
        url: Optional[Callable[[], str]] = None,
    ) -> None:
        self._hub = hub
        self._history = history
        self._root = root or SESSIONS_DIR
        if root is None:
            _move_old_sessions(self._root)
        self._url = url
        self.servers: Optional[AgentServers] = (
            AgentServers(auth, self._root, self._plain_folder)
            if auth is not None
            else None
        )
        self._api_key = api_key
        self._clock = clock
        self._lock = threading.RLock()
        self._held: Dict[str, _Held] = {}
        # What ended while this Hub ran, and why: the last agent of each
        # instrument, and every agent with no instrument.
        self._ended: Dict[str, Dict[str, Any]] = {}
        self._manager = manager or AgentSessionManager(
            root=self._root,
            command=command,
            reachable=lambda name: self._has_slot(name),
            env_for=lambda name: self._env(name),
        )
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._adopt()

    @property
    def root(self) -> Path:
        """Where this hub PC keeps its agents' session folders."""
        return self._root

    def _note(self, name: Optional[str], what: str, who: str, ok: bool = True) -> None:
        if self._history is not None:
            self._history.write(AGENT, what, who, name, ok)

    def _plain_folder(self, session_id: str) -> Optional[Path]:
        """The folder of a session with no instrument that ran here."""
        folder = find_folder(session_id, self._root) if session_id else None
        managed = read_json(folder / MANAGED) if folder else {}
        if not managed or instrument_of(managed) is not None:
            return None
        return folder

    # -- the limit of agents with no instrument --------------------------------

    def limit(self) -> int:
        found = self._hub.settings().get(LIMIT)
        if isinstance(found, bool) or not isinstance(found, int):
            return LIMIT_DEFAULT
        return max(0, min(found, LIMIT_MAX))

    def set_limit(self, value: Any) -> int:
        """Save the limit. Raises `GatewayRefused` for anything but 0 to
        `LIMIT_MAX`."""
        if isinstance(value, bool) or not isinstance(value, int):
            raise GatewayRefused(422, "bad_value", "The limit is a whole number.")
        if not 0 <= value <= LIMIT_MAX:
            raise GatewayRefused(
                422, "bad_value", f"The limit is a number from 0 to {LIMIT_MAX}."
            )
        self._hub.set_settings(**{LIMIT: value})
        return self.limit()

    def _adopt(self) -> None:
        """Take back the agents an earlier run of the Hub left running (it
        crashed or was restarted; one stopped on purpose ended them): each
        slot is renewed from the next round on. Its token went with that
        Hub, so where the gateway freed the slot meanwhile this Hub asks for
        it again as the same paired Hub."""
        for instrument in self._hub.instruments():
            agent = self._manager.agent(instrument.name)
            if agent is None or agent.state == "ended":
                continue
            managed = read_json(agent.folder / MANAGED)
            self._held[instrument.name] = _Held(
                agent.session_id,
                None,
                30.0,
                # Renewed on the first round, not a third of a lease later.
                float("-inf"),
                float("-inf"),
                dict(managed.get("about") or {}),
                state="away",
                why="the Hub was restarted",
                away_since=self._clock(),
                args=list(managed.get("args") or []),
                instrument=instrument.name,
            )
            log.info(
                "The Hub took back its agent for %s (session %s) after a restart.",
                instrument.name,
                agent.session_id,
            )
            self._note(
                instrument.name,
                "Took the agent back after the Hub restarted",
                "the Hub",
            )
        if self.servers is None or self._url is None:
            return
        # One with no instrument: its token went with that Hub too. It gets
        # a new Agent Server here, and on the next round it is stopped and
        # carries its session on with the new token.
        for folder in folders(self._root):
            managed = read_json(folder / MANAGED)
            session_id = managed.get("microscope")
            if not session_id or instrument_of(managed) is not None:
                continue
            agent = self._manager.agent(session_id)
            if agent is None or agent.state == "ended" or agent.folder != folder:
                continue
            token = self.servers.open(session_id, folder)
            args = list(managed.get("args") or [])
            if "--host" in args[:-1]:
                # A new Hub may listen on another port.
                args[args.index("--host") + 1] = self._address(session_id)
                managed["args"] = list(args)
                write_json(folder / MANAGED, managed)
            now = self._clock()
            self._held[session_id] = _Held(
                session_id,
                token,
                0.0,
                now,
                now,
                dict(managed.get("about") or {}),
                args=args,
                taken_back=True,
            )
            log.info(
                "The Hub took back its agent with no instrument (session %s) "
                "after a restart.",
                session_id,
            )
            self._note(
                None,
                "Took an agent with no instrument back after the Hub restarted",
                "the Hub",
            )

    # -- what the page shows -------------------------------------------------

    def state(self) -> Dict[str, Any]:
        """``{limit, agents}``: the agents running on this PC, newest first,
        then what ended while this Hub ran (the last agent of each
        instrument, and each agent with no instrument); and how many with
        no instrument may run at once. Each row says its ``instrument``, None
        for none, and whether the Hub serves its Agent page itself
        (``page``)."""
        with self._lock:
            rows = [dict(about) for about in self._ended.values()]
            for key, held in self._held.items():
                state = held.state
                if held.instrument is None:
                    agent = self._manager.agent(key)
                    waiting = agent is not None and agent.state == "waiting"
                    state = "waiting" if waiting else "running"
                rows.append(
                    {
                        **held.about,
                        "instrument": held.instrument,
                        "session_id": held.session_id,
                        "state": state,
                        "why": held.why,
                    }
                )
        for row in rows:
            row["page"] = row.get("instrument") is None
        rows.sort(key=lambda row: str(row.get("started") or ""), reverse=True)
        rows.sort(key=lambda row: row["state"] == "ended")
        return {"limit": self.limit(), "agents": rows}

    def _row(self, session_id: str) -> Dict[str, Any]:
        rows = self.state()["agents"]
        return next((row for row in rows if row["session_id"] == session_id), {})

    def _key(self, session_id: str) -> Optional[str]:
        """What the running agent of session *session_id* is kept by."""
        with self._lock:
            for key, held in self._held.items():
                if held.session_id == session_id:
                    return key
        return None

    def _address(self, session_id: str) -> str:
        url = self._url() if self._url is not None else ""
        return f"{url.rstrip('/')}{AGENT_SERVERS_AT}/{session_id}"

    def _has_slot(self, name: str) -> bool:
        with self._lock:
            held = self._held.get(name)
            return held is not None and held.state == "running"

    def _env(self, name: str) -> Dict[str, str]:
        with self._lock:
            held = self._held.get(name)
            token = held.token if held is not None else None
            plain = held is not None and held.instrument is None
        env = (
            {HOST_TOKEN_ENV if plain else "FIBSEM_SERVER_TOKEN": token} if token else {}
        )
        key = self._api_key()
        if key:
            env[API_KEY] = key
        return env

    # -- acting --------------------------------------------------------------

    def start(
        self,
        name: Optional[str],
        playbook: str,
        goal: Optional[str],
        level: str,
        who: str,
        budget_usd: Optional[float] = None,
        replace: bool = False,
        given: Optional[Given] = None,
    ) -> Dict[str, Any]:
        """Start an agent on this PC, for the instrument *name* or with None
        for no instrument. For an instrument its gateway is asked for the
        agent slot first. With none, *playbook* and *level* are not used.
        *given* is what the start gives the agent beyond its folder, checked
        (`agent_settings.launch`). Each failure undoes what came before it.
        Raises `GatewayRefused`."""
        goal = (goal or "").strip() or None
        if goal and len(goal) > MAX_GOAL:
            raise GatewayRefused(
                422,
                "goal_too_long",
                f"The goal is {len(goal)} characters: keep it to {MAX_GOAL} "
                "(the details can go to the agent in a message).",
            )
        session_id = str(uuid.uuid4())
        return self._run_session(
            name,
            session_id,
            None,
            playbook,
            goal,
            level,
            who,
            budget_usd,
            replace,
            given,
        )

    def _run_session(
        self,
        name: Optional[str],
        session_id: str,
        record: Optional[Dict[str, Any]],
        playbook: str,
        goal: Optional[str],
        level: str,
        who: str,
        budget_usd: Optional[float],
        replace: bool,
        given: Optional[Given] = None,
    ) -> Dict[str, Any]:
        """Start session *session_id* (new, or with its *record* an ended one
        carried on in its own folder): the one way an agent starts here."""
        resumed = record is not None
        more, settings = given or ([], {})
        if name is None and not {"--code", "--files"} & set(more):
            # An agent with no instrument always has a folder of its own, for
            # what it writes and what a person attaches. A session from
            # before that is carried on as it ran, with none.
            had = find_folder(session_id, self._root)
            if not resumed or (had is not None and (had / WORK).is_dir()):
                more = [*more, "--files"]
        instrument = self._may_run(name) if name is not None else None
        with self._lock:
            if name is None:
                key, playbook = session_id, PLAYBOOK
                if key in self._held:
                    raise GatewayRefused(
                        409, "agent_running", "That session's agent already runs."
                    )
                self._may_run_plain()
                folder = find_folder(session_id, self._root) or (
                    self._root / folder_name(session_id, time.time())
                )
                token = self.servers.open(session_id, folder)
                lease = 0.0
                reach = ["--host", self._address(session_id)]
            else:
                key = name
                self._free(name)
                token, answer = self._take(
                    name, session_id, playbook, goal, level, budget_usd, replace
                )
                lease = _lease(answer)
                reach = ["--url", self._hub.reach(instrument)]
            now = self._clock()
            about = {
                "started": timestamps.now().isoformat(),
                "instrument": name,
                "playbook": playbook,
                "goal": goal,
                **({"level": level} if name is not None else {}),
                "who": who,
                "budget_usd": budget_usd,
                **({"resumed": True} if resumed else {}),
                **({"settings": settings} if settings else {}),
            }
            args = ["--playbook", playbook, *reach]
            for option in ("model", "effort"):
                if resumed and record.get(option):
                    args += [f"--{option}", str(record[option])]
            if budget_usd is not None:
                args += ["--max-budget-usd", f"{float(budget_usd):g}"]
            args += more
            self._held[key] = _Held(
                session_id,
                token,
                lease,
                now,
                now,
                about,
                args=list(args),
                instrument=name,
            )
            self._ended.pop(key, None)
            try:
                if resumed:
                    self._manager.resume(
                        key, session_id, args, env=self._env(key), about=about
                    )
                else:
                    self._manager.start(
                        key,
                        session_id,
                        args,
                        goal=goal,
                        env=self._env(key),
                        about=about,
                    )
            except (AgentRunning, OSError) as error:
                del self._held[key]
                if name is None:
                    self.servers.close(session_id)
                else:
                    self._release(name, session_id)
                raise GatewayRefused(409, "agent_not_started", str(error)) from None
            log.info(
                "The hub %s session %s for %s for %s",
                "resumed" if resumed else "started",
                session_id,
                name or "no instrument",
                who,
            )
        did = "Resumed a session" if resumed else "Started an agent"
        what = f"({playbook}, {level})" if name is not None else "with no instrument"
        self._note(name, f"{did} on this hub PC {what}", who)
        return self._row(session_id)

    def _may_run(self, name: str):
        """*name*'s instrument, when an agent for it may run on this PC."""
        instrument = self._hub.instrument(name)
        if crosses_in_clear(instrument):
            raise GatewayRefused(
                409,
                "plain_http",
                f"{name} is reached by plain http, which would send the agent's "
                "token unprotected. Add it by its SSH address (user@host) to "
                "run an agent on this PC.",
            )
        self._needs_key()
        return instrument

    def _needs_key(self) -> None:
        if not self._api_key():
            raise GatewayRefused(
                409,
                "no_api_key",
                "No API key on this hub PC: set it in the Hub's Settings, or "
                f"run fibsem-cli key set {API_KEY} here.",
            )

    def _may_run_plain(self) -> None:
        """Whether one more agent with no instrument may run on this PC."""
        if self.servers is None or self._url is None:
            raise GatewayRefused(
                409,
                "not_available",
                "This Hub was started without what an agent with no instrument needs.",
            )
        self._needs_key()
        most = self.limit()
        running = sum(1 for held in self._held.values() if held.instrument is None)
        if running >= most:
            raise GatewayRefused(
                409,
                "too_many",
                f"{running} agents with no instrument already run on this hub "
                f"PC, and the limit is {most}: end one first, or raise the "
                "limit in the Hub's Settings.",
            )

    def _free(self, name: str) -> None:
        if name in self._held:
            raise GatewayRefused(
                409,
                "agent_running",
                f"An agent for {name} already runs on this PC: end it first.",
            )

    def _take(
        self,
        name: str,
        session_id: str,
        playbook: str,
        goal: Optional[str],
        level: str,
        budget_usd: Optional[float],
        replace: bool,
    ):
        """Ask *name*'s gateway for its slot: the agent's token and the
        gateway's answer."""
        answer = self._hub.ask(
            name,
            "POST",
            SLOT,
            {
                "session_id": session_id,
                "playbook": playbook,
                "goal": goal or None,
                "level": level,
                "budget_usd": budget_usd,
                "replace": replace,
            },
        )
        token = answer.get("token") if isinstance(answer, dict) else None
        if not isinstance(token, str) or not token:
            self._release(name, session_id)
            raise GatewayRefused(
                502, "no_token", f"{name}'s gateway gave the slot and no token."
            )
        return token, answer

    def resume(
        self,
        session_id: str,
        level: str,
        who: str,
        budget_usd: Optional[float] = None,
        replace: bool = False,
        launch: Optional[Launch] = None,
    ) -> Dict[str, Any]:
        """Carry on a session that ended on this hub PC, in its own folder,
        for the instrument it ran for or for none. An instrument's gateway
        is asked for the slot as for a start (its checks, a fresh token, the
        level). What it was given beyond its folder is checked again by
        *launch*, as this PC's settings are now. Raises `GatewayRefused`."""
        session_id = str(session_id or "")
        folder = self._manager.folder(session_id) if session_id else None
        managed = read_json(folder / MANAGED) if folder else {}
        record = read_json(folder / RECORD) if folder else {}
        if not record.get("session_id"):
            raise GatewayRefused(
                404, "no_session", f"No session {session_id} on this hub PC."
            )
        started = managed.get("about") or {}
        playbook = record.get("playbook")
        playbook = playbook.get("name") if isinstance(playbook, dict) else playbook
        playbook = playbook or started.get("playbook") or ""
        goal = record.get("goal") or started.get("goal")
        return self._run_session(
            instrument_of(managed),
            session_id,
            record,
            playbook,
            goal,
            level,
            who,
            budget_usd,
            replace,
            launch(started.get("settings")) if launch is not None else None,
        )

    def end(self, session_id: str, who: str) -> Dict[str, Any]:
        """End the running agent of session *session_id*; an instrument's
        slot is given back."""
        key = self._key(session_id)
        if key is None:
            raise GatewayRefused(409, "no_agent", "No such agent runs on this hub PC.")
        self._finish(key, f"ended by {who}", who=who)
        return self._row(session_id)

    def _finish(
        self, name: str, why: str, release: bool = True, who: str = "the Hub"
    ) -> None:
        """Stop the agent kept by *name* and forget its token. An
        instrument's slot is given back (with *release*: never while the
        gateway said the slot is not ours); with no instrument its Agent
        Server is let go, and opens again from its folder when its page is
        read."""
        self._manager.end(name)
        with self._lock:
            held = self._held.pop(name, None)
            if held is None:
                return
            self._ended[name] = {
                **held.about,
                "instrument": held.instrument,
                "session_id": held.session_id,
                "state": "ended",
                "why": why,
                "ended": timestamps.now().isoformat(),
            }
        if held.instrument is None:
            if self.servers is not None:
                self.servers.close(held.session_id)
            log.info(
                "The hub's agent with no instrument (%s) ended: %s",
                held.session_id,
                why,
            )
            self._note(
                None, f"An agent with no instrument on this hub PC ended: {why}", who
            )
            return
        if release:
            self._release(name, held.session_id)
        log.info("The hub's agent for %s ended: %s", name, why)
        self._note(name, f"The agent on this hub PC ended: {why}", who)

    def _release(self, name: str, session_id: str) -> None:
        try:
            self._hub.ask(
                name,
                "POST",
                f"{SLOT}/release",
                {"session_id": session_id},
                timeout=RENEW_S,
            )
        except GatewayRefused as refusal:
            # Its lease runs out there by itself.
            log.info("%s's slot wasn't given back: %s", name, refusal)

    # -- keeping the slot ----------------------------------------------------

    def poll(self) -> None:
        """Renew each slot that is due, join again where the connection came
        back, end the agents whose slot the gateway took away, and notice
        the agents that ended by themselves."""
        with self._lock:
            held = dict(self._held)
        for key, one in held.items():
            if one.instrument is None and one.taken_back:
                try:
                    self._carry_on_plain(key, one)
                except Exception:  # noqa: BLE001 - one agent never costs the others
                    log.debug("Carrying an agent on failed.", exc_info=True)
        self._manager.poll()
        for key, one in held.items():
            try:
                if one.instrument is None:
                    agent = self._manager.agent(key)
                    if agent is None or agent.state == "ended":
                        why = (agent.ended if agent is not None else None) or "it ended"
                        self._finish(key, why)
                else:
                    self._keep(key)
            except Exception:  # noqa: BLE001 - one agent never costs the others
                log.debug("Keeping %s's agent failed.", key, exc_info=True)

    def _carry_on_plain(self, session_id: str, held: _Held) -> None:
        """Stop an agent with no instrument taken back after a restart; it
        starts again on its session with this Hub's token on the manager's
        next round."""
        held.taken_back = False
        agent = self._manager.agent(session_id)
        parked = self._manager.park(session_id)
        if parked is None or parked is not agent or parked.state == "ended":
            return  # ended instead: the next round says so
        parked.env = self._env(session_id)
        self._manager.unpark(session_id)

    def _keep(self, name: str) -> None:
        with self._lock:
            held = self._held.get(name)
        if held is None:
            return
        agent = self._manager.agent(name)
        if agent is None or agent.state == "ended":
            why = (agent.ended if agent is not None else None) or "it ended"
            self._finish(name, why)
            return
        if held.token is None and agent.state == "waiting":
            # Taken back after a restart, and its process is gone: nothing
            # here has a token to start it with again.
            self._finish(
                name, "it stopped while the Hub was not running: resume it in Sessions"
            )
            return
        now = self._clock()
        if held.back_at is not None and agent.state == "running":
            log.info(
                "The hub's agent for %s runs again %.0f s after its slot came "
                "back (its first call follows in its own log).",
                name,
                now - held.back_at,
            )
            held.back_at = None
        due = held.lease_s / 3 if held.state == "running" else RETRY_S
        if now - max(held.renewed, held.tried) < due:
            return
        held.tried = now
        body: Dict[str, Any] = {"session_id": held.session_id}
        route = f"{SLOT}/renew"
        if held.why == "rejoin":
            route, body = SLOT, {**body, "rejoin": True, "token": held.token}
        try:
            answer = self._hub.ask(
                name, "POST", route, body, timeout=RENEW_S, read_again=False
            )
        except GatewayRefused as refusal:
            self._refused(name, held, refusal)
            return
        fresh = answer.get("token") if isinstance(answer, dict) else None
        if isinstance(fresh, str) and fresh and fresh != held.token:
            # Joined again after the slot was freed: the gateway unpaired the
            # old token then and made this one. The agent is stopped and
            # carries the same session on with it.
            log.info(
                "%s's gateway gave the slot back with a new token; the agent "
                "carries its session on with it.",
                name,
            )
            with self._lock:
                held.token = fresh
                held.back_at = self._clock()
            self._reach_again(name, held, agent)
            asked = self._clock()
            parked = self._manager.park(name)
            log.info(
                "The hub's agent for %s stopped %.0f s after it was asked, to "
                "start again with the new token.",
                name,
                self._clock() - asked,
            )
            if parked is agent and agent.state != "ended":
                agent.env = self._env(name)
                self._manager.unpark(name)
            elif not self._carry_on(name, held):
                return
        with self._lock:
            held.renewed = self._clock()
            held.lease_s = _lease(answer, held.lease_s)
            if held.state != "running":
                log.info(
                    "The hub's agent for %s has its slot again, after %.0f s.",
                    name,
                    self._clock() - held.away_since,
                )
            held.state, held.why = "running", None

    def _reach_again(self, name: str, held: _Held, agent: Any) -> None:
        """Where the agent reaches its instrument now, in what it is started
        again with: a tunnel opened by a new Hub may have another port."""
        try:
            url = self._hub.reach(self._hub.instrument(name))
        except (GatewayRefused, OSError):
            return
        args = list(held.args)
        if "--url" in args[:-1] and args[args.index("--url") + 1] != url:
            args[args.index("--url") + 1] = url
            held.args = args
            managed = read_json(agent.folder / MANAGED)
            if managed:
                managed["args"] = list(args)
                write_json(agent.folder / MANAGED, managed)

    def _carry_on(self, name: str, held: _Held) -> bool:
        """Start *name*'s agent again on its session: it didn't stop when
        asked and was ended, and the session is all there in its folder."""
        try:
            self._manager.resume(
                name,
                held.session_id,
                held.args + ["--carry-on"],
                env=self._env(name),
                about=held.about,
            )
        except (AgentRunning, OSError) as error:
            self._finish(name, f"it could not carry on: {error}")
            return False
        log.warning(
            "The hub's agent for %s didn't stop when asked; it was started "
            "again on its session.",
            name,
        )
        return True

    def _refused(self, name: str, held: _Held, refusal: GatewayRefused) -> None:
        reason = refusal.error_type
        if refusal.status == 503 or reason in _LATER:
            # Not answering: the agent stays, and the gateway's own rule
            # (its grace time, then Watch) covers the instrument meanwhile.
            with self._lock:
                if held.state == "running":
                    held.away_since = self._clock()
                    log.warning(
                        "%s's gateway doesn't answer the hub's agent's renewal "
                        "(%s); trying again every %g s.",
                        name,
                        refusal,
                        RETRY_S,
                    )
                held.state = "away"
                held.why = "rejoin" if held.why == "rejoin" else str(refusal)
            return
        if reason in _AWAY and held.why != "rejoin":
            # The slot was freed while this hub was away: ask for it again as
            # the same session, on the next round. A Hub that was restarted
            # has no token to show and asks as the same paired Hub.
            if held.state == "running":
                held.away_since = self._clock()
            log.warning(
                "%s's gateway freed the slot while the hub was away (%s); "
                "asking for it again as the same session.",
                name,
                refusal,
            )
            with self._lock:
                held.state, held.why, held.tried = "away", "rejoin", float("-inf")
            return
        log.info(
            "%s's gateway took the slot from the hub's agent (%s); ending the agent.",
            name,
            refusal,
        )
        self._finish(name, str(refusal), release=False)

    # -- the background keeping ----------------------------------------------

    def start_keeping(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="hub-agents", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop keeping, end every agent this hub runs and give their slots
        back: an agent never runs on with nobody keeping its slot."""
        self._stop.set()
        with self._lock:
            names = list(self._held)
        for name in names:
            self._finish(name, "the hub was stopped")
        if self.servers is not None:
            self.servers.close_all()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll()
            except Exception:  # noqa: BLE001 - the keeping goes on
                log.debug("The hub's agent keeping failed.", exc_info=True)
            self._stop.wait(POLL_S)


def _lease(answer: Any, default: float = 30.0) -> float:
    lease = answer.get("lease_s") if isinstance(answer, dict) else None
    return float(lease) if isinstance(lease, (int, float)) and lease > 0 else default


def _move_old_sessions(root: Path, old: Optional[Path] = None) -> None:
    """Bring the sessions an earlier version kept apart (those with no
    instrument, in their own folder) into the one sessions folder, each
    saying that it has no instrument."""
    old = old or _OLD_DIR
    if not old.is_dir():
        return
    root.mkdir(parents=True, exist_ok=True)
    for folder in sorted(old.iterdir()):
        if not folder.is_dir() or (root / folder.name).exists():
            continue
        managed = read_json(folder / MANAGED)
        if managed:
            managed["about"] = {**(managed.get("about") or {}), "instrument": None}
            write_json(folder / MANAGED, managed)
        shutil.move(str(folder), str(root / folder.name))
    try:
        old.rmdir()
    except OSError:
        pass  # something was left there: it stays
