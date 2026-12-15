"""The agents this hub computer runs: each for an instrument, or for none.

Every agent here is one session in one folder (``~/.fibsem/hub/sessions/``),
started, kept, ended and resumed the same way. Its record says which
instrument it is for, or that it has none (``about.instrument``). Only two
things differ between the two.

**For an instrument**, the agent is the same ``fibsem-agent`` its gateway
starts beside itself, reaching the instrument's servers through its gateway:
only the computer it runs on differs. The gateway still owns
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
level was changed at the computer, Stop or End was pressed there, another agent has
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
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_for
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

from fibsem.ai.agent import playbooks, sources
from fibsem.ai.agent.manager import (
    FOLDER_ASK,
    MANAGED,
    RECORD,
    RESTART,
    RESTARTS_USED_UP,
    WORK,
    AgentRunning,
    AgentSessionManager,
    find_folder,
    folder_name,
    folders,
    read_json,
    write_json,
)
from fibsem.api.report import MAX_GOAL
from fibsem.client.transport import HOST_TOKEN_ENV, VIA_HUB_ENV
from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub import agent_settings
from fibsem.hub.agent_servers import AT as AGENT_SERVERS_AT
from fibsem.hub.agent_servers import AgentServers
from fibsem.hub.history import AGENT, HubHistory
from fibsem.hub.hub import TOKENS_DIR, Hub, Instrument, crosses_in_clear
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
# Checks what a session was given against this computer's settings as they are now.
Launch = Callable[[Optional[Dict[str, Any]]], Given]

log = logging.getLogger(__name__)

API_KEY = "ANTHROPIC_API_KEY"
# Each hub agent's session folder, apart from a gateway's on the same computer.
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
# The time between two tries while the connection is away: the first, doubled
# after each try that fails, up to the most.
RETRY_S = 3.0
RETRY_MAX_S = 60.0
POLL_S = 1.0
# How many instruments' slots are kept at once: each on a thread of its own, so
# a gateway that doesn't answer never holds another instrument's renewal.
KEEPERS = 16
# How many ended agents with no instrument the page still shows: Sessions has
# every one.
ENDED_MAX = 50
# The gateway's refusals that mean "the slot was freed while you were away":
# the same session may ask to join again. Every other refusal ends the agent.
_AWAY = ("lost_slot",)
# A gateway that is busy or not ready is asked again, as one that didn't answer.
_LATER = ("busy", "not_ready")
# Who did what the Hub does by itself, in its history.
BY_HUB = "the Hub"


def stored_key() -> Optional[str]:
    """This computer's API key as a gateway reads its own: the environment's, else
    the one in this computer's key store. Read at each start, never kept."""
    return os.environ.get(API_KEY) or stored_secret(API_KEY)


def default_budget_usd() -> Optional[float]:
    """What the `PLAYBOOK` lets one run spend when a start names no budget."""
    checkout = sources.find_root(None, playbooks.DEFAULT)
    if checkout is None:
        return None
    return playbooks.load(PLAYBOOK, checkout).session.max_budget_usd


def instrument_of(managed: Dict[str, Any]) -> Optional[str]:
    """The instrument a session on this hub computer is for, from its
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
    # How long until the next try while away.
    retry_s: float = RETRY_S
    # The agent stopped for good while its gateway couldn't be reached: it
    # carries its session on once the slot is back.
    wakes: bool = False
    # The Hub's own read found the gateway not answering while away: the
    # first read that finds it answering again asks for the slot at once.
    unheard: bool = False
    # A folder added while it runs: what it is started again with, and who
    # added it, once it ends waiting on a person (`add_folder`).
    restart: Optional[Tuple[Given, str, str]] = None


class HubAgents:
    """Start, keep and end the agents this computer runs, for an instrument or
    for none.

    *api_key* gives the key the agents use, None when there is none. `poll`
    does the keeping; `start_keeping` runs it in the background. *auth* is
    the Hub's own and *url* gives the Hub's address: an agent with no
    instrument reaches its Agent Server there, and none starts without them.
    *launch* checks again what a session was given, as for `resume`, when a
    person's message starts an agent that ended idle.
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
        launch: Optional[Launch] = None,
    ) -> None:
        self._hub = hub
        # Checks what a session was given when a message starts it again.
        self._launch = launch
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
        # The instruments whose slot is being asked for by a start: none is
        # started twice, and no lock is held while its gateway answers.
        self._starting: set = set()
        # Each instrument whose keeping is under way, so a slow gateway is
        # asked by one thread at a time.
        self._keeping: Dict[str, Future] = {}
        self._keepers = ThreadPoolExecutor(KEEPERS, thread_name_prefix="hub-agent")
        # What keeping last failed with, by agent: said once per change.
        self._failing: Dict[str, str] = {}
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
        """Where this hub computer keeps its agents' session folders."""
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
        """Take back the instruments' agents an earlier run of the Hub left
        running (it crashed or was restarted; one stopped on purpose ended
        them): each slot is renewed from the next round on. Its token went
        with that Hub, so where the gateway freed the slot meanwhile this Hub
        asks for it again as the same paired Hub. An agent with no
        instrument is not carried on: it is ended."""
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
                BY_HUB,
            )
        # One with no instrument: nothing waits on it, and nobody asked for
        # it again, so it is not carried on. It is ended (stopped, where its
        # process outlived that Hub), and Resume in Sessions carries it on.
        for folder in folders(self._root):
            managed = read_json(folder / MANAGED)
            session_id = managed.get("microscope")
            if not session_id or instrument_of(managed) is not None:
                continue
            agent = self._manager.agent(session_id)
            if agent is None or agent.state == "ended" or agent.folder != folder:
                continue
            self._manager.end(session_id, "the Hub was restarted")
            log.info(
                "The Hub ended an agent with no instrument (session %s) left "
                "from before it restarted.",
                session_id,
            )
            self._note(
                None,
                "Ended an agent with no instrument left from before the Hub restarted",
                BY_HUB,
            )

    # -- what the page shows -------------------------------------------------

    def state(self) -> Dict[str, Any]:
        """``{limit, agents}``: the agents running on this computer, newest first,
        then what ended while this Hub ran (the last agent of each
        instrument, and each agent with no instrument); and how many with
        no instrument may run at once. Each row says its ``instrument``, None
        for none, whether the Hub serves its Agent page itself (``page``),
        and whether it has stopped until a person answers (``waits``)."""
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
                        **self._folder_state(held),
                    }
                )
        for row in rows:
            row["page"] = row.get("instrument") is None
            # An agent with no instrument that asked a person and stopped.
            row["waits"] = bool(
                row["page"]
                and row["state"] == "running"
                and self.servers is not None
                and self.servers.waits(row["session_id"])
            )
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
        if not plain:
            env[VIA_HUB_ENV] = "1"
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
        """Start an agent on this computer, for the instrument *name* or with None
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
        slot: Optional[Tuple[str, Any]] = None
        if name is not None:
            slot = self._take(
                name, session_id, playbook, goal, level, budget_usd, replace
            )
        with self._lock:
            # Held from the asking until the agent is kept, with no gap.
            self._starting.discard(name)
            if name is None:
                key, playbook, lease = session_id, PLAYBOOK, 0.0
                token = self._open_plain(session_id)
                reach = ["--host", self._address(session_id)]
            else:
                key = name
                token, answer = cast(Tuple[str, Any], slot)
                if self._stop.is_set():
                    self._release(name, session_id)
                    raise GatewayRefused(
                        409, "agent_not_started", "The Hub is being stopped."
                    )
                lease = _lease(answer)
                # _may_run answered the instrument, name not being None.
                reach = ["--url", self._hub.reach(cast(Instrument, instrument))]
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
            self._failing.pop(key, None)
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
                    cast(AgentServers, self.servers).close(session_id)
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
        self._note(name, f"{did} on this hub computer {what}", who)
        return self._row(session_id)

    def _may_run(self, name: str):
        """*name*'s instrument, when an agent for it may run on this computer."""
        instrument = self._hub.instrument(name)
        if crosses_in_clear(instrument):
            raise GatewayRefused(
                409,
                "plain_http",
                f"{name} is reached by plain http, which would send the agent's "
                "token unprotected. Add it by its SSH address (user@host) to "
                "run an agent on this computer.",
            )
        self._needs_key()
        return instrument

    def _needs_key(self) -> None:
        if not self._api_key():
            raise GatewayRefused(
                409,
                "no_api_key",
                "No API key on this hub computer: set it in the Hub's Settings, or "
                f"run fibsem-cli key set {API_KEY} here.",
            )

    def _may_run_plain(self) -> None:
        """Whether one more agent with no instrument may run on this computer."""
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
                f"computer, and the limit is {most}: end one first, or raise the "
                "limit in the Hub's Settings.",
            )

    def _open_plain(self, session_id: str) -> str:
        """The token of the Agent Server opened for a session with no
        instrument, when one more may run here."""
        if session_id in self._held:
            raise GatewayRefused(
                409, "agent_running", "That session's agent already runs."
            )
        self._may_run_plain()
        folder = find_folder(session_id, self._root) or (
            self._root / folder_name(session_id, time.time())
        )
        return cast(AgentServers, self.servers).open(session_id, folder)

    def _free(self, name: str) -> None:
        if name in self._starting:
            raise GatewayRefused(
                409,
                "agent_running",
                f"An agent for {name} is being started on this computer.",
            )
        if name in self._held:
            raise GatewayRefused(
                409,
                "agent_running",
                f"An agent for {name} already runs on this computer: end it first.",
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
        gateway's answer. No lock is held while it answers; *name* is marked
        as starting meanwhile, and stays so for the caller when the slot was
        given."""
        with self._lock:
            self._free(name)
            self._starting.add(name)
        try:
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
        except BaseException:
            with self._lock:
                self._starting.discard(name)
            raise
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
        """Carry on a session that ended on this hub computer, in its own folder,
        for the instrument it ran for or for none. An instrument's gateway
        is asked for the slot as for a start (its checks, a fresh token, the
        level). What it was given beyond its folder is checked again by
        *launch*, as this computer's settings are now. Raises `GatewayRefused`."""
        session_id = str(session_id or "")
        folder = self._manager.folder(session_id) if session_id else None
        managed = read_json(folder / MANAGED) if folder else {}
        record = read_json(folder / RECORD) if folder else {}
        if not record.get("session_id"):
            raise GatewayRefused(
                404, "no_session", f"No session {session_id} on this hub computer."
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
            raise GatewayRefused(
                409, "no_agent", "No such agent runs on this hub computer."
            )
        self._finish(key, f"ended by {who}", who=who)
        return self._row(session_id)

    def _finish(
        self,
        name: str,
        why: str,
        release: bool = True,
        who: str = BY_HUB,
        idle: bool = False,
    ) -> None:
        """Stop the agent kept by *name* and forget its token. An
        instrument's slot is given back (with *release*: never while the
        gateway said the slot is not ours); with no instrument its Agent
        Server is let go, and opens again from its folder when its page is
        read. *idle*: it ended waiting on a person, and their next message
        starts it again (`_wake_written`)."""
        self._manager.end(name, why)
        with self._lock:
            held = self._held.pop(name, None)
            self._failing.pop(name, None)
            if held is None:
                return
            self._ended[name] = {
                **held.about,
                "instrument": held.instrument,
                "session_id": held.session_id,
                "state": "ended",
                "why": why,
                # False when no person asked for the end: a refused rejoin,
                # a spent budget, a crash.
                "asked": who != BY_HUB,
                "ended": timestamps.now().isoformat(),
                **({"idle": True} if idle else {}),
            }
            plain = [key for key, row in self._ended.items() if not row["instrument"]]
            for key in plain[: max(0, len(plain) - ENDED_MAX)]:
                del self._ended[key]
        if held.instrument is None:
            if self.servers is not None:
                self.servers.close(held.session_id)
            log.info(
                "The hub's agent with no instrument (%s) ended: %s",
                held.session_id,
                why,
            )
            self._note(
                None,
                f"An agent with no instrument on this hub computer ended: {why}",
                who,
            )
            return
        if release:
            self._release(name, held.session_id)
        log.info("The hub's agent for %s ended: %s", name, why)
        self._note(name, f"The agent on this hub computer ended: {why}", who)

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

    def poll(self, wait: bool = True) -> None:
        """Renew each slot that is due, join again where the connection came
        back, end the agents whose slot the gateway took away, and notice
        the agents that ended by themselves. Each instrument is kept on a
        thread of its own, one round of it at a time; with *wait* off this
        returns without waiting for their gateways."""
        with self._lock:
            held = dict(self._held)
        self._manager.poll()
        self._wake_written()
        asked: List[Future] = []
        for key, one in held.items():
            if one.instrument is None:
                self._kept(key, self._notice_ended)
                continue
            with self._lock:
                before = self._keeping.get(key)
                if self._stop.is_set():
                    continue
                if before is None or before.done():
                    before = self._keepers.submit(self._kept, key, self._keep)
                    self._keeping[key] = before
            asked.append(before)
        with self._lock:
            for key in [key for key in self._keeping if key not in held]:
                if self._keeping[key].done():
                    del self._keeping[key]
        if wait:
            wait_for(asked)

    def _kept(self, key: str, keep: Callable[[str], None]) -> None:
        """Run one round of *keep* for the agent *key*. A failure never
        costs the other agents; it is logged when it starts, when it changes
        and when it is over, not every round."""
        try:
            keep(key)
        except Exception as error:  # noqa: BLE001 - one agent never costs the others
            said = f"{type(error).__name__}: {error}"
            with self._lock:
                new = self._failing.get(key) != said
                self._failing[key] = said
            if new:
                log.warning(
                    "Keeping %s's agent fails (%s); trying again every round.",
                    key,
                    said,
                    exc_info=True,
                )
            return
        with self._lock:
            over = self._failing.pop(key, None)
        if over is not None:
            log.info("Keeping %s's agent works again.", key)

    def _notice_ended(self, key: str) -> None:
        agent = self._manager.agent(key)
        if agent is None or agent.state == "ended":
            why = (agent.ended if agent is not None else None) or "it ended"
            folder = self._plain_folder(key)
            with self._lock:
                held = self._held.get(key)
                restart = held.restart if held is not None else None
            if restart is not None and _ended_for(folder, "restart"):
                self._restart(key, restart)
                return
            self._finish(key, why, idle=_ended_for(folder, "idle"))

    # -- a folder added while it runs -------------------------------------------

    def _folder_state(self, held: _Held) -> Dict[str, Any]:
        """For a running agent with no instrument: the folder it asked a
        person for, if any, and whether it waits to start again with one."""
        if held.instrument is not None:
            return {}
        folder = self._plain_folder(held.session_id)
        asked = read_json(folder / FOLDER_ASK) if folder is not None else {}
        return {
            **({"asks_folder": asked} if asked.get("path") else {}),
            **({"adding_folder": held.restart[2]} if held.restart else {}),
        }

    def _running_plain(self, session_id: str) -> Tuple[str, _Held]:
        key = self._key(session_id)
        with self._lock:
            held = self._held.get(key) if key is not None else None
        if key is None or held is None or held.instrument is not None:
            raise GatewayRefused(
                409,
                "no_agent",
                "A folder is added only to a running agent with no instrument "
                "on this hub computer.",
            )
        return key, held

    def add_folder(self, session_id: str, folder: str, who: str) -> Dict[str, Any]:
        """Give the running agent of session *session_id* (with no instrument)
        the data folder *folder* too: checked as at a start, then it ends as
        soon as only a person can wake it and is started again with it, the
        conversation carried on. Raises `GatewayRefused`."""
        key, held = self._running_plain(session_id)
        if self._launch is None:
            raise GatewayRefused(
                409, "not_available", "This Hub can't give a running agent more."
            )
        had = dict(held.about.get("settings") or {})
        before = agent_settings.asked_folders(had)
        if any(agent_settings.same_folder(folder, one) for one in before):
            raise GatewayRefused(409, "already_given", f"It has {folder} already.")
        given = self._launch({**had, "folder": None, "folders": [*before, folder]})
        added = given[1]["folders"][-1]["path"]
        with self._lock:
            if held.restart is not None:
                raise GatewayRefused(
                    409,
                    "busy",
                    f"{held.restart[2]} is being added: it starts again with it "
                    "once it waits on a person.",
                )
            held.restart = (given, who, added)
        plain = self._plain_folder(session_id)
        if plain is not None:
            (plain / RESTART).touch()
        log.info("Adding %s to session %s, for %s", added, session_id, who)
        self._note(None, f"Added a folder to an agent with no instrument: {added}", who)
        return self._row(session_id)

    def refuse_folder(self, session_id: str, who: str) -> Dict[str, Any]:
        """Turn down the folder the agent of session *session_id* asked for:
        the ask goes, and the agent is told."""
        self._running_plain(session_id)
        plain = self._plain_folder(session_id)
        asked = read_json(plain / FOLDER_ASK) if plain is not None else {}
        if plain is None or not asked.get("path"):
            raise GatewayRefused(409, "no_ask", "It asked for no folder.")
        (plain / FOLDER_ASK).unlink(missing_ok=True)
        if self.servers is not None:
            self.servers.tell(
                session_id, f"(The Hub) {who} did not give you {asked['path']}."
            )
        return self._row(session_id)

    def _restart(self, key: str, restart: Tuple[Given, str, str]) -> None:
        """The agent *key* ended to be given a folder: start it again with it,
        and tell it. A refusal ends it, saying why."""
        given, who, added = restart
        with self._lock:
            held = self._held.get(key)
            budget = held.about.get("budget_usd") if held is not None else None
        session_id = held.session_id if held is not None else key
        self._finish(key, f"restarted to be given {added}", who=who)
        plain = self._plain_folder(session_id)
        if plain is not None:
            (plain / FOLDER_ASK).unlink(missing_ok=True)
            (plain / RESTART).unlink(missing_ok=True)
        try:
            self.resume(session_id, "", who, budget, launch=lambda asked: given)
        except GatewayRefused as refusal:
            log.warning("Session %s didn't start again: %s", session_id, refusal)
            with self._lock:
                row = self._ended.get(session_id)
                if row is not None:
                    row["why"] = f"it didn't start again with {added}: {refusal}"
            return
        write = next(
            (f["write"] for f in given[1].get("folders", []) if f["path"] == added),
            False,
        )
        if self.servers is not None:
            self.servers.tell(
                session_id,
                f"(The Hub) You were started again with {added}: you can "
                f"{'read and write' if write else 'read'} it now.",
            )

    def _wake_written(self) -> None:
        """Start again each agent with no instrument that ended idle and
        that a person has written to on its page since: the message, on its
        record after the session's last cursor, is its first wake."""
        if self.servers is None:
            return
        for session_id in self.servers.written():
            with self._lock:
                if session_id in self._held:
                    continue
            folder = self._plain_folder(session_id)
            if not _ended_for(folder, "idle"):
                continue
            about = read_json(cast(Path, folder) / MANAGED).get("about") or {}
            try:
                self.resume(
                    session_id, "", BY_HUB, about.get("budget_usd"), launch=self._launch
                )
            except GatewayRefused as refusal:
                log.warning(
                    "A message didn't start the agent of session %s again: %s",
                    session_id,
                    refusal,
                )
                self._note(
                    None,
                    f"A message didn't start an agent with no instrument again: {refusal}",
                    BY_HUB,
                    ok=False,
                )
                with self._lock:
                    row = self._ended.get(session_id)
                    if row is not None:
                        row["why"] = f"a message didn't start it again: {refusal}"

    def _keep(self, name: str) -> None:
        with self._lock:
            held = self._held.get(name)
        if held is None:
            return
        agent = self._manager.agent(name)
        if agent is None or (
            agent.state == "ended" and not self._wakes_later(name, held, agent)
        ):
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
        due = held.lease_s / 3 if held.state == "running" else held.retry_s
        if held.state != "running" and self._answers_again(name, held):
            due = 0.0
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
            elif not self._carry_on(name, held, woken=held.wakes):
                return
            held.wakes = False
        with self._lock:
            held.renewed = self._clock()
            held.lease_s = _lease(answer, held.lease_s)
            if held.state != "running":
                log.info(
                    "The hub's agent for %s has its slot again, after %.0f s.",
                    name,
                    self._clock() - held.away_since,
                )
            held.state, held.why, held.retry_s = "running", None, RETRY_S
        if held.wakes:
            held.wakes = False
            self._carry_on(name, held, woken=True)

    def _answers_again(self, name: str, held: _Held) -> bool:
        """Whether *name*'s gateway, which the Hub's own read found not
        answering while the slot was away, answers again: the slot is asked
        for at once, not after the rest of a long wait."""
        answers = self._hub.answers(name)
        if answers is False:
            held.unheard = True
            return False
        if not answers or not held.unheard:
            return False
        held.unheard = False
        log.info("%s's gateway answers again; asking for the slot now.", name)
        return True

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

    def _wakes_later(self, name: str, held: _Held, agent: Any) -> bool:
        """Whether *name*'s agent, which ended, carries its session on once
        its slot is back: it ended only because the link stayed down past
        its restarts, while this hub couldn't reach its gateway either."""
        if held.wakes:
            return True
        if held.state != "away" or agent.ended != RESTARTS_USED_UP:
            return False
        held.wakes = True
        log.warning(
            "The hub's agent for %s stopped while its gateway couldn't be "
            "reached; it carries its session on once the slot is back.",
            name,
        )
        self._note(
            name,
            "The agent on this hub computer stopped while the link was down; "
            "it carries on once the link is back",
            BY_HUB,
        )
        return True

    def _carry_on(self, name: str, held: _Held, woken: bool = False) -> bool:
        """Start *name*'s agent again on its session, which is all there in
        its folder: it didn't stop when asked and was ended, or (*woken*) it
        stopped while the link was down."""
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
        if woken:
            log.warning(
                "The hub's agent for %s carries its session on: the link is "
                "back after %.0f s.",
                name,
                self._clock() - held.away_since,
            )
        else:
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
                    held.retry_s = RETRY_S
                    log.warning(
                        "%s's gateway doesn't answer the hub's agent's renewal "
                        "(%s); trying again after %g s, then less often, up "
                        "to every %g s.",
                        name,
                        refusal,
                        RETRY_S,
                        RETRY_MAX_S,
                    )
                else:
                    held.retry_s = min(held.retry_s * 2, RETRY_MAX_S)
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
            self._finish(name, "the Hub was stopped")
        if self.servers is not None:
            self.servers.close_all()
        self._keepers.shutdown(wait=False)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._kept("every", lambda _: self.poll(wait=False))
            self._stop.wait(POLL_S)


def _ended_for(folder: Optional[Path], why: str) -> bool:
    """Whether the session in *folder* last ended for *why*: ``idle``,
    waiting on a person, or ``restart``, as asked."""
    runs = read_json(folder / RECORD).get("runs") if folder is not None else None
    return bool(runs) and bool(runs[-1].get(why)) and "ended" in runs[-1]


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
