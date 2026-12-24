"""The Hub's own Slack messages: only what no instrument can say about itself.

Each instrument's App Server and gateway send their own (`fibsem.alerts`).
The Hub adds, each off until ticked in its settings:

- an instrument's gateway the Hub can't reach, once it is lost
  (`fibsem.liveness`), and again when it answers;
- an agent started here that lost its instrument or ended, when no person
  asked for the end;
- an agent with no instrument that waits on a person for longer than the
  wait, as an instrument's run waiting for an answer does.

An agent with no instrument has no App Server, so its ``notify_operator`` is
sent here (`notify`), with the same limits as an instrument's.

Each session gets one top message in the channel, its card, posted with its
first message; everything about it after goes as a reply in that message's
thread. The agent's notifications and failures are also shown in the
channel. Each post says who it is from, from the session's record, never
from the agent's own words.

The settings are kept with the Hub's others in its file (``hub.yaml``, under
``slack``) and changed only at the hub computer. The bot token is this
computer's ``FIBSEM_SLACK_TOKEN``, from its environment or key store, read
when the Hub starts: never in the file, never shown.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from fibsem import liveness
from fibsem.alerts.rules import AGENT, Alert
from fibsem.alerts.service import (
    TOKEN_ENV,
    NotifyLimit,
    check_text,
    slack_token,
)
from fibsem.alerts.slack import SlackChannel, SlackError
from fibsem.api.responses import Notified
from fibsem.gateway.gateway import GatewayRefused
from fibsem.util.files import write_atomic

__all__ = ["EVENTS", "SETTINGS", "HubSlack", "HubSlackSettings"]

log = logging.getLogger(__name__)

# What the Hub's file calls its Slack settings.
SETTINGS = "slack"
GATEWAY_LOST = "gateway_lost"
AGENT_ENDED = "agent_ended"
AGENT_WAITING = "agent_waiting"
EVENTS = {
    GATEWAY_LOST: "An instrument's gateway stopped answering",
    AGENT_ENDED: "An agent started here lost its instrument or ended",
    AGENT_WAITING: "An agent with no instrument is waiting on you",
}
# Each session's thread, kept beside the sessions so a Hub that was started
# again carries on in the same thread.
THREADS_FILE = "slack-threads.json"
THREADS_MAX = 200
GOAL_SHOWN = 300
TICK_S = 5.0


@dataclass
class HubSlackSettings:
    enabled: bool = False
    # As typed (``#lab-agents``), and the ID Slack answered for it.
    channel: str = ""
    channel_id: str = ""
    # An agent with no instrument may notify (its notify_operator).
    agent: bool = True
    # The Hub's events that post, by name (`EVENTS`); none by default.
    events: List[str] = field(default_factory=list)
    # How long an agent with no instrument waits on a person before anyone
    # is told.
    wait_minutes: float = 5.0
    # The Hub's page as the reader reaches it, for the Open button; empty is
    # this computer's own address.
    link: str = ""

    @classmethod
    def read(cls, saved: Any) -> "HubSlackSettings":
        """From the Hub's file; the defaults (nothing sent) for anything that
        doesn't read."""
        found = cls()
        if not isinstance(saved, dict):
            return found
        for key in ("enabled", "agent"):
            if isinstance(saved.get(key), bool):
                setattr(found, key, saved[key])
        for key in ("channel", "channel_id", "link"):
            if isinstance(saved.get(key), str):
                setattr(found, key, saved[key].strip())
        wait = saved.get("wait_minutes")
        if isinstance(wait, (int, float)) and not isinstance(wait, bool):
            found.wait_minutes = max(0.0, float(wait))
        events = saved.get("events")
        if isinstance(events, list):
            found.events = [e for e in EVENTS if e in events]
        return found

    def channel_name(self) -> str:
        return (self.channel_id or self.channel).strip()


def checked(changed: Dict[str, Any]) -> Dict[str, Any]:
    """The settings a page may change, checked. Raises `GatewayRefused`."""
    allowed = {
        "enabled": bool,
        "channel": str,
        "agent": bool,
        "events": list,
        "wait_minutes": (int, float),
        "link": str,
    }
    out: Dict[str, Any] = {}
    for key, value in changed.items():
        kind = allowed.get(key)
        if kind is None:
            raise GatewayRefused(422, "unknown_setting", f"No Slack setting {key}.")
        if not isinstance(value, kind) or (kind is not bool and value is True):
            raise GatewayRefused(422, "wrong_type", f"{key} has the wrong type.")
        if key == "events":
            unknown = [e for e in value if not isinstance(e, str) or e not in EVENTS]
            if unknown:
                raise GatewayRefused(
                    422,
                    "unknown_event",
                    f"No Hub event {', '.join(map(str, unknown))}.",
                )
            value = [e for e in EVENTS if e in value]
        if key == "wait_minutes" and isinstance(value, (int, float)) and value < 0:
            raise GatewayRefused(422, "wrong_type", "The wait is never negative.")
        out[key] = value.strip() if isinstance(value, str) else value
    if "channel" in out:
        # Answered again by the next test.
        out["channel_id"] = ""
    return out


@dataclass
class _Lost:
    since: float
    said: bool = False


class HubSlack:
    """The Hub's posts. *hub* holds the settings; *root* is where the
    sessions' folders are (the threads are kept there); *title(session_id)*
    names a session as a person named it, else None; *link()* is the Hub's
    own page, for the Open button when the settings name no other."""

    def __init__(
        self,
        hub: Any,
        root: Path,
        token: Optional[str] = None,
        channel: Callable[..., Any] = SlackChannel,
        title: Callable[[str], Optional[str]] = lambda session_id: None,
        link: Callable[[], str] = lambda: "",
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], float] = time.time,
    ) -> None:
        self._hub = hub
        self._threads_file = Path(root) / THREADS_FILE
        self._token = slack_token() if token is None else token
        self._make_channel = channel
        self._title = title
        self._link = link
        self._clock = clock
        self._now = now
        self._lock = threading.Lock()
        self._limits: Dict[str, NotifyLimit] = {}
        self._lost: Dict[str, _Lost] = {}
        # Each session waiting on a person: since when, and whether it was said.
        self._waiting: Dict[str, _Lost] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        # Told each event in words, and the session it is about, whether or
        # not Slack is set up (`fibsem.hub.persistent.PersistentAgents.heard`).
        self.heard: Optional[Callable[[str, Optional[str]], None]] = None

    # --- settings ----------------------------------------------------------------

    def settings(self) -> HubSlackSettings:
        return HubSlackSettings.read(self._hub.settings().get(SETTINGS))

    def save(self, **changed: Any) -> HubSlackSettings:
        merged = {**asdict(self.settings()), **checked(changed)}
        self._hub.set_settings(**{SETTINGS: merged})
        return self.settings()

    def view(self) -> Dict[str, Any]:
        """The settings as the page shows them, with the token's state (never
        the token) and the events' labels."""
        return {
            "settings": asdict(self.settings()),
            "token_set": bool(self._token),
            "token_name": TOKEN_ENV,
            "events": [{"name": k, "label": v} for k, v in EVENTS.items()],
        }

    def test(self) -> str:
        """Post a test to the channel the settings name, whether or not
        they are on, and keep the ID Slack answered. Raises `GatewayRefused`
        with why it didn't go."""
        settings = self.settings()
        if not self._token:
            raise GatewayRefused(
                409,
                "no_token",
                f"No Slack token: run fibsem-cli key set {TOKEN_ENV} on the hub "
                "computer, then start the Hub again.",
            )
        name = settings.channel_name()
        if not name:
            raise GatewayRefused(409, "no_channel", "No Slack channel: name one first.")
        alert = Alert(
            "test",
            "test",
            "Test from the Hub",
            ["The Hub's messages come here."],
            sender="fibsemOS: Hub",
            page="hub",
        )
        try:
            channel, _ = self._post(settings, alert)
        except SlackError as e:
            raise GatewayRefused(
                409, "slack_refused", f"Slack said {e.error}."
            ) from None
        except httpx.HTTPError:
            raise GatewayRefused(
                503, "slack_unreachable", "Slack couldn't be reached."
            ) from None
        self._hub.set_settings(
            **{SETTINGS: {**asdict(settings), "channel_id": channel}}
        )
        return channel

    # --- posting -----------------------------------------------------------------

    def _post(
        self,
        settings: HubSlackSettings,
        alert: Alert,
        thread: str = "",
        broadcast: bool = False,
    ) -> Tuple[str, str]:
        poster = self._make_channel(
            self._token, settings.channel_name(), settings.link or self._link()
        )
        try:
            return poster.post(alert, thread=thread, broadcast=broadcast)
        finally:
            poster.close()

    def _ready(self, settings: HubSlackSettings) -> bool:
        return bool(settings.enabled and self._token and settings.channel_name())

    def _threads(self) -> Dict[str, Dict[str, str]]:
        try:
            found = json.loads(self._threads_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return found if isinstance(found, dict) else {}

    def _keep_thread(self, session_id: str, named: str, channel: str, ts: str) -> None:
        threads = self._threads()
        threads.pop(session_id, None)
        threads[session_id] = {"named": named, "channel": channel, "ts": ts}
        kept = dict(list(threads.items())[-THREADS_MAX:])
        try:
            self._threads_file.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(self._threads_file, json.dumps(kept))
        except OSError:
            log.warning("The Hub couldn't keep its Slack threads.", exc_info=True)

    def sender(self, session_id: str, about: Dict[str, Any]) -> str:
        """``Agent: Hydra-2 · autolamella lead`` for an instrument's agent,
        ``Agent: Hub · <title>`` for one with none."""
        instrument = about.get("instrument")
        if instrument:
            playbook = (
                str(about.get("playbook") or "").replace("-", " ").replace("_", " ")
            )
            return " · ".join(x for x in (f"Agent: {instrument}", playbook) if x)
        title = self._title(session_id) or _first_line(about.get("goal")) or session_id
        return f"Agent: Hub · {title}"

    def _page(self, session_id: str, about: Dict[str, Any]) -> str:
        instrument = about.get("instrument")
        if instrument:
            return f"hub/agent/{instrument}"
        return f"hub/session/{session_id}"

    def _card(self, session_id: str, about: Dict[str, Any]) -> Alert:
        goal = str(about.get("goal") or "").strip()
        lines = [f"Started by {about.get('who') or 'someone'}"]
        if goal:
            lines.append(
                goal if len(goal) <= GOAL_SHOWN else goal[: GOAL_SHOWN - 1] + "…"
            )
        return Alert(
            f"card|{session_id}",
            "session",
            "An agent session",
            lines,
            page=self._page(session_id, about),
            sender=self.sender(session_id, about),
        )

    def _in_thread(
        self,
        settings: HubSlackSettings,
        session_id: str,
        about: Dict[str, Any],
        alert: Alert,
        broadcast: bool,
    ) -> str:
        """Post *alert* in the session's thread, its card first when it has
        none in this channel yet: the channel's ID."""
        channel_name = settings.channel_name()
        kept = self._threads().get(session_id) or {}
        ts = kept.get("ts", "")
        # A thread in the channel the settings name now: by its name as
        # typed, or by the ID Slack answered.
        here = channel_name in (kept.get("named"), kept.get("channel"))
        if not ts or not here:
            channel, ts = self._post(settings, self._card(session_id, about))
            self._keep_thread(session_id, channel_name, channel, ts)
        alert.page = alert.page or self._page(session_id, about)
        channel, _ = self._post(settings, alert, thread=ts, broadcast=broadcast)
        return channel

    # --- an agent with no instrument notifies ------------------------------------

    def notify(self, session_id: str, text: str, about: Dict[str, Any]) -> Notified:
        """The notify_operator of an agent with no instrument: where it went,
        or why it didn't. Raises ``ValueError`` for an empty or too long text."""
        text = check_text(text)
        settings = self.settings()
        why = _not_set_up(settings, self._token)
        if why:
            return Notified(False, why=why)
        with self._lock:
            limit = self._limits.setdefault(session_id, NotifyLimit(self._now))
            refused = limit.refusal(text)
            if refused:
                return Notified(False, why=refused)
            alert = Alert(
                f"notify|{session_id}",
                AGENT,
                "From the agent",
                [text],
                page=self._page(session_id, about),
                sender=self.sender(session_id, about),
            )
            try:
                self._in_thread(settings, session_id, about, alert, broadcast=True)
            except SlackError as e:
                log.warning("Hub Slack: Slack refused a notification: %s", e.error)
                return Notified(False, why=f"Slack refused it ({e.error})")
            except httpx.HTTPError as e:
                log.warning("Hub Slack: couldn't reach Slack: %s", type(e).__name__)
                return Notified(False, why="Slack couldn't be reached")
            limit.sent(text)
        return Notified(True, to=settings.channel or settings.channel_id)

    # --- events ------------------------------------------------------------------

    def _event(
        self,
        event: str,
        alert: Alert,
        session: Optional[Tuple[str, Dict[str, Any]]] = None,
        broadcast: bool = False,
    ) -> bool:
        """Post *alert* when *event* is ticked and Slack is set up: in the
        session's thread for a session, else in the channel. `heard` is told
        first, Slack or not. Never raises."""
        if self.heard is not None:
            try:
                self.heard(
                    " ".join([alert.headline + ".", *alert.lines[:1]]),
                    session[0] if session else None,
                )
            except Exception as e:  # noqa: BLE001 - say why, never stop
                log.warning("Hub events: couldn't pass on %r: %s", alert.headline, e)
        settings = self.settings()
        if not self._ready(settings) or event not in settings.events:
            return False
        try:
            with self._lock:
                if session is None:
                    self._post(settings, alert)
                else:
                    self._in_thread(settings, *session, alert, broadcast=broadcast)
            return True
        except Exception as e:  # noqa: BLE001 - say why, never the token
            log.warning(
                "Hub Slack: couldn't send %r: %s",
                alert.headline,
                f"{type(e).__name__}: {e}",
            )
            return False

    def ended(self, row: Dict[str, Any], lost_slot: bool) -> None:
        """An agent started here ended (`fibsem.hub.agents.HubAgents`): said
        when no person asked for it, and it is a failure, so also shown in
        the channel."""
        if row.get("asked"):
            return
        session_id = str(row.get("session_id") or "")
        instrument = row.get("instrument")
        if lost_slot and instrument:
            headline = f"The agent lost {instrument}"
        else:
            headline = "The agent's session ended"
        alert = Alert(
            f"ended|{session_id}",
            AGENT_ENDED,
            headline,
            [str(row.get("why") or "It ended."), f"Session {session_id}"],
            sender=self.sender(session_id, row),
        )
        self._event(AGENT_ENDED, alert, (session_id, row), broadcast=True)

    def ended_later(self, row: Dict[str, Any], lost_slot: bool) -> None:
        """`ended` on a thread of its own: an agent's end never waits on
        Slack."""
        threading.Thread(
            target=self.ended,
            args=(row, lost_slot),
            name="hub-slack-ended",
            daemon=True,
        ).start()

    def tick(self, state: Any, waiting: Dict[str, Dict[str, Any]]) -> None:
        """One pass: each instrument's gateway as the Hub last read it
        (`fibsem.hub.hub.HubState`), and the agents with no instrument that
        wait on a person now, by session, with their record's ``about``."""
        now = self._clock()
        lost_s = liveness.lost_s()
        names = set()
        for one in getattr(state, "instruments", []) or []:
            names.add(one.name)
            gone = one.paired and one.reachable is False
            held = self._lost.get(one.name)
            if gone and held is None:
                self._lost[one.name] = _Lost(now)
            elif (
                gone
                and held is not None
                and not held.said
                and now - held.since >= lost_s
            ):
                held.said = True
                self._event(
                    GATEWAY_LOST,
                    Alert(
                        f"lost|{one.name}",
                        GATEWAY_LOST,
                        f"{one.name}'s gateway isn't answering",
                        [
                            f"{liveness.lost_words(lost_s).capitalize()}.",
                            *([one.why] if one.why else []),
                        ],
                        page="hub",
                        sender=f"fibsemOS: Hub · {one.name}",
                    ),
                )
            elif not gone and held is not None:
                del self._lost[one.name]
                if held.said and one.reachable:
                    self._event(
                        GATEWAY_LOST,
                        Alert(
                            f"back|{one.name}",
                            GATEWAY_LOST,
                            f"{one.name}'s gateway answers again",
                            [],
                            page="hub",
                            sender=f"fibsemOS: Hub · {one.name}",
                        ),
                    )
        for gone in [name for name in self._lost if name not in names]:
            del self._lost[gone]
        wait_s = self.settings().wait_minutes * 60
        for session_id, about in waiting.items():
            held = self._waiting.setdefault(session_id, _Lost(now))
            if not held.said and now - held.since >= wait_s:
                held.said = True
                self._event(
                    AGENT_WAITING,
                    Alert(
                        f"waiting|{session_id}",
                        AGENT_WAITING,
                        "The agent is waiting on you",
                        ["It stopped until someone answers on its Agent page."],
                        sender=self.sender(session_id, about),
                    ),
                    (session_id, about),
                )
        for done in [s for s in self._waiting if s not in waiting]:
            del self._waiting[done]

    # --- running -----------------------------------------------------------------

    def start(self, read: Callable[[], Tuple[Any, Dict[str, Dict[str, Any]]]]) -> None:
        """Pass every `TICK_S` over what *read* answers: the Hub's state and
        the agents waiting on a person."""
        if self._thread is not None:
            return

        def run() -> None:
            while not self._stop.wait(TICK_S):
                try:
                    self.tick(*read())
                except Exception:  # noqa: BLE001 - one bad pass never ends the next
                    log.warning("Hub Slack: a pass failed", exc_info=True)

        self._thread = threading.Thread(target=run, name="hub-slack", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None


def _first_line(text: Any) -> str:
    line = str(text or "").strip().splitlines()[0] if str(text or "").strip() else ""
    return line if len(line) <= 60 else line[:59] + "…"


def _not_set_up(settings: HubSlackSettings, token: str) -> str:
    """Why an agent's notification can't go from the Hub; "" when it can."""
    if not settings.enabled:
        return "Slack messages are off on the Hub"
    if not settings.agent:
        return "notifications from agents with no instrument are turned off on the Hub"
    if not token:
        return f"no Slack token ({TOKEN_ENV}) is set on the hub computer"
    if not settings.channel_name():
        return "no Slack channel is named on the Hub"
    return ""
