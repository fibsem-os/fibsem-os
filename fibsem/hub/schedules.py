"""Agents the Hub starts by itself, on a schedule a person set.

A schedule is a saved start of an agent with no instrument: a name, a goal, a
budget for each run and what the run is given beyond its folder (a data
folder, connectors, code execution; checked as at any start), plus *when* it
runs. Schedules are kept with the Hub's other settings in its file
(``~/.fibsem/hub.yaml``, under ``schedules``); what each last did is kept apart
(``~/.fibsem/hub/schedules.json``), so a run never rewrites the settings.

*When* is one of five kinds, each a small dict (`next_after` reads them):

- ``{"once": "2026-12-18T17:00"}``
- ``{"every": "hour", "n": 2, "minute": 15}``: every 2 hours, at quarter past
- ``{"every": "day", "n": 1, "at": "07:00"}``
- ``{"every": "week", "days": ["mon", "thu"], "at": "07:00"}``
- ``{"every": "month", "day": 1, "at": "07:00"}``: the last day of a shorter month

Times are the hub computer's own clock. A run is started through the same
`HubAgents.start` as the New agent form, so it is an ordinary session on the
Hub, with ``who`` naming its schedule. A run that was due while the Hub was
off is skipped, never made up later; so is one due while the schedule's last
run still goes. Only a person makes, changes or starts a schedule: no agent
tool reaches these.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from calendar import monthrange
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fibsem.api.report import MAX_GOAL
from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub import agent_settings
from fibsem.hub.agents import PLAYBOOK, HubAgents
from fibsem.hub.history import AGENT, HubHistory
from fibsem.hub.hub import TOKENS_DIR, Hub
from fibsem.util.files import write_atomic

__all__ = ["DAYS", "STATE_FILE", "Schedules", "next_after", "words"]

log = logging.getLogger(__name__)

SETTING = "schedules"
STATE_FILE = TOKENS_DIR / "schedules.json"
DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DAY_NAMES = dict(
    zip(
        DAYS,
        ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    )
)
EVERY = ("hour", "day", "week", "month")
# How often the Hub looks for a run that is due.
CHECK_S = 20.0
# A run found due later than this after its time is taken as missed while
# the Hub was off, and skipped.
LATE = timedelta(minutes=5)
MOST = 50
NAME_MAX = 60
N_MAX = {"hour": 24, "day": 31}
# How far ahead a rule is followed for its next time: past this it never runs.
HORIZON_DAYS = 400


def _refused(message: str, error_type: str = "bad_schedule") -> GatewayRefused:
    return GatewayRefused(422, error_type, message)


def _clock_time(text: Any) -> time:
    try:
        return datetime.strptime(str(text), "%H:%M").time()
    except ValueError:
        raise _refused(f"{text!r} is not a time of day (HH:MM).") from None


def _whole(given: Any, low: int, high: int, what: str) -> int:
    if (
        isinstance(given, bool)
        or not isinstance(given, int)
        or not low <= given <= high
    ):
        raise _refused(f"{what} is a whole number from {low} to {high}.")
    return given


def checked_when(when: Any) -> Dict[str, Any]:
    """*when* as it is kept, after checking it. Raises `GatewayRefused`."""
    if not isinstance(when, dict):
        raise _refused("When is Once or Repeat.")
    if "once" in when:
        try:
            at = datetime.fromisoformat(str(when["once"]))
        except ValueError:
            raise _refused(f"{when['once']!r} is not a date and time.") from None
        return {
            "once": at.replace(second=0, microsecond=0).isoformat(timespec="minutes")
        }
    every = when.get("every")
    if every not in EVERY:
        raise _refused("Repeat is every hour, day, week or month.")
    if every == "hour":
        return {
            "every": "hour",
            "n": _whole(when.get("n", 1), 1, N_MAX["hour"], "Hours"),
            "minute": _whole(when.get("minute", 0), 0, 59, "The minute"),
        }
    at = _clock_time(when.get("at")).strftime("%H:%M")
    if every == "day":
        return {
            "every": "day",
            "n": _whole(when.get("n", 1), 1, N_MAX["day"], "Days"),
            "at": at,
        }
    if every == "week":
        days = when.get("days")
        if not isinstance(days, list) or not days or any(d not in DAYS for d in days):
            raise _refused("Pick at least one day of the week.")
        return {"every": "week", "days": [d for d in DAYS if d in days], "at": at}
    return {
        "every": "month",
        "day": _whole(when.get("day"), 1, 31, "The day"),
        "at": at,
    }


def _on_day(day: datetime, at: str) -> datetime:
    return datetime.combine(day.date(), _clock_time(at))


def _fits(when: Dict[str, Any], day: datetime) -> bool:
    """Whether a repeating day-based rule runs on *day*."""
    every = when["every"]
    if every == "day":
        return day.date().toordinal() % when["n"] == 0
    if every == "week":
        return DAYS[day.weekday()] in when["days"]
    last = monthrange(day.year, day.month)[1]
    return day.day == min(when["day"], last)


def next_after(when: Dict[str, Any], after: datetime) -> Optional[datetime]:
    """The first time *when* runs that is later than *after*; None when it
    never runs again (a Once that has passed)."""
    if "once" in when:
        at = datetime.fromisoformat(when["once"])
        return at if at > after else None
    if when["every"] == "hour":
        at = after.replace(minute=when["minute"], second=0, microsecond=0)
        if at <= after:
            at += timedelta(hours=1)
        for _ in range(48):
            if at.hour % when["n"] == 0:
                return at
            at += timedelta(hours=1)
        return None
    day = after.replace(hour=0, minute=0, second=0, microsecond=0)
    for _ in range(HORIZON_DAYS):
        at = _on_day(day, when["at"])
        if at > after and _fits(when, day):
            return at
        day += timedelta(days=1)
    return None


def upcoming(when: Dict[str, Any], after: datetime, count: int = 3) -> List[datetime]:
    """The next *count* times *when* runs after *after*."""
    found: List[datetime] = []
    at: Optional[datetime] = after
    while at is not None and len(found) < count:
        at = next_after(when, at)
        if at is not None:
            found.append(at)
    return found


def words(when: Dict[str, Any]) -> str:
    """*when* in a few words: "Mondays 07:00", "Every 2 hours at :15"."""
    if "once" in when:
        return "Once, " + datetime.fromisoformat(when["once"]).strftime(
            "%a %d %b %H:%M"
        )
    every, n = when["every"], when.get("n", 1)
    if every == "hour":
        hours = "Every hour" if n == 1 else f"Every {n} hours"
        return f"{hours} at :{when['minute']:02d}"
    if every == "day":
        return f"{'Every day' if n == 1 else f'Every {n} days'} {when['at']}"
    if every == "week":
        days = when["days"]
        if days == DAYS:
            return f"Every day {when['at']}"
        if days == DAYS[:5]:
            return f"Weekdays {when['at']}"
        names = ", ".join(DAY_NAMES[d] + "s" for d in days)
        return f"{names} {when['at']}"
    return f"Day {when['day']} of each month {when['at']}"


class Schedules:
    """The Hub's schedules, and the thread that starts their runs."""

    def __init__(
        self,
        hub: Hub,
        agents: HubAgents,
        history: Optional[HubHistory] = None,
        state_file: Optional[Path] = None,
        now: Callable[[], datetime] = datetime.now,
        every_s: float = CHECK_S,
        wake: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        """*wake* wakes a persistent agent by name (`PersistentAgents.wake`):
        a schedule that names an ``agent`` wakes it instead of starting a
        session of its own. None on a Hub with no persistent agents."""
        self._wake = wake
        self._hub = hub
        self._agents = agents
        self._history = history
        self._file = Path(state_file or STATE_FILE)
        self._now = now
        self._every_s = every_s
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # -- kept ----------------------------------------------------------------

    def _saved(self) -> List[Dict[str, Any]]:
        found = self._hub.settings().get(SETTING)
        return (
            [dict(row) for row in found if isinstance(row, dict)]
            if isinstance(found, list)
            else []
        )

    def _state(self) -> Dict[str, Dict[str, Any]]:
        try:
            found = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return found if isinstance(found, dict) else {}

    def _keep_state(self, state: Dict[str, Dict[str, Any]]) -> None:
        self._file.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(self._file, json.dumps(state, indent=1))

    def _note(self, what: str, who: str, ok: bool = True) -> None:
        if self._history is not None:
            self._history.write(AGENT, what, who, None, ok)

    # -- what the page shows -------------------------------------------------

    def listed(self) -> Dict[str, Any]:
        """``{schedules}``: each with its ``words``, ``next`` run and ``last``."""
        with self._lock:
            state = self._state()
            rows = []
            for row in self._saved():
                kept = state.get(row["id"], {})
                last = dict(kept.get("last") or {})
                if last.get("session_id"):
                    last["running"] = self._agents.running(last["session_id"])
                rows.append(
                    {
                        **row,
                        "words": words(row["when"]),
                        "next": kept.get("next") if row.get("on", True) else None,
                        "last": last or None,
                    }
                )
        return {"schedules": rows}

    def preview(self, when: Any) -> Dict[str, Any]:
        """``{words, next}``: *when* in words and its next three times."""
        checked = checked_when(when)
        return {
            "words": words(checked),
            "next": [
                at.isoformat(timespec="minutes")
                for at in upcoming(checked, self._now())
            ],
        }

    # -- changed by a person -------------------------------------------------

    def _checked(self, body: Any) -> Dict[str, Any]:
        """A schedule from *body*, every field checked. Raises `GatewayRefused`."""
        if not isinstance(body, dict):
            raise _refused("A schedule is a name, a goal, a budget and when it runs.")
        name = str(body.get("name") or "").strip()
        if not name or len(name) > NAME_MAX:
            raise _refused(f"Name it, in at most {NAME_MAX} characters.")
        goal = str(body.get("goal") or "").strip()
        if not goal or len(goal) > MAX_GOAL:
            raise _refused(f"Give it a goal of at most {MAX_GOAL} characters.")
        agent = str(body.get("agent") or "").strip()
        if agent:
            return self._checked_wake(name, goal, agent, body)
        try:
            budget = float(str(body.get("budget_usd")))
        except (TypeError, ValueError):
            budget = 0.0
        if not budget > 0:
            raise _refused(
                "A scheduled run needs a budget: it runs with nobody watching."
            )
        settings = (
            body.get("settings") if isinstance(body.get("settings"), dict) else {}
        )
        # The same checks as at a start, now, so a mistake shows when it is saved.
        agent_settings.launch(self._hub, settings)
        return {
            "name": name,
            "goal": goal,
            "budget_usd": budget,
            "when": checked_when(body.get("when")),
            "settings": settings,
            "on": body.get("on", True) is not False,
        }

    def _checked_wake(
        self, name: str, goal: str, agent: str, body: Dict[str, Any]
    ) -> Dict[str, Any]:
        """A schedule that wakes the persistent agent *agent* with *goal* as
        why: no budget or settings of its own, the agent has them."""
        if self._wake is None:
            raise _refused("This Hub has no persistent agents to wake.")
        return {
            "name": name,
            "goal": goal,
            "agent": agent,
            "when": checked_when(body.get("when")),
            "on": body.get("on", True) is not False,
        }

    def _write(self, rows: List[Dict[str, Any]]) -> None:
        self._hub.set_settings(**{SETTING: rows})

    def _plan(self, row: Dict[str, Any]) -> None:
        """Set *row*'s next run from now, in the kept state."""
        state = self._state()
        kept = state.setdefault(row["id"], {})
        at = next_after(row["when"], self._now()) if row.get("on", True) else None
        kept["next"] = at.isoformat(timespec="minutes") if at else None
        self._keep_state(state)

    def add(self, body: Any, who: str) -> Dict[str, Any]:
        with self._lock:
            rows = self._saved()
            if len(rows) >= MOST:
                raise _refused(f"This Hub keeps at most {MOST} schedules.", "too_many")
            row = {"id": uuid.uuid4().hex[:12], **self._checked(body)}
            self._write([*rows, row])
            self._plan(row)
        self._note(f"Made the schedule {row['name']} ({words(row['when'])})", who)
        return self._one(row["id"])

    def change(self, schedule_id: str, body: Any, who: str) -> Dict[str, Any]:
        with self._lock:
            rows = self._saved()
            at = self._index(rows, schedule_id)
            asked = {**rows[at], **(body if isinstance(body, dict) else {})}
            rows[at] = {"id": schedule_id, **self._checked(asked)}
            self._write(rows)
            self._plan(rows[at])
        self._note(f"Changed the schedule {rows[at]['name']}", who)
        return self._one(schedule_id)

    def remove(self, schedule_id: str, who: str) -> Dict[str, Any]:
        with self._lock:
            rows = self._saved()
            gone = rows.pop(self._index(rows, schedule_id))
            self._write(rows)
            state = self._state()
            state.pop(schedule_id, None)
            self._keep_state(state)
        self._note(f"Removed the schedule {gone['name']}", who)
        return {"removed": schedule_id}

    def _index(self, rows: List[Dict[str, Any]], schedule_id: str) -> int:
        for at, row in enumerate(rows):
            if row.get("id") == schedule_id:
                return at
        raise GatewayRefused(404, "no_schedule", "No such schedule.")

    def _one(self, schedule_id: str) -> Dict[str, Any]:
        return next(r for r in self.listed()["schedules"] if r["id"] == schedule_id)

    # -- runs ----------------------------------------------------------------

    def run_now(self, schedule_id: str, who: str) -> Dict[str, Any]:
        """Start *schedule_id*'s run now, whatever its time. Raises
        `GatewayRefused` when it can't start, as a start does."""
        with self._lock:
            rows = self._saved()
            row = rows[self._index(rows, schedule_id)]
            last = self._fire(row, who, raise_refusal=True)
        return {**self._one(schedule_id), "last": last}

    def _fire(
        self, row: Dict[str, Any], who: str, raise_refusal: bool = False
    ) -> Dict[str, Any]:
        """Start one run of *row*, and keep what came of it as its ``last``."""
        state = self._state()
        kept = state.setdefault(row["id"], {})
        before = kept.get("last") or {}
        at = self._now().isoformat(timespec="minutes")
        # A persistent agent is woken even while it runs: its session is told.
        if (
            not row.get("agent")
            and before.get("session_id")
            and self._agents.running(before["session_id"])
        ):
            last = {
                "at": at,
                "result": "skipped",
                "why": "The last run was still going.",
            }
        else:
            last = self._start(row, at, raise_refusal)
        kept["last"] = last
        self._keep_state(state)
        return last

    def _start(
        self, row: Dict[str, Any], at: str, raise_refusal: bool
    ) -> Dict[str, Any]:
        who = f"schedule {row['name']}"
        try:
            if row.get("agent") and self._wake is not None:
                woke = self._wake(
                    row["agent"], row["goal"], who, f"the schedule {row['name']}"
                )
                return {
                    "at": at,
                    "result": "woke",
                    "how": woke.get("how"),
                    "session_id": woke.get("session_id"),
                }
            started = self._agents.start(
                None,
                PLAYBOOK,
                row["goal"],
                "watch",
                who,
                row["budget_usd"],
                given=agent_settings.launch(self._hub, row.get("settings")),
            )
        except GatewayRefused as refusal:
            self._note(
                f"The schedule {row['name']} could not start: {refusal}", who, False
            )
            if raise_refusal:
                raise
            return {"at": at, "result": "failed", "why": str(refusal)}
        return {"at": at, "result": "started", "session_id": started.get("session_id")}

    def tick(self) -> None:
        """Start each run that is due; skip one that was due long ago."""
        with self._lock:
            now = self._now()
            for row in self._saved():
                if row.get("on", True):
                    self._due(row, now)

    def _due(self, row: Dict[str, Any], now: datetime) -> None:
        state = self._state()
        kept = state.get(row["id"]) or {}
        planned = kept.get("next")
        if planned is None:
            if "next" not in kept:
                self._plan(row)
            return
        due = datetime.fromisoformat(planned)
        if due > now:
            return
        if now - due > LATE:
            kept["last"] = {
                "at": planned,
                "result": "skipped",
                "why": "The Hub was off when it was due.",
            }
            state[row["id"]] = kept
            self._keep_state(state)
        else:
            self._fire(row, f"schedule {row['name']}")
        self._plan(row)

    # -- the thread ----------------------------------------------------------

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="hub-schedules", daemon=True
            )
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:  # noqa: BLE001 - one bad tick never stops the schedules
                log.exception("Checking the Hub's schedules failed.")
            self._stop.wait(self._every_s)
