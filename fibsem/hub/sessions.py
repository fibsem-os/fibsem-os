"""Every agent session the Hub knows of, in one list.

The sessions that ran on this hub PC are read from their folders here
(``~/.fibsem/hub/sessions/``); each one's record says its instrument, or that
it has none. Those that ran on a microscope PC are read from that
instrument's gateway (``GET /gateway/agent/sessions``), side by
side, and an instrument that doesn't answer is named rather than waited for.
Each row says which instrument, where it ran, its status, who started it and
what it spent, and one on this hub PC lists its runs; the totals add the spend up by instrument and by day. A row
also has the name a person gave the session here and whether they pinned it
(`fibsem.hub.marks`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fibsem import records
from fibsem.ai.agent.manager import MANAGED, RECORD, read_json
from fibsem.gateway.gateway import GatewayRefused
from fibsem.hub.agents import instrument_of
from fibsem.hub.hub import Hub
from fibsem.hub.marks import Marks

__all__ = ["HUB_PC", "MICROSCOPE_PC", "hub_pc_sessions", "list_sessions", "recent"]

HUB_PC = "hub"
MICROSCOPE_PC = "pc"
# What the totals call the sessions with no instrument.
NO_INSTRUMENT = "No instrument"
SESSIONS_SHOWN = 50
SESSIONS_MAX = 200
# One instrument's list: short, so one that is slow never holds the page.
READ_S = 4.0
# The statuses a session can be carried on from.
_STOPPED = (records.ENDED, records.LEFT, records.CRASHED)
DAYS = 14
# How the agent program records a run it was told to stop, and how a row says it.
_TOLD_TO_STOP = "stopped at fibsem-agent"
STOPPED = "stopped"
# The agents with no instrument the sidebar lists besides the pinned ones.
RECENT = 10


def _runs(folder: Path, ended: Optional[str] = None) -> List[Dict[str, Any]]:
    """Each run of the session in *folder*: when it started and ended, why
    it ended and what it spent. A run writes the session's running total, so
    its own spend is what that grew by. A run that was told to stop says
    only that; *ended*, why the Hub ended the session, is said for the last."""
    rows = []
    before = 0.0
    for run in read_json(folder / RECORD).get("runs") or []:
        if not isinstance(run, dict) or not run.get("started"):
            continue
        total = run.get("spent_usd")
        spent = None
        if isinstance(total, (int, float)) and not isinstance(total, bool):
            spent = round(max(0.0, total - before), 2)
            before = max(before, total)
        rows.append(
            {
                "started": run.get("started"),
                "ended": run.get("ended"),
                "reason": STOPPED
                if run.get("reason") == _TOLD_TO_STOP
                else run.get("reason"),
                "spent_usd": spent,
            }
        )
    if rows and ended and rows[-1]["ended"] and rows[-1]["reason"] == STOPPED:
        rows[-1]["reason"] = ended
    return rows


def hub_pc_sessions(root: Path, limit: int) -> List[Dict[str, Any]]:
    """The newest *limit* sessions that ran on this hub PC under *root*,
    each for its instrument or for none (``instrument`` is then None)."""
    rows = []
    for found in records.list_sessions(limit, root=root):
        managed = read_json(Path(found.folder) / MANAGED)
        about = managed.get("about") or {}
        if not managed:
            continue
        instrument = instrument_of(managed)
        rows.append(
            {
                "instrument": instrument,
                "runs_on": HUB_PC,
                "session_id": found.session_id,
                "started": found.started_at or about.get("started"),
                "ended": found.reason if found.status in _STOPPED else None,
                "status": found.status,
                "status_reason": found.reason,
                "last_active": found.last_active_at,
                "playbook": found.playbook,
                "goal": found.goal or about.get("goal"),
                "who": about.get("who"),
                "spent_usd": found.spent_usd,
                "last_level": about.get("level_now") or about.get("level"),
                "last_budget_usd": about.get("budget_usd"),
                # What it was given beyond its folder (a data folder,
                # connectors, code mode and its sites), if anything.
                "settings": about.get("settings") or None,
                "output": managed.get("output"),
                "runs": _runs(Path(found.folder), managed.get("ended")),
                "gateway": True,
            }
        )
    return rows


def _marked(rows: List[Dict[str, Any]], marks: Optional[Marks]) -> None:
    """Each row's ``title`` and ``pinned``, as a person set them here."""
    found = marks.all() if marks is not None else {}
    for row in rows:
        mark = found.get(row.get("session_id") or "") or {}
        row["title"] = mark.get("title") or None
        row["pinned"] = bool(mark.get("pinned"))


def recent(
    root: Path, marks: Optional[Marks] = None, limit: int = RECENT
) -> Dict[str, Any]:
    """``{sessions}``: the sessions with no instrument on this hub PC that
    the sidebar lists: the pinned ones, then the newest *limit* others."""
    rows = [
        row for row in hub_pc_sessions(root, SESSIONS_MAX) if row["instrument"] is None
    ]
    _marked(rows, marks)
    pinned = [row for row in rows if row["pinned"]]
    others = [row for row in rows if not row["pinned"]][: max(0, int(limit))]
    return {"sessions": pinned + others}


def _instrument_sessions(
    hub: Hub, name: str, limit: int
) -> Tuple[str, Optional[List[Dict[str, Any]]], Optional[str]]:
    try:
        answer = hub.ask(
            name, "GET", f"/gateway/agent/sessions?limit={limit}", timeout=READ_S
        )
    except GatewayRefused as refusal:
        return name, None, str(refusal)
    rows = answer.get("sessions") if isinstance(answer, dict) else None
    return (
        name,
        [
            {**row, "instrument": name, "runs_on": MICROSCOPE_PC}
            for row in rows or []
            if isinstance(row, dict)
        ],
        None,
    )


def _totals(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_instrument: Dict[str, float] = {}
    by_day: Dict[str, float] = {}
    for row in rows:
        spent = row.get("spent_usd")
        if not isinstance(spent, (int, float)) or isinstance(spent, bool):
            continue
        name = row["instrument"] or NO_INSTRUMENT
        by_instrument[name] = by_instrument.get(name, 0.0) + spent
        day = str(row.get("started") or "")[:10]
        if day:
            by_day[day] = by_day.get(day, 0.0) + spent
    return {
        "spent_usd": round(sum(by_instrument.values()), 2),
        "by_instrument": {
            name: round(spent, 2) for name, spent in sorted(by_instrument.items())
        },
        "by_day": [
            {"day": day, "spent_usd": round(by_day[day], 2)}
            for day in sorted(by_day, reverse=True)[:DAYS]
        ],
    }


def list_sessions(
    hub: Hub,
    root: Path,
    limit: int = SESSIONS_SHOWN,
    marks: Optional[Marks] = None,
) -> Dict[str, Any]:
    """``{sessions, totals, unread, more}``: the newest *limit* sessions on
    this hub PC (each for its instrument or for none) and on each paired
    instrument, newest first; the spend of the
    sessions read, by instrument and by day; and the instruments whose list
    could not be read, each with why."""
    limit = max(1, min(int(limit), SESSIONS_MAX))
    rows = hub_pc_sessions(root, limit + 1)
    more = len(rows) > limit
    rows = rows[:limit]
    unread: List[Dict[str, str]] = []
    paired = [i.name for i in hub.instruments() if hub.token(i.name) is not None]
    if paired:
        with ThreadPoolExecutor(max_workers=min(8, len(paired))) as pool:
            for name, found, why in pool.map(
                lambda name: _instrument_sessions(hub, name, limit + 1), paired
            ):
                if found is None:
                    unread.append({"instrument": name, "why": why or ""})
                    continue
                more = more or len(found) > limit
                rows += found[:limit]
    rows.sort(key=lambda row: str(row.get("started") or ""), reverse=True)
    _marked(rows, marks)
    return {
        "sessions": rows,
        "totals": _totals(rows),
        "unread": unread,
        "more": more,
    }
