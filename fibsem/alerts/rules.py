"""What fibsemOS tells someone who is not at the instrument.

Two kinds of post. The agent's own notifications (`AGENT`), which it sends
with its notify tool when the operator isn't there (`fibsem.alerts.service`);
its messages, waits and requests stay on the Agent page and are never posted.
And events (`EVENTS`), each posted only when ticked in Settings: a run that
failed, stalled, waits on an answer or finished, an action of the agent's that
failed, and the agent's session ending or nearly spending its budget. A run
waiting on an answer waits `wait_minutes` first, so someone at the computer
answers it before anyone is told, and it is dropped if answered meanwhile.

Read from the session's record, the same records the agent card's rows come
from (``fibsem.ai.agent.recent``), so the card and a post agree about what
failed. Each post names who it is from (`sender`): the agent, on this
instrument, with its playbook; or fibsemOS, for an event.
"""

from __future__ import annotations

import os
import socket
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from fibsem.ai.agent import evidence as evidence_record
from fibsem.ai.agent.drawing import evidence_png
from fibsem.ai.agent.recent import ACTION, RecentActions
from fibsem.workflows.events import kinds as event_kinds

# The agent's notification: turned on by the ``agent`` setting.
AGENT = "agent"
# The events, each turned on by its name in the ``events`` setting, and what
# Settings calls it. Fixed here: a new event is added in code.
RUN_FAILED = "run_failed"
RUN_STALLED = "run_stalled"
RUN_WAITING = "run_waiting"
RUN_FINISHED = "run_finished"
AGENT_ACTION_FAILED = "agent_action_failed"
AGENT_SESSION_ENDED = "agent_session_ended"
AGENT_SESSION_BUDGET = "agent_session_budget"
# Posted by the gateway, which watches the App Server from outside.
MICROSCOPE_NOT_ANSWERING = "microscope_not_answering"
EVENTS: Dict[str, str] = {
    RUN_FAILED: "A run failed",
    RUN_STALLED: "A run stalled on decisions",
    RUN_WAITING: "A run is waiting for an answer",
    RUN_FINISHED: "A run finished",
    AGENT_ACTION_FAILED: "An action of the agent's failed",
    AGENT_SESSION_ENDED: "The agent's session ended",
    AGENT_SESSION_BUDGET: "The agent has nearly used its budget",
    MICROSCOPE_NOT_ANSWERING: "The microscope stopped answering",
}

# Where in the web app each is answered or shown (a page under its /ui).
AGENT_PAGE, EXPERIMENT_PAGE = "agent", "experiment"


@dataclass
class Alert:
    """One message for someone away: a headline, a line or two, where it
    happened, and the picture it is about."""

    key: str
    kind: str
    headline: str
    lines: List[str] = field(default_factory=list)
    context: str = ""
    page: str = AGENT_PAGE
    # Draws the picture when one is sent: images are off by default, and
    # drawing reads an image from disk.
    image: Optional[Callable[[], Optional[bytes]]] = None
    # Who it is from (`sender`), never the agent's own words.
    sender: str = ""


def _words(name: Any) -> str:
    return str(name or "").replace("_", " ")


def _amount(value: Any) -> Optional[float]:
    """*value* as a number; None for anything else, a flag among them."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _dollars(value: Any) -> str:
    amount = _amount(value)
    return "" if amount is None else f"${amount:.2f}"


def _instrument_name(session: Any) -> str:
    """This instrument as people call it: its microscope's configured name,
    else this computer's."""
    info = getattr(
        getattr(getattr(session, "microscope", None), "system", None), "info", None
    )
    name = getattr(info, "name", None)
    if isinstance(name, str) and name.strip() and name != "Unknown":
        return name.strip()
    return socket.gethostname() or "this instrument"


# The records that carry the agent's session, its playbook among it.
_SESSION_KINDS = (
    event_kinds.AGENT_SESSION_STARTED,
    event_kinds.AGENT_SESSION_ENDED,
    event_kinds.AGENT_SESSION_BUDGET,
)


def _row_key(row: Any) -> str:
    # As the web app keys a row: what it is, when, and what it says.
    return f"{row.kind}|{row.at}|{row.text}"


class AlertRules:
    """Turns the session's records, and what waits in it, into alerts.

    ``feed`` takes each record of the session's stream; ``due`` says what to
    send now. Records fed with ``news=False`` are history: they set the rows
    up, and nothing in them is sent.
    """

    def __init__(self, session: Any, clock: Callable[[], float] = time.monotonic):
        self._session = session
        self._clock = clock
        self._rows = RecentActions()
        self._told: set = set()
        self._ready: List[Alert] = []
        # What waits for an answer: its key, to (first seen, its alert).
        self._waiting: Dict[str, Tuple[float, Alert]] = {}
        # The run held on a decision: (item, task) to the alert, while held.
        self._held: Dict[Tuple[str, str], Alert] = {}
        # The playbook of the agent's session, as its record last named it.
        self._playbook = ""

    # --- the record ------------------------------------------------------------

    def feed(self, record: Dict[str, Any], news: bool = True) -> None:
        if self._rows.add(record):
            for row in self._rows.rows:
                key = _row_key(row) + (f"|{row.outcome}" if row.kind == ACTION else "")
                if key in self._told:
                    continue
                self._told.add(key)
                alert = self._row_alert(row, key)
                if news and alert is not None:
                    self._ready.append(alert)
        kind = record.get("kind")
        payload = record.get("payload")
        p: Dict[str, Any] = payload if isinstance(payload, dict) else {}
        key = f"{kind}|{record.get('seq')}|{record.get('t')}"
        if kind in _SESSION_KINDS:
            playbook = p.get("playbook")
            if isinstance(playbook, dict):
                self._playbook = str(playbook.get("name") or "")
        if kind == event_kinds.PROPOSAL_HELD:
            names = (str(p.get("item_name") or ""), str(p.get("task_name") or ""))
            self._held[names] = self._held_alert(*names)
        elif kind == event_kinds.PROPOSAL_RELEASED:
            self._held.pop(
                (str(p.get("item_name") or ""), str(p.get("task_name") or "")), None
            )
        elif not news:
            return
        elif kind in (
            event_kinds.WORKFLOW_FAILED,
            event_kinds.WORKFLOW_STALLED,
            event_kinds.WORKFLOW_COMPLETED,
        ):
            self._ready.append(self._run_alert(kind, p, key))
        elif kind == event_kinds.FOLLOW_ON_REFUSED:
            self._ready.append(
                self._event(
                    key,
                    RUN_FAILED,
                    "The lamella workflow did not start after the grid run",
                    [str(p.get("reason") or "")],
                    p.get("experiment_name") or self._experiment_name(),
                    EXPERIMENT_PAGE,
                )
            )
        elif kind == event_kinds.AGENT_SESSION_ENDED:
            self._ready.append(self._ended_alert(p, key))
        elif kind == event_kinds.AGENT_SESSION_BUDGET:
            self._ready.append(self._budget_alert(p, key))

    def _event(self, key: str, kind: str, headline: str, *rest: Any, **more: Any):
        """An event's alert, from fibsemOS on this instrument."""
        alert = Alert(key, kind, headline, *rest, **more)
        alert.lines = [line for line in alert.lines if line]
        alert.sender = self.sender(agent=False)
        return alert

    def _row_alert(self, row: Any, key: str) -> Optional[Alert]:
        # The agent's messages and waits stay on the Agent page: it posts
        # only with its notify tool.
        if row.kind == ACTION and row.outcome == "failed":
            evidence = (row.evidence or {}).get("evidence_id")
            return self._event(
                key,
                AGENT_ACTION_FAILED,
                f"The agent's action failed: {row.text}",
                [row.why] if row.why else [],
                self._context(row.level),
                image=self._evidence_image(evidence),
            )
        return None

    def _run_alert(self, kind: str, p: Dict[str, Any], key: str) -> Alert:
        name = p.get("experiment_name") or self._experiment_name()
        counts = p.get("task_counts") or {}
        done = ", ".join(f"{n} {_words(s)}" for s, n in counts.items() if n)
        if kind == event_kinds.WORKFLOW_FAILED:
            lines = [str(p.get("error") or "")]
            remaining = p.get("tasks_remaining")
            if remaining:
                lines.append(
                    f"{remaining} tasks won't run until the run is started again."
                )
            return self._event(
                key,
                RUN_FAILED,
                "The run stopped with an error",
                lines,
                name,
                EXPERIMENT_PAGE,
            )
        if kind == event_kinds.WORKFLOW_STALLED:
            return self._event(
                key,
                RUN_STALLED,
                "The run stalled: decisions are waiting",
                ["Nothing failed, but the rest of the run waits on a decision."],
                name,
                EXPERIMENT_PAGE,
            )
        return self._event(
            key,
            RUN_FINISHED,
            f"Run finished: {name}" if name else "Run finished",
            [done] if done else [],
            name,
            EXPERIMENT_PAGE,
        )

    def _held_alert(self, item: str, task: str) -> Alert:
        what = " on ".join(x for x in (_words(task), item) if x)
        return self._event(
            f"held|{item}|{task}",
            RUN_WAITING,
            f"The run is waiting for an answer: {what}"
            if what
            else "The run is waiting for an answer",
            ["Nobody has answered yet. The run waits until someone does."],
            self._context(),
            EXPERIMENT_PAGE,
        )

    def _ended_alert(self, p: Dict[str, Any], key: str) -> Alert:
        lines = [str(p.get("reason") or "")]
        spent = _dollars(p.get("spent_usd"))
        if spent:
            budget = _dollars(p.get("budget_usd"))
            lines.append(f"Spent {spent}" + (f" of {budget}." if budget else "."))
        return self._event(
            key,
            AGENT_SESSION_ENDED,
            "The agent's session ended",
            lines,
            self._context(),
        )

    def _budget_alert(self, p: Dict[str, Any], key: str) -> Alert:
        budget, spent = _amount(p.get("budget_usd")), _amount(p.get("spent_usd"))
        line = ""
        if budget and spent is not None:
            line = (
                f"It has used {round(100 * spent / budget)}% of its "
                f"{_dollars(budget)} budget."
            )
        return self._event(
            key,
            AGENT_SESSION_BUDGET,
            "The agent has nearly used its budget",
            [line],
            self._context(),
        )

    def notification(self, key: str, text: str) -> Alert:
        """The agent's own notification, from the agent on this instrument."""
        alert = Alert(key, AGENT, "From the agent", [text], self._context())
        alert.sender = self.sender(agent=True)
        return alert

    def sender(self, agent: bool) -> str:
        """Who a post is from: ``Agent: Hydra-2 · autolamella lead`` for the
        agent, ``fibsemOS: Hydra-2`` for an event."""
        where = _instrument_name(self._session)
        if not agent:
            return f"fibsemOS: {where}"
        playbook = self._playbook.replace("-", " ").replace("_", " ")
        return " · ".join(x for x in (f"Agent: {where}", playbook) if x)

    # --- what waits now ----------------------------------------------------------

    def asks(self) -> List[Alert]:
        """What waits for an answer now, as alerts: the run held on a
        decision. The agent's own requests wait on the Agent page."""
        return list(self._held.values())

    def due(self, wait_s: float, asks: Optional[List[Alert]] = None) -> List[Alert]:
        """What to send now: everything that happened since the last call,
        and each ask that has waited ``wait_s``, once. ``asks`` is what
        waits now (`asks`); None keeps what was last seen."""
        now = self._clock()
        if asks is not None:
            seen = {alert.key: alert for alert in asks}
            for key in list(self._waiting):
                if key not in seen:
                    del self._waiting[key]  # answered, or gone
            for key, alert in seen.items():
                self._waiting.setdefault(key, (now, alert))
        out, self._ready = self._ready, []
        for key, (since, alert) in self._waiting.items():
            if now - since >= wait_s and key not in self._told:
                self._told.add(key)
                minutes = max(1, round((now - since) / 60))
                alert.lines = alert.lines + [f"Waiting {minutes} min."]
                out.append(alert)
        return out

    # --- where, and the pictures -----------------------------------------------

    def _experiment_name(self) -> str:
        experiment = getattr(self._session, "experiment", None)
        return str(getattr(experiment, "name", "") or "")

    def _context(self, level: str = "") -> str:
        parts = [level.capitalize() if level else "", self._experiment_name()]
        return " · ".join(p for p in parts if p)

    def _evidence_image(
        self, evidence_id: Any
    ) -> Optional[Callable[[], Optional[bytes]]]:
        if not evidence_id:
            return None
        experiment = getattr(self._session, "experiment", None)
        path = getattr(experiment, "path", None)

        def draw() -> Optional[bytes]:
            record = evidence_record.find(
                os.fspath(path) if path else None, evidence_id
            )
            return evidence_png(record) if record else None

        return draw
