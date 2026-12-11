"""The watchdog: a backstop outside the turn loop for an agent gone silent.

It looks at two things only, so it works whatever the harness thinks a turn
is doing: whether a turn is owed (the harness's, one the CLI started itself,
or watcher lines waiting to go in), and when the CLI last sent anything. A
turn owed with nothing from the CLI for `Watchdog.after_s` is cut short with
a CHECK line; still nothing `WATCHDOG_RESTART_S` later, the CLI is restarted
in a fresh context of the same session (`RESTARTS_MAX` a run); past that, the
operator is told once. It never stops a workflow: one waits at its next
question anyway.

It also watches the workflow's questions (`Questions`): one still waiting
behind a long turn after `QUESTION_WAIT_S` is said to the agent at its next
tool call, without cutting the turn short.
"""

import time
from datetime import timedelta
from typing import List, Optional, Tuple

from fibsem.ai.agent.harness.settings import (
    QUESTION_WAIT_S,
    RESTARTS_MAX,
    WATCHDOG_RESTART_S,
)
from fibsem.util import timestamps

# What `Watchdog.step` says to do.
CHECK, RESTART, TELL = "check", "restart", "tell"

# A turn of the harness's the watchdog ended, to restart the CLI.
RESTART_DUE = "watchdog_restart"

CHECK_LINE = (
    "CHECK: nothing came from you for {minutes:g} min with a turn owed; "
    "fibsem-agent cut it short."
)
# Why a fresh context started: the restart words' {why}.
STUCK = (
    "fibsem-agent restarted your CLI (restart {n} of {max} this run): nothing "
    "came from it for {minutes:g} min with a turn owed, and an interrupt at "
    "{checked} got no answer. {facts}"
)
CRASHED = (
    "fibsem-agent restarted your CLI (restart {n} of {max} this run): its "
    "process ended in the middle of a turn ({why}). {facts}"
)
TOLD = (
    "fibsem-agent: {what}, {why}. A running workflow carries on and waits at "
    "its next question. Stop and start the agent from the Agent page when you "
    "can."
)
SILENT = "the agent has sent nothing for {minutes:g} min with a turn owed"
ENDED = "the agent's CLI process ended in the middle of a turn"
USED_UP = "and its restarts this run are used up ({max})"
# The model declined a turn (stop_reason "refusal"): the operator is told
# once a run; the run goes on, and the next wake may go through.
DECLINED = (
    "fibsem-agent: the model declined its last turn (a safety check refused "
    "it). The run goes on and the next wake tries again; a running workflow "
    "waits at its next question."
)
FAILED = "and restarting it failed ({error})"


class Watchdog:
    """When the agent has gone silent with a turn owed, and what to do."""

    def __init__(
        self,
        after_s: float,
        restart_s: float = WATCHDOG_RESTART_S,
        restarts_max: int = RESTARTS_MAX,
    ) -> None:
        self.after_s = after_s
        self.restart_s = restart_s
        self.restarts_max = restarts_max
        self.restarts = 0
        # Since when a turn has been owed (monotonic), and when the CHECK went.
        self.owed_since: Optional[float] = None
        self.checked_at: Optional[float] = None
        # The operator was told: not again until the CLI is heard.
        self.told = False

    def step(self, now: float, owed: bool, heard: float) -> Optional[str]:
        """What to do at *now* (monotonic): `CHECK`, `RESTART`, `TELL` or
        nothing. *heard* is when the CLI last sent anything."""
        if not owed:
            self.owed_since = self.checked_at = None
            self.told = False
            return None
        if self.owed_since is None:
            self.owed_since = now
        if self.checked_at is not None and heard > self.checked_at:
            # It answered: the watch starts again.
            self.checked_at, self.told = None, False
        if self.checked_at is None:
            quiet = now - max(heard, self.owed_since)
            return CHECK if quiet >= self.after_s else None
        if self.told or now - self.checked_at < self.restart_s:
            return None
        return RESTART if self.may_restart else TELL

    def checked(self, now: float) -> None:
        self.checked_at = now

    @property
    def may_restart(self) -> bool:
        return self.restarts < self.restarts_max

    def restarted(self) -> int:
        """One more restart this run; its number."""
        self.restarts += 1
        self.owed_since = self.checked_at = None
        self.told = False
        return self.restarts


def clock(monotonic: Optional[float]) -> str:
    """*monotonic* as this computer's time of day, HH:MM:SS."""
    if monotonic is None:
        return "unknown"
    when = timestamps.now().astimezone() - timedelta(
        seconds=time.monotonic() - monotonic
    )
    return when.strftime("%H:%M:%S")


def facts(transcript: List[dict], waiting: int) -> str:
    """What the harness saw, for the fresh context to start from instead of
    a guess: the CLI's last line and the lines left waiting."""
    said = []
    if transcript:
        last = transcript[-1]
        text = " ".join(str(last.get("text", "")).split())[:200]
        said.append(
            f"The CLI's last line, at {clock(last.get('at'))}, was "
            f"{last.get('kind', 'a line')}: {text or '(no text)'}."
        )
    said.append(f"{waiting} watcher line(s) were waiting for you.")
    return " ".join(said)


# A workflow question still waiting behind the agent's turn: said once, at the
# agent's next tool call (`background.Runs.tell_foreground`).
QUESTION_WAITING = (
    "QUESTION WAITING: the workflow asked {minutes:g} min ago and waits for an "
    "answer while this turn goes on: {lines}. Answer it when you reach a point "
    "where you can (proposal_list)."
)


class Questions:
    """The workflow's questions (PROPOSAL lines) not yet given to the agent,
    each since it came; one past `QUESTION_WAIT_S` is due once."""

    def __init__(self, wait_s: float = QUESTION_WAIT_S) -> None:
        self.wait_s = wait_s
        self._waiting: List[Tuple[float, str]] = []
        self._said = False

    def came(self, line: str, now: float) -> None:
        self._waiting.append((now, str(line)))

    def given(self) -> None:
        """The agent's next prompt took them, or the workflow took them back."""
        self._waiting, self._said = [], False

    def due(self, now: float) -> Optional[str]:
        """The words for the agent, once, when the oldest has waited long enough."""
        if self._said or not self._waiting or now - self._waiting[0][0] < self.wait_s:
            return None
        self._said = True
        return QUESTION_WAITING.format(
            minutes=round((now - self._waiting[0][0]) / 60),
            lines="; ".join(line for _, line in self._waiting),
        )
