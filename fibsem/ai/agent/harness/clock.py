"""The time a wake says, when the playbook's ``time_line`` is on.

One line at the end of each prompt: the clock, how long this run has gone,
how long the agent has been on its plan's current step, and the plan's next
deadline. Facts only: it says no budget and counts nothing down, since a limit
the agent can see makes it wrap up early. Off by default, so a run with it
and one without can be compared (an ablation's ``set: {time_line: on}``).

The step's time counts from the first wake that found it current: the plan
keeps no times of its own, so it is as close as the wakes come.
"""

from datetime import datetime
from typing import Iterable, Optional

from fibsem.util import timestamps

LINE = "Time: {clock} on this computer; this run started {started} ({ran} ago)"
STEP = "; on the plan's current step since {since} ({spent})"
DEADLINE = "; the plan's next deadline is {by}"


def span(seconds: float) -> str:
    """*seconds* as a person says a duration: "40 min", "5 h 12 min"."""
    minutes = max(0, int(seconds // 60))
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def _at(when: datetime, now: datetime) -> str:
    """A clock time, with its day when it isn't today's."""
    return f"{when:%H:%M}" if when.date() == now.date() else f"{when:%a %d %b %H:%M}"


class TimeLine:
    """The time line of one run, started at *started*."""

    def __init__(self, started: Optional[datetime] = None) -> None:
        self.started = started or timestamps.now()
        self._step: Optional[str] = None
        self._step_since: Optional[datetime] = None

    def saw_step(self, step: Optional[str], now: Optional[datetime] = None) -> None:
        """The plan's current step as a wake read it (None: no open step)."""
        if step == self._step:
            return
        self._step = step
        self._step_since = (now or timestamps.now()) if step else None

    def line(
        self, deadlines: Iterable[str] = (), now: Optional[datetime] = None
    ) -> str:
        """The line for a wake sent *now*. *deadlines* are the plan's, as ISO
        times; the next one still ahead is named."""
        now = now or timestamps.now()
        said = LINE.format(
            clock=f"{now:%a %d %b %H:%M}",
            started=_at(self.started, now),
            ran=span((now - self.started).total_seconds()),
        )
        if self._step_since is not None:
            said += STEP.format(
                since=_at(self._step_since, now),
                spent=span((now - self._step_since).total_seconds()),
            )
        ahead = sorted(
            when
            for when in (timestamps.to_aware(by) for by in deadlines)
            if when is not None and when > now
        )
        if ahead:
            said += DEADLINE.format(by=_at(ahead[0].astimezone(now.tzinfo), now))
        return said + "."
