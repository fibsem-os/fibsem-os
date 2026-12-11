"""One rule for when a part has gone: lost, and stuck.

**Lost**: no answer for `LOST_MIN` (we can't reach it). A Hub-run agent whose
link dropped, an allowed agent the app no longer hears, a gateway the Hub
can't reach. **Stuck**: nothing moving for `STUCK_MIN` (we reach it, but
nothing progresses). A device call that runs on, a turn the agent's CLI never
answers.

Each computer may change both (``install.liveness`` in the preferences); a
playbook may still lengthen "stuck" for its own slow work. The page, Slack
and the agent say them the same way (`lost_words`, `stuck_words`).

Five minutes, not two, for lost: after a drop the SSH tunnel retries at 15,
30, 60 and 120 s, so a blip can take about two minutes to recover, and a false
"lost" sends a Hub-run agent to Watch.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Tuple

from fibsem import config

logger = logging.getLogger(__name__)

__all__ = [
    "LOST_MIN",
    "STUCK_MIN",
    "lost_s",
    "stuck_s",
    "lost_words",
    "stuck_words",
]

LOST_MIN = 5.0
STUCK_MIN = 20.0
# The preferences are read again at most this often: the checks run every few
# seconds, and a change takes effect within this.
READ_EVERY_S = 5.0
# Shorter than this is a slip in the file, not a choice: a minute's blip
# would end an agent's slot.
SHORTEST_MIN = 1.0

_read: Optional[Tuple[float, float, float]] = None


def _minutes() -> Tuple[float, float]:
    """This computer's (lost, stuck) minutes, read at most every
    `READ_EVERY_S`; the defaults when the preferences can't be read."""
    global _read
    now = time.monotonic()
    if _read is not None and now - _read[0] < READ_EVERY_S:
        return _read[1], _read[2]
    lost, stuck = LOST_MIN, STUCK_MIN
    try:
        set_here = config.load_user_preferences().install.liveness
        lost = max(SHORTEST_MIN, float(set_here.lost_min))
        stuck = max(SHORTEST_MIN, float(set_here.stuck_min))
    except Exception:  # noqa: BLE001 - an unreadable file is the defaults
        logger.debug("liveness: preferences unreadable, using defaults", exc_info=True)
    _read = (now, lost, stuck)
    return lost, stuck


def forget() -> None:
    """Read the preferences again on the next ask (tests, and a page that
    just saved them)."""
    global _read
    _read = None


def lost_s() -> float:
    """How long with no answer before a part counts as lost, on this
    computer."""
    return _minutes()[0] * 60


def stuck_s() -> float:
    """How long with nothing moving before a part counts as stuck, on this
    computer."""
    return _minutes()[1] * 60


def _min(seconds: float) -> str:
    return f"{seconds / 60:g} min"


def lost_words(seconds: Optional[float] = None) -> str:
    """``lost (no answer for 5 min)``."""
    return f"lost (no answer for {_min(lost_s() if seconds is None else seconds)})"


def stuck_words(seconds: Optional[float] = None) -> str:
    """``stuck (nothing for 20 min)``."""
    return f"stuck (nothing for {_min(stuck_s() if seconds is None else seconds)})"
