"""How long an overview tile takes on this microscope, measured from its runs.

A tile costs its scan, and then everything else: the stage move and settle, saving,
the layout check. The scan is arithmetic (`ImageSettings.scan_time`); the rest is
not, and on a real stage it is most of the run -- a 3 x 5 SEM overview scanned for 24
s and took 288 s. So the rest is measured, from each run that finishes, and a run's
estimate is made from the last one measured. Until a run has been measured there is
no estimate, rather than a guessed constant quoted as though it were one.

Kept in memory for the life of the process: one App Server drives one microscope.
"""

from __future__ import annotations

import threading
from typing import Dict, Optional, Sequence

# Fewer tile intervals than this and a run says nothing about the rest: one interval
# could be a row change or an autofocus.
MIN_INTERVALS = 2

_lock = threading.Lock()
_beyond_scan: Dict[str, float] = {}


def record_run(beam: str, intervals: Sequence[float], scan_time: float) -> None:
    """Keep what a run's tiles took beyond their scan, as the mean over its tile
    intervals (seconds from one tile acquired to the next, autofocus left out)."""
    if len(intervals) < MIN_INTERVALS:
        return
    beyond = max(0.0, sum(intervals) / len(intervals) - scan_time)
    with _lock:
        _beyond_scan[beam] = beyond


def seconds_beyond_scan(beam: str) -> Optional[float]:
    """What a tile took beyond its scan on the last measured run with this beam,
    or None before one."""
    with _lock:
        return _beyond_scan.get(beam)


def estimate_run(beam: str, tiles: int, scan_time_per_tile: float) -> Optional[float]:
    """Seconds a run of ``tiles`` tiles should take, from the last measured run with
    this beam, or None before one. Autofocus is not in it."""
    beyond = seconds_beyond_scan(beam)
    if beyond is None:
        return None
    return tiles * (scan_time_per_tile + beyond)
