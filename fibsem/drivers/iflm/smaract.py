"""The iFLM objective's piezo: one channel of a SmarAct controller, over TCP.

Positions here are in picometres, as the controller takes them, counted from the end
stop that ``reference`` finds. Until it has, no position can be trusted and no move is
made.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List

from fibsem.drivers.iflm.transport import ControllerError

logger = logging.getLogger(__name__)

# Speeds are in pm/s and the acceleration in pm/s^2.
TRAVEL_VELOCITY = 4_000_000_000
APPROACH_VELOCITY = 500_000_000
ACCELERATION = 10_000_000_000
# A move away from the end stop slows down once past this fraction of its target.
APPROACH_FRACTION = 6 / 7
# How far from its target, in pm, a finished move may be.
AT_POSITION_TOLERANCE = 2_000_000
# A target no stage reaches: the move runs until the end stop.
BEYOND_END_STOP = -9_999_999_999
ABSOLUTE, RELATIVE = 0, 1

MOVING, END_STOP = 0x1, 0x100
STATE_NAMES = {
    MOVING: "moving",
    0x00080: "referenced",
    END_STOP: "end stop reached",
    0x00200: "range limit reached",
    0x00800: "movement failed",
    0x02000: "positioner overload",
    0x04000: "over temperature",
    0x20000: "positioner fault",
}
FAULTS = 0x02000 | 0x04000 | 0x20000


def state_names(state: int) -> str:
    return ", ".join(name for bit, name in STATE_NAMES.items() if state & bit) or "idle"


class SmarActPositioner:
    def __init__(
        self, line: Any, channel: int, poll: float = 0.4, reference_poll: float = 0.5
    ):
        """*line* sends and queries lines (``transport.TcpLine``). *poll* and
        *reference_poll* are how often a move and a reference run are checked, in
        seconds."""
        self._line = line
        self._channel = channel
        self._poll = poll
        self._reference_poll = reference_poll
        self._stop = threading.Event()
        self.referenced = False

    def identity(self) -> Dict[str, str]:
        return {
            "name": self._line.query(":DEV:NAME?"),
            "serial": self._line.query(":DEV:SNUM?"),
        }

    def errors(self) -> List[str]:
        """The controller's queued errors, which reading clears."""
        count = self._number("SYST:ERR:COUN?")
        return [self._line.query(":SYST:ERR:NEXT?") for _ in range(count)]

    def state(self) -> int:
        return self._number(f"CHAN{self._channel}:STAT?")

    def position(self) -> int:
        return self._number(f"CHAN{self._channel}:POS?")

    def reference(self, limit: int, timeout: float = 120.0) -> None:
        """Drive to the end stop, call it zero, and let no move pass *limit*.

        The run goes towards the end stop with the range limit cleared, so nothing
        but the end stop ends it."""
        channel = self._channel
        self.referenced = False
        self._stop.clear()
        self._send(f"STOP{channel} ")
        if self.state() & MOVING:
            raise ControllerError("the objective keeps moving; nothing was started")
        self._send(f"CHAN{channel}:RLIMIT:MAX 0")
        self._send(f"CHAN{channel}:MMOD {RELATIVE}")
        self._send(f"CHAN{channel}:VEL {TRAVEL_VELOCITY}")
        self._send(f"CHAN{channel}:ACC {ACCELERATION}")
        self._send(f"MOVE{channel} {BEYOND_END_STOP}")
        deadline = time.monotonic() + timeout
        while True:
            if self._stop.is_set():
                raise ControllerError("the objective's reference run was stopped")
            state = self.state()
            if state & END_STOP:
                break
            if state & FAULTS or time.monotonic() > deadline:
                self._send(f"STOP{channel} ")
                raise ControllerError(
                    "the objective did not reach its end stop: " + state_names(state)
                )
            # Sent again each round: one such move does not always reach the stop.
            self._send(f"MOVE{channel} {BEYOND_END_STOP}")
            time.sleep(self._reference_poll)
        self._send(f"CHAN{channel}:POS 0")
        for error in self.errors():
            logger.info(f"The piezo controller reported: {error}")
        self._send(f"CHAN{channel}:RLIMIT:MAX {int(limit)}")
        self.referenced = True

    def move_to(self, target: int) -> int:
        """Move to *target* and wait for it. Returns where the move ended."""
        if not self.referenced:
            raise ControllerError("the objective is not referenced")
        state = self.state()
        if state & MOVING:
            raise ControllerError("the objective keeps moving; nothing was started")
        if state & FAULTS:
            raise ControllerError(f"the objective reports {state_names(state)}")
        target = int(target)
        start = self.position()
        self._stop.clear()
        distance = abs(target - start)
        deadline = (
            time.monotonic()
            + 30
            + distance / TRAVEL_VELOCITY
            + distance / APPROACH_VELOCITY
        )
        slow_from = target * APPROACH_FRACTION
        if target > start and start < slow_from:
            self._start(target, TRAVEL_VELOCITY)
            while True:
                time.sleep(self._poll)
                if self.position() >= slow_from:
                    break
                if not self._running_state(deadline) & MOVING:
                    raise ControllerError(
                        "the objective stopped before its target: "
                        + state_names(self.state())
                    )
        self._start(target, APPROACH_VELOCITY if target > start else TRAVEL_VELOCITY)
        time.sleep(self._poll)
        while self._running_state(deadline) & MOVING:
            time.sleep(self._poll)
        reached = self.position()
        if abs(reached - target) > AT_POSITION_TOLERANCE:
            raise ControllerError(
                f"the objective stopped at {reached} pm, not {target} pm "
                f"({state_names(self.state())})"
            )
        return reached

    def stop(self) -> None:
        """Interrupt a move or a reference run."""
        self._stop.set()
        self._send(f"STOP{self._channel} ")

    def close(self) -> None:
        self.referenced = False
        self._line.close()

    def _start(self, target: int, velocity: int) -> None:
        channel = self._channel
        self._send(f"CHAN{channel}:MMOD {ABSOLUTE}")
        self._send(f"CHAN{channel}:VEL {velocity}")
        self._send(f"CHAN{channel}:ACC {ACCELERATION}")
        self._send(f"MOVE{channel} {target}")

    def _running_state(self, deadline: float) -> int:
        """The state during a move, which a stop, a fault or the deadline ends."""
        if self._stop.is_set():
            raise ControllerError("the objective's move was stopped")
        state = self.state()
        if state & FAULTS or time.monotonic() > deadline:
            self._send(f"STOP{self._channel} ")
            raise ControllerError("the objective's move failed: " + state_names(state))
        return state

    def _send(self, command: str) -> None:
        logger.debug(f"piezo > :{command}")
        self._line.send(":" + command)

    def _number(self, command: str) -> int:
        reply = self._line.query(":" + command)
        try:
            return int(reply)
        except ValueError:
            raise ControllerError(
                f"the piezo controller answered {reply!r} to {command}, not a number"
            ) from None
