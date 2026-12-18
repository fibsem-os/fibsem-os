"""Things that go wrong on the simulator, when the sample settings say so.

``faults`` in the sample settings is a list, one entry per fault::

    faults:
      - {kind: beam_off, beam: ion, at: 3}        # the third FIB image
      - {kind: mill_drift, at: [2, 5], amount: 4e-7}   # a seeded pass from 2 to 5
      - {kind: stage_fails, at: 10}                # the tenth stage move

A fault fires once, on the `at`-th event of the kind it goes with, counted from
the start of the session (for a fault with a `beam`, that beam's events). `at`
as a pair is drawn between the two from the scene's seed. What fired is kept in
``log``, and goes out with the scene's record.

=============  =====  ============================================  =========
kind           event  what happens                                  amount
=============  =====  ============================================  =========
beam_off       image  the beam turns off: black frames until it is  -
               mill   turned on again; a pass mills nothing
current_drop   image  the beam current falls to `amount` of itself  0.3
               mill
charging       image  this frame charges `amount` more              3.0
blank_image    image  this frame is black                           -
noisy_image    image  this frame has `amount` times the noise       6.0
stage_fails    move   the move raises, the stage where it was       -
stage_off      move   the stage lands `amount` m off in x, and      5e-6
                      reads as if it had not
gis_closed     gis    the valve does not open: nothing is laid      -
                      down
mill_drift     mill   this pass drifts `amount` m more, up the      3e-7
                      image
mill_fails     mill   the pass fails with the instrument's error:   -
                      nothing is milled
stage_settling move   the move is refused before it starts, the     -
                      stage still settling (a refusal, not a
                      fault): nothing moved, the next one goes
link_lost      image  the microscope stops answering: this and      -
                      every image, move and pass after it fail
safety_halt    mill   the instrument halts: this and every command  -
                      after it is refused until a person clears it
=============  =====  ============================================  =========

beam_off and current_drop go with an image unless `on: mill` is given;
link_lost may go with a move or a pass, and safety_halt with an image or a
move. A fault that raises says ``message``, or the instrument's own words
(`MESSAGES`).

While ``FIBSEM_SIM_FAULTS_ARMED`` names a file that isn't there, nothing is
counted: an eval run's set-up moves and mills before the agent starts, and
its faults are counted from when the runner makes that file.
"""

import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from fibsem.devices.core import CommandUnavailable

logger = logging.getLogger(__name__)

# kind: (the event it goes with by default, the others it may, its amount)
KINDS = {
    "beam_off": ("image", ("mill",), 0.0),
    "current_drop": ("image", ("mill",), 0.3),
    "charging": ("image", (), 3.0),
    "blank_image": ("image", (), 0.0),
    "noisy_image": ("image", (), 6.0),
    "stage_fails": ("move", (), 0.0),
    "stage_off": ("move", (), 5e-6),
    "gis_closed": ("gis", (), 0.0),
    "mill_drift": ("mill", (), 3e-7),
    "mill_fails": ("mill", (), 0.0),
    "stage_settling": ("move", (), 0.0),
    "link_lost": ("image", ("move", "mill"), 0.0),
    "safety_halt": ("mill", ("image", "move"), 0.0),
}
BEAMS = ("electron", "ion")
KEYS = {"kind", "at", "on", "beam", "amount", "message"}
# What a fault that raises says, unless its entry gives a message
MESSAGES = {
    "stage_fails": "The stage did not complete its move.",
    "mill_fails": "Module is Unavailable (hardware is degraded)",
    "stage_settling": "The stage is still settling from the last move; try again.",
    "link_lost": "No connection to the microscope: the request timed out.",
    "safety_halt": "Chamber pressure out of range",
}
# The fault that lasts: once it fires it goes with every event after it
LASTING = "link_lost"
ARMED_ENV = "FIBSEM_SIM_FAULTS_ARMED"


def armed() -> bool:
    """Whether events count: always, unless ARMED_ENV names a file not yet
    made."""
    path = os.environ.get(ARMED_ENV)
    return not path or os.path.exists(path)


class SimulatedFault(RuntimeError):
    """A command the simulator was set to fail."""


# The kinds that fail their command, as the instrument's own error would
FAILS = ("link_lost", "mill_fails", "stage_fails")
# and all those that stop their command
RAISES = FAILS + ("stage_settling", "safety_halt")


def raise_fired(fired: Dict[str, "Fault"], halt, what: str) -> None:
    """Fail or refuse the command *what* as its fired faults (by kind) say:
    a Safety Halt set on *halt* (the instrument's `SafetyHalt`) refuses it,
    as every command after it; a settling stage refuses it; a fault fails it."""
    if "safety_halt" in fired:
        halt.set(fired["safety_halt"].message)
        halt.check(what)
    for kind in FAILS:
        if kind in fired:
            raise SimulatedFault(fired[kind].message)
    if "stage_settling" in fired:
        raise CommandUnavailable(fired["stage_settling"].message)


@dataclass
class Fault:
    kind: str
    on: str
    at: int
    beam: Optional[str]
    amount: float
    message: str = ""
    fired: bool = False


class Faults:
    """A sample's faults: asked at each event which are due."""

    def __init__(self, entries=None, seed: int = 0) -> None:
        self.faults: List[Fault] = []
        self.counts: Dict[tuple, int] = {}
        self.log: List[dict] = []
        for n, entry in enumerate(entries or []):
            unknown = set(entry) - KEYS
            kind = entry.get("kind")
            if unknown or kind not in KINDS:
                raise ValueError(f"Not a simulator fault: {dict(entry)}")
            event, others, amount = KINDS[kind]
            on = entry.get("on", event)
            beam = entry.get("beam")
            if on not in (event,) + others or beam not in (None,) + BEAMS:
                raise ValueError(f"Not a simulator fault: {dict(entry)}")
            at = entry.get("at", 1)
            if isinstance(at, (list, tuple)):
                rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 59, n])
                at = int(rng.integers(int(at[0]), int(at[1]) + 1))
            amount = float(entry.get("amount", amount))
            message = str(entry.get("message") or MESSAGES.get(kind, ""))
            self.faults.append(Fault(kind, on, int(at), beam, amount, message))

    def due(self, event: str, beam: Optional[str] = None) -> List[Fault]:
        """Count one `event` (an image or a pass of `beam`, a stage move, a
        valve opening) and give the faults that fire on it, and a lasting
        one that fired before it. Nothing counts while not `armed`."""
        if not armed():
            return []
        counts = []
        for key in {(event, None), (event, beam)}:
            self.counts[key] = self.counts.get(key, 0) + 1
            counts.append((key[1], self.counts[key]))
        out = []
        for fault in self.faults:
            if fault.fired or fault.on != event:
                continue
            if (fault.beam, fault.at) not in counts:
                continue
            fault.fired = True
            entry = {
                "kind": fault.kind,
                "on": event,
                "at": fault.at,
                "beam": beam,
                "amount": fault.amount,
                "time": time.time(),
            }
            if fault.message:
                entry["message"] = fault.message
            self.log.append(entry)
            logger.info({"msg": "sim_fault", **entry})
            out.append(fault)
        out += [
            f for f in self.faults if f.kind == LASTING and f.fired and f not in out
        ]
        return out
