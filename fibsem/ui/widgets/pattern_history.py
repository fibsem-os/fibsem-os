"""Undo and redo for the patterns of the milling stages shown on the canvas.

Holds whole snapshots of the stages' patterns: one is recorded before each
change made on the canvas (a move, a resize), and undo puts the patterns back
as they were. The history belongs to the stages it was recorded on, and is
cleared when other stages are shown.
"""

from __future__ import annotations

import copy
from typing import List, Optional, Sequence, Tuple

# The most changes kept to undo.
LIMIT = 50

_Snapshot = Tuple[Tuple[int, ...], list]  # the stages' ids, and their patterns


def _snapshot(stages: Sequence) -> _Snapshot:
    return tuple(id(s) for s in stages), [copy.deepcopy(s.pattern) for s in stages]


class PatternHistory:
    def __init__(self) -> None:
        self._undo: List[_Snapshot] = []
        self._redo: List[_Snapshot] = []

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()

    def record(self, stages: Sequence) -> None:
        """Before a change: keep the patterns as they are now, to undo to."""
        self._undo.append(_snapshot(stages))
        del self._undo[:-LIMIT]
        self._redo.clear()

    def drop_if_unchanged(self, stages: Sequence) -> None:
        """After a change: forget the record it made if nothing changed (a
        click, or a drag that went nowhere)."""
        if self._undo and self._undo[-1] == _snapshot(stages):
            self._undo.pop()

    def undo(self, stages: Sequence) -> Optional[list]:
        """The patterns to put back for an undo, or None with nothing to undo."""
        return self._step(stages, self._undo, self._redo)

    def redo(self, stages: Sequence) -> Optional[list]:
        return self._step(stages, self._redo, self._undo)

    def _step(self, stages: Sequence, source: list, target: list) -> Optional[list]:
        if not source:
            return None
        ids, patterns = source[-1]
        if ids != tuple(id(s) for s in stages):  # other stages now: start over
            self.clear()
            return None
        source.pop()
        target.append(_snapshot(stages))
        return copy.deepcopy(patterns)
