"""What a person calls a session on this hub PC, and which they pinned.

The Hub's sidebar lists the recent agents; a person may give one a name of
their own and pin it to the top. Both are the Hub's own notes about a session,
kept in one file beside the sessions (``marks.json``): the session's record
and the agent never see them.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from fibsem.ai.agent.manager import read_json

__all__ = ["FILE", "TITLE_MAX", "Marks"]

FILE = "marks.json"
TITLE_MAX = 80


class Marks:
    """The names and pins of the sessions under *root*."""

    def __init__(self, root: Path) -> None:
        self._path = Path(root) / FILE
        self._lock = threading.Lock()

    def all(self) -> Dict[str, Dict[str, Any]]:
        """``{session_id: {title, pinned}}``, only for sessions with either."""
        found = read_json(self._path)
        return {
            key: row
            for key, row in found.items()
            if isinstance(key, str) and isinstance(row, dict)
        }

    def of(self, session_id: str) -> Dict[str, Any]:
        """``{title, pinned}`` of one session: None and False when unset."""
        row = self.all().get(session_id) or {}
        return {"title": row.get("title") or None, "pinned": bool(row.get("pinned"))}

    def set(
        self,
        session_id: str,
        title: Optional[str] = None,
        pinned: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Name session *session_id* (*title*: an empty one takes the name
        away) or pin it (*pinned*); what is None is left as it is. Returns
        its ``{title, pinned}``."""
        with self._lock:
            rows = self.all()
            row = dict(rows.get(session_id) or {})
            if title is not None:
                row["title"] = " ".join(str(title).split())[:TITLE_MAX]
            if pinned is not None:
                row["pinned"] = bool(pinned)
            row = {key: value for key, value in row.items() if value}
            if row:
                rows[session_id] = row
            else:
                rows.pop(session_id, None)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            partial = self._path.with_suffix(".json.partial")
            partial.write_text(json.dumps(rows, indent=1), encoding="utf-8")
            os.replace(partial, self._path)
        return self.of(session_id)
