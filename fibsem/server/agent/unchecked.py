"""A Setup placement the agent decided with no second look, flagged on the
review list.

The skills ask for the quick reviewer, and the Verifier where they say, on
a placement before its alignment area is decided. Nothing refuses a
decision made without them: the flag is how the operator finds one. A
check counts when the session's transcript shows an ``autolamella-reviewer``
or ``autolamella-verifier`` call that started after the alignment area was
asked (Setup places one site at a time, so a check started then is this
site's).
"""

import logging
from datetime import datetime
from typing import Callable, Optional

from fastapi import Request

from fibsem.server.agent.files import AgentFiles
from fibsem.server.agent.plan import running_session
from fibsem.server.agent.review import OPTIONS, store_of
from fibsem.server.agent.transcript import read_runs
from fibsem.util.timestamps import to_datetime

logger = logging.getLogger(__name__)

CHECKERS = ("autolamella-reviewer", "autolamella-verifier")
TITLE = "Placement decided without a check"


def _files(request: Request, experiment_path: Callable[[], Optional[str]]):
    files = getattr(request.app.state, "agent_files", None)
    if files is None:
        files = request.app.state.agent_files = AgentFiles(experiment_path)
    return files


def _aware(value) -> Optional[datetime]:
    found = to_datetime(value)
    # a naive time is this machine's, as the record writes them
    return found.astimezone() if found is not None else None


def checked_since(folders, session_id: str, since: datetime) -> bool:
    """Whether *session_id* called a checker at or after *since*."""
    since = since.astimezone()
    for entry in read_runs(folders):
        if entry.get("kind") != "step" or entry.get("subagent") not in CHECKERS:
            continue
        if entry.get("session_id") not in (None, session_id):
            continue
        started = _aware(entry.get("t"))
        if started is not None and started >= since:
            return True
    return False


def flag_unchecked_placement(
    request: Request,
    experiment_path: Callable[[], Optional[str]],
    item_name: str,
    task_name: str,
    asked_at,
) -> Optional[dict]:
    """Put a ``check`` item on the running session's review list when no
    checker ran since the placement was asked (*asked_at*). The item added,
    or None. Never raises: a flag must not cost the decision."""
    try:
        session_id = running_session(request.app.state.auth)
        since = _aware(asked_at)
        if session_id is None or since is None:
            return None
        folders = _files(request, experiment_path).folders(session_id)
        if checked_since(folders, session_id, since):
            return None
        store = store_of(request, experiment_path)
        return store.add(
            session_id,
            {
                "level": "check",
                "title": TITLE,
                "text": (
                    f"{item_name}'s alignment area was decided in {task_name} "
                    "with no quick reviewer or Verifier call after it was "
                    "asked. Look at the placement before it is milled."
                ),
                "about": item_name,
                "item_name": item_name,
                "task_name": task_name,
                "images": [],
                "marks": {},
                "facts": [],
                "options": list(OPTIONS),
            },
        )
    except Exception:  # noqa: BLE001 - the flag never costs the decision
        logger.warning("could not check the placement's second look", exc_info=True)
        return None
