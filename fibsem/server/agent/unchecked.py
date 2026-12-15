"""A decision that asks for a second look, made by the agent with none,
flagged on the review list.

The session's playbook names the questions that want one (``second_look``,
`fibsem.ai.agent.review_rules`), and the skills say which subagent to ask. Nothing refuses a decision made without
it: the flag is how the operator finds one. A second look counts when the
session's transcript shows a call to a subagent whose file says it is one
(``checks: second-look``, `fibsem.ai.agent.subagents.CHECKS`) that started
after the question was asked (a task asks one item's question at a time, so
a look started then is this one's).
"""

import logging
from datetime import datetime
from typing import Callable, Optional

from fastapi import Request

from fibsem.ai.agent.files import AgentFiles
from fibsem.api.report import RECORD_ELSEWHERE
from fibsem.server.agent.plan import running_session
from fibsem.server.agent.review import OPTIONS, store_of
from fibsem.server.agent.session import running_playbook
from fibsem.server.agent.transcript import read_runs
from fibsem.util.timestamps import to_datetime
from fibsem.workflows.events.kinds import AGENT_SECOND_LOOK_DUE

logger = logging.getLogger(__name__)

SECOND_LOOK = "second-look"
TITLE = "Decided without a second look"


def second_looks(auth) -> list:
    """The running session's playbook's second looks; none with no session."""
    playbook = running_playbook(auth.agent_session) if running_session(auth) else None
    return list(playbook.second_look) if playbook is not None else []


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
    """Whether *session_id* called a second look at or after *since*."""
    since = since.astimezone()
    for entry in read_runs(folders):
        if entry.get("kind") != "step" or not entry.get("subagent"):
            continue
        if SECOND_LOOK not in (entry.get("checks") or ()):
            continue
        if entry.get("session_id") not in (None, session_id):
            continue
        started = _aware(entry.get("t"))
        if started is not None and started >= since:
            return True
    return False


def flag_unchecked_decision(
    request: Request,
    experiment_path: Callable[[], Optional[str]],
    item_name: str,
    task_name: str,
    asked_at,
    emit: Optional[Callable[..., None]] = None,
) -> Optional[dict]:
    """Put a ``check`` item on the running session's review list when no
    second look ran since the question was asked (*asked_at*). The item
    added, or None. A session whose record an Agent Server keeps is checked
    there: the question goes on the record with *emit*
    (`AGENT_SECOND_LOOK_DUE`). Never raises: a flag must not cost the
    decision."""
    try:
        auth = request.app.state.auth
        session_id = running_session(auth)
        if session_id is None:
            return None
        if (auth.agent_session or {}).get("record_at") == RECORD_ELSEWHERE:
            if emit is not None:
                emit(
                    AGENT_SECOND_LOOK_DUE,
                    {
                        "session_id": session_id,
                        "item_name": item_name,
                        "task_name": task_name,
                        "asked_at": _iso(asked_at),
                    },
                    actor="agent",
                )
            return None
        return flag_in(
            session_id,
            _files(request, experiment_path),
            store_of(request, experiment_path),
            item_name,
            task_name,
            asked_at,
        )
    except Exception:  # noqa: BLE001 - the flag never costs the decision
        logger.warning("could not check the decision's second look", exc_info=True)
        return None


def _iso(value) -> Optional[str]:
    found = _aware(value)
    return found.isoformat(timespec="seconds") if found is not None else None


def flag_in(
    session_id: str, files, store, item_name: str, task_name: str, asked_at
) -> Optional[dict]:
    """`flag_unchecked_decision` over a session's *files* (its transcript)
    and review *store*, wherever they are kept."""
    since = _aware(asked_at)
    if since is None:
        return None
    if checked_since(files.folders(session_id), session_id, since):
        return None
    return store.add(
        session_id,
        {
            "level": "check",
            "title": TITLE,
            "text": (
                f"{item_name}'s question in {task_name} wants a second "
                "look, and was decided with no call to one after it was "
                "asked. Look at the decision before the run goes on."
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
