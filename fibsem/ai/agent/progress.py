"""The operator's ``/status`` table: the work done and left, made from the
App Server's record, not from the agent's memory.

`table` builds it from the answers of a few reads (the experiment summary,
its protocol, the task history, the workflow status and the agent's plan);
`read` makes those reads on a client. The side answer to ``/status``
(`fibsem.ai.agent.aside`) adds it below the agent's own summary, so the counts
stay right even when the summary is old or does not come at all. Needs nothing
from the SDK at import.
"""

import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

# The reads the table is made from, by what it calls them.
READS = {
    "summary": "/app/experiment",
    "protocol": "/app/experiment/protocol",
    "history": "/app/experiment/task_history",
    "status": "/app/workflow/status",
    "plan": "/app/agent/plan",
}
# Most task rows in the table; past that the last line says how many more.
MOST_ROWS = 12
# A task run that leaves nothing more for that task to do on its item.
_DONE = "Completed"
_NOT_NEEDED = "Skipped"
HEADING = "**Progress** (from the experiment record)"


def read(client, timeout: float = 10.0) -> Dict[str, Any]:
    """The answers `table` needs, each by its name in `READS`; a read that
    failed or was refused is left out. Best effort: nothing here raises."""
    found: Dict[str, Any] = {}
    for name, path in READS.items():
        try:
            response = client.request("GET", path, timeout=timeout)
            if response.status_code != 200:
                continue
            answer = response.json()
        except Exception:  # noqa: BLE001 - a missing read leaves its part out
            log.debug("Status read %s failed.", path, exc_info=True)
            continue
        if isinstance(answer, dict):
            found[name] = answer
    return found


def _rows(answer: Any) -> List[Dict[str, Any]]:
    items = answer.get("items") if isinstance(answer, dict) else None
    return [r for r in items or [] if isinstance(r, dict)]


def _protocol_tasks(protocol: Any) -> List[str]:
    """The protocol's task names, in order."""
    tasks = protocol.get("tasks") if isinstance(protocol, dict) else None
    names = [t.get("name") for t in tasks or [] if isinstance(t, dict)]
    return [n for n in names if isinstance(n, str) and n]


def _other_tasks(planned: List[str], history: List[Dict[str, Any]]) -> List[str]:
    """The tasks the history ran that the protocol does not list, in the
    order they first ran: run by hand, so nothing is left of them."""
    names: List[str] = []
    for row in history:
        name = row.get("task_name")
        if isinstance(name, str) and name and name not in planned + names:
            names.append(name)
    return names


def _cell(text: str) -> str:
    """*text* safe in a table cell: one line, no pipes."""
    return " ".join(str(text).replace("|", "/").split())


def _now_line(status: Any) -> Optional[str]:
    workflow = status.get("workflow") if isinstance(status, dict) else None
    if not isinstance(workflow, dict) or not workflow.get("running"):
        return None
    task, item = workflow.get("current_task"), workflow.get("current_item")
    if not task:
        return f"Running ({workflow.get('phase') or 'running'})."
    line = f"Running {task}" + (f" on {item}" if item else "")
    position, total = workflow.get("queue_position"), workflow.get("queue_total")
    if position and total:
        line += f", {position} of {total} in the queue"
    return line + "."


def _plan_line(plan: Any) -> Optional[str]:
    steps = plan.get("steps") if isinstance(plan, dict) else None
    if not steps:
        return None
    done = sum(1 for s in steps if isinstance(s, dict) and s.get("done"))
    return f"Plan steps: {done} of {len(steps)} done."


class Counts:
    """Each task's items done and settled, from the experiment summary's
    *items* and the task *history* (rows as their routes answer them)."""

    def __init__(self, items: List[Dict[str, Any]], history: List[Dict[str, Any]]):
        self.names = {r.get("item_name") for r in items}
        self.failed = {r.get("item_name") for r in items if r.get("is_failure")}
        self.done: Dict[str, set] = {}
        self.settled: Dict[str, set] = {}
        for row in history:
            if row.get("item_name") not in self.names:
                continue
            task, status = row.get("task_name"), row.get("task_status")
            if status == _DONE:
                self.done.setdefault(task, set()).add(row["item_name"])
            if status in (_DONE, _NOT_NEEDED):
                self.settled.setdefault(task, set()).add(row["item_name"])

    def of(self, task: str) -> Dict[str, int]:
        """*task*'s items done and left (still in the run, not settled)."""
        left = self.names - self.failed - self.settled.get(task, set())
        return {"done": len(self.done.get(task, ())), "left": len(left)}


def table(reads: Dict[str, Any]) -> Optional[str]:
    """The ``/status`` table as Markdown, from *reads* (`read`'s answer): a
    row per task with the items done and left, then a line each for the
    items, what runs now and the plan's steps. None when there is nothing to
    show (no experiment open and no plan steps).

    Done counts the items with a completed run of the task. Left counts the
    items still in the run (not failed) with no completed or skipped run; a
    task outside the protocol has none left."""
    items = _rows(reads.get("summary"))
    history = _rows(reads.get("history"))
    blocks: List[str] = []
    if items:
        counts = Counts(items, history)
        names, failed = counts.names, counts.failed
        done = counts.done
        planned = _protocol_tasks(reads.get("protocol"))
        tasks = planned + _other_tasks(planned, history)
        if tasks:
            rows = ["| Task | Done | Left |", "|---|---|---|"]
            for task in tasks[:MOST_ROWS]:
                left = str(counts.of(task)["left"]) if task in planned else "–"
                rows.append(f"| {_cell(task)} | {len(done.get(task, ()))} | {left} |")
            if len(tasks) > MOST_ROWS:
                rows.append(f"| {len(tasks) - MOST_ROWS} more tasks | | |")
            blocks.append("\n".join(rows))
        count = f"{len(names)} item{'s' if len(names) != 1 else ''}"
        blocks.append(f"{count} in the experiment, {len(failed)} failed.")
    for line in (_now_line(reads.get("status")), _plan_line(reads.get("plan"))):
        if line:
            blocks.append(line)
    if not blocks:
        return None
    # A block a paragraph: the chat's Markdown runs single lines together.
    return "\n\n".join([HEADING] + blocks)
