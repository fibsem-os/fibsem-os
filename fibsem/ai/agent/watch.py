"""``fibsem-mcp watch``: long-poll a running app's events, one line per wake-up.

MCP is request-response: the App Server cannot wake an idle agent, and a
looping ``app_get_events`` tool blocks the agent's turn while it waits. So an
agent runs this as a background process its harness monitors, and each line
it prints wakes the agent. It must never be the actor: run in the foreground,
it would block the agent from acting on what it prints.

    fibsem-mcp watch
    fibsem-mcp watch --since 42          # resume after event 42
    python -m fibsem.ai.agent.mcp.server watch   # where fibsem-mcp is not on PATH

The lines: ``PROPOSAL``, ``PROPOSAL RELEASED``, ``REQUEST`` (the agent's
request decided, finished or cancelled, its suggestions among them),
``COMMAND ENDED`` (unless a caller was waiting for it with
``service_wait_for_run``, so has the end), the instrument kind's own
(`wake_lines`: a FIB-SEM's ``MILL STAGE STARTED``, ``MILL ENDED`` and
``MILL READING``), ``AUTOFOCUS`` and ``ALIGNMENT`` (every one, with
its check: passed, doubtful and why, or unchecked), task ``EVENT`` lines,
``WORKFLOW STARTED``, ``WORKFLOW ENDED``, ``STOPPED`` (the operator stopped
the agent, a run or a mill), ``INTERRUPT`` (the operator cut the agent's
turn short for a message they had sent), ``QUIET`` (a workflow is running
and nothing has been said for a while), ``MESSAGE`` (the operator wrote to
the agent from its card; one still unanswered when the watch starts
is said first; a side question, sent with ``/btw``, says so, and
fibsem-agent answers it outside the agent's turns; one sent with ``/now``
cut the agent's turn short to be said), ``NOTE`` (the operator kept a note on a
grid, or one for the record with ``/note``, which waits for the next turn), ``GAP``, ``RESTARTED``, ``LEVEL`` (the operator
changed the agent level) and ``AGENT OFF``/``AGENT BACK``.

It follows the whole session, not one workflow: the agent starts and stops
workflows itself, and between them it still has to hear the app. A
workflow's end is a line, not the end of the watch, and so is one that stops
without an end event: ``WORKFLOW ENDED (stopped without an end event)``, once
``/app/workflow/status`` says nothing is running. It exits only when the
server cannot be watched (1), or when it is stopped. While the operator has the
agent level at Off the app refuses the agent, but it is still running: the
watch says so once and waits for the level to come back.

An agent only wakes on a line, so a run that goes quiet for ``--quiet-after``
minutes gets one ``QUIET`` line to look at it; the next one waits for
something else to be said first.

It finds the server the way the MCP server does (``--url``/``--token``, the
environment, the discovery file) and follows a restarted server the same way,
on the same transport (`fibsem.client.transport`). It works wherever
fibsem is installed, without the [mcp] extra.
"""

import argparse
import sys
import time
from urllib.parse import quote

from fibsem.ai.agent import aside, wake_lines
from fibsem.ai.agent.aside import ASIDE
from fibsem.ai.agent.wake_lines import item_of
from fibsem.client.transport import Transport
from fibsem.server.access.levels import AgentLevel
from fibsem.util.durations import format_duration_rounded
from fibsem.workflows.actions import ACTION, is_message
from fibsem.workflows.actions import OPERATOR_STOP as STOPPED_NO_REASON
from fibsem.workflows.events import event_id
from fibsem.workflows.events import kinds as event_kinds
from fibsem.workflows.events import payloads as typed

# Kinds that end a workflow: report it, and keep watching. A stalled workflow
# drained with decisions pending; a failed one died outside a task.
WORKFLOW_ENDS = {
    "workflow_completed",
    "workflow_cancelled",
    "workflow_stalled",
    "workflow_failed",
}
# Kinds worth a wake-up line of their own (proposals have theirs).
INTERESTING = {
    "task_started",
    "task_completed",
    "task_failed",
    "task_cancelled",
    "task_skipped",
}


class Wake(str):
    """One wake-up: the line the agent reads, with its ``kind`` and the ids of
    the operator's messages it carries, so nothing reads them back out of the
    text. A task event's kind is the event's (``task_completed``).

    ``facts`` is what the line says that the harness's wake policy reads
    (`wake_policy`): ``ok`` when it went as expected, ``level`` for a level
    it sets, ``run_id`` and ``state`` for a long command's end."""

    kind: str
    message_ids: tuple
    facts: dict

    def __new__(cls, kind: str, text: str, message_ids=(), **facts):
        wake = super().__new__(cls, text)
        wake.kind = kind
        wake.message_ids = tuple(message_ids)
        wake.facts = facts
        return wake


class Aside(Wake):
    """The operator's side question (``/btw``): a ``MESSAGE`` line for an agent
    reading the watch's output, which fibsem-agent answers beside the agent's
    conversation instead (`aside`). ``question`` is the text after ``/btw``."""

    id: str
    question: str

    def __new__(cls, message_id: str, question: str, text: str):
        wake = super().__new__(cls, ASIDE, text, [message_id] if message_id else ())
        wake.id = message_id
        wake.question = question
        return wake


def kinds(lines) -> set:
    """The kinds of the wake-ups among *lines*."""
    return {line.kind for line in lines if isinstance(line, Wake)}


PROPOSAL = "proposal"
PROPOSAL_RELEASED = "proposal_released"
REQUEST = "request"
COMMAND_ENDED = "command_ended"
COMMAND_FAILED = "command_failed"
AUTOFOCUS = "autofocus"
ALIGNMENT = "alignment"
# Another program on this PC is connected to the microscope too.
MICROSCOPE_SHARED = "microscope_shared"
NOTE = "note"
# The operator's note for the record (/note): it wakes the agent for nothing.
RECORD_NOTE = "record_note"
MESSAGE = "message"
PLAN_EDITED = "plan_edited"
CONTEXT_RESET = "context_reset"
# The operator asked for a fresh context (``POST /app/agent/context-reset``).
CONTEXT_RESET_LINE = (
    "CONTEXT RESET ASKED by the operator: at your next quiet moment (between "
    "steps, never during a mill), bring the plan up to date and call "
    "context_reset with your handoff note. Without that tool, tell the operator."
)
LEVEL = "level"
LEVEL_LOWERED = "level_lowered"
# The operator stopped the agent, a run or a mill.
OPERATOR_STOP = "operator_stop"
# The operator cut the agent's turn short for a message already sent
# (*Interrupt now* on one not read yet).
INTERRUPT = "interrupt"
WORKFLOW_STARTED = "workflow_started"
WORKFLOW_ENDED = "workflow_ended"
# A workflow failed, or ended without an end event. One the operator stopped
# is their STOPPED line; one the agent stopped is no news to it.
WORKFLOW_FAILED = "workflow_failed"
QUIET = "quiet"
GAP = "gap"
# The instrument an Agent Server follows was lost or found again.
LINK = "link"
RESTARTED = "restarted"
AGENT_BACK = "agent_back"
SERVER_UNAVAILABLE = "server_unavailable"
SERVER_GONE = "server_gone"
NO_EVENTS = "no_events"
# A poll's failure when nothing answered: the failure says what to check.
UNREACHABLE = "unreachable"
# What the watch says just before it gives up.
LAST_KINDS = {SERVER_UNAVAILABLE, SERVER_GONE, NO_EVENTS}

ENDED = "WORKFLOW ENDED"
NO_END_EVENT_LINE = Wake(WORKFLOW_FAILED, f"{ENDED} (stopped without an end event)")

POLL_S = 25.0  # the server caps a park at 30 s
RETRY_DELAY_S = 5.0
# Two minutes of refusals: an app's restart (close, open, connect) takes more
# than 20 s.
FAILURES_BEFORE_GIVING_UP = 24

GAP_LINE = Wake(
    GAP,
    "GAP: events were lost before they could be read -- re-read /app/workflow/proposals "
    "and /app/workflow/status rather than assuming nothing happened.",
)
# A new event stream: its seqs start again. Nothing was lost, and everything in
# it is news.
RESTARTED_LINE = Wake(
    RESTARTED,
    "RESTARTED: the app restarted (new session); following its events from the start.",
)
# The operator set the level to Off: the app is running but refuses the agent
# (403 agent_off), so the watch waits for the level to come back.
AGENT_OFF = "agent_off"
AGENT_OFF_LINE = Wake(
    AGENT_OFF,
    "AGENT OFF: the operator set the agent level to Off; waiting for it to be raised.",
)
AGENT_BACK_LINE = Wake(
    AGENT_BACK,
    "AGENT BACK: the operator raised the agent level; following events again.",
)
# How long a running workflow may go without a line before the watch wakes the
# agent to look at it, once.
QUIET_S = 20 * 60.0


def _quiet_line(quiet_s):
    return Wake(
        QUIET,
        f"QUIET: the workflow is running and nothing has happened for "
        f"{quiet_s / 60:g} min -- check app_get_status, proposal_list and any "
        "unanswered message, then end your turn. Said once until something happens",
    )


def report_read(client, ids) -> None:
    """Tell the App Server the agent has read the messages *ids*, so the web
    page stops showing them as waiting. Best effort: the watch goes on."""
    if not ids:
        return
    try:
        client.request("POST", "/app/agent/read", json={"ids": ids}, timeout=10.0)
    except Exception:  # noqa: BLE001 - a missed mark never stops the watch
        pass


def _poll(client, since, timeout, after=None):
    """One long-poll: (payload, None), or (None, why it failed). *after* is an
    event id, in place of *since*."""
    cursor = f"after={quote(after)}" if after else f"since={since}"
    try:
        response = client.request(
            "GET",
            f"/app/events?{cursor}&timeout={timeout}",
            timeout=timeout + 10.0,
        )
    except (OSError, ValueError) as error:
        return None, f"{UNREACHABLE} ({error})"
    if response.status_code >= 400:
        if _error_type(response) == AGENT_OFF:
            return None, AGENT_OFF
        return None, f"HTTP {response.status_code}"
    try:
        return response.json(), None
    except ValueError:
        return None, "a reply that is not JSON"


def _error_type(response):
    """A refusal's ``error_type`` (``agent_off``, ``level``), or None."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        return None
    return detail.get("error_type") if isinstance(detail, dict) else None


# The wake-up each event kind gives, every instrument's: from the event, its
# payload as a dict and as its type (`payloads`), and the marked images. None
# for no line. An instrument kind adds its own (`wake_lines`).
LINES: dict = {}


def _on(*kinds):
    def register(line):
        for kind in kinds:
            if kind in LINES:
                raise ValueError(f"{kind} already has a wake-up line")
            LINES[kind] = line
        return line

    return register


@_on(event_kinds.PROPOSAL_HELD)
def _proposal_held(event, data, p, marked):
    return _proposal_line(p.item_name, p.task_name)


@_on(event_kinds.PROPOSAL_RELEASED)
def _proposal_released(event, data, p, marked):
    return Wake(
        PROPOSAL_RELEASED, f"PROPOSAL RELEASED item={p.item_name} task={p.task_name}"
    )


@_on(
    event_kinds.REQUEST_DECIDED,
    event_kinds.REQUEST_FINISHED,
    event_kinds.REQUEST_CANCELLED,
)
def _request(event, data, p, marked):
    return Wake(REQUEST, _request_line(event.get("kind", ""), data))


@_on(event_kinds.COMMAND_ENDED)
def _command_ended(event, data, p, marked):
    """A long command the agent started (a mill, a spot burn) ended."""
    if p.waited:
        return None  # a caller waiting for it (service_wait_for_run) has the end
    line = f"COMMAND ENDED {p.service}.{p.command} run={p.run_id} state={p.state}"
    # The agent's own (its call's labels name its level): it waits for that
    # end, so it is not routine.
    mine = str(event.get("actor") or "").startswith("agent") or ("level" in data)
    return Wake(
        COMMAND_FAILED if p.state == "failed" else COMMAND_ENDED,
        f"{line} ({p.error})" if p.error else line,
        run_id=p.run_id,
        state=p.state,
        ok=p.state == "done" and not mine,
    )


@_on(ACTION)
def _action(event, data, p, marked):
    if event.get("actor") != "operator":
        return None
    if data.get("interrupts"):
        return Wake(
            INTERRUPT,
            f"INTERRUPT the operator stopped your turn so you read their "
            f"message id={data['interrupts']} now",
        )
    if data.get("stops"):
        stopped_agent = data.get("stops") == "agent" and data.get("level")
        facts = {"level": str(data["level"])} if stopped_agent else {}
        return Wake(OPERATOR_STOP, _operator_stop_line(data), **facts)
    return None


@_on(event_kinds.AUTOFOCUS)
def _autofocus(event, data, p, marked):
    return Wake(AUTOFOCUS, _autofocus_line(event, data), ok=_passed(data))


@_on(event_kinds.ALIGNMENT)
def _alignment(event, data, p, marked):
    return Wake(ALIGNMENT, _alignment_line(event, data), ok=_passed(data))


@_on(event_kinds.MICROSCOPE_SHARED)
def _microscope_shared(event, data, p, marked):
    return Wake(MICROSCOPE_SHARED, _shared_line(data))


@_on(event_kinds.NOTE, event_kinds.OPERATOR_MESSAGE)
def _note(event, data, p, marked):
    operator_note = (
        event.get("kind") == event_kinds.NOTE and event.get("actor") == "operator"
    )
    if operator_note and data.get(aside.FOR_RECORD):
        # The operator's /note: for the record, said with the next turn.
        return Wake(
            RECORD_NOTE,
            f"NOTE from the operator, for the record: {data.get('text', '')} "
            "-- not to you and nothing to answer; keep it in mind",
        )
    if operator_note and not is_message(event):
        # A note the operator kept on an item (a grid's note), not to the agent.
        text = " ".join(str(data.get("text", "")).split())
        return Wake(NOTE, f"NOTE from the operator on {data.get('item_name')}: {text}")
    if _is_message(event):
        return _message_line(data, marked)
    return None


@_on(event_kinds.AGENT_PLAN_EDITED)
def _plan_edited(event, data, p, marked):
    sections = ", ".join(str(s) for s in p.sections or [])
    return Wake(PLAN_EDITED, f"PLAN EDITED by the operator: {sections}")


@_on(event_kinds.INSTRUMENT_LINK)
def _instrument_link(event, data, p, marked):
    name = p.instrument or "the instrument"
    away = format_duration_rounded(p.away_s)
    if p.state == "down":
        return Wake(
            LINK,
            f"LINK DOWN: {name} has not answered for {away}; its tools fail "
            "until it is back. Your plan, notes and messages still work, and "
            "a mill already running carries on there.",
        )
    parts = [f"LINK: {name}."]
    if p.state == "back":
        parts = [
            f"LINK BACK: {name} answers again after {away}. Before acting, "
            "check what it did meanwhile (the workflow, the stage, a mill); "
            "never repeat a relative move or a mill unchecked."
        ]
    if p.restarted or p.state == "restarted":
        parts.append("Its app started again: what it did since follows.")
    if p.gap or p.state == "gap":
        parts.append(str(GAP_LINE))
    return Wake(LINK, " ".join(parts))


@_on(event_kinds.AGENT_CONTEXT_RESET_ASKED)
def _context_reset(event, data, p, marked):
    return Wake(CONTEXT_RESET, CONTEXT_RESET_LINE)


@_on(event_kinds.AGENT_LEVEL_SET)
def _level_set(event, data, p, marked):
    line = _level_line(p)
    if not line:
        return None
    return Wake(LEVEL_LOWERED if _lowered(p) else LEVEL, line, level=p.level)


@_on(event_kinds.WORKFLOW_STARTED)
def _workflow_started(event, data, p, marked):
    return Wake(WORKFLOW_STARTED, "WORKFLOW STARTED")


@_on(*WORKFLOW_ENDS)
def _workflow_ended(event, data, p, marked):
    kind = event.get("kind", "")
    detail = p.error or _counts(p.task_counts)
    return Wake(
        WORKFLOW_FAILED if kind == event_kinds.WORKFLOW_FAILED else WORKFLOW_ENDED,
        f"{ENDED} ({kind}: {detail})" if detail else f"{ENDED} ({kind})",
    )


@_on(*INTERESTING)
def _task(event, data, p, marked):
    kind = event.get("kind", "")
    task = p.task_name
    line = f"EVENT {kind} {p.item_name or ''}"
    line = f"{line} {task}" if task else line
    reason = _skip_reason(p) if kind == event_kinds.TASK_SKIPPED else None
    return Wake(kind, f"{line} ({reason})" if reason else line)


def _print_events(events, since, say, marked=None, lines=None):
    """Say the wake-ups (`Wake`) of *events*; returns (new_since, running).

    ``running`` is True when the last workflow event among them started one,
    False when it ended one, and None when there was neither. *marked* keeps
    the images the operator marked, by evidence id, for the messages citing
    them, across calls. *lines* are the instrument kind's own
    (`wake_lines.for_kind`), the FIB-SEM's when None."""
    running = None
    marked = {} if marked is None else marked
    lines = wake_lines.for_kind(None) if lines is None else lines
    for event in events:
        kind = event.get("kind", "")
        since = max(since, event.get("seq", since))
        _keep_marked(event, marked)
        if kind == event_kinds.WORKFLOW_STARTED:
            running = True
        elif kind in WORKFLOW_ENDS:
            running = False
        wake = _wake(event, kind, marked, lines)
        if wake is not None:
            say(wake)
    return since, running


def _wake(event, kind, marked, lines):
    """*event*'s wake-up, or None: every instrument's line for its kind, else
    the instrument kind's own (*lines*)."""
    if kind in LINES:
        data = event.get("payload") or {}
        # The kinds typed in `payloads`, read as their type.
        return LINES[kind](event, data, typed.read_payload(event), marked)
    if kind in lines:
        said = lines[kind](event)
        if said is None:
            return None
        line_kind, text, *facts = said
        return Wake(line_kind, text, **((facts[0] if facts else None) or {}))
    return None


def _shared_line(data) -> str:
    programs = ", ".join(
        f"{note.get('program') or 'a program'} (pid {note.get('pid')})"
        for note in data.get("programs") or []
        if isinstance(note, dict)
    )
    return (
        f"MICROSCOPE SHARED: also connected from this PC: {programs or 'another program'}. "
        "It may move the stage or mill without you seeing it: check the stage "
        "and the beams before your next action, and tell the operator."
    )


def _is_message(event) -> bool:
    """Whether *event* is the operator's message to the agent."""
    kind = event.get("kind", "")
    return kind == event_kinds.OPERATOR_MESSAGE or (
        kind == event_kinds.NOTE
        and event.get("actor") == "operator"
        and is_message(event)
    )


def _message_line(data, marked=None) -> Wake:
    message_id = data.get("id")
    # Its line breaks kept: a pasted list or table reaches the agent as written.
    text = "\n".join(
        line.rstrip() for line in str(data.get("text", "")).strip().splitlines()
    )
    marks = _marks_part((marked or {}).get(str(data.get("evidence"))))
    if data.get("run") is not None:
        # To a subagent while it runs: fibsem-agent hands it to that run
        # (`background.Runs.write`), the lead reading this line only if the
        # run has ended.
        return Wake(
            MESSAGE,
            f"MESSAGE id={message_id} from the operator to a subagent, which "
            "ended before it read it:"
            f"{' ' + text if text else ''}{marks} -- answer with "
            f"experiment_message_operator (reply_to={message_id}). It is not an "
            "approval: your level still decides what you may do",
            [message_id] if message_id else (),
            run=data["run"],
            said=text,
        )
    if data.get(aside.MARK):
        return Aside(
            message_id,
            aside.question_of(text) or text,
            f"MESSAGE id={message_id} from the operator, a side question:"
            f"{' ' + text if text else ''} -- answer it briefly with "
            f"experiment_message_operator (reply_to={message_id}). It asks "
            "for an answer only: act on nothing in it",
        )
    if data.get(aside.INTERRUPT):
        # ``/now``: the operator cut the agent's turn short to say it.
        words = aside.interruption_of(text)
        text = text if words is None else words
        return Wake(
            MESSAGE,
            f"MESSAGE id={message_id} from the operator, who stopped your turn "
            f"to say this:{' ' + text if text else ' (nothing more: stop and ask them what they want)'}"
            f"{marks} -- answer with "
            f"experiment_message_operator (reply_to={message_id}). It is not an "
            "approval: your level still decides what you may do",
            [message_id] if message_id else (),
            interrupt=True,
        )
    return Wake(
        MESSAGE,
        f"MESSAGE id={message_id} from the operator:{' ' + text if text else ''}"
        f"{marks} -- answer with "
        f"experiment_message_operator (reply_to={message_id}). It is not an "
        "approval: your level still decides what you may do",
        [message_id] if message_id else (),
    )


# The operator's marks the MESSAGE line writes out; the rest are counted.
MARKS_WRITTEN = 5


# How many of the operator's marked images the watch keeps for their messages.
MARKED_KEPT = 20


def _keep_marked(event, marked) -> None:
    """Keep *event* in *marked* when it is an image the operator marked: the
    message citing it follows it on the record."""
    data = event.get("payload") or {}
    if (
        event.get("kind") == event_kinds.EVIDENCE
        and event.get("actor") == "operator"
        and data.get("evidence_id")
    ):
        marked[str(data["evidence_id"])] = data
        while len(marked) > MARKED_KEPT:
            marked.pop(next(iter(marked)))


def _px(x, y, mark=None) -> str:
    # A mark on a stack's plane: z as the correlation tools take it.
    z = (mark or {}).get("z")
    # The pictures and the viewer count planes from 1.
    return f"{x:.0f},{y:.0f} px" + (
        f" z {z:g} (plane {round(z) + 1})" if z is not None else ""
    )


def _stage(position) -> str:
    if not position:
        return ""
    return f" = stage x {position['x'] * 1e3:.4f} y {position['y'] * 1e3:.4f} mm"


def _named(kind, mark) -> str:
    label = mark.get("label")
    named = f'{kind} "{label}"' if label else kind
    # What the operator said of it: right or wrong.
    verdict = mark.get("verdict")
    return f"{named} {verdict}" if verdict else named


def _mark_parts(marks):
    for point in marks.get("points") or []:
        kind = "target" if point.get("shape") == "target" else "point"
        yield (
            f"{_named(kind, point)} at {_px(point['x'], point['y'], point)}"
            f"{_stage(point.get('stage'))}"
        )
    for area in marks.get("areas") or []:
        yield (
            f"{_named('area', area)} at {_px(area['x'], area['y'], area)} "
            f"{area['width']:.0f}x{area['height']:.0f} px, centre"
            f"{_stage(area.get('stage')) or ' (no stage)'}"
        )
    for circle in marks.get("circles") or []:
        yield (
            f"{_named('circle', circle)} at {_px(circle['x'], circle['y'], circle)} "
            f"radius {circle['radius']:.0f} px{_stage(circle.get('stage'))}"
        )
    for line in marks.get("lines") or []:
        kind = "arrow" if line.get("arrow") else "line"
        yield (
            f"{_named(kind, line)} from {_px(line['x1'], line['y1'], line)}"
            f"{_stage(line.get('stage1'))} to {_px(line['x2'], line['y2'])}"
            f"{_stage(line.get('stage2'))}"
        )
    for outline in marks.get("outlines") or []:
        xs = [x for x, _ in outline["points"]]
        ys = [y for _, y in outline["points"]]
        yield (
            f"{_named('outline', outline)} of {len(xs)} corners around "
            f"{min(xs):.0f}-{max(xs):.0f},{min(ys):.0f}-{max(ys):.0f} px, centre"
            f"{_stage(outline.get('stage')) or ' (no stage)'}"
        )


# A pick's kind, as the MESSAGE line names it.
_PICK = {
    "points": "point",
    "areas": "area",
    "circles": "circle",
    "lines": "line",
    "outlines": "outline",
}


def _judged_parts(judged):
    """What the operator said of each of the agent's marks it answered."""
    for one in judged or []:
        label = one.get("label")
        name = (
            f'"{label}"'
            if label
            else f"{_PICK.get(one['kind'], 'mark')} {one['index'] + 1}"
        )
        part = f"{name} {one['verdict']}" if one.get("verdict") else name
        moved = one.get("moved_to")
        if moved:
            far = one.get("moved_m")
            how = f"{far * 1e6:.1f} µm" if far else f"{one.get('moved_px', 0):.0f} px"
            part += (
                f", moved {how} to {_px(moved['x'], moved['y'])}"
                f"{_stage(moved.get('stage'))}"
            )
        yield part


def _marks_part(evidence) -> str:
    """The marks of the image the operator sent with a message, written out:
    where each is in the image's pixels (and a stack's plane, z), and, when
    the image says where it was taken, on the stage."""
    if not evidence:
        return ""
    marks = evidence.get("marks") or {}
    parts = list(_mark_parts(marks))
    shown = "; ".join(parts[:MARKS_WRITTEN])
    if len(parts) > MARKS_WRITTEN:
        shown += f"; and {len(parts) - MARKS_WRITTEN} more"
    channels = evidence.get("channels")
    planes = any("z" in mark for kind in marks.values() for mark in kind)
    on = f"{evidence.get('image')}" + (
        f" ({'' if planes else 'max projection of '}{', '.join(channels)})"
        if channels
        else ""
    )
    head = f" -- marks on {on} (evidence {evidence.get('evidence_id')})"
    if not evidence.get("answers"):
        return f"{head}: {shown}" if shown else f"{head}, no marks"
    # Feedback on one of the agent's pictures: what was said of it, then
    # the operator's own marks.
    said = []
    if evidence.get("verdict"):
        said.append(f"the picture {evidence['verdict']}")
    judged = list(_judged_parts(evidence.get("judged")))
    if judged:
        said.append("your marks: " + "; ".join(judged))
    if shown:
        said.append(f"operator's marks: {shown}")
    return (
        f" -- answers your picture (evidence {evidence['answers']}) on {on} "
        f"(evidence {evidence.get('evidence_id')}): " + ("; ".join(said) or "no marks")
    )


def _unanswered(events):
    """The operator's messages among *events* that no note answers yet, oldest
    first: sent while no agent was watching, they wait for the next one."""
    answered = {(e.get("payload") or {}).get("reply_to") for e in events}
    waiting = []
    for event in events:
        data = event.get("payload") or {}
        if _is_message(event) and data.get("id") and data["id"] not in answered:
            waiting.append(data)
    return waiting


def _level_line(p: typed.LevelSet):
    """The operator changed the level. Off has no line here: the agent is
    refused, and the watch says AGENT OFF."""
    try:
        level = AgentLevel(p.level)
    except ValueError:
        return None
    if level is AgentLevel.OFF:
        return None
    return f"LEVEL {level.value} (was {p.previous}): the operator set the agent level"


# The levels from least to most the agent may do.
_RANK = {level: rank for rank, level in enumerate(AgentLevel)}


def _lowered(p: typed.LevelSet) -> bool:
    """Whether the operator set the level lower than it was."""
    try:
        level = AgentLevel(p.level)
        previous = AgentLevel(p.previous)
    except ValueError:
        return False
    return _RANK[level] < _RANK[previous]


def _operator_stop_line(data):
    """The operator stopped something: the agent (down to Watch, its action
    stopped), a run, a task or a mill."""
    line = f"STOPPED by the operator: {data.get('what')}"
    reason = " ".join(str(data.get("reason") or "").split())
    if reason and reason != STOPPED_NO_REASON:
        line += f" ({reason})"
    if data.get("stops") == "agent":
        line += f"; your level is now {data.get('level')}"
        if data.get("stopped"):
            line += f" and {data['stopped']} was stopped"
    return line


def _passed(data) -> bool:
    """Whether an auto function completed and its check passed."""
    check = data.get("check") or {}
    return data.get("status") == "completed" and check.get("verdict") == "passed"


def _check_part(data):
    """How an auto function's result was judged, for its line: `` passed``,
    `` doubtful (why)``, or how it ended when it did not complete."""
    status = data.get("status")
    if status != "completed":
        reason = data.get("error") or data.get("reason")
        return f" status={status}" + (f" ({reason})" if reason else "")
    check = data.get("check") or {}
    verdict = check.get("verdict", "unchecked")
    reasons = check.get("reasons") or []
    return f" {verdict}" + (f" ({'; '.join(reasons)})" if reasons else "")


def _autofocus_line(event, data):
    """An autofocus ended: the beam, the working distance it left and moved
    from, its score and its check, so a bad focus is seen, not trusted."""
    line = f"AUTOFOCUS{item_of(event)} beam={data.get('beam_type')}"
    start, wd = data.get("initial_working_distance"), data.get("working_distance")
    if isinstance(start, (int, float)) and isinstance(wd, (int, float)):
        line += f" wd={start * 1e3:.3f}->{wd * 1e3:.3f} mm"
    if data.get("focus_score") is not None:
        line += f" score={data['focus_score']:.3g}"
    line += _check_part(data)
    return f"{line} path={data['path']}" if data.get("path") else line


def _alignment_line(event, data):
    """An alignment ended: its name, the beam, the last step's shift and
    score, and its check (the methods agree, every step moved)."""
    line = (
        f"ALIGNMENT '{data.get('name')}'{item_of(event)} beam={data.get('beam_type')}"
    )
    steps = data.get("results") or []
    if steps:
        last = steps[-1]
        shift = last.get("shift") or {}
        x, y = shift.get("x"), shift.get("y")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            line += f" shift=({x * 1e9:.0f}, {y * 1e9:.0f}) nm"
        if isinstance(last.get("score"), (int, float)):
            line += f" score={last['score']:.2f}"
    line += _check_part(data)
    return f"{line} path={data['path']}" if data.get("path") else line


def _request_line(kind, data):
    """The agent's request moved on: decided, finished, cancelled."""
    head = f"REQUEST {data.get('request_id')}"
    if kind == event_kinds.REQUEST_CANCELLED:
        return f"{head} cancelled: {data.get('why')}"
    if kind == event_kinds.REQUEST_FINISHED:
        counts = f"{data.get('applied')} of {data.get('of')}"
        # An applied action stopped part way, a mill say.
        if data.get("cancelled"):
            return f"{head} {data.get('status')} ({counts}; run cancelled)"
        return f"{head} {data.get('status')} ({counts} applied)"
    if data.get("outcome") == "rejected":
        reason = data.get("reason")
        return f"{head} rejected" + (f": {reason}" if reason else "")
    return f"{head} approved"


def _skip_reason(p: typed.TaskEvent):
    """``missing_prereqs: Mill Fiducial``: why a task was skipped, and for a
    missing requirement which one."""
    reason = p.skip_reason
    missing = p.missing_prereqs
    if reason and missing:
        return f"{reason}: {', '.join(str(name) for name in missing)}"
    return reason


def _counts(counts):
    """``nothing ran, 2 skipped`` or ``3 completed, 1 failed``: how a completed
    run's tasks ended, so a run that skipped everything does not read as done."""
    if not isinstance(counts, dict):
        return None
    ran = [
        f"{counts[status]} {status}"
        for status in ("completed", "failed")
        if counts.get(status)
    ]
    skipped = [f"{counts['skipped']} skipped"] if counts.get("skipped") else []
    return ", ".join((ran or ["nothing ran"]) + skipped)


def _proposal_line(item_name, task_name):
    return Wake(
        PROPOSAL,
        f"PROPOSAL item={item_name} task={task_name} "
        "-- the run is stopped on a proposal: find it in proposal_list; "
        "decide it at Drive, suggest a decision in a request at Assist",
    )


def _held_proposals(client):
    """The proposals a run is stopped on now, as (item_name, task_name), from
    /app/workflow/status; empty when it cannot say."""
    try:
        response = client.request("GET", "/app/workflow/status", timeout=10.0)
        if response.status_code >= 400:
            return []
        asking = response.json()["workflow"].get("asking") or []
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return []
    return [
        (q.get("item_name"), q.get("task_name")) for q in asking if isinstance(q, dict)
    ]


def _run_is_live(client):
    """Whether /app/workflow/status says a run is going; None when it cannot say."""
    try:
        response = client.request("GET", "/app/workflow/status", timeout=10.0)
        if response.status_code >= 400:
            return None
        return bool(response.json()["workflow"]["running"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def watch(
    client,
    out=None,
    sleep_fn=None,
    poll_s=POLL_S,
    clock=None,
    since=None,
    quiet_s=QUIET_S,
    report_reads=True,
    on_seeded=None,
    after=None,
    on_cursor=None,
    lines=None,
):
    """Watch until the server cannot be watched (1). Workflows starting and
    ending are lines along the way, not the end of the watch.

    ``since`` resumes after that event seq, so a watch restarted after the
    last one returned misses nothing in between; None starts at the tail.
    ``after`` resumes after that event id instead, across an app restart too:
    a ``GAP`` line first when the server no longer has all of what followed.

    ``client`` is httpx-style (``request(method, path, timeout=...)``), in
    practice a `Transport`: a 401 or a refused connection re-reads the
    discovery file once per request, so a restarted app is followed without
    this loop knowing.

    ``quiet_s`` is how long a running workflow may go without a line before
    one ``QUIET`` line; 0 or None never says it.

    With ``report_reads``, a ``MESSAGE`` line marks its message read as it is
    printed: the agent reads it on the wake it makes. fibsem-agent turns it
    off and marks them as the turn carrying them starts.

    Each line said is a `Wake`. ``on_seeded`` is called once the event stream
    first answers: from there on, no line is missed.

    ``on_cursor`` is called with the id of the newest event read, after the
    lines it made were said: a later ``after=`` that id picks up from there.

    ``lines`` are the instrument kind's own (`wake_lines.for_kind`): the
    FIB-SEM's mills when None, as the App Server serves a FIB-SEM.
    """
    say = out or _print_line
    sleep_fn = sleep_fn or time.sleep
    clock = clock or time.monotonic
    said_at = clock()
    nudged = False

    def out(line):
        nonlocal said_at, nudged
        said_at = clock()
        nudged = False
        say(line)
        if report_reads:
            report_read(client, list(getattr(line, "message_ids", ())))

    def moved(events):
        if on_cursor is not None and events:
            last = event_id(events[-1])
            if last:
                on_cursor(last)

    def seeded(snapshot):
        if on_seeded is not None and snapshot.get("available"):
            on_seeded()

    # Seed the cursor at the tail: the buffer outlives workflows, so starting at
    # 0 would replay history -- stale PROPOSAL lines, and a previous workflow's
    # end reported as news.
    snapshot, failure = _poll(client, since=0, timeout=0.0, after=after)
    if failure == AGENT_OFF:
        out(AGENT_OFF_LINE)
        while failure == AGENT_OFF:
            sleep_fn(RETRY_DELAY_S)
            snapshot, failure = _poll(client, since=0, timeout=0.0, after=after)
        if failure is None:
            seeded(snapshot)
            out(AGENT_BACK_LINE)
    elif failure is None:
        seeded(snapshot)
    if failure is not None:
        out(
            Wake(
                SERVER_UNAVAILABLE,
                f"SERVER UNAVAILABLE: /app/events gave {failure}."
                + ("" if failure.startswith(UNREACHABLE) else " Is the app running?"),
            )
        )
        return 1
    if not snapshot.get("available"):
        out(
            Wake(
                NO_EVENTS,
                "NO EVENTS: the server has no event stream, so there is nothing "
                "to watch.",
            )
        )
        return 1
    stream = snapshot.get("stream")
    # Started at the tail, a proposal asked before this watch began is behind
    # the cursor: said below, first, while a run is live.
    held_before = since is None and after is None
    marked = {}
    if after is not None:
        # Everything after it is news, from whichever stream it was in.
        if not snapshot.get("resumed"):
            out(GAP_LINE)
        _print_events(snapshot.get("events", []), 0, out, marked, lines)
        since = snapshot.get("latest_seq") or 0
    elif since is None:
        since = snapshot.get("latest_seq") or 0
    elif (snapshot.get("latest_seq") or 0) < since:
        # Resumed with a seq from before the app restarted.
        out(RESTARTED_LINE)
        since = 0
    # A workflow can end without an end event: one that dies outside a task
    # fires none. So while one is live, /app/workflow/status is the
    # backstop.
    workflow_live = _run_is_live(client) is True
    if workflow_live and held_before:
        # An agent that reconnects to a held run hears what it is held on.
        for item_name, task_name in _held_proposals(client):
            out(_proposal_line(item_name, task_name))
    if held_before:
        # Messages sent while no agent was watching, still unanswered.
        for event in snapshot.get("events", []):
            _keep_marked(event, marked)
        for data in _unanswered(snapshot.get("events", [])):
            out(_message_line(data, marked))
    if held_before or after is not None:
        # Everything up to the snapshot's newest event has been said (or was
        # history before this watch began). A watch resumed by seq has not
        # said the events after that seq yet.
        moved(snapshot.get("events", []))
    checked_at = clock()

    failures = 0
    agent_off = False
    while True:
        payload, failure = _poll(client, since=since, timeout=poll_s)
        if failure == AGENT_OFF:
            # The app is up; its events wait in the buffer for the level to
            # come back, so the cursor holds and nothing is missed.
            if not agent_off:
                out(AGENT_OFF_LINE)
                agent_off = True
            failures = 0
            sleep_fn(RETRY_DELAY_S)
            continue
        if failure is not None:
            # A refusal is usually a restart that has not rewritten the
            # discovery file yet: the next request re-reads it.
            failures += 1
            if failures >= FAILURES_BEFORE_GIVING_UP:
                out(
                    Wake(
                        SERVER_GONE,
                        f"SERVER GONE: /app/events gave {failure}."
                        + (
                            ""
                            if failure.startswith(UNREACHABLE)
                            else " The app has stopped."
                        ),
                    )
                )
                return 1
            sleep_fn(RETRY_DELAY_S)
            continue
        failures = 0
        if agent_off:
            out(AGENT_BACK_LINE)
            agent_off = False

        if not payload.get("available"):
            out(
                Wake(
                    NO_EVENTS,
                    "NO EVENTS: the server's event stream went away. Stopping.",
                )
            )
            return 1

        latest = payload.get("latest_seq") or 0
        restarted = payload.get("stream") != stream
        stream = payload.get("stream")
        if latest < since or restarted:
            # A new stream (the app restarted with a fresh buffer): its seqs
            # start again, and this cursor would wait past all of them. All
            # of it is news, since it began after this watch did. (A server
            # that names no stream is told by its seqs going back.)
            out(RESTARTED_LINE)
            since = 0
            continue
        oldest = payload.get("oldest_available")
        if oldest is not None and oldest > since + 1:
            # Eviction ate events between polls; continuity is broken.
            out(GAP_LINE)

        events = payload.get("events", [])
        since, running = _print_events(events, since, out, marked, lines)
        moved(events)
        since = max(since, latest)
        if running is not None:
            workflow_live = running
            checked_at = clock()

        # Asked on a quiet poll, and at least once a poll on a busy one.
        if workflow_live and (not events or clock() - checked_at >= poll_s):
            checked_at = clock()
            if _run_is_live(client) is False:
                # An end event may have landed since the poll: report that
                # one rather than the fallback.
                last, failure = _poll(client, since=since, timeout=0.0)
                running = None
                if failure is None and last.get("available"):
                    since, running = _print_events(
                        last.get("events", []), since, out, marked, lines
                    )
                    moved(last.get("events", []))
                if running is None:
                    out(NO_END_EVENT_LINE)
                    running = False
                workflow_live = running

        if quiet_s and workflow_live and not nudged and clock() - said_at >= quiet_s:
            out(_quiet_line(quiet_s))
            nudged = True


def _print_line(line):
    print(line, flush=True)


def connect(url=None, token=None, transport=Transport):
    """A *transport* to the server, or None when no server is known."""
    try:
        return transport(url, token)
    except OSError:  # ServerUnreachable: none found
        return None


def main(argv=None):
    """``fibsem-mcp watch``; returns the exit code."""
    from fibsem.ai.agent.mcp.server import _NO_SERVER_MSG

    parser = argparse.ArgumentParser(
        prog="fibsem-mcp watch",
        description="Print one line per app event worth waking an agent for.",
    )
    parser.add_argument("--url", default=None, help="Server URL")
    parser.add_argument("--token", default=None, help="Bearer token")
    parser.add_argument(
        "--since",
        type=int,
        default=None,
        help="Print events after this seq (default: only new ones)",
    )
    parser.add_argument(
        "--after",
        default=None,
        metavar="ID",
        help="Print events after this event id, across an app restart too",
    )
    parser.add_argument(
        "--quiet-after",
        type=float,
        default=QUIET_S / 60,
        metavar="MIN",
        help=f"Wake the agent once when a running workflow has said nothing for "
        f"this many minutes; 0 never does (default {QUIET_S / 60:g})",
    )
    args = parser.parse_args(argv)

    # Item names can carry operator-typed text; never let an exotic character
    # kill the watch on a cp1252 console.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass

    client = connect(args.url, args.token)
    if client is None:
        _print_line(f"NO SERVER: {_NO_SERVER_MSG}")
        return 1
    try:
        return watch(
            client,
            since=args.since,
            quiet_s=args.quiet_after * 60,
            after=args.after,
        )
    except KeyboardInterrupt:
        return 1
    finally:
        client.close()
