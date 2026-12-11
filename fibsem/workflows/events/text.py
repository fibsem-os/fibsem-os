"""What an event record says, in words: one describer for every reader.

`describe` gives a record's label, detail, a quieter note and an error. The App
Server sends it with each record when asked (``/app/events?text=true``), and the
web Events page shows it rather than reading payloads itself.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Mapping, Optional

from fibsem.util.durations import format_duration_rounded
from fibsem.workflows.events import kinds as k

Text = Dict[str, Any]
# Each legacy question as raised, by "<session>:<question_id>", so its answer can
# say what was asked and which button.
Asked = Dict[str, Mapping[str, Any]]


def note_asked(asked: Asked, record: Mapping[str, Any]) -> None:
    payload = record.get("payload") or {}
    if record.get("kind") == k.PROMPT_RAISED and isinstance(payload, dict):
        asked[f"{record.get('session') or ''}:{payload.get('question_id')}"] = payload


def with_text(
    record: Mapping[str, Any], asked: Optional[Asked] = None
) -> Dict[str, Any]:
    """*record* with its ``text`` and ``group``: a copy, never the buffer's own."""
    return {
        **record,
        "text": describe(record, asked),
        "group": k.group_of(str(record.get("kind") or "")),
    }


def _join(*parts: Any) -> str:
    return " · ".join(
        str(p) for p in parts if p is not None and p != "" and p is not False
    )


def _num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _um(value: Any) -> str:
    return f"{value * 1e6:.2f} µm" if _num(value) else "?"


def _signed(value: Any) -> Optional[str]:
    if not _num(value):
        return None
    return f"{'+' if value >= 0 else '−'}{abs(value * 1e6):.2f} µm"


def _file_name(path: Any) -> str:
    return str(path or "").replace("\\", "/").split("/")[-1]


def _cites(p: Mapping[str, Any]) -> Optional[str]:
    return f"evidence {p['evidence']}" if p.get("evidence") else None


def _position(at: Any) -> str:
    if not isinstance(at, dict):
        return ""
    parts = [f"{a} {_um(at[a])}" for a in ("x", "y", "z") if _num(at.get(a))]
    parts += [f"{a} {math.degrees(at[a]):.1f}°" for a in ("r", "t") if _num(at.get(a))]
    return " · ".join(parts)


def _text(label: str, **fields: Any) -> Text:
    """Leaves out the empty fields, as the page would not show them."""
    out: Text = {"label": label}
    for key, value in fields.items():
        if value not in (None, "", False):
            out[key] = value
    return out


def _stage_move(p: Mapping[str, Any]) -> Text:
    r = p.get("request") or {}
    failed = (
        {"error": f"failed: {p['error']}", "failed": True} if p.get("error") else {}
    )
    move = p.get("move")
    if move in ("stable_move", "vertical_move"):
        return _text(
            "moved stage",
            detail=_join(move.replace("_", " ", 1), r.get("beam_type")),
            note=_join(_signed(r.get("dx")), _signed(r.get("dy"))),
            **failed,
        )
    if move == "move_to_orientation":
        return _text(
            "moved stage", detail=f"to the {r.get('orientation')} orientation", **failed
        )
    if move == "move_to_milling_angle":
        # The record keeps radians, the stage's own unit.
        angle = r.get("milling_angle")
        shown = f" {math.degrees(angle):.1f}°" if _num(angle) else ""
        return _text("moved stage", detail=f"to milling angle{shown}", **failed)
    return _text(
        "moved stage",
        detail=str(move or "move").replace("_", " "),
        note=_position(r.get("position") or r.get("stage_position")),
        **failed,
    )


def _plain(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


Payload = Mapping[str, Any]
Say = Callable[[Payload, Payload, Asked], Text]
# What each kind says, from its payload, the record and the questions asked so
# far. A kind missing here says its plain fields (`_fields`).
_SAYS: Dict[str, Say] = {}


def _says(*kinds: str) -> Callable[[Say], Say]:
    def register(say: Say) -> Say:
        for kind in kinds:
            if kind in _SAYS:
                raise ValueError(f"{kind} already has a describer")
            _SAYS[kind] = say
        return say

    return register


def _label(label: str, **fields: Any) -> Say:
    """A describer that always says *label*, with *fields* named from the payload."""

    def say(p: Payload, record: Payload, asked: Asked) -> Text:
        return _text(label, **{name: p.get(key) for name, key in fields.items()})

    return say


@_says(k.PROMPT_RAISED)
def _prompt_raised(p: Payload, record: Payload, asked: Asked) -> Text:
    positive, negative = p.get("positive"), p.get("negative")
    choice = f"{positive}{f' or {negative}' if negative else ''}" if positive else None
    return _text("asked", detail=p.get("message") or p.get("type"), note=choice)


@_says(k.PROMPT_ANSWERED)
def _prompt_answered(p: Payload, record: Payload, asked: Asked) -> Text:
    q = asked.get(f"{record.get('session') or ''}:{p.get('question_id')}") or {}
    yes = p.get("response")
    button = (q.get("positive") if yes else q.get("negative")) or (
        "yes" if yes else "no"
    )
    return _text(
        "answered",
        detail=_join(q.get("message") or p.get("type"), button),
        note=_join(
            p.get("adjusted") and "adjusted",
            p.get("suggested_by") and f"suggested by {p.get('suggested_by')}",
        ),
    )


@_says(k.PROMPT_SUGGESTED)
def _prompt_suggested(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text(
        "suggested",
        detail=_join(p.get("type"), "yes" if p.get("response") else "no"),
        note=p.get("reason"),
    )


_says(k.PROMPT_CANCELLED)(_label("withdrawn", detail="type"))
_says(k.PROMPT_SUGGESTION_DISMISSED)(
    _label("suggestion dismissed", detail="type", note="reason")
)


@_says(k.PROPOSAL_HELD, k.QUESTION_ASKED)
def _proposal_held(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text("proposal held", detail="the run waits on a proposal")


_says(k.PROPOSAL_RELEASED, k.QUESTION_RELEASED)(_label("proposal released"))


@_says(k.PROPOSAL_ASKED)
def _proposal_asked(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text(
        "proposed",
        detail=p.get("field") or p.get("kind") or p.get("type"),
        note=_cites(p),
    )


@_says(k.PROPOSAL_DECIDED)
def _proposal_decided(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text(
        "decided", detail=_join(p.get("field") or p.get("kind"), p.get("outcome"))
    )


@_says(k.REVIEW_DECIDED)
def _review_decided(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text(
        "reviewed",
        detail=_join(p.get("field"), p.get("outcome") or p.get("decision")),
    )


@_says(k.ACTION)
def _action(p: Payload, record: Payload, asked: Asked) -> Text:
    if p.get("stops"):
        return _text(
            "stopped",
            detail=f"{p.get('target') or p.get('what')}{' (its own)' if p.get('own') else ''}",
            note=p.get("reason") or p.get("via"),
        )
    if p.get("refused"):
        return _text(
            "refused",
            detail=p.get("what"),
            note=f"{p.get('error_type')} at {p.get('level')}",
        )
    ok = bool(p.get("ok"))
    return _text(
        "did" if ok else "failed",
        detail=p.get("what"),
        note=_join(p.get("request_id") and f"request {p.get('request_id')}", _cites(p)),
        error=None if ok else (p.get("error_type") or p.get("status")),
        failed=not ok,
    )


@_says(k.NOTE)
def _note(p: Payload, record: Payload, asked: Asked) -> Text:
    message = (
        p.get("to")
        or p.get("reply_to")
        or (record.get("actor") == "operator" and p.get("id"))
    )
    return _text(
        "message" if message else "note",
        detail=_join(p.get("text"), p.get("item_name")),
        note=_cites(p),
    )


@_says(k.EVIDENCE)
def _evidence(p: Payload, record: Payload, asked: Asked) -> Text:
    own = " (the agent's own)" if p.get("uploaded") else ""
    return _text(
        "evidence",
        detail=f"{_file_name(p.get('image'))}{own}",
        note=p.get("evidence_id"),
    )


@_says(k.AGENT_NOTE)
def _agent_note(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text("message" if p.get("reply_to") else "note", detail=p.get("text"))


_says(k.OPERATOR_MESSAGE)(_label("message", detail="text"))


@_says(k.AGENT_MESSAGES_READ)
def _messages_read(p: Payload, record: Payload, asked: Asked) -> Text:
    ids = p.get("ids") or []
    many = isinstance(ids, list) and len(ids) > 1
    return _text(
        "read",
        detail="The agent read your messages"
        if many
        else "The agent read your message",
    )


@_says(k.AGENT_PLAN_EDITED)
def _plan_edited(p: Payload, record: Payload, asked: Asked) -> Text:
    sections = p.get("sections") or []
    return _text("plan edited", detail=", ".join(map(str, sections)) or None)


@_says(k.AGENT_CONTEXT_RESET_ASKED)
def _context_reset(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text("context reset", detail="You asked the agent for a fresh context")


@_says(k.INSTRUMENT_LINK)
def _instrument_link(p: Payload, record: Payload, asked: Asked) -> Text:
    name = p.get("instrument") or "the instrument"
    state = p.get("state")
    if state == "down":
        return _text("link down", detail=f"{name} is out of reach", failed=True)
    if state == "back":
        away = format_duration_rounded(p.get("away_s"))
        return _text("link back", detail=f"{name} answers again after {away}")
    if state == "restarted":
        return _text("app restarted", detail=f"{name}'s app started again")
    return _text("events lost", detail=f"some of {name}'s events were lost")


@_says(k.AGENT_SAMPLE_SET)
def _sample_set(p: Payload, record: Payload, asked: Asked) -> Text:
    was, sample = p.get("was"), p.get("sample")
    return _text("sample", detail=f"{was} → {sample}" if was else sample)


@_says(k.AGENT_STOP)
def _agent_stop(p: Payload, record: Payload, asked: Asked) -> Text:
    own = " (its own)" if p.get("own") else ""
    return _text(
        "stopped",
        detail=f"{p.get('what') or p.get('action')}{own}",
        note=p.get("reason"),
    )


@_says(k.AGENT_SESSION_BUDGET)
def _budget(p: Payload, record: Payload, asked: Asked) -> Text:
    budget, spent = p.get("budget_usd"), p.get("spent_usd")
    used = round(100 * spent / budget) if _num(budget) and budget and _num(spent) else 0
    shown = budget if isinstance(budget, int) else f"{float(budget or 0):.2f}"
    return _text("budget", detail=f"The agent has used {used}% of its ${shown} budget")


@_says(k.AGENT_CALLED)
def _agent_called(p: Payload, record: Payload, asked: Asked) -> Text:
    if p.get("ok"):
        return _text("called", detail=p.get("action"), note=f"at {p.get('level')}")
    return _text(
        "call failed",
        detail=p.get("action"),
        note=f"at {p.get('level')}",
        error=p.get("error_type") or p.get("status"),
        failed=True,
    )


@_says(k.AGENT_REFUSED)
def _agent_refused(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text(
        "refused",
        detail=p.get("action"),
        note=f"{p.get('error_type')} at {p.get('level')}",
    )


@_says(k.REQUEST_RAISED)
def _request_raised(p: Payload, record: Payload, asked: Asked) -> Text:
    tools = ", ".join(
        str(a.get("tool")) for a in p.get("actions") or [] if isinstance(a, dict)
    )
    return _text("requested", detail=tools, note=p.get("reason"))


@_says(k.REQUEST_DECIDED)
def _request_decided(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text(
        "rejected" if p.get("outcome") == "rejected" else "approved",
        detail=f"request {p.get('request_id')}",
        note=p.get("reason"),
    )


@_says(k.REQUEST_APPLIED)
def _request_applied(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text("applied", detail=f"request {p.get('request_id')}")


@_says(k.REQUEST_FINISHED)
def _request_finished(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text(
        "finished",
        detail=f"request {p.get('request_id')} · {p.get('status')}",
        note=f"{p.get('applied')} of {p.get('of')} applied",
    )


@_says(k.REQUEST_CANCELLED)
def _request_cancelled(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text(
        "cancelled", detail=f"request {p.get('request_id')}", note=p.get("why")
    )


_says(k.TASK_STARTED)(_label("started", detail="task_name"))
_says(k.TASK_COMPLETED)(_label("completed", detail="task_name"))
_says(k.TASK_CANCELLED)(_label("stopped", detail="task_name"))


@_says(k.TASK_FAILED)
def _task_failed(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text("failed", detail=p.get("task_name"), error=p.get("error"), failed=True)


@_says(k.TASK_SKIPPED)
def _task_skipped(p: Payload, record: Payload, asked: Asked) -> Text:
    missing = p.get("missing_prereqs")
    reason = p.get("skip_reason")
    note = f"{reason}: {', '.join(map(str, missing))}" if missing else reason
    return _text("skipped", detail=p.get("task_name"), note=note)


@_says(k.TASK_STEP)
def _task_step(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text("step", detail=p.get("display_message") or p.get("step"))


_says(k.WORKFLOW_STARTED)(_label("run started"))
_says(k.WORKFLOW_COMPLETED)(_label("run completed"))
_says(k.WORKFLOW_CANCELLED)(_label("run stopped"))
_says(k.ITEM_COMPLETED)(_label("item done"))
_says(k.EXPERIMENT_COMPLETED)(_label("experiment done"))


@_says(k.WORKFLOW_STALLED)
def _workflow_stalled(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text("run stalled", error=p.get("error"), failed=True)


@_says(k.WORKFLOW_FAILED)
def _workflow_failed(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text("run failed", error=p.get("error"), failed=True)


@_says(k.WORKFLOW_CHANGED)
def _workflow_changed(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text("setting", detail=f"{p.get('field')} → {_plain(p.get('value'))}")


@_says(k.EDIT)
def _edit(p: Payload, record: Payload, asked: Asked) -> Text:
    item = p.get("item")
    name = item.get("name") if isinstance(item, dict) else None
    return _text(
        "edited",
        detail=_join(name, p.get("task"), p.get("target")),
        note=p.get("via"),
    )


@_says(k.STAGE_MOVED)
def _stage_moved(p: Payload, record: Payload, asked: Asked) -> Text:
    return _stage_move(p)


_says(k.BEAM_SHIFTED)(_label("beam shift", detail="beam_type"))
_says(k.ALIGNMENT)(_label("alignment", detail="status"))


@_says(k.IMAGE_ACQUIRED, k.FM_IMAGE_ACQUIRED)
def _image(p: Payload, record: Payload, asked: Asked) -> Text:
    hfw = p.get("hfw")
    fm = "FM" if record.get("kind") == k.FM_IMAGE_ACQUIRED else ""
    return _text(
        "image",
        detail=_join(
            p.get("beam_type") or fm, f"{hfw * 1e6:.0f} µm" if _num(hfw) else None
        ),
        note=_file_name(p.get("path")) if p.get("path") else None,
    )


@_says(k.MILLING)
def _milling(p: Payload, record: Payload, asked: Asked) -> Text:
    failed = p.get("status") == "failed"
    return _text(
        "milling",
        detail=_join(p.get("milling_task_name"), None if failed else p.get("status")),
        note=p.get("reason"),
        error="failed" if failed else None,
        failed=failed,
    )


@_says(k.MILLING_STAGE_STARTED)
def _milling_stage(p: Payload, record: Payload, asked: Asked) -> Text:
    stage = p.get("stage")
    stage_name = stage.get("name") if isinstance(stage, dict) else None
    return _text(
        "milling stage", detail=p.get("name") or p.get("stage_name") or stage_name
    )


@_says(k.AUTOFOCUS)
def _autofocus(p: Payload, record: Payload, asked: Asked) -> Text:
    return _text("autofocus", detail=_join(p.get("beam_type"), p.get("method")))


def _fields(kind: str, p: Mapping[str, Any]) -> Text:
    """A kind with no describer: its plain fields, briefly."""
    brief = [
        f"{key} {_plain(value)}"
        for key, value in p.items()
        if value is None or isinstance(value, (str, int, float, bool))
    ][:4]
    return _text(kind.replace("_", " "), note=" · ".join(brief))


def describe(record: Mapping[str, Any], asked: Optional[Asked] = None) -> Text:
    """What *record* says: ``label``, and when it has them ``detail``, ``note``,
    ``error`` and ``failed``."""
    kind = str(record.get("kind") or "")
    p = record.get("payload")
    p = p if isinstance(p, dict) else {}
    say = _SAYS.get(kind)
    return say(p, record, asked or {}) if say else _fields(kind, p)


def line(record: Mapping[str, Any], asked: Optional[Asked] = None) -> str:
    """*record* as one line for an agent: its id, time, who acted, the item and
    what `describe` says, e.g.
    ``ab12-40 14:03:19 task 01-lamella · milling ended · Rough Mill``."""
    said = describe(record, asked)
    t = str(record.get("t") or "")
    clock = t[11:19] if len(t) >= 19 else t
    item = record.get("item")
    item_name = item.get("name") if isinstance(item, dict) else None
    words = _join(
        said.get("label"), said.get("detail"), said.get("note"), said.get("error")
    )
    head = " ".join(
        str(part)
        for part in (record.get("id"), clock, record.get("actor"), item_name)
        if part
    )
    return f"{head} · {words}" if words else head
