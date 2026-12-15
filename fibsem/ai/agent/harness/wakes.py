"""What wakes the agent besides the watcher: alarms, idleness, deadlines and the playbook's
control, and the tools the agent sets them with."""

import asyncio
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fibsem.ai.agent import (
    aside,
    instruments,
    playbooks,
    wake_lines,
    wake_policy,
)
from fibsem.ai.agent import handoff as handoff_mod
from fibsem.ai.agent import watch as watch_mod
from fibsem.ai.agent.harness.prompts import Loaded, _kind, defaults, turn_prompt
from fibsem.ai.agent.harness.settings import ALARM, HARNESS_SERVER, log
from fibsem.ai.agent.wake_lines import fibsem as fibsem_lines

DEADLINE = "deadline"

# The wake-ups that cut the agent's turn short: news that makes the turn's
# work wrong, not news that is only new. Everything else waits for the turn
# to end. The operator's message waits too, unless they sent it with /now
# (`is_urgent`).
URGENT = frozenset(
    {
        # The operator cut the turn short for a message already sent.
        watch_mod.INTERRUPT,
        # The level went down, or the operator took control back.
        watch_mod.LEVEL_LOWERED,
        watch_mod.AGENT_OFF,
        watch_mod.OPERATOR_STOP,
        # A run stopped or failed, or the hardware failed. The operator's
        # stop is OPERATOR_STOP above.
        watch_mod.WORKFLOW_FAILED,
        "task_failed",
        watch_mod.COMMAND_FAILED,
        fibsem_lines.MILL_FAILED,
        # A milling monitor's stop rule fired.
        fibsem_lines.STOP_RULE,
    }
)

# Said first in the turn after one cut short. A call cut short is not undone:
# the MCP server finishes its request and the App Server the action, but the
# agent never sees the answer.
INTERRUPTED = (
    "Your last turn was cut short by a line below. A call you were waiting on "
    "then may have finished on the instrument after you stopped waiting, and "
    "its answer was lost: read where things stand (the stage's position, "
    "app_get_status, service_wait_for_run with wait=0 for a long command you "
    "started) before you act. Never repeat a relative move, or any call that "
    "changes something by an amount, until you have checked it did not "
    "already happen."
)

CARRY_ON = (
    "WAKE your last turn reached its step limit before you finished: carry on "
    "from where you were."
)

# Said once, in the next turn, when the run's spend first reaches
# `BUDGET_WARNING` of its budget: the CLI is given no budget, so it says none.
BUDGET_LOW = (
    "Budget: ${spent:.2f} of this run's ${budget:g} is spent ({used:.0f}%). "
    "fibsem-agent stops at the end of the turn that spends the rest: tell the "
    "operator now if the work needs more."
)


def is_urgent(line) -> bool:
    """Whether *line* cuts the agent's turn short: one of `URGENT`, or the
    operator's message sent with ``/now``."""
    kind = getattr(line, "kind", None)
    if kind in URGENT:
        return True
    return kind == watch_mod.MESSAGE and bool(
        (getattr(line, "facts", None) or {}).get(aside.INTERRUPT)
    )


class Wakes:
    """The watcher's lines, held while the operator has the agent at Off and
    given to the agent as one turn otherwise. The wake policy (*wake_on*,
    `wake_policy.WakeOn`) holds routine lines for a digest."""

    def __init__(
        self,
        remind: Optional[Callable[[List[str]], List[str]]] = None,
        words: Optional[instruments.Texts] = None,
        waking: Optional[Callable[[], Optional[frozenset]]] = None,
        wake_on: Optional[wake_policy.WakeOn] = None,
        sizes_said: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.off = False
        # Whether the next turn already says the context's size (a mark line,
        # `handoff`): the policy's note about it then waits.
        self._sizes_said = sizes_said
        self._wake_on = wake_on if wake_on is not None else wake_policy.WakeOn()
        # What the policy says about a level line, for the next turn.
        self._notes: List[str] = []
        # The line kinds the playbook lets wake the agent (`wake_lines.waking`),
        # read at each line: None for every line.
        self._waking = waking
        self._held: List[str] = []
        # The operator's messages in the turns given, until they are read.
        self.unread: List[str] = []
        # The reminders a turn's lines call for (`playbooks.Reminders.for_lines`).
        self._remind = remind
        self._words = words

    def add(self, lines: List[str]) -> Optional[str]:
        """The next turn's prompt, or None when there is nothing to say yet."""
        policy = self._wake_on
        for line in lines:
            kind = getattr(line, "kind", None)
            if kind == wake_policy.DIGEST_DUE:
                continue  # the policy knows the digest is due
            if kind == watch_mod.AGENT_OFF:
                self.off = True
            elif kind == watch_mod.AGENT_BACK:
                if not self.off:
                    # The level came back before the agent heard it go.
                    continue
                self.off = False
            level = (getattr(line, "facts", None) or {}).get("level")
            if level:
                note = policy.at_level(level)
                if note:
                    self._notes.append(note)
            if policy.holds(line):
                policy.keep_held(line)
                continue
            self._held.append(line)
        if self.off:
            return None
        due = policy.due()
        if not due and (not self._held or not self._wakes_now()):
            return None
        lines, self._held = self._held, []
        held, digest = policy.take(due or "with this wake")
        for line in lines:
            self.unread += getattr(line, "message_ids", ())
        remind = self._remind(held + lines) if self._remind else None
        notes, self._notes = self._notes, []
        if not (self._sizes_said and self._sizes_said()):
            notes.append(policy.idle_note())
        return turn_prompt(lines, remind, self._words, digest, notes)

    def _wakes_now(self) -> bool:
        """Whether a held line wakes the agent: any, unless the playbook names
        its ``wakes``; then one of those, an urgent one or one that always does
        (`wake_lines.ALWAYS`). The rest wait for the next turn."""
        # The operator's /note waits for a line that wakes the agent.
        held = [
            line
            for line in self._held
            if getattr(line, "kind", None) != watch_mod.RECORD_NOTE
        ]
        if not held:
            return False
        kinds = self._waking() if self._waking is not None else None
        if kinds is None:
            return True
        for line in held:
            kind = getattr(line, "kind", None)
            if kind is None or kind in kinds or kind in wake_lines.ALWAYS:
                return True
            if is_urgent(line):
                return True
        return False

    def read(self) -> List[str]:
        """The ids of the operator's messages in the turns given since the
        last call: read, once their turn starts."""
        ids, self.unread = self.unread, []
        return ids


class Alarm:
    """The agent's wake-up timer (the ``wake_after`` tool): one at a time, a
    new one replacing it. When it rings, a ``WAKE`` line joins the watcher's
    lines, so it is a turn like any other and is held while the agent is Off."""

    def __init__(self, max_min: Optional[float] = None) -> None:
        # The longest a wake-up can be set for, in minutes.
        self.max_min = max_min or defaults().wake_max_min
        self._ring: Optional[Callable[[str], None]] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._timer: Optional[asyncio.TimerHandle] = None
        self.reason: Optional[str] = None
        # When it rings, local time, while one is set.
        self.due: Optional[datetime] = None

    def bind(self, loop: asyncio.AbstractEventLoop, ring: Callable[[str], None]):
        """Ring through *ring* on *loop* (`Harness.run`)."""
        self._loop, self._ring = loop, ring

    def set(self, minutes: float, reason: str) -> str:
        """Wake the agent after *minutes*; 0 cancels. What to tell the agent."""
        self.cancel()
        if minutes <= 0:
            return "No wake-up is set."
        if self._loop is None:
            return "The harness can't wake you yet; the watcher's lines still will."
        minutes = min(float(minutes), self.max_min)
        self.reason = reason.strip() or "you asked to be woken"
        line = watch_mod.Wake(
            ALARM, f"WAKE {self.reason} (you asked {minutes:g} min ago)"
        )
        self._timer = self._loop.call_later(minutes * 60, self._rang, line)
        self.due = datetime.now().astimezone() + timedelta(minutes=minutes)
        log.info("Wake-up in %g min: %s", minutes, self.reason)
        return (
            f"You will be woken in {minutes:g} min with: {self.reason}. A new "
            "wake_after replaces it; 0 cancels it."
        )

    def cancel(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer, self.reason, self.due = None, None, None

    @property
    def set_for(self) -> Optional[str]:
        """The wake-up set, as a handoff note says it; None with none set."""
        if self._timer is None or not self.reason:
            return None
        at = f" at {self.due.strftime('%H:%M')}" if self.due is not None else ""
        return f"{self.reason!r}{at}"

    def _rang(self, line: str) -> None:
        self._timer, self.reason, self.due = None, None, None
        if self._ring is not None:
            self._ring(line)


IDLE_LINE = (
    "IDLE: no workflow is running, you have no wake-up set and nothing has "
    "happened for {minutes:g} min. If the session's work isn't done, take the "
    "next step. If it can't go on without the operator (a workflow start that "
    "failed twice, a fault you can't clear), message them with waits and set "
    "wake_after. If it is done, end your turn. Said once until something happens."
)
# Why a session with no instrument ended idle (`IdleEnd`): its record's reason.
IDLE_END = "it waited on a person for {minutes:g} min; a message carries it on"
# Why a run ended to be started again with more given (`Harness.restart`),
# and how often it looks whether only a person can wake the agent yet.
RESTART_END = "restarted to be given more"
RESTART_POLL_S = 1.0


class Idle:
    """The backstop for a session gone still. A turn that ends with no
    workflow running and no wake-up set waits for the next line, and with
    nothing running nothing may come, however long the operator is away.
    So *after_s* after the last turn or line, when *still* (a coroutine)
    says nothing is going on, one ``IDLE`` line wakes the agent; the next
    waits for something else to happen first. 0 never says it."""

    def __init__(self, after_s: float, still: Callable[[], Any]) -> None:
        self.after_s = after_s
        self._still = still
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ring: Optional[Callable[[str], None]] = None
        self._timer: Optional[asyncio.TimerHandle] = None
        # Said since the last thing that happened: not said again until another.
        self.said = False

    def bind(self, loop: asyncio.AbstractEventLoop, ring: Callable[[str], None]):
        self._loop, self._ring = loop, ring

    def heard(self) -> None:
        """A line came: the stillness counts from now, and may be said again."""
        self.said = False
        self.restart()

    def restart(self) -> None:
        self.cancel()
        if self._loop is None or not self.after_s or self.said:
            return
        self._timer = self._loop.call_later(self.after_s, self._rang)

    def cancel(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
        self._timer = None

    def _rang(self) -> None:
        self._timer = None
        asyncio.ensure_future(self._check())

    async def _check(self) -> None:
        try:
            still = await self._still()
        except Exception:  # noqa: BLE001 - a backstop that can't tell stays quiet
            log.debug("Could not tell whether the session is idle.", exc_info=True)
            return
        if not still or self.said or self._ring is None:
            return
        self.said = True
        self._act(self._ring)

    def _act(self, ring: Callable[[str], None]) -> None:
        log.info(
            "Idle for %g min with nothing running: waking the agent.", self.after_s / 60
        )
        ring(
            watch_mod.Wake(
                ALARM, IDLE_LINE.format(minutes=self.after_s / 60), idle=True
            )
        )


class IdleEnd(Idle):
    """Ends a session with no instrument that has waited on a person for
    *after_s*: *still* says nothing else is going on, and *end* stops the
    run. Its record says it ended idle, and the Hub starts it again when the
    person writes (`fibsem.hub.agents`). 0 never ends it."""

    def __init__(
        self, after_s: float, still: Callable[[], Any], end: Callable[[], None]
    ) -> None:
        super().__init__(after_s, still)
        self._end = end

    def _act(self, ring: Callable[[str], None]) -> None:
        log.info(
            "Waited on a person for %g min with nothing else going on: "
            "the session ends until they write.",
            self.after_s / 60,
        )
        self._end()


class Deadlines:
    """The plan's deadlines (Rules with a time): each wakes the agent *warn_s*
    before it (the playbook's ``deadline_warn_min``) and at it, with a
    ``DEADLINE`` line, like the watcher's lines. A deadline kept from one
    report to the next keeps its timers."""

    def __init__(self, warn_s: Optional[float] = None) -> None:
        self.warn_s = warn_s or defaults().deadline_warn_min * 60
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ring: Optional[Callable[[str], None]] = None
        self._timers: Dict[Tuple[str, str], List[asyncio.TimerHandle]] = {}

    def bind(self, loop: asyncio.AbstractEventLoop, ring: Callable[[str], None]):
        self._loop, self._ring = loop, ring

    def set(self, deadlines: Optional[List[Dict[str, Any]]]) -> None:
        """The session's deadlines as the App Server reports them."""
        wanted = {
            (c["text"], c["by"])
            for c in deadlines or []
            if isinstance(c, dict) and c.get("text") and c.get("by")
        }
        for key in set(self._timers) - wanted:
            for timer in self._timers.pop(key):
                timer.cancel()
        if self._loop is None:
            return
        now = datetime.now().astimezone()
        for text, by in wanted - set(self._timers):
            try:
                when = datetime.fromisoformat(by)
            except ValueError:
                continue
            at = when.strftime("%H:%M")
            lines = (
                (
                    self.warn_s,
                    watch_mod.Wake(
                        DEADLINE,
                        f"DEADLINE in {self.warn_s / 60:g} min: {text} (by {at})",
                    ),
                ),
                (0.0, watch_mod.Wake(DEADLINE, f"DEADLINE now: {text} (by {at})")),
            )
            self._timers[(text, by)] = [
                self._loop.call_later(delay, self._ring, line)
                for before, line in lines
                if (delay := (when - now).total_seconds() - before) > 0
            ]

    def cancel(self) -> None:
        self.set(None)

    @property
    def times(self) -> List[str]:
        return sorted(by for _, by in self._timers)


class PlaybookControl:
    """The session's playbook, as its tools set it: which one runs, who chose
    it, and which of its optional skills are loaded (`playbooks.Reminders`).
    Each change is said on the transcript (*say*) and kept (*keep*)."""

    def __init__(
        self,
        reminders: playbooks.Reminders,
        checkout: Optional[Path],
        say: Optional[Callable[[str], None]] = None,
        keep: Optional[Callable[[dict], None]] = None,
        loaded: Optional[Loaded] = None,
    ) -> None:
        self.reminders = reminders
        self.checkout = checkout
        # What the session loaded at its start; None takes any playbook.
        self.loaded_names = loaded
        self.say = say or (lambda text: None)
        self.keep = keep or (lambda state: None)

    def _changed(self, line: str) -> None:
        log.info(line)
        self.say(line)
        self.keep(self.reminders.state())

    def list(self) -> str:
        """The playbooks of the session's instrument kind: its tools and words
        are fixed at its start."""
        rows = []
        for name in playbooks.available(self.checkout):
            try:
                found = playbooks.load(name, self.checkout)
            except playbooks.PlaybookError as error:
                rows.append({"name": name, "error": str(error)})
                continue
            if _kind(found) == _kind(self.reminders.playbook):
                rows.append(found.summary())
        current = self.reminders.playbook
        return json.dumps(
            {"current": current.name if current else None, "playbooks": rows},
            ensure_ascii=False,
        )

    def set(self, name: str, chosen_by: str) -> str:
        """Run playbook *name* from now on; an empty name, the base one. Its
        session settings count only at a session's start, so are not given."""
        try:
            found = playbooks.load(name or playbooks.DEFAULT, self.checkout)
        except playbooks.PlaybookError as error:
            return f"Refused: {error}"
        if _kind(found) != _kind(self.reminders.playbook):
            return (
                f"Refused: the {found.name} playbook is for a {_kind(found)} "
                f"instrument, and this session runs a "
                f"{_kind(self.reminders.playbook)}'s tools."
            )
        missing = self.loaded_names.missing(found) if self.loaded_names else []
        if missing:
            return (
                f"Refused: the {found.name} playbook needs {', '.join(missing)}, "
                "which this session didn't load. Tell the operator to restart the "
                f"agent with the {found.name} playbook."
            )
        self.reminders.set(found, chosen_by)
        self._changed(f"Playbook set: {found.name}, {chosen_by}")
        self._subagents([])
        summary = found.summary()
        summary.pop("session", None)
        return (
            f"Running the {found.name} playbook. Its reminders are on now and its "
            "rules hold. The model, budget and mode stay as this session started. "
            "Read its skills, and an optional one when its when holds:\n"
            + json.dumps(summary, ensure_ascii=False)
        )

    def loaded(self, skill: str) -> None:
        """The agent read *skill* with the Skill tool."""
        before = self.reminders.subagents()
        entry = self.reminders.loaded(skill)
        if entry is not None:
            self._changed(f"Skill loaded: {skill}, because {entry.when}")
            self._subagents(before)

    def _subagents(self, before: List[str]) -> None:
        """Say the subagents on now, when they changed."""
        now = self.reminders.subagents()
        if now != before and now:
            self._changed(f"Subagents on: {', '.join(now)}")

    def done(self, skill: str, summary: str) -> str:
        if not self.reminders.finished(skill, summary):
            return (
                f"Refused: {skill} is not an optional skill of this session's "
                "playbook that you have read."
            )
        self._changed(f"Skill done: {skill}, {summary}".rstrip(", "))
        return f"{skill} is done: its reminders are off."

    def hooks(self) -> List[dict]:
        """The reminders on now, as the Agent page shows them."""
        rows = []
        for when, option in self.reminders.options().items():
            for say in self.reminders.texts(when):
                rows.append({"when": when, "label": option.label, "say": say})
        return rows


def wake_server(
    alarm: Alarm,
    control: Optional[PlaybookControl] = None,
    handoff: Optional[handoff_mod.Handoff] = None,
    wake_on: Optional[wake_policy.WakeOn] = None,
    ask_folder: Optional[Callable[[str, str], str]] = None,
):
    """The harness's in-process MCP server: the ``wake_after`` tool on
    *alarm*, with *control* the playbook tools, with *handoff* the
    ``context_reset`` tool, with *wake_on* the ``wake_on`` tool, and with
    *ask_folder* the ``folder_request`` tool (`folder_tool`)."""
    from claude_agent_sdk import create_sdk_mcp_server, tool

    more = []
    if ask_folder is not None:
        more.append(folder_tool(ask_folder))
    if handoff is not None:

        @tool(handoff_mod.TOOL, handoff_mod.DESCRIPTION, handoff_mod.SCHEMA)
        async def context_reset(args):
            said = handoff.request(args or {})
            return {"content": [{"type": "text", "text": said}]}

        more.append(context_reset)

    @tool(
        "wake_after",
        "Wake yourself after some minutes to look again: after a long mill, to "
        "check drift, before a deadline. When it rings you get a WAKE line with "
        f"your reason, like the watcher's lines. One at a time, at most "
        f"{alarm.max_min:g} min: a new one replaces it and minutes 0 cancels it. "
        "The watcher still wakes you for anything that happens before then.",
        {"minutes": float, "reason": str},
    )
    async def wake_after(args):
        said = alarm.set(float(args.get("minutes", 0)), str(args.get("reason", "")))
        return {"content": [{"type": "text", "text": said}]}

    own = [wake_after]
    if wake_on is not None:
        own.append(wake_on_tool(wake_on))
    if control is None:
        return create_sdk_mcp_server(HARNESS_SERVER, tools=own + more)

    def text(said: str) -> dict:
        return {"content": [{"type": "text", "text": said}]}

    @tool(
        "playbook_list",
        "The playbooks you can run: each one's description, skills, optional "
        "skills with when to read them, reminders and rules, and the one "
        "running now.",
        {},
    )
    async def playbook_list(args):
        return text(control.list())

    @tool(
        "playbook_set",
        "Run a playbook from now on: its reminders go on at once and its rules "
        "hold. Set it once the operator has agreed to it, or when they name "
        "one. chosen_by says who chose it, as the operator reads it: 'named by "
        "the operator', or 'proposed by the agent, confirmed by the "
        "operator'. An empty name runs the base fibsem-agent playbook.",
        {"name": str, "chosen_by": str},
    )
    async def playbook_set(args):
        return text(
            control.set(
                str(args.get("name", "")).strip(),
                str(args.get("chosen_by", "")).strip() or "by the agent",
            )
        )

    @tool(
        "skill_done",
        "An optional skill of the playbook is done for this session: its "
        "reminders go off. summary says in a few words what came of it, "
        "('9 usable squares, 6 sites chosen').",
        {"skill": str, "summary": str},
    )
    async def skill_done(args):
        return text(
            control.done(
                str(args.get("skill", "")).strip(), str(args.get("summary", "")).strip()
            )
        )

    return create_sdk_mcp_server(
        HARNESS_SERVER,
        tools=own + [playbook_list, playbook_set, skill_done] + more,
    )


def folder_tool(ask: Callable[[str, str], str]):
    """The ``folder_request`` tool: *ask(path, why)* files the ask and
    answers what the agent is told."""
    from claude_agent_sdk import tool

    @tool(
        "folder_request",
        "Ask the person for a folder on the hub computer that the work needs "
        "and you can't read now: path, the folder, and why, in a few words. "
        "They allow it on your Agent page, from the folders the Hub lists. "
        "Once allowed, you are started again with it as soon as you are waiting "
        "on them: the conversation carries on, and a message tells you. One "
        "ask at a time; a new one replaces it. Say it in a message too.",
        {"path": str, "why": str},
    )
    async def folder_request(args):
        said = ask(str(args.get("path", "")).strip(), str(args.get("why", "")).strip())
        return {"content": [{"type": "text", "text": said}]}

    return folder_request


def wake_on_tool(policy: wake_policy.WakeOn):
    """The ``wake_on`` tool on *policy*: called with nothing, it answers what
    wakes the agent now."""
    from claude_agent_sdk import tool

    @tool(
        "wake_on",
        "What wakes you, and what waits for a digest. Called with nothing, it "
        "says the policy now and how many lines are held. mode: 'all' (every "
        "watcher line wakes you), 'digest' (routine lines, such as a task "
        "finishing normally or an autofocus that passed, wait and come "
        "together at the top of a later wake), or 'default' (the playbook's "
        "for your level). every_min and after_lines: a digest comes this long "
        "after the first line was held, or once this many are held (0: never "
        "on that ground). wake / hold: routine line kinds, comma separated, "
        "that wake you at once under digest, or wait under all ('none' "
        "clears). Messages, the level, proposals, failures and your own "
        "wake-ups always wake you. It holds until you change it.",
        {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["all", "digest", "default"]},
                "every_min": {"type": "number", "minimum": 0},
                "after_lines": {"type": "integer", "minimum": 0},
                "wake": {"type": "string"},
                "hold": {"type": "string"},
            },
        },
    )
    async def wake_on(args):
        given = {k: v for k, v in args.items() if v not in (None, "")}
        if not given:
            said = policy.describe()
        else:
            said = policy.set(
                mode=str(given.get("mode", "")),
                every_min=given.get("every_min"),
                after_lines=given.get("after_lines"),
                wake=str(given.get("wake", "")),
                hold=str(given.get("hold", "")),
            )
        return {"content": [{"type": "text", "text": said}]}

    return wake_on
