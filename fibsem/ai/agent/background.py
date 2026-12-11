"""Subagents in the background: which may run there, and what they may do.

The lead may start a subagent in the background (``run_in_background``) and
carry on; its answer comes back on its own, as a turn of the lead's. Only a
subagent that never acts on the microscope may: every fibsem tool its file
lists is a Watch tool, every lab server's tool it lists works at Watch
(``extra_mcp``), and it starts no subagent of its own. At most
`MAX_RUNNING` run in the background at once, and a subagent's own calls run
in its turn. The microscope stays one agent's at a time: a background run's
call to anything but a Watch tool is refused (`lease_hook`), whatever its file
lists.

The operator may write to a subagent while it runs, blocking or not. The
message waits here and goes in after its next tool call (`deliver_hook`),
without a turn of the lead's; the lead hears of it in its next wake. A message
its run never read, because it ended first, goes to the lead instead.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from fibsem.ai.agent import extra_mcp, subagents, watch
from fibsem.api.catalog import CATALOG

log = logging.getLogger("fibsem.agent.harness")

MAX_RUNNING = 2
# The tools that start a subagent (`harness.SUBAGENT_TOOLS`).
AGENT_TOOLS = ("Agent", "Task")
# Watch tools a subagent in the background still may not call: they change
# what the run decides from (a site kept or dropped), the lead's or its
# blocking subagent's to say.
RUN_RECORDS = frozenset(spec.name for spec in CATALOG if spec.run_record)
# The fibsem tools that never act on the microscope: the Watch level's, less
# those.
WATCH_TOOLS = (
    frozenset(spec.name for spec in CATALOG if spec.level == "watch") - RUN_RECORDS
)
# The servers whose tools are fibsem's own: the instrument's MCP server and,
# with an agent host, the record's (`harness.SERVER`, `harness.RECORD_SERVER`).
FIBSEM_SERVERS = ("fibsem", "fibsem_record")

NOT_HERE = (
    "Only a subagent that can't act on the microscope may run in the "
    "background, and {name} can. Call it again without run_in_background: the "
    "microscope is one agent's at a time."
)
FULL = (
    "{count} subagents run in the background already, the most at once. "
    "Wait for one to answer, or call this one without run_in_background."
)
SHELL = (
    "Commands run in the foreground here: call Bash again without run_in_background."
)
NESTED = (
    "A subagent's own calls run in its turn: call {name} without run_in_background."
)
# A subagent whose file says it vetoes (``checks: veto``) is waited for
# before anything irreversible while it runs in the background. Its verdict
# stays advice (the skill's rule).
IRREVERSIBLE = {spec.name for spec in CATALOG if spec.irreversible}
# A background run whose end never came (a missed notification) is let go
# after this long, so it doesn't hold a place for the rest of the session.
RUN_GONE_S = 3600.0
# How long milling waits for a veto's answer before it is taken as none.
VETO_WAIT_S = 600.0
WAIT = (
    "{tool} is refused while {name} runs in the background: its answer "
    "may be a veto. Wait for its answer (it wakes you), then decide. If it "
    "has run long, stop it with TaskStop and take it as no answer: a "
    "disagreement, so hold its item."
)
OVERDUE = (
    "{name} in the background has run over {minutes} minutes without an "
    "answer, so milling no longer waits for it. Take it as no answer, a "
    "disagreement: hold the item it was checking, and stop it with TaskStop "
    "if you no longer need it"
)
# What the lead is told of the operator's messages to a run.
TOLD_RUN = (
    "The operator wrote to the {name} while it ran (message id={id}), and it "
    "read it: {text}"
)
MISSED_RUN = (
    "MESSAGE id={id} from the operator to the {name}, which ended before it "
    "read it: {text} -- answer with experiment_message_operator "
    "(reply_to={id})."
)
LEASE = (
    "{tool} is refused: a subagent in the background doesn't act on the "
    "microscope or change the run's site lists, which are the lead's or its "
    "blocking subagent's. Say what you would do in your answer instead."
)
DELIVERED = "The operator wrote to you while you work (message id={id}): {text}"


def off_microscope(
    tool: str, labs: Optional[Mapping[str, extra_mcp.Server]] = None
) -> bool:
    """Whether *tool* never acts on the microscope: a fibsem Watch tool, one
    of the CLI's own (code mode's shell has no network, so the fibsem tools
    are its only way there, `code_mode`), or a tool of one of the session's
    lab servers (*labs*, by name) that works at Watch, as a notebook's reads
    do. Any other lab server's tool may act."""
    parts = tool.split("__")
    if parts[0] != "mcp":
        return True
    if len(parts) != 3:
        return False
    if parts[1] in FIBSEM_SERVERS:
        return parts[2] in WATCH_TOOLS
    lab = (labs or {}).get(parts[1])
    return lab is not None and lab.allows(parts[2]) and lab.at_watch(parts[2])


def may_run(text: str, labs: Optional[Mapping[str, extra_mcp.Server]] = None) -> bool:
    """Whether the subagent file *text* lists no tool that acts on the
    microscope, with the session's lab servers *labs*: no tools line (every
    tool), a subagent of its own or one acting tool says no."""
    data, _ = subagents.front_matter(text)
    if not data or not data.get("tools"):
        return False
    try:
        tools = subagents.names(data.get("tools"))
    except subagents.SubagentError:
        return False
    starts = [tool for tool in tools if tool.split("(")[0] in AGENT_TOOLS]
    return not starts and all(off_microscope(tool, labs) for tool in tools)


@dataclass
class Run:
    """A subagent's run: the Agent call that started it."""

    call_id: str
    subagent: str
    background: bool
    task_id: Optional[str] = None
    # The transcript line of its Agent call, which the page names it by.
    seq: Optional[int] = None
    # The operator's messages it hasn't read yet: (message id, text).
    waiting: List[tuple] = field(default_factory=list)
    # A veto past `VETO_WAIT_S`: milling no longer waits for it.
    overdue: bool = False
    since: float = field(default_factory=time.monotonic)


class Runs:
    """The session's subagent runs while they last, for the hooks and the
    harness. *folder*: the session's working folder, whose
    ``.claude/agents/`` holds the subagents it started with. *labs*: the
    session's lab servers by name, whose Watch tools a background run may
    call."""

    def __init__(
        self,
        folder: Optional[Path] = None,
        labs: Optional[Mapping[str, extra_mcp.Server]] = None,
    ) -> None:
        self.folder = folder
        self.labs: Mapping[str, extra_mcp.Server] = labs or {}
        self._runs: Dict[str, Run] = {}
        # What the harness says to the lead or a foreground subagent next.
        self._foreground: List[str] = []
        self._may: Dict[str, bool] = {}
        self._checks: Dict[str, List[str]] = {}
        # Told of a message delivered to a run, and of one it never read:
        # (run, message id, text).
        self.on_delivered: Optional[Callable[[Run, str, str], None]] = None
        self.on_unread: Optional[Callable[[Run, str, str], None]] = None
        # Told of a background veto that ran past its wait.
        self.on_overdue: Optional[Callable[[Run], None]] = None
        self.veto_wait_s = VETO_WAIT_S
        self.run_gone_s = RUN_GONE_S

    def _text(self, name: str) -> str:
        """Subagent *name*'s file as the session started with it; empty when
        there is none."""
        if self.folder is None or not name:
            return ""
        try:
            path = self.folder / ".claude" / "agents" / f"{name}.md"
            return path.read_text(encoding="utf-8")
        except OSError:
            return ""

    def may_run_in_background(self, name: str) -> bool:
        if name not in self._may:
            text = self._text(name)
            self._may[name] = bool(text) and may_run(text, self.labs)
        return self._may[name]

    def checks(self, name: str) -> List[str]:
        """What subagent *name*'s answer is to the run (`subagents.CHECKS`),
        as its file says."""
        if name not in self._checks:
            data, _ = subagents.front_matter(self._text(name))
            self._checks[name] = subagents.checks_of(data)
        return self._checks[name]

    def vetoes(self, name: str) -> bool:
        return "veto" in self.checks(name)

    def running_in_background(self) -> int:
        self.let_go()
        return sum(1 for run in self._runs.values() if run.background)

    def let_go(self) -> None:
        """Forget the background runs past `RUN_GONE_S`: their end never came."""
        now = time.monotonic()
        for call_id, run in list(self._runs.items()):
            if run.background and now - run.since > self.run_gone_s:
                log.warning(
                    "let go of %s: no end in %.0f s", run.subagent, self.run_gone_s
                )
                self.ended(call_id)

    def vetoing(self) -> Optional[Run]:
        """A veto running in the background, still waited for; None."""
        for run in self._runs.values():
            if run.background and not run.overdue and self.vetoes(run.subagent):
                return run
        return None

    def unplaced_in_background(self) -> bool:
        """Whether a background run's task id hasn't come yet."""
        return any(run.background and not run.task_id for run in self._runs.values())

    def called(self, call_id: str, subagent: str, background: bool) -> Run:
        """An Agent call allowed (`agent_hook`), or shown (`shown`), whichever
        comes first: the CLI asks the hook and prints the call side by side."""
        run = self._runs.get(call_id)
        if run is None:
            run = self._runs[call_id] = Run(call_id, subagent, background)
        else:
            run.subagent, run.background = subagent or run.subagent, background
        if background and self.vetoes(run.subagent):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None
            if loop is not None:
                loop.call_later(self.veto_wait_s, self.overdue, call_id)
        return run

    def overdue(self, call_id: str) -> None:
        """A background veto ran past its wait: milling goes on without it,
        and the lead is told (`on_overdue`)."""
        run = self._runs.get(call_id)
        if run is None or run.overdue:
            return
        run.overdue = True
        log.info("%s ran past %.0f s in the background", run.subagent, self.veto_wait_s)
        if self.on_overdue is not None:
            self.on_overdue(run)

    def shown(self, call_id: str, seq: Optional[int]) -> None:
        """The call's transcript line, which the operator's messages name."""
        run = self._runs.get(call_id)
        if run is None:
            run = self._runs[call_id] = Run(call_id, "", False)
        run.seq = seq

    def get(self, call_id: Optional[str]) -> Optional[Run]:
        return self._runs.get(call_id) if call_id else None

    def started(self, call_id: Optional[str], task_id: Optional[str]) -> None:
        run = self.get(call_id)
        if run is not None and task_id:
            run.task_id = task_id

    def of_task(self, task_id: Optional[str]) -> Optional[Run]:
        for run in self._runs.values():
            if task_id and run.task_id == task_id:
                return run
        return None

    def ended(self, call_id: Optional[str]) -> Optional[Run]:
        """The run is over: its unread messages go to the lead."""
        run = self._runs.pop(call_id, None) if call_id else None
        if run is not None and run.waiting and self.on_unread is not None:
            for message_id, text in run.waiting:
                self.on_unread(run, message_id, text)
            run.waiting = []
        return run

    def write(self, call_id: Any, message_id: str, text: str) -> bool:
        """The operator's message to the run of the Agent call *call_id*:
        kept for its next tool call. False when no such run is going."""
        run = self.get(str(call_id)) if call_id else None
        if run is None:
            return False
        run.waiting.append((message_id, text))
        return True

    def tell_foreground(self, text: str) -> None:
        """*text* for the next tool call of the lead or a subagent it waits on
        (`deliver_hook`), not a background run's."""
        self._foreground.append(text)

    def take_foreground(self, task_id: Optional[str]) -> List[str]:
        run = self.of_task(task_id)
        if (run is not None and run.background) or not self._foreground:
            return []
        said, self._foreground = self._foreground, []
        return said

    def take(self, task_id: Optional[str]) -> List[tuple]:
        run = self.of_task(task_id)
        if run is None or not run.waiting:
            return []
        waiting, run.waiting = run.waiting, []
        for message_id, text in waiting:
            if self.on_delivered is not None:
                self.on_delivered(run, message_id, text)
        return waiting


def _deny(event: str, why: str) -> dict:
    return {
        "hookSpecificOutput": {
            "hookEventName": event,
            "permissionDecision": "deny",
            "permissionDecisionReason": why,
        }
    }


def agent_hook(runs: Runs):
    """PreToolUse on the Agent tool: a call in the background only for a
    subagent that reads, from the lead, and while fewer than `MAX_RUNNING`
    run there; every allowed call is kept. On Bash: never in the background."""

    async def hook(hook_input, tool_use_id, context):
        arguments = hook_input.get("tool_input") or {}
        background = bool(arguments.get("run_in_background"))
        if hook_input.get("tool_name") not in AGENT_TOOLS:
            # Code mode's shell: only subagents run in the background.
            return _deny("PreToolUse", SHELL) if background else {}
        name = str(arguments.get("subagent_type") or "")
        if background:
            why = None
            if hook_input.get("agent_id"):
                why = NESTED.format(name=name)
            elif not runs.may_run_in_background(name):
                why = NOT_HERE.format(name=name)
            elif runs.running_in_background() >= MAX_RUNNING:
                why = FULL.format(count=runs.running_in_background())
            if why is not None:
                log.info("refused %s in the background: %s", name, why)
                return _deny("PreToolUse", why)
        if tool_use_id:
            runs.called(tool_use_id, name, background)
        return {}

    return hook


def lease_hook(runs: Runs):
    """PreToolUse on every tool: a call that may act on the microscope from a
    background run is refused. It fails closed: a subagent's call whose run
    the harness can't place (its task id never came) is refused when it is a
    subagent that only looks, or when a background run's task id is still
    missing and the call doesn't say which subagent it is."""

    async def hook(hook_input, tool_use_id, context):
        task_id = hook_input.get("agent_id")
        if not task_id:
            return {}  # the lead's own call
        tool = str(hook_input.get("tool_name") or "")
        if off_microscope(tool, runs.labs):
            return {}
        run = runs.of_task(task_id)
        name = str(hook_input.get("agent_type") or "")
        if run is not None:
            refuse = run.background
            name = run.subagent
        elif name:
            refuse = runs.may_run_in_background(name)
        else:
            refuse = runs.unplaced_in_background()
        if not refuse:
            return {}
        log.info("refused %s from %s in the background", tool, name or task_id)
        return _deny("PreToolUse", LEASE.format(tool=tool.split("__")[-1]))

    return hook


def wait_hook(runs: Runs):
    """PreToolUse on every tool: nothing irreversible while a veto runs in the
    background, from the lead or its worker."""

    async def hook(hook_input, tool_use_id, context):
        tool = str(hook_input.get("tool_name") or "")
        parts = tool.split("__")
        if (
            len(parts) != 3
            or parts[1] not in FIBSEM_SERVERS
            or parts[2] not in IRREVERSIBLE
        ):
            return {}
        veto = runs.vetoing()
        if veto is None:
            return {}
        log.info("refused %s while %s runs in the background", tool, veto.subagent)
        return _deny("PreToolUse", WAIT.format(tool=parts[2], name=veto.subagent))

    return hook


def overdue(run: Run, wait_s: float = VETO_WAIT_S):
    """The lead's wake for a background veto (*run*) past its wait."""
    minutes = round(wait_s / 60)
    return watch.Wake(watch.NOTE, OVERDUE.format(name=run.subagent, minutes=minutes))


def deliver_hook(runs: Runs):
    """PostToolUse on every tool: the operator's waiting messages to the run
    that made the call, and what the harness has for the foreground
    (`Runs.tell_foreground`), after its result."""

    async def hook(hook_input, tool_use_id, context):
        agent_id = hook_input.get("agent_id")
        waiting = runs.take(agent_id)
        told = runs.take_foreground(agent_id)
        if not waiting and not told:
            return {}
        said = "\n\n".join(
            [DELIVERED.format(id=message_id, text=text) for message_id, text in waiting]
            + told
        )
        return {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": said,
            }
        }

    return hook


def with_hooks(hooks: Optional[dict], runs: Optional[Runs]) -> Optional[dict]:
    """*hooks* with the background hooks first."""
    if runs is None:
        return hooks
    from claude_agent_sdk import HookMatcher

    hooks = dict(hooks or {})
    hooks["PreToolUse"] = [
        HookMatcher(matcher="Agent|Task|Bash", hooks=[agent_hook(runs)]),
        HookMatcher(hooks=[lease_hook(runs)]),
        HookMatcher(hooks=[wait_hook(runs)]),
    ] + list(hooks.get("PreToolUse", []))
    hooks["PostToolUse"] = [HookMatcher(hooks=[deliver_hook(runs)])] + list(
        hooks.get("PostToolUse", [])
    )
    return hooks
