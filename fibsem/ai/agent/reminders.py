"""Reminders: what is said to the agent at the moment it makes a matching
tool call, so it doesn't rely on remembering a skill. A playbook lists its own
(``reminders: {when: say}``). ``HOOK_OPTIONS`` are the hooks any playbook can
use: which tools, before or after the call. One on an instrument kind's tools
is for playbooks of that kind only.

A hook for one app's workflow (a task of its protocol, a proposal its tasks
ask) is defined by that app's playbook under ``hooks:`` (`define`), for it and
the playbooks that extend it, so nothing here names an app's tasks. A hook only
adds words to the agent's context: it never refuses or changes a call, so a
playbook may define one; what gates the agent stays in code.

    fibsem-agent --list-hooks
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class HookOption:
    """When a reminder fires: *event* is the SDK's hook event, *tools* a
    pattern on the fibsem tool's name."""

    label: str
    event: str
    tools: str
    # For a failure: only a server error (5xx), never a refusal.
    server_errors_only: bool = False
    # After the call: only when its answer has this in it.
    answer_has: str = ""
    # Only when these arguments match (a pattern, searched, any case): the
    # call's own, or for a request (request_create) its actions'.
    input_matches: Tuple[Tuple[str, str], ...] = ()
    # For event WATCHER: the kind of wake-up (`watch.Wake.kind`) it is said with.
    wake: str = ""
    # The instrument kind whose tools it fires on, or "" for any kind.
    instrument: str = ""

    def fits(self, kind: Optional[str]) -> bool:
        """Whether a playbook of instrument *kind* can use it."""
        return not self.instrument or self.instrument == kind

    def on_lines(self, lines: List[str]) -> bool:
        return bool(self.wake) and any(
            getattr(line, "kind", None) == self.wake for line in lines
        )

    def applies(self, hook_input: dict, server: str) -> bool:
        name = str(hook_input.get("tool_name", ""))
        prefix = f"mcp__{server}__"
        if not name.startswith(prefix):
            return False
        if not re.fullmatch(self.tools, name[len(prefix) :]):
            return False
        if self.server_errors_only:
            return str(hook_input.get("error", "")).startswith("failed (5")
        given = hook_input.get("tool_input") or {}
        for key, pattern in self.input_matches:
            if not re.search(pattern, _argument(given, key), re.IGNORECASE):
                return False
        if self.answer_has:
            return self.answer_has in str(hook_input.get("tool_response", ""))
        return True


def _argument(given: dict, key: str) -> str:
    """The call's *key* argument; for a request, its actions' *key* arguments."""
    if key in given:
        return str(given[key])
    actions = given.get("actions")
    if not isinstance(actions, list):
        return ""
    return " ".join(
        str(action["arguments"][key])
        for action in actions
        if isinstance(action, dict)
        and isinstance(action.get("arguments"), dict)
        and key in action["arguments"]
    )


# An option said with a turn of watcher lines, not by an SDK hook on a call.
WATCHER = "Watcher"

# The FIB-SEM's kind, for the options on its tools (milling, beams, alignment).
FIBSEM = "fibsem"

HOOK_OPTIONS: Dict[str, HookOption] = {
    "site": HookOption(
        "At a site",
        "PreToolUse",
        "item_add|item_set_position|item_set_pose|item_move_to_pose",
    ),
    "before_milling": HookOption(
        "Before milling", "PreToolUse", "milling_run_.*", instrument=FIBSEM
    ),
    "after_auto": HookOption(
        "After an auto step",
        "PostToolUse",
        "beam_auto_.*|fm_auto_focus|alignment_.*",
        instrument=FIBSEM,
    ),
    # A task finished: the watcher's line, not a tool call.
    "after_task": HookOption(
        "After a task finishes", WATCHER, "", wake="task_completed"
    ),
    "hardware_error": HookOption(
        "On a hardware error", "PostToolUseFailure", ".*", server_errors_only=True
    ),
    "workflow_start": HookOption(
        "When a workflow starts", "PreToolUse", "workflow_start|workflow_start_grids"
    ),
}


# The SDK's events a hook fires on, besides the watcher's lines.
SDK_EVENTS = ("PreToolUse", "PostToolUse", "PostToolUseFailure")
# What a playbook's hook says for ``event``: before or after the call.
EVENTS = {"before": "PreToolUse", "after": "PostToolUse"}
# A playbook's hook definition's fields.
DEFINE_FIELDS = ("label", "event", "tools", "arguments", "answer_has", "instrument")
_HOOK_NAME = re.compile(r"[a-z][a-z0-9_]*")


class HookError(ValueError):
    """A playbook's hook definition that can't be used, in words."""


def options(defined: Optional[Dict[str, HookOption]] = None) -> Dict[str, HookOption]:
    """Every hook a playbook can use: the built-in ones, then those it (and
    what it extends) defines."""
    return {**HOOK_OPTIONS, **(defined or {})}


def offered(
    kind: Optional[str], defined: Optional[Dict[str, HookOption]] = None
) -> List[str]:
    """The hooks a playbook of instrument *kind* can set reminders on, with
    *defined* the hooks it defines."""
    return [when for when, option in options(defined).items() if option.fits(kind)]


def define(name: Any, value: Any, tools: Iterable[str]) -> HookOption:
    """A playbook's hook definition (``hooks: {name: {...}}``) as a hook
    option, checked against *tools*, the fibsem tools' names: it must fire on
    a tool that exists. Raises `HookError`.

        setup_placement:
          label: Placing a lamella at Setup
          event: before                       # or after
          tools: proposal_decide|request_create
          arguments: {task_name: setup|select.*position}   # searched, any case
          answer_has: Pass data               # after only: in the call's answer
          instrument: fibsem                  # optional: that kind's playbooks only
    """
    if not isinstance(name, str) or not _HOOK_NAME.fullmatch(name):
        raise HookError(
            f"a hook's name is lower case letters, digits and _, not {name!r}"
        )
    if name in HOOK_OPTIONS:
        raise HookError(f"{name} is a built-in hook: name yours otherwise")
    if not isinstance(value, dict):
        raise HookError(f"hook {name} is a mapping of {', '.join(DEFINE_FIELDS)}")
    unknown = sorted(set(value) - set(DEFINE_FIELDS))
    if unknown:
        raise HookError(f"hook {name}: unknown field(s) {', '.join(map(str, unknown))}")
    label, event, pattern = value.get("label"), value.get("event"), value.get("tools")
    if not isinstance(label, str) or not label.strip():
        raise HookError(f"hook {name} needs a label: what the operator reads")
    if event not in EVENTS:
        raise HookError(f"hook {name}: event is one of {', '.join(EVENTS)}")
    if not isinstance(pattern, str) or not pattern.strip():
        raise HookError(
            f"hook {name} needs tools: a pattern on the fibsem tools' names"
        )
    names = list(tools)
    for part in pattern.split("|"):
        try:
            matched = any(re.fullmatch(part, tool) for tool in names)
        except re.error as error:
            raise HookError(
                f"hook {name}: tools {part!r} isn't a pattern: {error}"
            ) from None
        if not matched:
            raise HookError(f"hook {name}: tools {part!r} matches no fibsem tool")
    arguments = value.get("arguments") or {}
    if not isinstance(arguments, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v for k, v in arguments.items()
    ):
        raise HookError(f"hook {name}: arguments maps an argument to a pattern")
    for key, found in arguments.items():
        try:
            re.compile(found)
        except re.error as error:
            raise HookError(
                f"hook {name}: arguments {key} isn't a pattern: {error}"
            ) from None
    answer_has = value.get("answer_has") or ""
    if not isinstance(answer_has, str):
        raise HookError(f"hook {name}: answer_has is text")
    if answer_has and event != "after":
        raise HookError(
            f"hook {name}: answer_has needs event: after, when there is an answer"
        )
    instrument = value.get("instrument") or ""
    if not isinstance(instrument, str):
        raise HookError(f"hook {name}: instrument is one instrument kind's name")
    return HookOption(
        " ".join(label.split()),
        EVENTS[event],
        pattern.strip(),
        answer_has=answer_has,
        input_matches=tuple(arguments.items()),
        instrument=instrument,
    )


@dataclass
class Hook:
    when: str
    say: str


def reminder(texts: List[str]) -> str:
    return "Reminder: " + " ".join(texts)


def callback(option: HookOption, texts: List[str], server: str):
    """The SDK hook for one option: its reminders when the call matches."""

    async def hook(hook_input, tool_use_id, context):
        if not option.applies(hook_input, server):
            return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": option.event,
                "additionalContext": reminder(texts),
            }
        }

    return hook


def sdk_hooks(
    hooks: List[Hook], server: str, defined: Optional[Dict[str, HookOption]] = None
) -> Optional[dict]:
    """*hooks* as the SDK's ``hooks`` option, or None; *defined*, the hooks
    the playbook defines."""
    if not hooks:
        return None
    from claude_agent_sdk import HookMatcher

    known = options(defined)
    said: Dict[str, List[str]] = {}
    for hook in hooks:
        said.setdefault(hook.when, []).append(hook.say)
    matchers: Dict[str, list] = {}
    for when, texts in said.items():
        option = known[when]
        if option.event == WATCHER:
            continue
        matchers.setdefault(option.event, []).append(
            HookMatcher(
                matcher=f"mcp__{server}__({option.tools})",
                hooks=[callback(option, texts, server)],
            )
        )
    return matchers


def hook_rows(defined: Optional[Dict[str, Dict[str, HookOption]]] = None) -> List[dict]:
    """``--list-hooks``: each option, when it fires and on which tools; then
    those the playbooks define (*defined*: per playbook, its own)."""
    rows = []
    found = [("", key, option) for key, option in HOOK_OPTIONS.items()]
    for playbook, own in (defined or {}).items():
        found += [(playbook, key, option) for key, option in own.items()]
    for playbook, key, option in found:
        timing = {
            "PreToolUse": "before the call",
            "PostToolUse": "after the call",
            "PostToolUseFailure": "when the call fails with a server error",
            WATCHER: "on the watcher's line",
        }[option.event]
        rows.append(
            {
                "when": key,
                "label": option.label,
                "fires": timing,
                "tools": option.tools or option.wake,
                "instrument": option.instrument or "any",
                "playbook": playbook,
            }
        )
    return rows
