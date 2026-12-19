"""What the agent is told: the system prompt, the kick-off and each turn's prompt, and which
skills and subagents a session loads."""

import collections
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from fibsem.ai.agent import (
    code_mode,
    extra_mcp,
    instruments,
    playbooks,
    reminders,
    sources,
    upload_link,
)
from fibsem.ai.agent import handoff as handoff_mod
from fibsem.ai.agent import watch as watch_mod
from fibsem.ai.agent.harness.settings import (
    ALARM,
    BASE_SKILL,
    NO_CODE,
    SERVER,
    UPLOAD_TOOL,
    log,
)
from fibsem.api import report as report_mod


def defaults() -> playbooks.SessionSettings:
    """The shipped base playbook's session settings: what a timer or a
    watcher built without them uses."""
    base = playbooks.shipped_base(find_checkout())
    return base.session if base is not None else playbooks.SessionSettings()


def texts(kind: Optional[str] = None) -> instruments.Texts:
    """What the agent is told for instrument *kind* (else the base
    playbook's), from the shipped files."""
    checkout = find_checkout()
    if kind is None:
        base = playbooks.shipped_base(checkout)
        kind = base.instrument if base is not None else None
    return instruments.shipped(kind or instruments.DEFAULT, checkout)


def harness_prompt(
    work: Optional[Path] = None,
    code: bool = True,
    words: Optional[instruments.Texts] = None,
    deadline_warn_min: Optional[float] = None,
    extras: Optional[Dict[str, extra_mcp.Server]] = None,
    servers: Optional[List[str]] = None,
    grants: Optional[code_mode.Grants] = None,
) -> str:
    """What the harness tells the agent about itself; with a work folder (code
    mode, or files only), about it too; and about the lab's extra MCP servers
    (*extras*, else read), if any. *servers*, the session's MCP servers, are
    named in place of the fibsem MCP server's when they are others."""
    words = words or texts()
    fibsem = not servers or SERVER in servers
    tools = NO_CODE if work is None else code_mode.prompt(work, code, fibsem, grants)
    tools = _name_servers(tools, servers)
    extras = extra_mcp.usable()[0] if extras is None else extras
    for more in (
        extra_mcp.prompt_lines(extras),
        upload_link.prompt_line(extras, UPLOAD_TOOL),
    ):
        if more:
            tools += "\n" + more
    warn = deadline_warn_min or defaults().deadline_warn_min
    return words.prompt.format(tools=tools, deadline_warn_min=f"{warn:g}")


def _name_servers(tools: str, servers: Optional[List[str]]) -> str:
    """*tools*, the prompt's tool line, naming *servers* where it names the
    fibsem MCP server, when the session's servers are others (an agent host)."""
    if not servers or servers == [SERVER]:
        return tools
    named = ", ".join(f"mcp__{name}__*" for name in servers)
    return (
        tools.replace("the mcp__fibsem__* tools", f"the {named} tools")
        .replace("the matching mcp__fibsem__ tool", "the matching tool")
        .replace("so the mcp__fibsem__* tools", "so those tools")
        .replace("can't reach the App Server or", "can't reach your servers or")
    )


def system_prompt(
    work: Optional[Path] = None,
    code: bool = True,
    playbook: Optional[playbooks.Playbook] = None,
    words: Optional[instruments.Texts] = None,
    extras: Optional[Dict[str, extra_mcp.Server]] = None,
    servers: Optional[List[str]] = None,
    grants: Optional[code_mode.Grants] = None,
) -> str:
    """The harness's prompt, and the rules of the playbook the session
    started on after it, so they are read every turn."""
    warn = playbook.session.deadline_warn_min if playbook is not None else None
    prompt = harness_prompt(work, code, words, warn, extras, servers, grants)
    if playbook is not None and playbook.session.fibsem_tools == "files":
        prompt += (
            "\n- Of the mcp__fibsem__* tools, only "
            + ", ".join(playbooks.FILE_TOOLS_ONLY)
            + " are on in this session; the others are off."
        )
    if playbook is not None and playbook.rules:
        prompt += (
            f"\n\nRules of the {playbook.name} playbook you started on, unless "
            "the goal or the operator says otherwise:\n"
            + "\n".join(f"- {rule}" for rule in playbook.rules)
        )
    return prompt


@dataclass
class Loaded:
    """The skills and subagents a session loads, fixed at its start: the CLI
    reads them from its folder once."""

    skills: List[str]
    agents: List[str]

    def missing(self, playbook: playbooks.Playbook) -> List[str]:
        """What *playbook* names that the session didn't load."""
        return [n for n in playbook.all_skills() if n not in self.skills] + [
            n for n in playbook.all_agents() if n not in self.agents
        ]


# The playbooks already said to be left out, and why.
_LEFT_OUT: Set[Tuple[str, str]] = set()


def session_names(
    checkout: Optional[Path], playbook: Optional[playbooks.Playbook] = None
) -> Loaded:
    """What a session loads. Started on a playbook other than the base one:
    that playbook's skills and subagents (with what it extends), and those of
    every playbook built on it, so the session can move on to one of them
    (autolamella to autolamella-correlative) without a restart. Else every
    playbook's of its instrument kind, as intake may set any of them. The lab's
    own skills and subagents always, a lab copy of a shipped one replacing it.
    An isolated playbook's own only (`playbooks.SessionSettings.isolated`)."""
    if playbook is not None and playbook.session.isolated:
        return Loaded(playbook.all_skills(), playbook.all_agents())
    named = playbook is not None and playbook.name != playbooks.DEFAULT
    kind = _kind(playbook)
    found = [playbook] if named else []
    for name in playbooks.available(checkout):
        if named and name == playbook.name:
            continue
        try:
            each = playbooks.load(name, checkout)
        except playbooks.PlaybookError as error:
            said = (name, str(error))
            if said not in _LEFT_OUT:
                # Read again at each look (the Knowledge window asks often):
                # said once.
                _LEFT_OUT.add(said)
                log.warning("Playbook %s is left out: %s", name, error)
            continue
        if _kind(each) != kind:
            continue
        if not named or playbook.name in each.chain[:-1]:
            found.append(each)
    skills: List[str] = []
    agents: List[str] = []
    for each in found:
        skills += [n for n in each.all_skills() if n not in skills]
        agents += [n for n in each.all_agents() if n not in agents]
    skills += [n for n in sources.lab_skills() if n not in skills]
    agents += [n for n in sources.lab_agents() if n not in agents]
    return Loaded(skills, agents)


def _kind(playbook: Optional[playbooks.Playbook]) -> str:
    """*playbook*'s instrument kind; the default kind's for none."""
    kind = playbook.instrument if playbook is not None else None
    return kind or instruments.DEFAULT


def subagent_tools(names: List[str]) -> List[str]:
    """The ``Agent(<name>)`` rules for the session's subagents."""
    return [f"Agent({name})" for name in names]


# The CLI's last lines on stderr: why a resumed conversation would not load.
CLI_SAID: "collections.deque[str]" = collections.deque(maxlen=50)

# What the CLI says when it can't load a conversation: none by that id, one too
# large for it, or a file it can't read. Only these start a fresh context on a
# resume; any other failure stops as before.
CANNOT_LOAD = re.compile(
    r"no conversation found|session\b.*\bnot found|invalid string length"
    r"|heap out of memory|allocation failed|unexpected (token|end of json)"
    r"|failed to (load|parse|read|resume)",
    re.IGNORECASE,
)


def _cli_said(line: str) -> None:
    log.debug("claude: %s", line.rstrip())
    CLI_SAID.append(line.rstrip())


def _last_said() -> str:
    """The CLI's last line that says why it can't load, shortened."""
    for line in reversed(CLI_SAID):
        if CANNOT_LOAD.search(line):
            return line.strip()[:200]
    return ""


def cannot_load(*texts: str) -> bool:
    """Whether *texts* (an error, the CLI's last lines) say the conversation
    itself can't be loaded."""
    return any(CANNOT_LOAD.search(text or "") for text in texts)


def _reload_failed(error: BaseException) -> str:
    why = str(error).strip().splitlines()[0] if str(error).strip() else ""
    return handoff_mod.RELOAD_FAILED.format(why=why[:200] or type(error).__name__)


# Said at the start of a session that loads no skills, whose start still
# names them: an eval run of the bare model.
NO_SKILLS = (
    "This session has no skills: where these steps or your instructions "
    "name a skill, go on without it."
)

# A session whose fibsem tools are only the file tools
# (`playbooks.SessionSettings.fibsem_tools`).
FILE_TOOLS_ONLY = (
    "This session's only fibsem tools are "
    + ", ".join(playbooks.FILE_TOOLS_ONLY)
    + ": skip the steps that need any other (capabilities, playbooks, the "
    "plan, the experiment, messages to the operator) and go straight to the goal."
)


def kickoff(
    resumed: bool = False,
    goal: Optional[str] = None,
    words: Optional[instruments.Texts] = None,
    skills: bool = True,
    fibsem_tools: bool = True,
) -> str:
    """The first turn: the skills, the level, and where things stand, and the
    goal the operator gave, if any. *skills* False: the session has none;
    *fibsem_tools* False: only the file tools."""
    words = words or texts()
    prompt = words.resumed if resumed else words.start
    if not skills:
        prompt += "\n\n" + NO_SKILLS
    if not fibsem_tools:
        prompt += "\n\n" + FILE_TOOLS_ONLY
    if goal:
        prompt += "\n\n" + words.goal.format(goal=goal)
    return prompt


def turn_prompt(
    lines: List[str],
    remind: Optional[List[str]] = None,
    words: Optional[instruments.Texts] = None,
    digest: Optional[str] = None,
    notes: Optional[List[str]] = None,
) -> str:
    """The watcher's lines as one turn, with what a GAP or a level change
    asks of the agent first, and the reminders *remind* the lines call for.
    The *digest* of held lines (`wake_policy`) comes first, and *notes* about
    what wakes the agent right after the lines."""
    words = words or texts()
    parts = [digest] if digest else []
    if lines:
        parts.append("The watcher printed:\n" + "\n".join(lines))
    parts += [note for note in notes or [] if note]
    prompt = "\n\n".join(parts)
    if remind:
        prompt += "\n\n" + reminders.reminder(remind)
    said = watch_mod.kinds(lines)
    if watch_mod.GAP in said:
        prompt += "\n\n" + words.reread_proposals
    if said & {
        watch_mod.AGENT_BACK,
        watch_mod.RESTARTED,
        watch_mod.LEVEL,
        watch_mod.LEVEL_LOWERED,
        watch_mod.OPERATOR_STOP,
    }:
        prompt += "\n\n" + words.reread_level
    if said & {ALARM, watch_mod.PLAN_EDITED}:
        prompt += "\n\n" + words.reread_plan
    return prompt


def context_parts(categories) -> List[Dict[str, Any]]:
    """The CLI's ``/context`` categories as the session reports them: each
    part's name and tokens, without the free space and the tools only named
    (deferred), at most `report_mod.MAX_PARTS`."""
    parts = []
    for category in categories if isinstance(categories, list) else []:
        if not isinstance(category, dict) or category.get("isDeferred"):
            continue
        name = " ".join(str(category.get("name") or "").split())[: report_mod.MAX_ITEM]
        tokens = category.get("tokens")
        if (
            not name
            or name.lower() == "free space"
            or isinstance(tokens, bool)
            or not isinstance(tokens, (int, float))
            or tokens <= 0
        ):
            continue
        parts.append({"name": name, "tokens": int(tokens)})
    return parts[: report_mod.MAX_PARTS]


def find_checkout(given: Optional[str] = None) -> Optional[Path]:
    """The folder whose ``.claude`` holds the shipped skills: the checkout
    given, else the one this module runs from, else the current folder, else
    the copy in the package (`sources.find_root`)."""
    return sources.find_root(given, BASE_SKILL)
