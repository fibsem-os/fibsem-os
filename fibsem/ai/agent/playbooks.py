"""Playbooks: how a kind of job is run, as a YAML file the agent runs with.

    # playbooks/autolamella.yaml
    description: On-grid lamellae, not correlative.
    extends: fibsem-agent            # optional
    instrument: fibsem               # the instrument kind its prompts are for
    mcp: [notebook]                  # MCP servers it uses, by name (`extra_mcp`)
    tools: [item_list]               # fibsem tools loaded from the first turn
    wakes: [decisions, run]          # what wakes the agent (`wake_lines.GROUPS`)
    session:                         # what a session STARTED on it runs with
      level: watch                   # the level the gateway's card picks first
      model: opus
      effort: high
      max_budget_usd: 500
      max_turns: 40
      mode: files                    # none, files or code
      knowledge: on                  # off: no knowledge_* tools, for an eval ablation
      fibsem_tools: all              # files: only the experiment file tools, for an eval ablation
      isolated: false                # true: load only this chain's skills, for an eval run
      wake_max_min: 240              # the longest wake-up the agent can set
      deadline_warn_min: 30          # a deadline wakes it this long before
      quiet_min: 20                  # a quiet running workflow wakes it after
      wake_on_watch: digest          # what wakes it at Watch: all or digest
      wake_on_assist: all            # ... at Assist
      wake_on_drive: all             # ... at Drive
      digest_min: 30                 # held routine lines come this long after
      digest_lines: 20               # ... or once this many are held
    skills: [autolamella]            # read at the start of the job
    optional:                        # read only when the job needs them
      - skill: autolamella-polishing
        when: before the first polishing pass
        reminders:                   # on only while that skill is loaded
          polishing_pass: Measure the band before you decide.
        agents: [autolamella-verifier]   # subagents, on while it is loaded
    agents: [my-checker]             # subagents, on with the playbook
    hooks:                           # hooks of its own (`reminders.define`)
      polishing_pass:
        label: Deciding a polishing pass
        event: before
        tools: proposal_decide|request_create
        arguments: {task_name: polish}
    reminders:
      before_milling: Confirm the current and depth.
    rules:
      - Stop at the operator's thickness target, 200 nm by default.
    scores: {...}                    # what its runs are scored on (`review_rules`)
    second_look: [{task: setup, kind: alignment_area}]   # decisions that want one
    plan: [Brief, Playbook, Rules, Steps, Progress, What worked, Summary]   # plan.md's headings

A playbook is ``<name>.yaml`` in the lab's ``~/.fibsem/knowledge/playbooks/``
or the shipped ``.claude/fibsem-agent/playbooks/``, the lab's winning. Skills,
optional skills, subagents, hooks, reminders and rules add up along ``extends``, the parent's
first; ``session`` settings and ``instrument`` too, the child's winning.
``mcp`` adds up the same way: the MCP servers the agent uses, by name, each
``fibsem`` (the MCP server, built in) or a server in the lab's ``mcp.yaml``
(`extra_mcp`). The shipped base names ``fibsem``, under every playbook of
its instrument kind; a playbook for another kind names its own, and one with
no instrument (``instrument: none``) names no ``fibsem``.

``tools`` names fibsem tools (`catalog.CATALOG`) whose schemas the CLI
loads from the first turn, where it otherwise defers every MCP tool until
the agent finds it with ToolSearch: the MCP server marks them
``anthropic/alwaysLoad``. They add up along ``extends``, under the base's
for a playbook of its instrument kind, like skills. Each costs context from
the first turn, so the list stays short. Only the playbook a session starts
on counts: the MCP server lists its tools once.

``wakes`` names the watcher's lines that wake the agent, by group
(`wake_lines.GROUPS`): the nearest playbook that names them wins, and one
that names none lets every line wake it. A line that doesn't wake it goes in
its next turn. The operator's messages, the level, Stop, the watch's own
state and the agent's own wake-ups always wake it (`wake_lines.ALWAYS`).

The shipped base playbook is the one place the agent's defaults live: it sits
under every playbook, a lab's copy of the base included, so its session
settings and its instrument kind hold wherever nothing overrides them, and its
skills under every playbook of its instrument kind (`load`). A session starts on the
playbook its launch names, else on ``fibsem-agent``, the base the shipped ones
extend; the agent proposes a better fit at intake and sets it with
``playbook_set`` once the operator agrees. ``session`` counts only at the
start: a running session keeps its model, budget and mode.

`Reminders` is what is on now: the playbook's, and those of the
optional skills the agent has loaded and not yet finished. The SDK's hooks ask
it at each call, so setting a playbook or loading a skill needs no restart.
"""

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from fibsem.ai.agent import instruments, reminders, review_rules, sources, wake_lines
from fibsem.api.catalog import CATALOG

PLAYBOOK_DIR = Path(sources.CLAUDE) / "fibsem-agent" / "playbooks"
# The playbook a session starts on when its launch names none.
DEFAULT = "fibsem-agent"
FIELDS = (
    "description",
    "extends",
    "instrument",
    "mcp",
    "tools",
    "wakes",
    "session",
    "skills",
    "optional",
    "agents",
    "hooks",
    "reminders",
    "rules",
    "scores",
    "second_look",
    "plan",
)
# plan.md's headings when a playbook names none (fibsem.server.agent.plan).
PLAN = ["Brief", "Playbook", "Rules", "Steps", "Progress", "What worked", "Summary"]
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
# An MCP server's name, as it sits in mcp__<server>__<tool> (`extra_mcp.NAME`).
_SERVER = re.compile(r"[A-Za-z][\w-]*")
# The fibsem tools a playbook's ``tools`` may name.
_TOOL_NAMES = frozenset(spec.name for spec in CATALOG)
SESSION = (
    "level",
    "model",
    "effort",
    "max_budget_usd",
    "max_turns",
    "mode",
    "knowledge",
    "fibsem_tools",
    "isolated",
    "folder",
    "wake_max_min",
    "deadline_warn_min",
    "quiet_min",
    "call_limit_min",
    "context_marks",
    "compact_window",
    "resume_max_context",
    "context_suggest",
    "context_ceiling",
    "wake_on_watch",
    "wake_on_assist",
    "wake_on_drive",
    "digest_min",
    "digest_lines",
)
# What wakes the agent at each level (`wake_policy`).
WAKE_ON = ("wake_on_watch", "wake_on_assist", "wake_on_drive")
# Numbers above 0, and the type each is read as.
NUMBERS = {
    "max_budget_usd": float,
    "max_turns": int,
    "wake_max_min": float,
    "deadline_warn_min": float,
    "quiet_min": float,
    "call_limit_min": float,
    "compact_window": int,
    "resume_max_context": int,
    "context_suggest": int,
    "context_ceiling": int,
    "digest_min": float,
    "digest_lines": int,
}
MODES = ("none", "files", "code")
# Whether the agent reads and writes the lab's knowledge (the knowledge_* tools).
KNOWLEDGE = ("on", "off")
KNOWLEDGE_TOOLS = ("knowledge_list", "knowledge_get", "knowledge_write")
# Which fibsem tools the agent has: all, or only those reading the open
# experiment's files (an eval ablation's: the model with its own code).
FIBSEM_TOOLS = ("all", "files")
# The session settings read as text naming one of a few values.
SWITCHES = ("knowledge", "fibsem_tools")
FILE_TOOLS_ONLY = (
    "experiment_list_files",
    "experiment_read_file",
    "experiment_fetch_file",
)
LEVELS = ("watch", "assist", "drive")


class PlaybookError(ValueError):
    """A playbook that can't be used, with the reason in words."""


@dataclass
class SessionSettings:
    """What a session started on the playbook runs with; None is the default."""

    level: Optional[str] = None
    """The level the gateway's Agent card picks first; the operator still starts it."""
    model: Optional[str] = None
    effort: Optional[str] = None
    max_budget_usd: Optional[float] = None
    max_turns: Optional[int] = None
    mode: Optional[str] = None
    knowledge: Optional[str] = None
    """``off`` takes the knowledge_* tools away: an eval ablation's, to measure
    what the lab's knowledge is worth. None is on."""
    fibsem_tools: Optional[str] = None
    """``files`` leaves only the fibsem tools that read the experiment's files
    (`FILE_TOOLS_ONLY`): an eval ablation's, to measure what the tools are
    worth against the model with its own code. For static eval cases; None is
    all."""
    isolated: Optional[bool] = None
    """True: the session loads only the skills and subagents this playbook's
    own chain names, not the shipped base's beneath a lab copy of it, the
    playbooks built on it or the lab's own: an eval run's, so an ablation
    measures only what it left out."""
    folder: Optional[str] = None
    wake_max_min: Optional[float] = None
    """The longest wake-up the agent can set, in minutes."""
    deadline_warn_min: Optional[float] = None
    """A deadline wakes the agent this many minutes before it, and at it."""
    quiet_min: Optional[float] = None
    """A running workflow quiet this many minutes wakes the agent, once."""
    call_limit_min: Optional[float] = None
    """The longest one fibsem tool call may hold the agent's turn, in minutes:
    a call still unanswered then comes back as an error. None is
    `harness.settings.CALL_LIMIT_MIN`."""
    context_marks: Optional[List[int]] = None
    """Context sizes, in tokens, at which the agent is told once how full its
    context is (`handoff.Marks`)."""
    compact_window: Optional[int] = None
    """The CLI's auto-compact window, in tokens (100k to 1M); None leaves the
    CLI's own, which compacts near the model's window."""
    resume_max_context: Optional[int] = None
    """A resume reloads the session's last conversation only while its
    context was below this many tokens; above it, or when the reload fails,
    the session carries on in a fresh context rebuilt from its record
    (`handoff`). None always reloads it."""
    context_suggest: Optional[int] = None
    """Above this many tokens of context, the agent is told once, at a natural
    point (`handoff.natural_point`), that it may call context_reset there."""
    context_ceiling: Optional[int] = None
    """Above this many tokens, a fresh context is due: the agent is asked for
    one at each natural point, more firmly after a few, until it resets. The
    CLI's compaction (``compact_window``) is the backstop."""
    wake_on_watch: Optional[str] = None
    """What wakes the agent at Watch until it sets its own (`wake_policy`):
    ``all`` lines, or ``digest``, routine ones held and given together."""
    wake_on_assist: Optional[str] = None
    wake_on_drive: Optional[str] = None
    digest_min: Optional[float] = None
    """Held routine lines come this many minutes after the first was held."""
    digest_lines: Optional[int] = None
    """Held routine lines come once this many are held."""

    def merged(self, child: "SessionSettings") -> "SessionSettings":
        """This, with *child*'s settings winning where it has them."""
        return SessionSettings(
            **{
                key: getattr(child, key)
                if getattr(child, key) is not None
                else getattr(self, key)
                for key in SESSION
            }
        )

    def as_dict(self) -> dict:
        return {
            key: getattr(self, key) for key in SESSION if getattr(self, key) is not None
        }


@dataclass
class Optional_:
    """An optional skill: read *when* the job needs it, its reminders on while
    it is loaded."""

    skill: str
    when: str
    hooks: List[reminders.Hook] = field(default_factory=list)
    # Subagents on while it is loaded.
    agents: List[str] = field(default_factory=list)


@dataclass
class Playbook:
    name: str
    path: Path
    hash: str
    description: Optional[str] = None
    # The chain, this playbook last: ["autolamella", "autolamella-correlative"].
    chain: List[str] = field(default_factory=list)
    skills: List[str] = field(default_factory=list)
    optional: List[Optional_] = field(default_factory=list)
    hooks: List[reminders.Hook] = field(default_factory=list)
    # The hooks it and what it extends define (``hooks``), for its reminders
    # to use beside the built-in ones (`reminders.HOOK_OPTIONS`).
    defined: Dict[str, reminders.HookOption] = field(default_factory=dict)
    rules: List[str] = field(default_factory=list)
    # What the review list scores its runs on, and the decisions that want a
    # second look (`review_rules`).
    scores: List[review_rules.ScoreKind] = field(default_factory=list)
    second_look: List[review_rules.SecondLook] = field(default_factory=list)
    # The subagents its work calls (`subagents`), by name.
    agents: List[str] = field(default_factory=list)
    # plan.md's headings, the nearest playbook's that names them.
    plan: List[str] = field(default_factory=lambda: list(PLAN))
    session: SessionSettings = field(default_factory=SessionSettings)
    # The instrument kind its prompts are for (`instruments`).
    instrument: Optional[str] = None
    # The MCP servers it uses, by name: ``fibsem`` or a lab's (`extra_mcp`).
    mcp: List[str] = field(default_factory=list)
    # The fibsem tools the CLI loads from the first turn, not deferred.
    tools: List[str] = field(default_factory=list)
    # The groups of lines that wake the agent (`wake_lines.GROUPS`); None
    # for every line.
    wakes: Optional[List[str]] = None

    def optional_skill(self, name: str) -> Optional[Optional_]:
        return next((o for o in self.optional if o.skill == name), None)

    def all_skills(self) -> List[str]:
        """Its skills, the optional ones too."""
        return _merge(self.skills, [o.skill for o in self.optional])

    def all_agents(self) -> List[str]:
        """Its subagents, those of its optional skills too, each once: two
        optional skills may name the same one."""
        named = self.agents + [a for o in self.optional for a in o.agents]
        return list(dict.fromkeys(named))

    def summary(self) -> dict:
        """The playbook as the agent and the Agent page read it."""
        return {
            "name": self.name,
            "description": self.description,
            "extends": self.chain[:-1],
            "instrument": self.instrument,
            "mcp": list(self.mcp),
            "tools": list(self.tools),
            "wakes": list(self.wakes) if self.wakes is not None else None,
            "hooks": list(self.defined),
            "skills": list(self.skills),
            "optional": [
                {
                    "skill": o.skill,
                    "when": o.when,
                    **({"agents": o.agents} if o.agents else {}),
                }
                for o in self.optional
            ],
            "reminders": [
                {"when": h.when, "label": _label(h.when, self.defined), "say": h.say}
                for h in self.hooks
            ],
            "rules": list(self.rules),
            "agents": list(self.agents),
            "plan": list(self.plan),
            "session": self.session.as_dict(),
        }

    def about(self) -> dict:
        """The playbook as it was loaded, for the Agent page
        (`fibsem.api.report.PlaybookAbout`): what the session runs,
        whatever its file says now."""

        def reminders_of(hooks: List[reminders.Hook]) -> List[dict]:
            return [
                {
                    "when": h.when,
                    "label": _label(h.when, self.defined),
                    "say": _clip(h.say),
                }
                for h in hooks
            ]

        return {
            "name": self.name,
            "hash": self.hash,
            "description": _clip(self.description) if self.description else None,
            "extends": self.chain[:-1],
            "instrument": self.instrument,
            "source": source(self.path),
            "skills": list(self.skills),
            "optional": [
                {
                    "skill": o.skill,
                    "when": _clip(o.when),
                    **({"agents": list(o.agents)} if o.agents else {}),
                    **({"reminders": reminders_of(o.hooks)} if o.hooks else {}),
                }
                for o in self.optional
            ],
            "reminders": reminders_of(self.hooks),
            "rules": [_clip(rule) for rule in self.rules],
            "agents": list(self.agents),
            "mcp": list(self.mcp),
            "tools": list(self.tools),
        }


def _clip(text: str, most: int = 2000) -> str:
    """*text*, cut to what a session report takes."""
    return text if len(text) <= most else text[: most - 1] + "…"


def source(path: Path) -> str:
    """Where playbook *path* is from: ``lab`` (the lab's own copy),
    ``plugin`` or ``shipped`` (fibsemOS's)."""
    if path.is_relative_to(sources.lab_folder("playbooks")):
        return "lab"
    for root in sources.plugin_roots():
        if path.is_relative_to(root):
            return "plugin"
    return "shipped"


def _label(when: str, defined: Optional[Dict[str, reminders.HookOption]] = None) -> str:
    option = reminders.options(defined).get(when)
    return option.label if option else when


def dirs(checkout: Optional[Path], lab: Optional[Path] = None) -> List[Path]:
    """Where playbooks are looked for, the first found winning: the lab's
    (*lab* in its place when given), the shipped ones, then the plugins'."""
    return [
        lab if lab is not None else sources.lab_folder("playbooks"),
        *sources.claude_dirs(checkout, str(PLAYBOOK_DIR.relative_to(sources.CLAUDE))),
    ]


def find(
    name: str, checkout: Optional[Path], lab: Optional[Path] = None
) -> Optional[Path]:
    if not _NAME.fullmatch(name or ""):
        return None
    for folder in dirs(checkout, lab):
        path = folder / f"{name}.yaml"
        if path.is_file():
            return path
    return None


def available(checkout: Optional[Path]) -> List[str]:
    """Every playbook's name, sorted."""
    names = set()
    for folder in dirs(checkout):
        if folder.is_dir():
            names.update(path.stem for path in folder.glob("*.yaml"))
    return sorted(names)


def own_hooks(checkout: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """Per playbook, the hooks it defines itself, not those it extends; a
    playbook that doesn't load is left out."""
    found: Dict[str, Dict[str, Any]] = {}
    for name in available(checkout):
        try:
            playbook = load(name, checkout)
            parent = playbook.chain[-2] if len(playbook.chain) > 1 else None
            inherited = load(parent, checkout).defined if parent else {}
        except PlaybookError:
            continue
        own = {k: v for k, v in playbook.defined.items() if inherited.get(k) != v}
        if own:
            found[name] = own
    return found


def load(
    name: str, checkout: Optional[Path], efforts=(), lab: Optional[Path] = None
) -> Playbook:
    """Playbook *name* with what it extends added in, on the shipped base
    playbook's session settings and instrument kind, and its skills and
    servers for a playbook of the base's instrument kind; a
    `PlaybookError` says what is wrong with it. *efforts*, when given, are
    the efforts allowed. *lab*, when given, is read in place of the lab's
    playbooks folder."""
    playbook = _load(name, checkout, [], tuple(efforts), lab)
    base = shipped_base(checkout)
    if base is not None:
        playbook.instrument = playbook.instrument or base.instrument
        # The base's skills and servers are for its instrument kind: a
        # playbook for another kind names its own.
        if playbook.instrument == base.instrument:
            if not playbook.session.isolated:
                playbook.skills = _merge(base.skills, playbook.skills)
            playbook.mcp = _merge(base.mcp, playbook.mcp)
            playbook.tools = _merge(base.tools, playbook.tools)
        playbook.session = base.session.merged(playbook.session)
    if playbook.session.knowledge == "off":
        playbook.tools = [t for t in playbook.tools if t not in KNOWLEDGE_TOOLS]
    if playbook.session.fibsem_tools == "files":
        playbook.tools = [t for t in playbook.tools if t in FILE_TOOLS_ONLY]
    if checkout is not None:
        kinds = instruments.kinds(checkout)
        if (playbook.instrument or instruments.DEFAULT) not in kinds:
            raise PlaybookError(
                f"{playbook.path}: no instrument kind {playbook.instrument!r} "
                f"(one of {', '.join(kinds) or 'none'})"
            )
    _check_reminders(playbook)
    return playbook


def _check_reminders(playbook: Playbook) -> None:
    """Refuse a reminder on a hook the playbook can't use: another instrument
    kind's. It would never fire."""
    kind = playbook.instrument or instruments.DEFAULT
    offered = reminders.offered(kind, playbook.defined)
    hooks = playbook.hooks + [h for o in playbook.optional for h in o.hooks]
    for when in sorted({h.when for h in hooks} - set(offered)):
        raise PlaybookError(
            f"{playbook.path}: reminder {when} is for another instrument kind's "
            f"tools, not {kind}'s"
        )


def shipped_base(checkout: Optional[Path]) -> Optional[Playbook]:
    """The base playbook as fibsemOS ships it, never the lab's copy: where
    the agent's defaults live. None without a checkout or the file."""
    if checkout is None:
        return None
    path = checkout / PLAYBOOK_DIR / f"{DEFAULT}.yaml"
    if not path.is_file():
        return None
    return _read(DEFAULT, path, checkout, None, ())


def shipped_names(checkout: Optional[Path]) -> Dict[str, List[str]]:
    """Every skill (the optional ones too) and subagent the shipped playbooks
    name, in file order: what fibsem-agent may load of the checkout's
    ``.claude``, whose other skills are for developers."""
    found: Dict[str, List[str]] = {"skills": [], "agents": []}
    folder = checkout / PLAYBOOK_DIR if checkout is not None else None
    if folder is None or not folder.is_dir():
        return found
    for path in sorted(folder.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_bytes()) or {}
        except yaml.YAMLError:
            continue
        if not isinstance(data, dict):
            continue
        optional = [o for o in data.get("optional") or [] if isinstance(o, dict)]
        skills = list(data.get("skills") or []) + [o.get("skill") for o in optional]
        agents = list(data.get("agents") or []) + [
            a for o in optional for a in o.get("agents") or []
        ]
        for kind, names in (("skills", skills), ("agents", agents)):
            found[kind] = _merge(
                found[kind], [n for n in names if isinstance(n, str) and n]
            )
    return found


def _load(
    name: str,
    checkout: Optional[Path],
    seen: List[str],
    efforts=(),
    lab: Optional[Path] = None,
) -> Playbook:
    if name in seen:
        raise PlaybookError(
            f"playbook {name} extends itself: {' -> '.join(seen + [name])}"
        )
    path = find(name, checkout, lab)
    if path is None:
        where = " or ".join(str(d) for d in dirs(checkout, lab))
        if seen:
            raise PlaybookError(f"{seen[-1]} extends {name}, which isn't in {where}")
        raise PlaybookError(f"No playbook {name!r} in {where}")
    return _read(name, path, checkout, seen, efforts, lab)


def _read(
    name: str,
    path: Path,
    checkout: Optional[Path],
    seen: Optional[List[str]],
    efforts=(),
    lab: Optional[Path] = None,
) -> Playbook:
    """The playbook in *path*; with *seen* (the chain so far), what it
    extends added in, else on its own."""
    raw = path.read_bytes()
    try:
        data = yaml.safe_load(raw) or {}
    except yaml.YAMLError as error:
        raise PlaybookError(f"{path} isn't YAML: {error}") from None
    if not isinstance(data, dict):
        raise PlaybookError(f"{path} must be a mapping")
    unknown = sorted(set(data) - set(FIELDS))
    if unknown:
        raise PlaybookError(f"{path}: unknown field(s) {', '.join(unknown)}")
    parent = None
    if data.get("extends") is not None:
        extends = data["extends"]
        if not isinstance(extends, str):
            raise PlaybookError(f"{path}: extends is one playbook's name")
        if seen is not None:
            parent = _load(extends, checkout, seen + [name], efforts, lab)
    instrument = data.get("instrument")
    if instrument is not None and (
        not isinstance(instrument, str) or not _NAME.fullmatch(instrument)
    ):
        raise PlaybookError(f"{path}: instrument is one instrument kind's name")
    skills = _names(data.get("skills"), "skills", path)
    mcp = _names(data.get("mcp"), "mcp", path)
    bad = [m for m in mcp if not _SERVER.fullmatch(m)]
    if bad:
        raise PlaybookError(
            f"{path}: mcp lists servers by name, not {', '.join(bad)}: letters, "
            "digits, _ and -, letter first"
        )
    tools = _names(data.get("tools"), "tools", path)
    unknown = [t for t in tools if t not in _TOOL_NAMES]
    if unknown:
        raise PlaybookError(
            f"{path}: tools names no fibsem tool {', '.join(unknown)}: a tool's "
            "name without mcp__fibsem__, as fibsem-mcp lists it"
        )
    wakes = None
    if data.get("wakes") is not None:
        wakes = _names(data.get("wakes"), "wakes", path)
        unknown = [w for w in wakes if w not in wake_lines.GROUPS]
        if unknown:
            raise PlaybookError(
                f"{path}: wakes names {', '.join(unknown)}; one of "
                f"{', '.join(wake_lines.GROUPS)}"
            )
    defined = {
        **(parent.defined if parent else {}),
        **_defined(data.get("hooks"), path),
    }
    optional = _optional(data.get("optional"), path, defined)
    hooks = _reminders(data.get("reminders"), path, defined)
    rules = _names(data.get("rules"), "rules", path)
    try:
        scores = review_rules.scores(data.get("scores"))
        looks = review_rules.second_looks(data.get("second_look"))
    except review_rules.RuleError as error:
        raise PlaybookError(f"{path}: {error}") from None
    agents = _names(data.get("agents"), "agents", path)
    plan = _names(data.get("plan"), "plan", path)
    session = _session(data.get("session"), path, efforts)
    if any("#" in h or len(h) > 60 for h in plan):
        raise PlaybookError(
            f"{path}: plan lists headings, no # and at most 60 characters"
        )
    if checkout is not None:
        missing = [
            skill
            for skill in skills + [o.skill for o in optional]
            if sources.skill_dir(skill, checkout) is None
        ]
        if missing:
            raise PlaybookError(f"{path}: no skill {', '.join(missing)}")
        named = agents + [a for o in optional for a in o.agents]
        missing = [a for a in named if sources.agent_file(a, checkout) is None]
        if missing:
            raise PlaybookError(f"{path}: no subagent {', '.join(missing)}")
    digest = hashlib.sha256(raw)
    if parent is not None:
        digest.update(parent.hash.encode())
    description = data.get("description")
    playbook = Playbook(
        name=name,
        path=path,
        hash=digest.hexdigest()[:12],
        description=str(description).strip() if description else None,
        chain=(parent.chain if parent else []) + [name],
        skills=_merge(parent.skills if parent else [], skills),
        optional=_merge_optional(parent.optional if parent else [], optional),
        hooks=(parent.hooks if parent else []) + hooks,
        defined=defined,
        rules=_merge(parent.rules if parent else [], rules),
        scores=review_rules.merged(parent.scores if parent else [], scores),
        second_look=(parent.second_look if parent else []) + looks,
        agents=_merge(parent.agents if parent else [], agents),
        plan=plan or (parent.plan if parent else list(PLAN)),
        session=(parent.session if parent else SessionSettings()).merged(session),
        instrument=instrument or (parent.instrument if parent else None),
        mcp=_merge(parent.mcp if parent else [], mcp),
        tools=_merge(parent.tools if parent else [], tools),
        wakes=wakes if wakes is not None else (parent.wakes if parent else None),
    )
    return playbook


def _session(value: Any, path: Path, efforts=()) -> SessionSettings:
    if value is None:
        return SessionSettings()
    if not isinstance(value, dict):
        raise PlaybookError(f"{path}: session is a mapping of settings")
    unknown = sorted(set(value) - set(SESSION))
    if unknown:
        raise PlaybookError(f"{path}: unknown session setting(s) {', '.join(unknown)}")
    found = {}
    for key in ("level", "model", "effort", "mode", *SWITCHES, "folder", *WAKE_ON):
        given = value.get(key)
        if given is None:
            continue
        if isinstance(given, bool) and key == "knowledge":
            # YAML reads a bare on or off as true or false
            given = "on" if given else "off"
        if not isinstance(given, str) or not given.strip():
            raise PlaybookError(f"{path}: session {key} must be text")
        found[key] = given.strip()
    for key, kind in NUMBERS.items():
        given = value.get(key)
        if given is None:
            continue
        if isinstance(given, bool) or not isinstance(given, (int, float)) or given <= 0:
            raise PlaybookError(f"{path}: session {key} must be a number above 0")
        found[key] = kind(given)
    isolated = value.get("isolated")
    if isolated is not None:
        if not isinstance(isolated, bool):
            raise PlaybookError(f"{path}: session isolated is true or false")
        found["isolated"] = isolated
    marks = value.get("context_marks")
    if marks is not None:
        if not isinstance(marks, list) or not all(
            isinstance(m, int) and not isinstance(m, bool) and m > 0 for m in marks
        ):
            raise PlaybookError(
                f"{path}: session context_marks must be a list of token counts above 0"
            )
        found["context_marks"] = sorted(set(marks))
    if found.get("level", "watch") not in LEVELS:
        raise PlaybookError(f"{path}: session level is one of {', '.join(LEVELS)}")
    if found.get("mode", "none") not in MODES:
        raise PlaybookError(f"{path}: session mode is one of {', '.join(MODES)}")
    if found.get("knowledge", "on") not in KNOWLEDGE:
        raise PlaybookError(f"{path}: session knowledge is on or off")
    if found.get("fibsem_tools", "all") not in FIBSEM_TOOLS:
        raise PlaybookError(f"{path}: session fibsem_tools is all or files")
    for key in WAKE_ON:
        if found.get(key, "all") not in wake_lines.WAKE_MODES:
            raise PlaybookError(
                f"{path}: session {key} is one of {', '.join(wake_lines.WAKE_MODES)}"
            )
    if efforts and found.get("effort", efforts[0]) not in efforts:
        raise PlaybookError(f"{path}: session effort is one of {', '.join(efforts)}")
    return SessionSettings(**found)


def _names(value: Any, key: str, path: Path) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(
        isinstance(v, str) and v.strip() for v in value
    ):
        raise PlaybookError(f"{path}: {key} must be a list of text")
    return [v.strip() for v in value]


def _defined(value: Any, path: Path) -> Dict[str, reminders.HookOption]:
    """The hooks a playbook defines (``hooks: {name: {...}}``), checked."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise PlaybookError(
            f"{path}: hooks defines this playbook's own hooks, a mapping of name "
            "to {label, event, tools, arguments, answer_has, instrument}; an app's "
            "hooks are no longer built in, so its playbook defines them"
        )
    try:
        return {
            name: reminders.define(name, given, _TOOL_NAMES)
            for name, given in value.items()
        }
    except reminders.HookError as error:
        raise PlaybookError(f"{path}: {error}") from None


def _reminders(
    value: Any,
    path: Path,
    defined: Optional[Dict[str, reminders.HookOption]] = None,
) -> List[reminders.Hook]:
    """``{when: say}`` as hooks, in the file's order; *defined*, the hooks the
    playbook defines beside the built-in ones."""
    if value is None:
        return []
    if not isinstance(value, dict):
        raise PlaybookError(f"{path}: reminders is a mapping of when to what to say")
    known = reminders.options(defined)
    hooks = []
    for when, say in value.items():
        if when not in known:
            raise PlaybookError(
                f"{path}: no hook option {when!r} "
                f"(one of {', '.join(known)}; fibsem-agent --list-hooks)"
            )
        if not isinstance(say, str) or not say.strip():
            raise PlaybookError(f"{path}: the {when} reminder says nothing")
        hooks.append(reminders.Hook(when, " ".join(say.split())))
    return hooks


def _optional(
    value: Any,
    path: Path,
    defined: Optional[Dict[str, reminders.HookOption]] = None,
) -> List[Optional_]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise PlaybookError(f"{path}: optional is a list of skills")
    found = []
    for entry in value:
        if not isinstance(entry, dict) or not {"skill", "when"} <= set(entry):
            raise PlaybookError(f"{path}: each optional skill has a skill and a when")
        extra = sorted(set(entry) - {"skill", "when", "reminders", "agents"})
        if extra:
            raise PlaybookError(f"{path}: unknown field(s) {', '.join(extra)}")
        skill, when = entry["skill"], entry["when"]
        if not isinstance(skill, str) or not isinstance(when, str) or not when.strip():
            raise PlaybookError(f"{path}: an optional skill's skill and when are text")
        found.append(
            Optional_(
                skill,
                " ".join(when.split()),
                _reminders(entry.get("reminders"), path, defined),
                _names(entry.get("agents"), "agents", path),
            )
        )
    return found


def _merge(first: List[str], then: List[str]) -> List[str]:
    return first + [item for item in then if item not in first]


def _merge_optional(first: List[Optional_], then: List[Optional_]) -> List[Optional_]:
    """The parent's, then the child's; a child's entry for the same skill
    replaces its when and adds its reminders."""
    merged = {
        o.skill: Optional_(o.skill, o.when, list(o.hooks), list(o.agents))
        for o in first
    }
    for o in then:
        if o.skill in merged:
            merged[o.skill].when = o.when
            merged[o.skill].hooks += o.hooks
            merged[o.skill].agents = _merge(merged[o.skill].agents, o.agents)
        else:
            merged[o.skill] = Optional_(o.skill, o.when, list(o.hooks), list(o.agents))
    return list(merged.values())


class Reminders:
    """What is said at each moment now: the playbook's reminders, and those
    of its optional skills while they are loaded. All that apply are said
    together, duplicates dropped."""

    def __init__(self, on_change: Optional[Callable[[], None]] = None) -> None:
        self.playbook: Optional[Playbook] = None
        self.chosen_by: Optional[str] = None
        # Optional skills: name -> "loaded" | "done".
        self.skills: Dict[str, str] = {}
        self.done: Dict[str, str] = {}
        self._on_change = on_change

    def set(self, playbook: Optional[Playbook], chosen_by: str) -> None:
        self.playbook, self.chosen_by = playbook, chosen_by
        self.skills, self.done = {}, {}
        self._changed()

    def loaded(self, skill: str) -> Optional[Optional_]:
        """*skill* was read: an optional one's reminders go on. Answers the
        playbook's entry for it, else None."""
        entry = self.playbook.optional_skill(skill) if self.playbook else None
        if entry is not None and self.skills.get(skill) != "loaded":
            self.skills[skill] = "loaded"
            self._changed()
        return entry

    def finished(self, skill: str, summary: str) -> bool:
        """An optional skill is done: its reminders go off. False if it
        isn't one the playbook has loaded."""
        if self.skills.get(skill) != "loaded":
            return False
        self.skills[skill] = "done"
        self.done[skill] = summary
        self._changed()
        return True

    def subagents(self) -> List[str]:
        """The subagents on now: the playbook's, and those of its optional
        skills while they are loaded. None without a playbook."""
        if self.playbook is None:
            return []
        on = list(self.playbook.agents)
        for entry in self.playbook.optional:
            if self.skills.get(entry.skill) == "loaded":
                on += [a for a in entry.agents if a not in on]
        return on

    def texts(self, when: str) -> List[str]:
        said: List[str] = []
        hooks: List[reminders.Hook] = []
        if self.playbook is not None:
            hooks += self.playbook.hooks
            for entry in self.playbook.optional:
                if self.skills.get(entry.skill) == "loaded":
                    hooks += entry.hooks
        for hook in hooks:
            if hook.when == when and hook.say not in said:
                said.append(hook.say)
        return said

    def for_lines(self, lines: List[str]) -> List[str]:
        """What is said with a turn of watcher *lines*: the reminders of the
        watcher options a line matches."""
        said: List[str] = []
        for when, option in self.options().items():
            if option.event == reminders.WATCHER and option.on_lines(lines):
                said += [t for t in self.texts(when) if t not in said]
        return said

    def state(self) -> dict:
        """For the session record and the Agent page."""
        if self.playbook is None:
            return {"playbook": None}
        return {
            "playbook": {
                "name": self.playbook.name,
                "hash": self.playbook.hash,
                "chosen_by": self.chosen_by,
                "skills": [
                    {
                        "skill": o.skill,
                        "state": self.skills.get(o.skill, "not loaded"),
                        **(
                            {"summary": self.done[o.skill]}
                            if o.skill in self.done
                            else {}
                        ),
                    }
                    for o in self.playbook.optional
                ],
            }
        }

    def restore(self, state: dict, checkout: Optional[Path]) -> Optional[str]:
        """Pick up a resumed session's playbook; why not, if it can't be."""
        given = (state or {}).get("playbook")
        if not given:
            return None
        # A session that ended before it kept its playbook's state recorded only
        # the name it started with.
        if isinstance(given, str):
            given = {"name": given}
        try:
            playbook = load(given["name"], checkout)
        except PlaybookError as error:
            return str(error)
        self.playbook, self.chosen_by = playbook, given.get("chosen_by")
        for row in given.get("skills") or []:
            if row.get("state") in ("loaded", "done"):
                self.skills[row["skill"]] = row["state"]
            if row.get("summary"):
                self.done[row["skill"]] = row["summary"]
        return None

    def _changed(self) -> None:
        if self._on_change is not None:
            self._on_change()

    def options(self) -> Dict[str, reminders.HookOption]:
        """The hooks the playbook on now can use: the built-in ones and those
        it defines."""
        return reminders.options(self.playbook.defined if self.playbook else None)

    def sdk_hooks(self, server: str) -> dict:
        """One SDK matcher per event a hook can fire on, each asking at the
        call which hooks match and what is on now: a playbook set later may
        define hooks the session's first one didn't."""
        from claude_agent_sdk import HookMatcher

        return {
            event: [
                HookMatcher(
                    matcher=f"mcp__{server}__.*",
                    hooks=[self.callback(event, server)],
                )
            ]
            for event in reminders.SDK_EVENTS
        }

    def callback(self, event: str, server: str):
        async def hook(hook_input, tool_use_id, context):
            texts: List[str] = []
            for when, option in self.options().items():
                if option.event != event or not option.applies(hook_input, server):
                    continue
                texts += [t for t in self.texts(when) if t not in texts]
            if not texts:
                return {}
            return {
                "hookSpecificOutput": {
                    "hookEventName": event,
                    "additionalContext": reminders.reminder(texts),
                }
            }

        return hook
