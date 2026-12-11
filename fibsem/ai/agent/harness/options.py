"""The SDK's options for a session: its MCP servers, the tools it is granted and the level gate."""

import asyncio
import json
import os
import re
import shutil
import sys
import sysconfig
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

from fibsem.ai.agent import background as background_mod
from fibsem.ai.agent import (
    code_mode,
    extra_mcp,
    instruments,
    mirror,
    playbooks,
    reminders,
    wake_policy,
)
from fibsem.ai.agent import handoff as handoff_mod
from fibsem.ai.agent.harness.prompts import (
    Loaded,
    _cli_said,
    defaults,
    session_names,
    subagent_tools,
    system_prompt,
    texts,
)
from fibsem.ai.agent.harness.settings import (
    ALLOWED_TOOLS,
    BACKGROUND_OFF,
    BUILT_IN_TOOLS,
    CALL_LIMIT_MIN,
    CLI_ENV,
    DENIED_TOOLS,
    HARNESS_SERVER,
    HUB_SERVER,
    HUB_URL_ENV,
    MAX_BUFFER_SIZE,
    PERMISSION_MODE,
    RECORD_SERVER,
    SERVER,
    SetupRefused,
    log,
)
from fibsem.ai.agent.harness.wakes import Alarm, PlaybookControl, wake_server
from fibsem.api.catalog import INSTRUMENT_ENV
from fibsem.client.tools import LONGEST_WAIT_ENV
from fibsem.client.transport import (
    HOST_TOKEN_ENV,
    SERVER_TOKEN_ENV,
    SERVER_URL_ENV,
)


def mcp_names(
    playbook: Optional[playbooks.Playbook],
    extras: Dict[str, extra_mcp.Server],
    host: bool = False,
) -> List[str]:
    """The MCP servers *playbook* names (``mcp``): ``fibsem``, the MCP server,
    and any of the lab's (*extras*). Without a playbook, the MCP server alone.
    A lab server that isn't there is left off, with a warning. Raises
    `SetupRefused`, without an
    agent *host*, for a playbook without ``fibsem``: the agent's wake-ups and
    its record go through the App Server then. A playbook with no instrument
    (``instrument: none``) has no ``fibsem`` and runs through a host."""
    if playbook is not None and playbook.instrument == instruments.NONE:
        if not host:
            raise SetupRefused(
                f"The {playbook.name} playbook has no instrument: it keeps its "
                "record on an Agent Server, so start it with --host."
            )
        if SERVER in playbook.mcp:
            raise SetupRefused(
                f"The {playbook.name} playbook has no instrument, so no "
                f"{SERVER} server: take {SERVER} out of its mcp."
            )
        names = list(playbook.mcp)
    else:
        names = (
            list(playbook.mcp) if playbook is not None and playbook.mcp else [SERVER]
        )
    missing = [n for n in names if n not in (SERVER, HUB_SERVER) and n not in extras]
    if playbook is not None and HUB_SERVER in names and not os.environ.get(HUB_URL_ENV):
        # Only an agent the Hub starts, with a playbook that names it, has it.
        log.warning(
            f"The {playbook.name} playbook uses the {HUB_SERVER} server, which "
            "only an agent the Hub runs has; the agent starts without it."
        )
        names = [n for n in names if n != HUB_SERVER]
    if missing:
        # Not set up, or set up wrong (`extra_mcp.usable`): the session runs
        # without it, and the skills say what to do then.
        log.warning(
            f"The {playbook.name} playbook uses the MCP server(s) "
            f"{', '.join(missing)}, which {extra_mcp.path()} doesn't set up "
            "usably; the agent starts without them."
        )
        names = [n for n in names if n not in missing]
    if SERVER not in names and not host:
        raise SetupRefused(
            f"The {playbook.name} playbook's mcp has no {SERVER}: without "
            "--host the agent hears from the app and keeps its record through "
            "it, so it needs it."
        )
    return names


def used_servers(
    extras: Dict[str, extra_mcp.Server], names: List[str]
) -> Dict[str, extra_mcp.Server]:
    """The lab's servers (*extras*) the session's *names* name: a lab server
    is on only for a playbook that names it in ``mcp``."""
    return {name: extras[name] for name in names if name in extras}


def granted_tools(
    loaded: Loaded,
    extras,
    host: bool = False,
    fibsem: bool = True,
    hub: bool = False,
) -> List[str]:
    """The tools allowed without asking: the fibsem tools (with *fibsem*, the
    MCP server among the session's servers), the harness's, the subagents', the
    lab servers', with an agent host the record tools and with *hub* the
    Hub's reads."""
    mcp_server = f"mcp__{SERVER}__*"
    own = [t for t in ALLOWED_TOOLS if fibsem or t != mcp_server]
    granted = own + subagent_tools(loaded.agents) + extra_mcp.allowed(extras)
    if host:
        granted = granted + [f"mcp__{RECORD_SERVER}__*"]
    if hub:
        granted = granted + [f"mcp__{HUB_SERVER}__*"]
    return granted


def _servers(
    names: List[str],
    server: Dict[str, Any],
    extras: Dict[str, extra_mcp.Server],
    host: Optional[str],
    command: List[str],
    always: List[str],
) -> Dict[str, Any]:
    """The session's MCP servers by name: those *names* names, and with an
    agent *host* the record server there."""
    servers: Dict[str, Any] = {}
    lab = extra_mcp.definitions(extras)
    for name in names:
        if name == HUB_SERVER:
            servers[name] = hub_server(host is not None)
        else:
            servers[name] = server if name == SERVER else lab[name]
    if host:
        # The address goes on the command line; its token, by name only.
        servers[RECORD_SERVER] = {
            "type": "stdio",
            "command": command[0],
            "args": command[1:]
            + ["--url", host, "--token-env", HOST_TOKEN_ENV, "--record-only"]
            + always,
        }
    return servers


def hub_server(host: bool) -> Dict[str, Any]:
    """The Hub's read-only server (`fibsem.hub.see_mcp`): its address on the
    command line, and the agent's own token (the Agent Server's with a *host*,
    else the gateway's) by the name of the variable that holds it."""
    return {
        "type": "stdio",
        "command": sys.executable,
        "args": [
            "-I",
            "-m",
            "fibsem.hub.see_mcp",
            "--url",
            os.environ.get(HUB_URL_ENV, ""),
            "--token-env",
            HOST_TOKEN_ENV if host else SERVER_TOKEN_ENV,
        ],
    }


def _hidden(extras, secrets: Dict[str, str]) -> List[str]:
    """The lab servers' tools that mcp.yaml doesn't list, kept from the
    model. A server that can't be listed is warned about: its other tools stay
    in sight, and the level gate still refuses them."""
    if not extras:
        return []
    try:
        return extra_mcp.hidden(extras, secrets)
    except extra_mcp.ExtraMcpError as error:
        log.warning(f"{error}; the agent may see tools mcp.yaml doesn't list")
        return []


def level_gate(extras, url: Optional[str], token: Optional[str]):
    """The PreToolUse hook that refuses a lab server's tool the agent level
    doesn't reach (`extra_mcp.refusal`), reading the level from the App
    Server at each call, so the operator's change holds at once."""

    async def hook(hook_input, tool_use_id, context):
        tool = str(hook_input.get("tool_name") or "")
        why = await asyncio.to_thread(
            extra_mcp.refusal, extras, tool, lambda: extra_mcp.read_level(url, token)
        )
        if why is None:
            return {}
        log.info(f"refused {tool}: {why}")
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": why,
            }
        }

    return hook


def _with_level_gate(hooks: Optional[dict], extras, url, token) -> Optional[dict]:
    """*hooks* with the level gate on every lab server's tools."""
    if not extras:
        return hooks
    from claude_agent_sdk import HookMatcher

    names = "|".join(re.escape(name) for name in extras)
    hooks = dict(hooks or {})
    hooks["PreToolUse"] = [
        HookMatcher(
            matcher=f"mcp__({names})__.*", hooks=[level_gate(extras, url, token)]
        )
    ] + list(hooks.get("PreToolUse", []))
    return hooks


def _name_call(url: str, token: Optional[str], body: Dict[str, str]) -> None:
    request = urllib.request.Request(
        url.rstrip("/") + "/app/agent/calls",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {token}"} if token else {}),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=CALL_NAME_TIMEOUT_S):
            pass
    except Exception:  # noqa: BLE001 - the call goes ahead, unnamed
        log.debug("could not name the agent of a call", exc_info=True)


# How long a call waits to have its agent named before it goes ahead unnamed.
CALL_NAME_TIMEOUT_S = 2.0


def call_names_hook(url: Optional[str], token: Optional[str]):
    """The PreToolUse hook on fibsem's tools that tells the App Server which
    agent makes each call (``POST /app/agent/calls``): the lead, or a
    subagent's name and its run's id. The MCP server names the call by the same
    id, so the record of it names the agent."""

    async def hook(hook_input, tool_use_id, context):
        if not url or not tool_use_id:
            return {}
        agent_id = hook_input.get("agent_id")
        name = hook_input.get("agent_type") or ("subagent" if agent_id else "lead")
        body = {"call_id": str(tool_use_id), "agent": str(name)}
        if agent_id:
            body["agent_id"] = str(agent_id)
        await asyncio.to_thread(_name_call, url, token, body)
        return {}

    return hook


def _with_call_names(hooks: Optional[dict], url, token) -> Optional[dict]:
    """*hooks* with `call_names_hook` on fibsem's tools."""
    if not url:
        return hooks
    from claude_agent_sdk import HookMatcher

    hooks = dict(hooks or {})
    hooks["PreToolUse"] = [
        HookMatcher(matcher=f"mcp__{SERVER}__.*", hooks=[call_names_hook(url, token)])
    ] + list(hooks.get("PreToolUse", []))
    return hooks


def mcp_server_command() -> List[str]:
    """``fibsem-mcp`` of this environment, by absolute path. Failing that,
    ``python -I -m``, which keeps the current folder off the path, so another
    checkout there cannot shadow the installed fibsem."""
    scripts = sysconfig.get_path("scripts")
    found = shutil.which("fibsem-mcp", path=scripts) if scripts else None
    if found:
        return [str(Path(found).resolve())]
    return [sys.executable, "-I", "-m", "fibsem.ai.agent.mcp.server"]


def always_loaded(playbook: Optional[playbooks.Playbook]) -> List[str]:
    """The MCP server's arguments for the playbook's ``tools``: none without."""
    if playbook is None or not playbook.tools:
        return []
    return ["--always-load", ",".join(playbook.tools)]


def _limit_calls(server: dict, limit_min: Optional[float]) -> Dict[str, str]:
    """Set *server*'s per-call limit (`playbooks.SessionSettings.call_limit_min`)
    and answer the CLI's environment that ends the MCP server's own wait a
    minute sooner, so its answer comes first."""
    limit_s = (limit_min or CALL_LIMIT_MIN) * 60
    server["timeout"] = int(limit_s * 1000)
    return {LONGEST_WAIT_ENV: f"{max(limit_s - 60, limit_s / 2):g}"}


def build_options(
    checkout: Path,
    url: Optional[str] = None,
    token: Optional[str] = None,
    model: Optional[str] = None,
    max_turns: Optional[int] = None,
    resume: Optional[str] = None,
    effort: Optional[str] = None,
    work: Optional[Path] = None,
    session_id: Optional[str] = None,
    code: bool = True,
    alarm: Optional[Alarm] = None,
    playbook: Optional[playbooks.Playbook] = None,
    transcript: Optional[Path] = None,
    cwd: Optional[Path] = None,
    control: Optional[PlaybookControl] = None,
    loaded: Optional[Loaded] = None,
    words: Optional[instruments.Texts] = None,
    extras: Optional[Dict[str, extra_mcp.Server]] = None,
    host: Optional[str] = None,
    host_token: Optional[str] = None,
    handoff: Optional[handoff_mod.Handoff] = None,
    wake_on: Optional[wake_policy.WakeOn] = None,
    grants: Optional[code_mode.Grants] = None,
    runs: Optional[background_mod.Runs] = None,
):
    """The SDK session: the MCP servers the *playbook* names (``mcp``; the
    MCP server alone without one), among them the lab's (*extras*, else read;
    `extra_mcp`) and no other of the lab's, the *loaded* skills and
    subagents (`session_names`) and nothing else of the user's Claude Code
    config. With an agent *host*, its own MCP server offers the record tools
    there, and the instrument's MCP server offers the rest. Settings left None are the base playbook's. With ``work``, code
    mode: the code tools, sandboxed, in ``work`` (``code_mode.prepare`` has
    copied the skills there); without ``code``, the file tools only. The
    *playbook* the session starts on puts its rules in the prompt, and its
    reminders hold when there is no *control* to ask. With
    *transcript*, a folder, the CLI's transcript is copied there as it is
    written (`mirror.TranscriptMirror`). With *handoff*, the agent has the
    ``context_reset`` tool. The CLI's compaction is always asked to keep what
    the instrument kind's ``handoff.md`` says, and the playbook's
    ``compact_window`` sets where it compacts. With *runs*, the subagents
    that only read may run in the background (`background`)."""
    from claude_agent_sdk import ClaudeAgentOptions

    loaded = loaded or session_names(checkout, playbook)
    extras = extra_mcp.usable()[0] if extras is None else extras
    base = defaults()
    compact = (
        words or texts(playbook.instrument if playbook is not None else None)
    ).handoff_compact
    command = mcp_server_command()
    # The playbook's tools, which the CLI loads from the first turn; each
    # MCP server marks those it offers.
    always = always_loaded(playbook)
    server = {
        "type": "stdio",
        "command": command[0],
        "args": command[1:] + (["--no-record"] if host else []) + always,
    }
    # In the CLI's environment, which the MCP server inherits: the server entry
    # goes on the CLI's command line, where anyone can list it.
    env = dict(CLI_ENV)
    if runs is None:
        # Nothing to say which subagents may: none runs in the background.
        env[BACKGROUND_OFF] = "1"
    settings_now = playbook.session if playbook is not None else base
    env.update(handoff_mod.compact_env(settings_now.compact_window))
    env.update(_limit_calls(server, settings_now.call_limit_min))
    if url:
        env[SERVER_URL_ENV] = url
    if token:
        env[SERVER_TOKEN_ENV] = token
    # The MCP server offers this instrument kind's tools only.
    kind = playbook.instrument if playbook is not None else None
    if kind:
        env[INSTRUMENT_ENV] = kind
    # The playbook's servers, in its order: the MCP server and the lab's it
    # names. The lab's others are off.
    names = mcp_names(playbook, extras, host is not None)
    extras = used_servers(extras, names)
    # The extra servers' tokens: their entries name them, ${NAME}, and the
    # CLI fills them in from here (`extra_mcp.definitions`).
    secrets = extra_mcp.tokens(extras)
    env.update(secrets)
    if host_token:
        env[HOST_TOKEN_ENV] = host_token
    granted = granted_tools(
        loaded, extras, host is not None, SERVER in names, HUB_SERVER in names
    )
    tools, allowed, denied = BUILT_IN_TOOLS, granted, DENIED_TOOLS
    settings = None
    if work is not None:
        env.update(code_mode.env(work))
        given = code_mode.tools(code)
        tools = BUILT_IN_TOOLS + given
        allowed = granted + code_mode.allowed_tools(work, code, grants)
        denied = [tool for tool in DENIED_TOOLS if tool not in given]
        settings = code_mode.settings_json(work, {**os.environ, **env}, code, grants)
    denied = denied + _hidden(extras, secrets)
    if playbook is not None and playbook.session.knowledge == "off":
        denied = denied + [f"mcp__{SERVER}__{t}" for t in playbooks.KNOWLEDGE_TOOLS]
    servers = _servers(names, server, extras, host, command, always)
    if alarm is not None:
        servers[HARNESS_SERVER] = wake_server(alarm, control, handoff, wake_on)
    return ClaudeAgentOptions(
        # Its .claude holds the session's skills (`sources.assemble`; CLAUDE.md
        # is off, see CLI_ENV), and none of ~/.claude: the user's own
        # settings, hooks and skills stay out.
        cwd=str(work or cwd or checkout),
        setting_sources=["project"],
        skills=list(loaded.skills),
        tools=list(tools),
        allowed_tools=list(allowed),
        disallowed_tools=list(denied),
        permission_mode=PERMISSION_MODE,
        settings=settings,
        mcp_servers=servers,
        env=env,
        # Only the servers above: not a `fibsem` registered in ~/.claude.json.
        strict_mcp_config=True,
        system_prompt={
            "type": "preset",
            "preset": "claude_code",
            "append": system_prompt(
                work,
                code,
                playbook,
                words,
                extras,
                [n for n in names if n != HUB_SERVER] + [RECORD_SERVER]
                if host
                else None,
                grants,
            ),
        },
        # With a playbook control, the reminders on now, asked at each call;
        # and the lab servers' tools gated by the agent level.
        # And what the CLI's compaction keeps, should it run.
        # And which subagents may run in the background, and what they do there.
        # And which agent makes each of fibsem's calls, for the record.
        hooks=handoff_mod.compact_hooks(
            background_mod.with_hooks(
                _with_call_names(
                    _with_level_gate(
                        control.reminders.sdk_hooks(SERVER)
                        if control is not None
                        else reminders.sdk_hooks(
                            playbook.hooks, SERVER, playbook.defined
                        )
                        if playbook
                        else None,
                        extras,
                        url,
                        token,
                    ),
                    url,
                    token,
                ),
                runs,
            ),
            compact,
        ),
        # Watcher lines carry operator-typed text: never expand an @path in it.
        verbatim_prompts=True,
        # Subagents' words too, so the transcript shows each run in full.
        forward_subagent_text=True,
        # No max_budget_usd: given one, the CLI puts the spend in a reminder
        # on every model call. The harness keeps the budget (`Harness`).
        max_turns=max_turns or base.max_turns,
        model=model,
        effort=effort or base.effort,
        resume=resume,
        session_id=session_id,
        session_store=(
            mirror.TranscriptMirror(transcript, resume or session_id)
            if transcript is not None
            else None
        ),
        session_store_flush="eager",
        max_buffer_size=MAX_BUFFER_SIZE,
        stderr=_cli_said,
    )
