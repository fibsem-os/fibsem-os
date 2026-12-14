"""``--show-config``: what a session would run with, printed."""

import json
from pathlib import Path
from typing import Dict, List, Optional

from fibsem.ai.agent import (
    code_mode,
    extra_mcp,
    instruments,
    playbooks,
)
from fibsem.ai.agent.harness.options import granted_tools, mcp_names, used_servers
from fibsem.ai.agent.harness.prompts import Loaded, session_names, system_prompt
from fibsem.ai.agent.harness.settings import (
    BUILT_IN_TOOLS,
    DENIED_TOOLS,
    EFFORTS,
    RECORD_SERVER,
    SERVER,
    WATCHDOG_MIN,
)


def show_config(
    args,
    checkout: Path,
    work: Optional[Path],
    code: bool,
    playbook: playbooks.Playbook,
    loaded: Optional[Loaded] = None,
    words: Optional[instruments.Texts] = None,
    extras: Optional[Dict[str, extra_mcp.Server]] = None,
    left_off: Optional[List[str]] = None,
) -> dict:
    """``--show-config``: everything the agent would run with, from the same
    pieces `build_options` uses, without the SDK and without starting. The
    extra servers with their tokens' names, never the tokens, and why any of
    them is left off (*left_off*)."""
    loaded = loaded or session_names(checkout, playbook)
    problems = list(left_off or [])
    if extras is None:
        extras, problems = extra_mcp.usable()
    host = getattr(args, "host", None)
    grants = getattr(args, "grants", None)
    named = mcp_names(playbook, extras, host is not None)
    # The lab's servers this playbook leaves off, so none goes unnoticed.
    unused = sorted(set(extras) - set(named))
    extras = used_servers(extras, named)
    servers = named + ([RECORD_SERVER] if host else [])
    granted = granted_tools(loaded, extras, host is not None, SERVER in servers)
    tools, allowed, denied = BUILT_IN_TOOLS, granted, DENIED_TOOLS
    if work is not None:
        given = code_mode.tools(code)
        tools = BUILT_IN_TOOLS + given
        allowed = granted + code_mode.allowed_tools(work, code, grants)
        denied = [tool for tool in DENIED_TOOLS if tool not in given]
    config = {
        "level": playbook.session.level,
        "description": playbook.description,
        "model": args.model,
        "effort": args.effort,
        "max_budget_usd": args.max_budget_usd,
        "max_turns": args.max_turns,
        "wake_max_min": playbook.session.wake_max_min,
        "deadline_warn_min": playbook.session.deadline_warn_min,
        "quiet_min": playbook.session.quiet_min,
        "watchdog_min": playbook.session.watchdog_min or WATCHDOG_MIN,
        # What wakes the agent at each level, until it sets its own
        # (`wake_policy`): every line, or routine ones held for a digest.
        "wake_on": {
            "watch": playbook.session.wake_on_watch,
            "assist": playbook.session.wake_on_assist,
            "drive": playbook.session.wake_on_drive,
            "digest_min": playbook.session.digest_min,
            "digest_lines": playbook.session.digest_lines,
        },
        "instrument": words.kind if words else playbook.instrument,
        # The playbook's servers, and the lab's it doesn't name (off).
        "mcp": servers,
        "mcp_unused": unused,
        # The lab's servers set up wrong or without their token: left off.
        "mcp_left_off": problems,
        # The lines that wake the agent, by group; None for every line.
        "wakes": playbook.wakes,
        # The agent host its record and wake-ups go through; None for the
        # App Server.
        "host": host,
        "mode": ("code" if code else "files") if work is not None else "none",
        "folder": str(work) if work is not None else None,
        # What the start gives beyond that folder: folders read and never
        # written, and the sites the code sandbox reaches (none: no network).
        "read": [str(folder) for folder in grants.read] if grants else [],
        "write": [str(folder) for folder in grants.write] if grants else [],
        "sites": list(grants.sites) if grants else [],
        "checkout": str(checkout),
        "skills": list(loaded.skills),
        "specialists": list(loaded.agents),
        "tools": list(tools),
        # The fibsem tools loaded from the first turn; the CLI defers the rest.
        "always_loaded": list(playbook.tools),
        "allowed_tools": list(allowed),
        "denied_tools": list(denied),
        # Its reminders are on from the start; the agent may propose another.
        "playbook": {
            **playbook.summary(),
            "path": str(playbook.path),
            "hash": playbook.hash,
        },
        "system_prompt": system_prompt(
            work, code, playbook, words, extras, servers if host else None, grants
        ),
    }
    if extras:
        config["extra_mcp"] = {
            name: {
                "where": s.url or " ".join(s.command),
                "token": s.token,
                "about": s.about,
                "tools": [extra_mcp.ALL] if s.every else s.tools,
                "watch": ([extra_mcp.ALL] if s.every and s.at_watch("") else s.watch),
                "subagents": s.subagents,
            }
            for name, s in extras.items()
        }
    return config


def _playbook_rows(checkout: Path) -> List[dict]:
    rows = []
    for name in playbooks.available(checkout):
        try:
            found = playbooks.load(name, checkout, EFFORTS)
        except playbooks.PlaybookError as error:
            rows.append({"name": name, "error": str(error)})
            continue
        rows.append(
            {
                "name": found.name,
                "path": str(found.path),
                "hash": found.hash,
                "description": found.description,
                "level": found.session.level,
                "mode": found.session.mode or "none",
                # "none" for a playbook with no instrument: it runs through
                # an Agent Server, never against an instrument's app.
                "instrument": found.instrument,
            }
        )
    return rows


def _print(data, as_json: bool, as_text) -> int:
    print(json.dumps(data, indent=2) if as_json else as_text(data))
    return 0


def _hook_text(rows: List[dict]) -> str:
    return "\n".join(
        f"{row['when']:<18}{row['label']}, {row['fires']}: {row['tools']}"
        f" ({row['instrument']} instrument"
        f"{', defined by the ' + row['playbook'] + ' playbook' if row['playbook'] else ''})"
        for row in rows
    )


def _playbook_text(rows: List[dict]) -> str:
    if not rows:
        return "No playbooks."
    return "\n".join(
        f"{row['name']:<26}"
        + (f"error: {row['error']}" if "error" in row else f"{row['mode']:<6}")
        + (f"  {row['path']}" if "path" in row else "")
        for row in rows
    )


def _wake_on_text(wake_on: dict) -> str:
    """``Wakes:    every line at Drive and Assist; at Watch, routine lines in a
    digest every 30 min or 20 lines``."""
    order = ("drive", "assist", "watch")
    modes = {level: wake_on.get(level) or "all" for level in order}
    every = [level.title() for level in order if modes[level] == "all"]
    held = [level.title() for level in order if modes[level] != "all"]
    parts = []
    if every:
        parts.append(f"every line at {' and '.join(every)}")
    if held:
        due = []
        if wake_on.get("digest_min"):
            due.append(f"every {wake_on['digest_min']:g} min")
        if wake_on.get("digest_lines"):
            due.append(f"{wake_on['digest_lines']} lines")
        parts.append(
            f"at {' and '.join(held)}, routine lines in a digest "
            f"{' or '.join(due) or 'with the next line that wakes it'}"
        )
    return f"Wakes:    {'; '.join(parts)} (the agent changes it with wake_on)"


def _config_text(config: dict) -> str:
    playbook = config["playbook"]
    lines = [
        f"Playbook: {' <- '.join(playbook['extends'] + [playbook['name']])} "
        f"({playbook['path']}, {playbook['hash']})",
        f"Model:    {config['model'] or 'the CLI default'}, {config['effort']} effort",
        f"Budget:   ${config['max_budget_usd']:g} per run, "
        f"{config['max_turns']} tool calls per wake-up",
        f"Timers:   wake-ups up to {config['wake_max_min']:g} min, deadlines "
        f"warned {config['deadline_warn_min']:g} min before, a quiet workflow "
        f"looked at after {config['quiet_min']:g} min, a silent turn cut short "
        f"after {config['watchdog_min']:g} min",
        _wake_on_text(config["wake_on"]),
        f"Instrument: {config['instrument']}",
        f"Mode:     {config['mode']}"
        + (f" in {config['folder']}" if config["folder"] else ""),
        f"Skills:   {', '.join(config['skills'])}",
        f"Agents:   {', '.join(config['specialists'])}",
        f"Tools:    {', '.join(config['tools'])}",
        f"Loaded:   {', '.join(config['always_loaded']) or 'none'} (the other "
        "fibsem tools wait for ToolSearch)",
        f"Allowed:  {', '.join(config['allowed_tools'])}",
        f"Denied:   {', '.join(config['denied_tools'])}",
    ]
    lines += [
        f"MCP {name} ({each['where']}"
        + (f", token {each['token']}" if each["token"] else "")
        + f"): {', '.join(each['tools'])}; at Watch: "
        f"{', '.join(each.get('watch', [])) or 'none'}, the rest at Drive; specialists: "
        f"{', '.join(each['subagents']) or 'none'}"
        for name, each in config.get("extra_mcp", {}).items()
    ]
    if config.get("mcp_unused"):
        lines.append(
            f"MCP off (the lab's, not named in this playbook's mcp): "
            f"{', '.join(config['mcp_unused'])}"
        )
    lines += [f"MCP left off: {problem}" for problem in config.get("mcp_left_off", [])]
    if config.get("wakes") is not None:
        lines.append(
            "Wakes on: "
            + (", ".join(config["wakes"]) or "nothing")
            + " (and always messages, the level, Stop and its own wake-ups)"
        )
    lines.append(f"Playbook skills: {', '.join(playbook['skills']) or 'none'}")
    lines += [f"  When needed: {o['skill']}, {o['when']}" for o in playbook["optional"]]
    lines.append("Reminders:")
    lines += [f"  {r['label']}: {r['say']}" for r in playbook["reminders"]] or [
        "  none"
    ]
    lines += [f"Rule: {rule}" for rule in playbook["rules"]]
    return "\n".join(lines + ["", "System prompt (appended):", config["system_prompt"]])
