"""The agent's messages as transcript lines and pictures."""

import json
import re
import textwrap
import time
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from fibsem.ai.agent import (
    code_mode,
    extra_mcp,
    sources,
    wake_policy,
)
from fibsem.ai.agent.harness.settings import (
    HANDOFF_TOOL,
    HARNESS_SERVER,
    PICTURE_MAX_B64,
    PICTURE_TYPES,
    PICTURES_PER_RESULT,
    PICTURES_WAITING,
    RECORD_SERVER,
    SERVER,
    STEP_ENDED,
    SUBAGENT_ANSWER,
    SUBAGENT_BRIEF,
    SUBAGENT_TOOLS,
    WAKE_TOOL,
    log,
)

if TYPE_CHECKING:
    from fibsem.ai.agent.harness.sdk_agent import SdkAgent


def _short(name: str) -> str:
    return name.replace(f"mcp__{SERVER}__", "")


def _origin(result) -> Optional[str]:
    """What started the turn *result* ends, when the CLI started it itself (a
    background run's answer, ``task-notification``); None for the harness's."""
    origin = getattr(result, "origin", None)
    kind = origin.get("kind") if isinstance(origin, dict) else None
    return kind if kind not in (None, "human") else None


def _clip(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _result_text(content) -> str:
    if isinstance(content, list):
        parts = [
            item.get("text", f"[{item.get('type')}]")
            for item in content
            if isinstance(item, dict)
        ]
        return " ".join(parts)
    return str(content or "")


# The code tools' lines: what was done, to which file.
_FILE_VERBS = {
    "Write": "Wrote",
    "Edit": "Edited",
    "MultiEdit": "Edited",
    "Read": "Read",
}


def step(name: str, arguments: dict, cwd: Optional[Path] = None) -> tuple:
    """A tool call as the transcript says it, (verb, text): ("Wrote",
    "analyse.py"), ("Ran", "python analyse.py"), ("Fetched", "02/ref.tif");
    any other tool ("Called", "<name> <its arguments, clipped>")."""
    arguments = arguments if isinstance(arguments, dict) else {}
    short = _short(name)
    if name in _FILE_VERBS:
        path = str(arguments.get("file_path", ""))
        if cwd is not None:
            try:
                path = str(Path(path).relative_to(cwd))
            except ValueError:
                pass
        return _FILE_VERBS[name], path
    if name == "Bash":
        command = str(arguments.get("command", "")).strip().splitlines() or [""]
        more = " ..." if len(command) > 1 else ""
        return "Ran", _clip(command[0], 160) + more
    if name in ("Glob", "Grep"):
        return "Searched", _clip(arguments.get("pattern", ""), 160)
    if name == "Skill":
        return "Read", f"the {arguments.get('skill', '')} skill"
    if name in SUBAGENT_TOOLS:
        return "Asked", _clip(arguments.get("description", ""), 160)
    if name == WAKE_TOOL:
        minutes = arguments.get("minutes", "")
        return "Set", _clip(
            f"a wake-up in {minutes} min: {arguments.get('reason', '')}", 200
        )
    if name == HANDOFF_TOOL:
        return "Asked", _clip(
            f"for a fresh context, to carry on with: {arguments.get('next', '')}", 200
        )
    if short == "experiment_fetch_file":
        return "Fetched", _clip(arguments.get("path", ""), 160)
    text = json.dumps(arguments, ensure_ascii=False) if arguments else ""
    return "Called", _clip(f"{short} {text}".strip(), 200)


def _one_picture(lines: List[dict]) -> List[dict]:
    """*lines* up to the second picture: a send carries one picture at most."""
    pictures = [i for i, line in enumerate(lines) if line["kind"] == "picture"]
    return lines[: pictures[1]] if len(pictures) > 1 else lines


def _lab_tool(name: str) -> bool:
    """Whether *name* is a tool of a lab's MCP server (`extra_mcp`), not one
    of the harness's own."""
    parts = name.split("__")
    return len(parts) >= 3 and parts[0] == "mcp" and parts[1] not in extra_mcp.RESERVED


def _images(content) -> List[tuple]:
    """The images in a tool result's *content*: (media type, base64) each,
    as the CLI gives them (``source``) or as MCP does (``data``, ``mimeType``)."""
    found = []
    for item in content if isinstance(content, list) else []:
        if not isinstance(item, dict) or item.get("type") != "image":
            continue
        source = item.get("source") if isinstance(item.get("source"), dict) else item
        data = source.get("data")
        media_type = source.get("media_type") or source.get("mimeType")
        if isinstance(data, str) and isinstance(media_type, str):
            found.append((media_type, data))
    return found


def _show_pictures(agent, content, step: int) -> None:
    """The pictures a lab tool, or any tool in a subagent's run, answered
    with, on the transcript under its step, so the web page shows what the
    agent saw. At most
    `PICTURES_WAITING` wait to be sent; one past that is left off."""
    for media_type, data in _images(content)[:PICTURES_PER_RESULT]:
        waiting = sum(
            1 for line in getattr(agent, "transcript", []) if line["kind"] == "picture"
        )
        if (
            waiting >= PICTURES_WAITING
            or len(data) > PICTURE_MAX_B64
            or media_type not in PICTURE_TYPES
        ):
            log.info("A picture from step %s is left off the transcript.", step)
            continue
        _line(agent, "picture", "", step=step, image=data, media_type=media_type)


def _line(agent, kind: str, text: str, **extra) -> Optional[int]:
    """Keep a printed line on *agent*'s transcript, if it keeps one."""
    keep = getattr(agent, "line", None)
    return keep(kind, text, **extra) if keep is not None else None


def _compacting(agent) -> None:
    """The CLI began compacting the context: a step that runs until it ends."""
    if getattr(agent, "_compacting", None) is not None:
        return
    log.info("Compacting the context.")
    seq = _line(agent, "step", "the context", verb="Compacted")
    if seq is not None:
        agent._compacting = (seq, time.monotonic())


def _compacted(agent) -> None:
    """The compaction ended: its step is done."""
    began = getattr(agent, "_compacting", None)
    if began is None:
        return
    agent._compacting = None
    _line(
        agent, "done", "", step=began[0], took_s=round(time.monotonic() - began[1], 1)
    )


def _servers_now(data: dict) -> List[dict]:
    """The MCP servers a turn's ``init`` names, with their status and how
    many tools each offers: the instrument's and the lab's, not the
    harness's own."""
    tools = data.get("tools") or []
    rows = []
    for server in data.get("mcp_servers") or []:
        name = server.get("name")
        if not isinstance(name, str) or name in (HARNESS_SERVER, RECORD_SERVER):
            continue
        prefix = f"mcp__{name}__"
        rows.append(
            {
                "name": name,
                "status": str(server.get("status") or "unknown"),
                "tools": sum(1 for tool in tools if str(tool).startswith(prefix)),
            }
        )
    return rows


def _show(message, agent: "SdkAgent") -> None:
    """One SDK message on the console and in the log, readably."""
    from claude_agent_sdk import (
        AssistantMessage,
        SystemMessage,
        TextBlock,
        ThinkingBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )

    if isinstance(message, SystemMessage):
        data = message.data or {}
        if message.subtype == "init" and hasattr(agent, "mcp_servers"):
            agent.mcp_servers = _servers_now(data)
        # Every turn starts with one; the first says it all.
        if message.subtype == "init" and not agent.introduced:
            agent.introduced = True
            conversation = data.get("session_id")
            # The session's id stays as it started; a fresh context is a new
            # conversation in it.
            agent.session_id = agent.session_id or conversation
            if hasattr(agent, "conversation_id"):
                agent.conversation_id = conversation or agent.conversation_id
            agent.model = data.get("model") or agent.model
            if conversation and conversation != agent.session_id:
                log.info("Session %s, conversation %s", agent.session_id, conversation)
            else:
                log.info("Session %s", agent.session_id)
            tools = data.get("tools") or []
            ours = [tool for tool in tools if tool.startswith(f"mcp__{SERVER}__")]
            others = [tool for tool in tools if tool not in ours]
            log.info(
                "Tools: %d from %s, and %s. Model %s.",
                len(ours),
                SERVER,
                ", ".join(others) or "nothing else",
                data.get("model"),
            )
            for server in data.get("mcp_servers") or []:
                if server.get("status") != "connected":
                    log.warning(
                        "MCP server %s is %s.", server.get("name"), server.get("status")
                    )
        elif message.subtype == "status":
            # The CLI says "compacting" as it starts and clears it when done:
            # the page shows a running step meanwhile, not a frozen agent.
            if data.get("status") == "compacting":
                _compacting(agent)
            else:
                _compacted(agent)
        elif message.subtype == "task_started":
            runs = getattr(agent, "background", None)
            if runs is not None:
                runs.started(data.get("tool_use_id"), data.get("task_id"))
        elif message.subtype == "task_notification":
            _task_ended(agent, data)
        elif message.subtype == "compact_boundary":
            agent.compacted = True
            meta = data.get("compact_metadata") or {}
            log.info(
                "Context compacted (%s, %s tokens before).",
                meta.get("trigger"),
                meta.get("pre_tokens"),
            )
            _compacted(agent)
            before = meta.get("pre_tokens")
            _line(
                agent,
                "context",
                "Context compacted: "
                + (f"{before / 1000:.0f}k tokens before, " if before else "")
                + (
                    "by the agent"
                    if meta.get("trigger") == "manual"
                    else "automatically"
                ),
            )
    elif isinstance(message, AssistantMessage):
        run = _run_of(agent, message)
        for block in message.content:
            if isinstance(block, TextBlock) and block.text.strip():
                log.info("%s: %s", "subagent" if run else "agent", block.text.strip())
                _line(agent, "said", block.text.strip(), **run)
            elif isinstance(block, ThinkingBlock) and block.thinking.strip():
                # Notes between tool calls come back as thinking blocks on
                # newer models: their summary (`options.THINKING`).
                who = "subagent" if run else "agent"
                log.info("%s thought: %s", who, block.thinking.strip())
                _line(agent, "thought", block.thinking.strip(), **run)
            elif isinstance(block, ToolUseBlock):
                skill = block.input.get("skill") if block.name == "Skill" else None
                if skill and skill not in agent.skills_read:
                    agent.skills_read.append(skill)
                control = getattr(agent, "playbook", None)
                if skill and control is not None:
                    control.loaded(skill)
                verb, text = step(block.name, block.input, getattr(agent, "cwd", None))
                log.info("%s %s", verb, text)
                extra = dict(run)
                if block.name in SUBAGENT_TOOLS:
                    extra["subagent"] = _clip(block.input.get("subagent_type", ""), 60)
                    extra["call"] = block.id
                    # What its file says its answer is (`subagents.CHECKS`).
                    runs = getattr(agent, "background", None)
                    if runs is not None and runs.checks(extra["subagent"]):
                        extra["checks"] = runs.checks(extra["subagent"])
                    if block.input.get("run_in_background"):
                        # The lead carries on: its answer comes on its own.
                        extra["background"] = True
                    # Its brief, for the operator to read on the run's card.
                    brief = block.input.get("prompt")
                    if isinstance(brief, str) and brief.strip():
                        # Its lines kept: a brief is read as written.
                        brief = brief.strip()
                        if len(brief) > SUBAGENT_BRIEF:
                            brief = brief[: SUBAGENT_BRIEF - 1] + "…"
                        extra["brief"] = brief
                seq = _line(
                    agent, "step", text, verb=verb, tool=_short(block.name), **extra
                )
                if seq is not None:
                    agent._steps[block.id] = (
                        seq,
                        time.monotonic(),
                        block.name,
                        run.get("run"),
                    )
                runs = getattr(agent, "background", None)
                if runs is not None and block.name in SUBAGENT_TOOLS:
                    runs.shown(block.id, seq)
    elif isinstance(message, UserMessage) and isinstance(message.content, list):
        run = _run_of(agent, message)
        # A subagent's results are its own, not the agent's.
        parent = getattr(message, "parent_tool_use_id", None)
        for block in message.content:
            if not isinstance(block, ToolResultBlock):
                continue
            seq, took, name = None, None, ""
            runs = getattr(agent, "background", None)
            going = runs.get(block.tool_use_id) if runs is not None else None
            if going is not None and going.background and not block.is_error:
                # Started, not answered: its run's step stays open until the
                # CLI says it ended (`_task_ended`).
                continue
            if going is not None:
                runs.ended(block.tool_use_id)
            made = getattr(agent, "_steps", {}).pop(block.tool_use_id, None)
            if made is not None:
                seq, took = made[0], round(time.monotonic() - made[1], 1)
                name = made[2]
            if block.is_error:
                why = _clip(_result_text(block.content))
                log.warning("failed: %s", why)
                _line(agent, "failed", _clip(why, 160), step=seq, took_s=took, **run)
            elif seq is not None:
                # The step is done: the web page stops showing it as running.
                # A subagent's answer is kept on it, for its run to show.
                answer, verdict = "", {}
                if name in SUBAGENT_TOOLS:
                    answer, verdict = _answer(block.content)
                    answer = _clip(answer, SUBAGENT_ANSWER)
                _line(agent, "done", answer, step=seq, took_s=took, **run, **verdict)
                # A lab tool's pictures, and every picture a subagent saw: its
                # run shows what it looked at, as the agent's messages do.
                if _lab_tool(name) or run:
                    _show_pictures(agent, block.content, seq)
            runs = getattr(agent, "runs_started", None)
            if runs is not None and not block.is_error:
                # A subagent's long commands too: its lead may never read them.
                runs.saw(block.content)
            policy = getattr(agent, "wake_on", None)
            if policy is not None and not block.is_error and not parent:
                # A long command's end the agent read itself wakes no one.
                for run_id in wake_policy.ended_runs(name, block.content):
                    policy.saw_run_end(run_id)


def _task_ended(agent, data: dict) -> None:
    """A subagent's run ended: for one in the background, its step is done
    with its answer, as a blocking run's result does."""
    runs = getattr(agent, "background", None)
    call = data.get("tool_use_id")
    going = runs.get(call) if runs is not None else None
    if going is None or not going.background:
        return
    runs.ended(call)
    made = getattr(agent, "_steps", {}).pop(call, None)
    if made is None:
        return
    seq, took = made[0], round(time.monotonic() - made[1], 1)
    run = {"run": made[3]} if made[3] is not None else {}
    status = data.get("status")
    log.info("The %s in the background ended: %s", going.subagent, status)
    if status == "completed":
        answer, verdict = _answer(data.get("summary") or "")
        _line(
            agent,
            "done",
            _clip(answer, SUBAGENT_ANSWER),
            step=seq,
            took_s=took,
            **run,
            **verdict,
        )
    elif status == "stopped":
        _line(agent, "failed", STEP_ENDED, step=seq, took_s=took, **run)
    else:
        why = _clip(data.get("summary") or f"it {status or 'failed'}", 160)
        _line(agent, "failed", why, step=seq, took_s=took, **run)


def _run_of(agent, message) -> dict:
    """``{"run": <seq>}`` for a subagent's message: the line number of the
    Agent call that started it, so its lines show under that run; ``{}`` for
    the agent's own."""
    parent = getattr(message, "parent_tool_use_id", None)
    made = getattr(agent, "_steps", {}).get(parent) if parent else None
    return {"run": made[0]} if made is not None else {}


_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)

_TOOLS_USED = re.compile(
    r"<tools-used-before-summary>.*?</tools-used-before-summary>", re.DOTALL
)

_HAND_BACK = re.compile(
    r"\[Subagent hand-back\].*?The report follows:[ \t]*\n?", re.DOTALL
)


def _unframed(text: str) -> str:
    """A subagent's report without the frame the CLI puts round it: the list
    of tools it used, the hand-back note before the report, and the two-space
    indent the CLI gives each of the report's lines."""
    text = _TOOLS_USED.sub("", text)
    framed = _HAND_BACK.search(text)
    if framed is None:
        return text.strip()
    report = text[framed.end() :]
    return textwrap.dedent(report).strip()


def _answer(content) -> tuple:
    """A subagent's answer, without the CLI's agentId footer, and what its
    closing JSON block says for the run's card: ``verdict`` (agree or concern)
    from a boolean ``agree``, a check's, and ``attention`` from a boolean
    ``attention``. The answer is then the block's ``summary``, else its
    ``concern``, else the words before the block; any other answer is kept as
    it is."""
    text = _unframed(re.split(r"\s*agentId: ", _result_text(content))[0])
    blocks = _JSON_BLOCK.findall(text)
    try:
        said = json.loads(blocks[-1]) if blocks else None
    except ValueError:
        said = None
    if not isinstance(said, dict):
        return text, {}
    flags = {}
    if isinstance(said.get("agree"), bool):
        flags["verdict"] = "agree" if said["agree"] else "concern"
    if isinstance(said.get("attention"), bool):
        flags["attention"] = said["attention"]
    if not flags:
        return text, {}
    for key in ("summary", "concern"):
        words = said.get(key)
        if isinstance(words, str) and words.strip():
            return words.strip(), flags
    return text[: text.rfind("```json")].strip(), flags


# A bare --resume: the last session run in the same folder.
LAST = "last"

# --code or --files without a folder: work/ in the session's folder.
IN_SESSION = ":session:"


def status(
    args,
    checkout: Path,
    log_path: Path,
    work: Optional[Path],
    session_id: str,
    code: bool = True,
) -> List[str]:
    """What this run is, at its start: one line each."""
    from fibsem import __version__

    rows = [
        ("fibsem", __version__),
        *(
            [
                ("Host", args.host),
                (
                    "Server",
                    args.url
                    or "this computer's App Server, if the playbook names fibsem",
                ),
            ]
            if getattr(args, "host", None)
            else [("Server", args.url or "this computer's App Server")]
        ),
        ("Playbook", getattr(args, "playbook", None) or "none"),
        ("Model", args.model or "Claude Code's default"),
        ("Goal", args.goal or "none: the skills decide"),
        (
            "Budget",
            f"${args.max_budget_usd:g} per run, {args.max_turns} tool calls "
            "per wake-up",
        ),
        ("Session", f"{session_id} ({'resumed' if args.resume else 'new'})"),
        ("Skills", _skills_line(checkout)),
        ("Code", code_mode.describe(work, code, getattr(args, "grants", None))),
        ("Log", str(log_path)),
    ]
    return [f"{label + ':':<10}{value}" for label, value in rows]


def _skills_line(checkout: Path) -> str:
    lab = sources.lab_skills()
    if not lab:
        return str(checkout)
    return f"{checkout}; the lab's own: {', '.join(lab)}"
