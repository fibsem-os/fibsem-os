"""The harness's constants: server and tool names, limits and timings, and its logger."""

import logging

from fibsem.ai.agent import handoff as handoff_mod
from fibsem.ai.agent import (
    wake_policy,
)

# The skill that marks a folder as holding the shipped .claude (`find_checkout`).
# Which skills and subagents a session loads is its playbooks' (`session_names`).
BASE_SKILL = "fibsem-agent"

SERVER = "fibsem"

# With an agent host (--host), the agent's record tools on the host: its plan,
# notes and messages (`catalog.RECORD_TOOLS`), from a second MCP server.
RECORD_SERVER = "fibsem_record"

# What the Agent page says the instrument's own server is.
SERVER_ABOUT = "This instrument's App Server"

# The harness's own tools, in-process: the wake-up timer (`Alarm`).
HARNESS_SERVER = "fibsem_agent"

WAKE_TOOL = f"mcp__{HARNESS_SERVER}__wake_after"

# What wakes the agent (`wake_policy.WakeOn`), on the same in-process server.
WAKE_ON_TOOL = f"mcp__{HARNESS_SERVER}__wake_on"

# The playbook tools (`PlaybookControl`), on the same in-process server.
PLAYBOOK_TOOLS = [
    f"mcp__{HARNESS_SERVER}__{name}"
    for name in ("playbook_list", "playbook_set", "skill_done")
]

# The fresh-context tool (`handoff`), on the same in-process server.
HANDOFF_TOOL = f"mcp__{HARNESS_SERVER}__{handoff_mod.TOOL}"

# The server's level gate decides what the fibsem tools may do, so they need no
# prompt; ToolSearch only finds them. The session's subagents are added
# (`subagent_tools`).
ALLOWED_TOOLS = (
    [f"mcp__{SERVER}__*", "ToolSearch", "SendMessage", "TaskStop"]
    + [WAKE_TOOL, WAKE_ON_TOOL]
    + PLAYBOOK_TOOLS
    + [HANDOFF_TOOL]
)

# The only built-in tools the agent has: reading its skills, finding the
# MCP server's tools when the CLI defers them, calling a specialist, writing to
# one while it runs or carrying one on (one checker over an item's later
# passes), and stopping one in the background (`background`).
BUILT_IN_TOOLS = ["Skill", "ToolSearch", "Agent", "SendMessage", "TaskStop"]

# Named as well, so a CLI that adds one back still refuses it: a specialist
# that lists a tool gets it unless it is denied here. The CLI's own agents
# would carry every fibsem tool, without a specialist's limits.
DENIED_TOOLS = [
    "Bash",
    "Read",
    "Grep",
    "Glob",
    "Write",
    "Edit",
    "MultiEdit",
    "NotebookEdit",
    "WebFetch",
    "WebSearch",
    "Agent(claude)",
    "Agent(general-purpose)",
    "Agent(Explore)",
    "Agent(Plan)",
    "Agent(statusline-setup)",
    "Agent(claude-code-guide)",
]

# Nothing waits on a permission prompt: what is not allowed above is denied.
PERMISSION_MODE = "dontAsk"

EFFORTS = ("low", "medium", "high", "xhigh", "max")

# The model can't answer until someone fixes the sign-in or the account, so
# waiting for the next wake-up would wait for ever.
FATAL_ERRORS = {"authentication_failed", "billing_error"}

API_KEY = "ANTHROPIC_API_KEY"

# The CLI's environment: no CLAUDE.md (the checkout's is developer guidance)
# and no auto memory from a developer's sessions in the same folder. A
# subagent that only reads may run in the background (`background`): its
# answer comes as a turn of the CLI's own, which `SdkAgent` reads between the
# harness's turns.
CLI_ENV = {
    "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
    "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
    # The agent's prompt cache lasts an hour, not the CLI's 5 min: a Watch
    # session waits longer than that between wakes (`wake_policy`).
    "CLAUDE_CODE_PROMPT_CACHE_TTL": wake_policy.PROMPT_CACHE_TTL,
    # A subagent may start one more: a worker asks a checker before it acts
    # (its tools line names only those, `Agent(<name>)`).
    "CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH": "2",
    # The CLI says when it is running a turn and when it is idle, owing none
    # (`SdkAgent.turn`): a prompt the CLI merged into a turn of its own gets
    # no result of its own, and only "idle" says so.
    "CLAUDE_CODE_EMIT_SESSION_STATE_EVENTS": "1",
}

BACKGROUND_OFF = "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"

# What the model's thinking comes back as. On Opus 5.5 a note it writes between
# tool calls (what it found, what it does next) comes back as a thinking
# block, empty unless a display is asked for; summarized keeps those notes on
# the Agent page (`show._show`), with summaries of its reasoning among them.
THINKING = {"type": "adaptive", "display": "summarized"}

# The longest one fibsem tool call may hold the agent's turn, when the playbook
# doesn't say (`SessionSettings.call_limit_min`): the CLI gives up on it after
# this, wall clock (the MCP server entry's ``timeout``). A mill or an overview
# is a long command that answers at once, so only a stuck call reaches it.
CALL_LIMIT_MIN = 20.0

# The lead's next wake, of the operator's message to a running subagent: read
# by it, or missed because it ended first.

# One message from the CLI: a tool result carrying an image (the Read tool on
# a plot, in code mode) is more than the SDK's 1 MB default.
MAX_BUFFER_SIZE = 32 * 1024 * 1024

SERVER_WAIT_S = 600.0

# How long the CLI has to say how full the context is, after a turn.
CONTEXT_WAIT_S = 10.0

# A turn whose CLI is idle with no result for it this long is over: an
# interrupt into an idle CLI, or a prompt it took without answering, gets
# nothing back. A prompt just sent says "running" well within it.
IDLE_GRACE_S = 10.0

# A turn the CLI sends nothing at all for this long, with no call running, is
# over: a backstop for a CLI that doesn't say when it is idle. Longer than the
# model takes to answer.
TURN_QUIET_S = 30 * 60.0

# How often a wake waiting for the CLI's own turn to end looks again.
BUSY_POLL_S = 0.25

# The watchdog (`harness.watchdog`): a turn owed with nothing from the CLI for
# this many minutes is cut short with a CHECK line, when the playbook doesn't
# say (`SessionSettings.watchdog_min`). Longer than any one call may take.
WATCHDOG_MIN = 60.0
# Still nothing this long after the CHECK: the CLI is restarted.
WATCHDOG_RESTART_S = 10 * 60.0
# The most restarts in one run; then the operator is told.
RESTARTS_MAX = 3
# How often the watchdog looks.
WATCHDOG_POLL_S = 30.0
# A workflow question still waiting behind the agent's turn this long is said
# to the agent at its next tool call; the turn is not cut short.
QUESTION_WAIT_S = 20 * 60.0

# The transcript (`Harness._send_transcript`): sent this soon after a line is
# printed, so a burst goes together, and again this often while the server
# can't take it; at most this many lines at once, at most this many kept while
# the server can't take them.
TRANSCRIPT_SOON_S = 1.0

TRANSCRIPT_EVERY_S = 10.0

TRANSCRIPT_BATCH = 200

TRANSCRIPT_KEEP = 2000

# A line's words at most, as the App Server takes them
# (`fibsem.server.agent.transcript.MAX_TEXT`): a subagent's last words, its
# answer, run longer.
TRANSCRIPT_TEXT = 2000

# A step's failed line when its run ended before it answered.
STEP_ENDED = "Ended without an answer: the run stopped."

# A lab tool's pictures on the transcript, and a subagent's
# (`_show_pictures`): at most this many
# from one result, this many waiting to be sent, and this big (base64, under
# the server's 5 MB). A send carries one picture at most.
PICTURES_PER_RESULT = 4

PICTURES_WAITING = 20

PICTURE_MAX_B64 = 6_800_000

# The kinds the server keeps (`fibsem.server.agent.transcript.PICTURE_TYPES`).
PICTURE_TYPES = ("image/png", "image/jpeg", "image/gif", "image/webp")

# The tools that start a subagent: its run's lines carry the call's number.
SUBAGENT_TOOLS = ("Agent", "Task")

# How much of a subagent's answer its run keeps.
SUBAGENT_ANSWER = 1500

# How much of a subagent's brief its run's card keeps.
SUBAGENT_BRIEF = 8000

# While a turn goes on, its tokens and the context's fill are reported this
# often (when they changed), not only as it ends: a turn can run for an hour.
REPORT_EVERY_S = 30.0

RETRY_MAX_S = 60.0

NO_CODE = """\
- Your tools are the mcp__fibsem__* tools, Skill, and Agent for the subagents \
the playbook names. There is no shell, no file access and no web, for \
you or for them. Where a skill shows curl, python or a script, use the \
matching mcp__fibsem__ tool, or say what you can't do."""

log = logging.getLogger("fibsem.agent.harness")

# The kinds of the harness's own wake-ups: the agent's timer (and a fresh
# context starting), a turn cut at its step limit, a session gone still, and
# a silent turn the watchdog cut short.
# Only the timer's asks the agent to read its plan again.
ALARM = "alarm"
CARRY_ON_KIND = "carry_on"
IDLE_KIND = "idle"
# The watchdog cut a silent turn short.
CHECK_KIND = "check"


class SetupRefused(Exception):
    """Why fibsem-agent can't run with what it was given."""
