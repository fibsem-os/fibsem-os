"""``fibsem-agent``: the fibsem agent, with nobody at a terminal.

The Claude Agent SDK runs one long session with the ``fibsem-mcp`` MCP server as
its only MCP server, and the harness runs ``fibsem-mcp watch`` itself: each
batch of the watcher's lines is the agent's next turn. The App Server still
decides what the agent may do, and the harness never sets the level. Needs the
[agent] extra; nothing else in fibsem imports ``claude_agent_sdk``.

What it runs with comes from its playbook (`playbooks`): skills, subagents,
session settings and the instrument kind whose words it is told
(`instruments`). The shipped base playbook holds the defaults; the code keeps
no second copy.

    fibsem-agent
    fibsem-agent --resume <session id>
    fibsem-agent --resume                     # the last session run in the same folder
    fibsem-agent --session-id <id>            # a new session with this id (a manager's)
    fibsem-agent --code                       # it writes and runs code, sandboxed,
                                              # in work/ in the session's folder
    fibsem-agent --files ~/fibsem-work        # it reads and writes files there, runs nothing
    fibsem-agent --playbook autolamella       # what it runs with, from a playbook
    fibsem-agent --playbook autolamella --show-config
"""

# ruff: noqa: F401
# Every name the module had before it was a package, the modules it imported included.
import argparse
import asyncio
import collections
import functools
import json
import logging
import os
import re
import shutil
import signal
import sys
import sysconfig
import textwrap
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from fibsem import diagnostics
from fibsem.ai.agent import (
    aside,
    code_mode,
    extra_mcp,
    host_link,
    instruments,
    mirror,
    playbooks,
    reminders,
    sources,
    subagents,
    usage,
    wake_lines,
    wake_policy,
)
from fibsem.ai.agent import background as background_mod
from fibsem.ai.agent import handoff as handoff_mod
from fibsem.ai.agent import manager as sessions
from fibsem.ai.agent import watch as watch_mod
from fibsem.ai.agent.harness.cli import (
    FROM_RECORD,
    NO_CHECKOUT,
    PINNED,
    REQUIRED,
    Setup,
    _about,
    _budget,
    _failed,
    _Formatter,
    _from_record,
    _log_to,
    _main,
    _parser,
    _resolve,
    _run_folder,
    _session_id,
    _setup,
    _spent_before,
    _too_large_to_resume,
    main,
    playbook_configuration,
    playbook_list,
)
from fibsem.ai.agent.harness.loop import (
    Harness,
)
from fibsem.ai.agent.harness.options import (
    _hidden,
    _with_level_gate,
    always_loaded,
    build_options,
    granted_tools,
    level_gate,
    mcp_names,
    mcp_server_command,
    used_servers,
)
from fibsem.ai.agent.harness.prompts import (
    CANNOT_LOAD,
    CLI_SAID,
    Loaded,
    _cli_said,
    _kind,
    _last_said,
    _name_servers,
    _reload_failed,
    cannot_load,
    context_parts,
    defaults,
    find_checkout,
    harness_prompt,
    kickoff,
    session_names,
    subagent_tools,
    system_prompt,
    texts,
    turn_prompt,
)
from fibsem.ai.agent.harness.sdk_agent import (
    SdkAgent,
)
from fibsem.ai.agent.harness.settings import (
    ALARM,
    ALLOWED_TOOLS,
    API_KEY,
    BACKGROUND_OFF,
    BASE_SKILL,
    BUILT_IN_TOOLS,
    CLI_ENV,
    CONTEXT_WAIT_S,
    DENIED_TOOLS,
    EFFORTS,
    FATAL_ERRORS,
    FOLDER_TOOL,
    HANDOFF_TOOL,
    HARNESS_SERVER,
    MAX_BUFFER_SIZE,
    NO_CODE,
    PERMISSION_MODE,
    PICTURE_MAX_B64,
    PICTURE_TYPES,
    PICTURES_PER_RESULT,
    PICTURES_WAITING,
    PLAYBOOK_TOOLS,
    RECORD_SERVER,
    REPORT_EVERY_S,
    RETRY_MAX_S,
    SERVER,
    SERVER_ABOUT,
    SERVER_WAIT_S,
    STEP_ENDED,
    SUBAGENT_ANSWER,
    SUBAGENT_BRIEF,
    SUBAGENT_TOOLS,
    TRANSCRIPT_BATCH,
    TRANSCRIPT_EVERY_S,
    TRANSCRIPT_KEEP,
    TRANSCRIPT_SOON_S,
    TRANSCRIPT_TEXT,
    WAKE_ON_TOOL,
    WAKE_TOOL,
    SetupRefused,
    log,
)
from fibsem.ai.agent.harness.show import (
    _FILE_VERBS,
    _HAND_BACK,
    _JSON_BLOCK,
    _TOOLS_USED,
    IN_SESSION,
    LAST,
    _answer,
    _clip,
    _compacted,
    _compacting,
    _images,
    _lab_tool,
    _line,
    _one_picture,
    _origin,
    _result_text,
    _run_of,
    _servers_now,
    _short,
    _show,
    _show_pictures,
    _skills_line,
    _task_ended,
    _unframed,
    status,
    step,
)
from fibsem.ai.agent.harness.show_config import (
    _config_text,
    _hook_text,
    _playbook_rows,
    _playbook_text,
    _print,
    _wake_on_text,
    show_config,
)
from fibsem.ai.agent.harness.wakes import (
    BUDGET_LOW,
    CARRY_ON,
    DEADLINE,
    IDLE_END,
    IDLE_LINE,
    INTERRUPTED,
    RESTART_END,
    URGENT,
    Alarm,
    Deadlines,
    Idle,
    IdleEnd,
    PlaybookControl,
    Wakes,
    is_urgent,
    wake_on_tool,
    wake_server,
)
from fibsem.ai.agent.harness.watcher import (
    STOP_JOIN_S,
    TurnEnd,
    Watcher,
    _close,
    _Cursor,
    _last_line,
    _level_of,
    _reachable,
    _Seeded,
    _Stopped,
    _WatchClient,
    _WatchEnded,
)
from fibsem.ai.agent.session import BUDGET_WARNING
from fibsem.ai.agent.wake_lines import fibsem as fibsem_lines
from fibsem.api import report as report_mod
from fibsem.api.catalog import INSTRUMENT_ENV
from fibsem.api.discovery import ApiMismatch, check_api, code_mismatch
from fibsem.api.report import SessionReport, plain
from fibsem.client.transport import (
    HOST_TOKEN_ENV,
    SERVER_TOKEN_ENV,
    SERVER_URL_ENV,
    server_env,
    unreachable_why,
)
from fibsem.codec import decode
from fibsem.extras import missing_extra_message
from fibsem.keystore import get_secret
from fibsem.logo import print_fibsem_logo
from fibsem.unreleased import refuse
from fibsem.util import timestamps
