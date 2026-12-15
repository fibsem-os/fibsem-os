"""The command line: the parser, set-up, resume and budget from the record, and ``main``."""

import argparse
import asyncio
import functools
import logging
import os
import signal
import sys
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from fibsem import diagnostics
from fibsem.ai.agent import background as background_mod
from fibsem.ai.agent import (
    code_mode,
    extra_mcp,
    host_link,
    instruments,
    playbooks,
    reminders,
    sources,
    subagents,
    usage,
    wake_policy,
)
from fibsem.ai.agent import handoff as handoff_mod
from fibsem.ai.agent import manager as sessions
from fibsem.ai.agent import watch as watch_mod
from fibsem.ai.agent.harness.loop import Harness
from fibsem.ai.agent.harness.options import build_options, mcp_names, used_servers
from fibsem.ai.agent.harness.prompts import Loaded, find_checkout, session_names
from fibsem.ai.agent.harness.sdk_agent import SdkAgent
from fibsem.ai.agent.harness.settings import (
    API_KEY,
    EFFORTS,
    RECORD_SERVER,
    SERVER,
    SERVER_WAIT_S,
    SetupRefused,
    log,
)
from fibsem.ai.agent.harness.show import IN_SESSION, LAST, _line, status
from fibsem.ai.agent.harness.show_config import (
    _config_text,
    _hook_text,
    _playbook_rows,
    _playbook_text,
    _print,
    show_config,
)
from fibsem.ai.agent.harness.wakes import Alarm, PlaybookControl
from fibsem.client.transport import (
    HOST_TOKEN_ENV,
    server_env,
)
from fibsem.extras import missing_extra_message
from fibsem.keystore import get_secret
from fibsem.logo import print_fibsem_logo
from fibsem.unreleased import refuse
from fibsem.util import log_fields, timestamps


class _Formatter(logging.Formatter):
    """A log line's time as an aware ISO 8601 instant, with its offset."""

    def formatTime(self, record, datefmt=None):
        return timestamps.from_posix(record.created).isoformat(timespec="seconds")


def _log_to(path: Path, session_id: Optional[str] = None) -> None:
    log.setLevel(logging.DEBUG)
    log.propagate = False
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    log.addHandler(console)
    path.parent.mkdir(parents=True, exist_ok=True)
    file = logging.FileHandler(path, encoding="utf-8")
    file.setFormatter(_Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(file)
    # The same lines as JSON beside it, each naming this session.
    log_fields.set_fields(program="fibsem-agent", session=session_id)
    json_file = log_fields.json_handler(path)
    if json_file is not None:
        log.addHandler(json_file)


NO_CHECKOUT = (
    "fibsem-agent found no skills: this fibsem has none shipped and "
    "isn't a checkout; pass --checkout <path to a fibsem-os checkout>."
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fibsem-agent",
        description="Run the fibsem agent through the App Server, with no "
        "terminal session: it wakes on the app's events.",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="App Server URL, for a server on another machine; its token goes "
        "in FIBSEM_SERVER_TOKEN, never on the command line",
    )
    parser.add_argument(
        "--host",
        nargs="?",
        const="",
        default=None,
        metavar="URL",
        help="an Agent Server (fibsem-agent-server) to hear from and keep the "
        "agent's record through, in place of the App Server: the one running "
        "on this PC, or at URL. It asks the operator to allow this agent, and "
        "keeps the token it is given; or set the token in "
        f"{HOST_TOKEN_ENV} (environment or key store). The instrument's "
        "server is then one of the playbook's mcp servers, or none",
    )
    parser.add_argument("--model", default=None, help="model (default: the CLI's)")
    parser.add_argument(
        "--goal",
        default=None,
        help="what the agent is to do, in a sentence; the app shows it",
    )
    parser.add_argument(
        "--effort",
        choices=EFFORTS,
        default=None,
        help="the agent's reasoning effort (default: the playbook's); each "
        "subagent sets its own",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="tool calls the agent may make per wake-up (default: the playbook's)",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="what this run may spend: fibsem-agent stops at the end of the "
        "turn that spends it, so that turn can go over (by at most its "
        "--max-turns model calls and the subagents it called); the operator "
        "can set a new budget while it runs, PUT /app/agent/budget "
        "(default: the playbook's)",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const=LAST,
        default=None,
        metavar="SESSION_ID",
        help="carry on a session; with no id, the last one run in the same "
        "folder (the --code or --files folder, else the checkout; with no "
        "folder given, the last one that worked in its own)",
    )
    parser.add_argument(
        "--carry-on",
        action="store_true",
        # A manager's resume after a crash or an app restart: the run goes
        # on, on the budget it had (the session's record), not a fresh one.
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--session-id",
        default=None,
        type=_session_id,
        metavar="SESSION_ID",
        help="start a new session with this id (a UUID), as a manager does so "
        "it can find the session's folder",
    )
    parser.add_argument(
        "--server-wait",
        type=float,
        default=SERVER_WAIT_S,
        help="seconds to wait for an App Server that isn't answering before "
        f"stopping (default {SERVER_WAIT_S:.0f})",
    )
    parser.add_argument(
        "--log",
        default=None,
        help="log file (default: in the session's folder, "
        "~/.fibsem/agent/sessions/<date>-<session id>/)",
    )
    parser.add_argument(
        "--checkout",
        default=None,
        help="the fibsem-os checkout whose .claude/skills the agent reads",
    )
    parser.add_argument(
        "--code",
        nargs="?",
        const=IN_SESSION,
        default=None,
        metavar="PATH",
        help="code mode: the agent writes and runs its own code in PATH (if "
        "none, work/ in the session's folder), sandboxed (macOS and Linux only)",
    )
    parser.add_argument(
        "--files",
        nargs="?",
        const=IN_SESSION,
        default=None,
        metavar="PATH",
        help="the agent reads and writes files in PATH (if none, work/ in the "
        "session's folder) and runs nothing: no shell",
    )
    parser.add_argument(
        "--read",
        action="append",
        default=None,
        metavar="FOLDER",
        help="a data folder the agent may read and never write, beside its "
        "own folder (with --files or --code); give it again for another",
    )
    parser.add_argument(
        "--write",
        action="append",
        default=None,
        metavar="FOLDER",
        help="a data folder the agent may read and write, beside its own "
        "folder (with --files or --code); give it again for another",
    )
    parser.add_argument(
        "--allow-site",
        action="append",
        default=None,
        metavar="HOST",
        help="a site the code sandbox may reach (with --code), by name, such "
        "as pypi.org; never a local address. Without one the sandbox has no "
        "network; give it again for another",
    )
    parser.add_argument(
        "--connector",
        action="append",
        default=None,
        metavar="NAME",
        help="one of this PC's connectors (its mcp.yaml) to use beside the "
        "playbook's own; give it again for another",
    )
    parser.add_argument(
        "--playbook",
        default=None,
        metavar="NAME",
        help="start on the playbook NAME.yaml, from ~/.fibsem/knowledge/playbooks/ "
        "or the checkout's .claude/fibsem-agent/playbooks/ (default: "
        f"{playbooks.DEFAULT}); its session settings apply, and flags given here "
        "win over them",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="print what the agent would run with, and start nothing",
    )
    parser.add_argument(
        "--list-playbooks", action="store_true", help="list the playbooks found"
    )
    parser.add_argument(
        "--list-hooks",
        action="store_true",
        help="list when a playbook's reminders can fire",
    )
    parser.add_argument(
        "--json", action="store_true", help="with --show-config or --list-*: JSON"
    )
    return parser


@dataclass
class Setup:
    """What a session runs with, from its command line and its playbook."""

    playbook: playbooks.Playbook
    words: instruments.Texts
    loaded: Loaded
    work: Optional[Path]
    code: bool
    session_id: str
    folder: Path
    run: Optional[Path]
    extras: Dict[str, extra_mcp.Server]
    # Why each of the lab's servers set up wrong is left off (`extra_mcp.usable`).
    left_off: List[str] = field(default_factory=list)
    # What the start gives beyond the agent's folder (--read, --allow-site).
    grants: Optional[code_mode.Grants] = None


def _setup(args, checkout: Path) -> Setup:
    """Read the playbook and settle the session's folders; fills what *args*
    left out from the playbook. Raises `SetupRefused`."""
    _from_record(args)
    try:
        playbook = playbooks.load(args.playbook or playbooks.DEFAULT, checkout, EFFORTS)
    except playbooks.PlaybookError as error:
        raise SetupRefused(f"{error} (fibsem-agent --list-playbooks).") from None
    _resolve(args, playbook.session)
    unset = [key for key in REQUIRED if getattr(playbook.session, key) is None]
    if unset:
        raise SetupRefused(
            f"The {playbook.name} playbook has no {', '.join(unset)}, and the "
            f"shipped {playbooks.DEFAULT} playbook gives none: is it missing?"
        )
    try:
        words = instruments.load(playbook.instrument, checkout)
    except instruments.InstrumentError as error:
        raise SetupRefused(str(error)) from None
    # What it loads is fixed for the session: a playbook named at launch
    # narrows it (`session_names`).
    loaded = session_names(checkout, playbook if args.playbook else None)
    # A lab server that is set up wrong, or whose token isn't stored, is left
    # off (logged): the session runs without it rather than not at all.
    extras, left_off = extra_mcp.usable()
    # The connectors this start names, beside the playbook's: asked for by
    # name, so one that isn't usable here refuses the start.
    for name in getattr(args, "connector", None) or []:
        if name == SERVER or name not in extras:
            raise SetupRefused(
                f"--connector {name}: no usable connector of that name on "
                f"this PC ({extra_mcp.path()})."
            )
        if name not in playbook.mcp:
            playbook.mcp.append(name)
    names = mcp_names(playbook, extras, getattr(args, "host", None) is not None)
    # A specialist gets only the lab servers its session has.
    used = used_servers(extras, names)
    try:
        for name in loaded.agents:
            subagents.check_file(name, checkout, EFFORTS, used)
    except subagents.SubagentError as error:
        raise SetupRefused(str(error)) from None
    work = None
    code = bool(args.code)
    given = args.code or args.files
    in_session = given == IN_SESSION
    if given and not in_session:
        work = code_mode.workdir(given)
    if args.resume == LAST:
        own = sessions.WORK if in_session else sessions.RUN
        args.resume = sessions.last_session(work, own=own)
        if args.resume is None and work is None and not in_session:
            # A session from before run/: the CLI ran it in the checkout.
            args.resume = sessions.last_session(checkout)
        if args.resume is None:
            where = work or "its own folder"
            raise SetupRefused(
                f"No earlier fibsem-agent session in {where} to resume: pass "
                "its id (the Session line of its log)."
            )
    # A new session's id is chosen here, so the status can name it.
    session_id = args.resume or args.session_id or str(uuid.uuid4())
    folder = sessions.session_folder(session_id)
    if in_session:
        work = folder / sessions.WORK
    # Without a work folder the CLI runs in the session's run/, which holds
    # only the session's skills; a session from before it keeps its folder.
    run = None if work is not None else _run_folder(args.resume, folder, checkout)
    if work is not None:
        refused = code_mode.refusal(work, checkout, code)
        if refused:
            raise SetupRefused(refused)
    try:
        grants = code_mode.grants(
            getattr(args, "read", None) or [],
            getattr(args, "allow_site", None) or [],
            work,
            code,
            getattr(args, "write", None) or [],
        )
    except ValueError as refused:
        raise SetupRefused(str(refused)) from None
    # Read by the status and --show-config, which are given the arguments.
    args.grants = grants
    return Setup(
        playbook,
        words,
        loaded,
        work,
        code,
        session_id,
        folder,
        run,
        extras,
        left_off,
        grants,
    )


def playbook_list() -> List[dict]:
    """What ``fibsem-agent --list-playbooks`` prints. Raises `SetupRefused`."""
    checkout = find_checkout(None)
    if checkout is None:
        raise SetupRefused(NO_CHECKOUT)
    return _playbook_rows(checkout)


def playbook_configuration(name: str) -> dict:
    """What ``fibsem-agent --playbook NAME --show-config`` prints. Raises
    `SetupRefused`."""
    args = _parser().parse_args(["--playbook", name])
    checkout = find_checkout(None)
    if checkout is None:
        raise SetupRefused(NO_CHECKOUT)
    setup = _setup(args, checkout)
    return show_config(
        args,
        checkout,
        setup.work,
        setup.code,
        setup.playbook,
        setup.loaded,
        setup.words,
        setup.extras,
        setup.left_off,
    )


def main(argv=None) -> int:
    """``fibsem-agent``. Every exit but a clean one says why: on the console,
    and in the session's log once it is open."""
    opened: List[sessions.SessionFolder] = []
    try:
        return _main(argv, opened)
    except sessions.SessionRunning as busy:
        print(f"fibsem-agent: {busy}", file=sys.stderr)
        return 1
    except Exception as error:  # noqa: BLE001 - said, then the exit code
        _failed(error, opened)
        return 1


def _failed(error: Exception, opened: List["sessions.SessionFolder"]) -> None:
    """Say why fibsem-agent failed outside its run: in its log, with the
    traceback, once the log is open, else on the console."""
    why = f"fibsem-agent failed: {type(error).__name__}: {error}"
    if any(isinstance(h, logging.FileHandler) for h in log.handlers):
        log.error(why, exc_info=error)
        say = log.error
    else:
        print(why, file=sys.stderr)
        traceback.print_exception(error)
        say = functools.partial(print, file=sys.stderr)
    for session in opened:
        session_id = session.record().get("session_id")
        if session_id:
            say(f"--resume {session_id} carries the session on.")
        try:
            session.end(1, why)
        except Exception:  # noqa: BLE001 - what was said stands
            log.debug("Could not record the run's end.", exc_info=True)


def _instrument_report(args, token):
    """With the record on an agent host and an instrument to act on: how to
    reach the instrument's App Server, which is told the session too."""
    if not (args.host and args.url):
        return None
    return lambda: watch_mod.connect(args.url, token)


def _main(argv, opened: List["sessions.SessionFolder"]) -> int:
    refuse("fibsem-agent")
    diagnostics.install("fibsem-agent")
    parser = _parser()
    args = parser.parse_args(argv)
    if args.code and args.files:
        parser.error("--code already gives the agent its files: use one of them")
    if args.session_id and args.resume:
        parser.error("--session-id starts a new session: --resume carries one on")
    if args.list_hooks:
        checkout = find_checkout(getattr(args, "checkout", None))
        rows = reminders.hook_rows(playbooks.own_hooks(checkout))
        return _print(rows, args.json, _hook_text)
    if args.host is not None:
        # --host alone: the host running on this PC, from its discovery file.
        url = host_link.host_url(args.host)
        if url is None and not args.show_config:
            print(host_link.NO_HOST, file=sys.stderr)
            return 1
        args.host = url or host_link.ON_THIS_PC

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError, ValueError):
        pass
    checkout = find_checkout(args.checkout)
    if checkout is None:
        print(NO_CHECKOUT, file=sys.stderr)
        return 1
    if args.list_playbooks:
        return _print(_playbook_rows(checkout), args.json, _playbook_text)

    try:
        setup = _setup(args, checkout)
    except SetupRefused as refused:
        print(refused, file=sys.stderr)
        return 1
    playbook, words, loaded = setup.playbook, setup.words, setup.loaded
    work, code, session_id = setup.work, setup.code, setup.session_id
    folder, run, extras = setup.folder, setup.run, setup.extras
    if args.show_config:
        config = show_config(
            args, checkout, work, code, playbook, loaded, words, extras, setup.left_off
        )
        return _print(config, args.json, _config_text)
    missing = missing_extra_message("agent", "fibsem-agent")
    if missing:
        print(missing, file=sys.stderr)
        return 1
    # From the environment, so it is not in the process list or shell history.
    token = server_env()[1]
    # The agent's token at the host: set, kept from an Allow there, or asked for.
    host_token = None
    if args.host:
        try:
            host_token = host_link.host_token(args.host)
        except (LookupError, PermissionError) as why:
            print(f"fibsem-agent: {why}", file=sys.stderr)
            return 1
    # The agent runs on an API key only, never on this computer's Claude login.
    # The CLI reads the key from its environment, which it inherits from here.
    key = get_secret(API_KEY)
    if not key:
        print(
            f"fibsem-agent: No API key: run fibsem-cli key set {API_KEY} on this PC.",
            file=sys.stderr,
        )
        return 1
    os.environ[API_KEY] = key
    session = sessions.SessionFolder.open(
        session_id, _about(args, checkout, work, code, playbook, run), folder=folder
    )
    opened.append(session)
    log_path = Path(args.log).expanduser() if args.log else session.log_path
    print_fibsem_logo()
    _log_to(log_path, session_id)
    for line in status(args, checkout, log_path, work, session_id, code):
        log.info(line)
    # The specialists' tools on the extra servers go on their copies in the
    # folder just assembled; with nothing assembled (run is the checkout),
    # the files are the shipped ones and stay as they are.
    labs = used_servers(
        extras, mcp_names(playbook, extras, getattr(args, "host", None) is not None)
    )
    extra_tools = extra_mcp.subagent_allowed(labs)
    # The skills and specialists the session started with, kept in its own
    # folder: a resume runs on them, not on today's files.
    pinned = session.folder / PINNED
    if work is not None:
        code_mode.prepare(work, checkout, loaded.skills, loaded.agents, pinned)
        subagents.add_tools(work, loaded.agents, extra_tools)
        for line in code_mode.details():
            log.debug(line)
    elif run != checkout:
        sources.assemble(run, checkout, loaded.skills, loaded.agents, pinned)
        subagents.add_tools(run, loaded.agents, extra_tools)
    if args.host is not None and (work is not None or run != checkout):
        subagents.record_on_host(
            work if work is not None else run,
            loaded.agents,
            playbook.instrument != instruments.NONE,
            RECORD_SERVER,
        )

    alarm = Alarm(playbook.session.wake_max_min)
    wake_on = wake_policy.WakeOn(
        wake_policy.Settings.of(playbook.session), keep=session.keep_wake_on
    )
    control = PlaybookControl(
        playbooks.Reminders(),
        checkout,
        keep=session.keep_playbook,
        loaded=loaded,
    )
    record = session.record() if args.resume else {}
    if record:
        why = control.reminders.restore(record, checkout)
        if why:
            log.warning("The session's playbook can't be picked up again: %s", why)
    # A resumed session keeps the playbook it had, or none if one was cleared.
    named = "playbook" not in record
    if named:
        control.reminders.set(
            playbook, "named at launch" if args.playbook else "the default"
        )
        session.keep_playbook(control.reminders.state())
    if control.reminders.playbook is not None:
        log.info("Playbook: %s", control.reminders.playbook.name)
    # Fresh contexts: a resume carries on the newest one's conversation.
    handoff = handoff_mod.Handoff(
        words,
        playbook.session.context_marks,
        keep=session.keep_handoff,
        contexts=1 + len(record.get(sessions.CONTEXTS) or []),
    )
    conversation = sessions.conversation(record) if args.resume else None
    # A resume whose last conversation is too large to be worth reloading
    # carries on in a fresh context, rebuilt from the record (`Harness._recover`).
    recover = _too_large_to_resume(
        record, session.folder, playbook.session.resume_max_context, words
    )
    fresh_conversation = str(uuid.uuid4()) if recover else None
    # The agent's own wake policy, if it set one before a resume.
    wake_on.restore(record.get(sessions.WAKE_ON))
    # The subagents that only read may run in the background, the lab
    # servers' Watch tools counting as reads.
    runs = background_mod.Runs(labs=labs)
    options = build_options(
        checkout,
        alarm=alarm,
        wake_on=wake_on,
        control=control,
        url=args.url,
        token=token,
        model=args.model,
        max_turns=args.max_turns,
        resume=None if recover else conversation or args.resume,
        effort=args.effort,
        work=work,
        session_id=fresh_conversation or (None if args.resume else session_id),
        code=code,
        playbook=playbook,
        transcript=session.folder,
        cwd=run,
        loaded=loaded,
        words=words,
        extras=extras,
        host=args.host,
        host_token=host_token,
        handoff=handoff,
        grants=setup.grants,
        runs=runs,
    )
    runs.folder = Path(options.cwd)
    agent = SdkAgent(
        options, usage_path=session.folder / usage.FILE, session_id=session_id
    )
    agent.background = runs
    agent.calls.segment = handoff.contexts
    agent.runs_started = handoff.runs
    agent.playbook = control
    agent.server_about = {name: server.about for name, server in extras.items()}
    agent.wake_on = wake_on
    control.say = lambda text: _line(agent, "context", text)
    wake_on.say = control.say
    if named:
        control.say(f"Playbook set: {playbook.name}, {control.reminders.chosen_by}")
    budget = _budget(args, record)
    session.keep_budget(**budget)
    harness = Harness(
        agent,
        # Its record and wake-ups: the agent host's, else the App Server's.
        (
            (lambda: watch_mod.connect(args.host, host_token))
            if args.host
            else (lambda: watch_mod.connect(args.url, token))
        ),
        url=args.host or args.url,
        also_report=_instrument_report(args, token),
        resumed=args.resume is not None,
        server_wait_s=args.server_wait,
        goal=args.goal,
        budget_usd=budget["usd"],
        spent_before_usd=budget["spent_before_usd"],
        keep_budget=session.keep_budget,
        playbook=control,
        words=words,
        deadline_warn_s=playbook.session.deadline_warn_min * 60,
        quiet_s=playbook.session.quiet_min * 60,
        after=record.get(sessions.EVENT_AFTER),
        keep_cursor=session.keep_event_cursor,
        keep_where=session.keep_where,
        handoff=handoff,
        keep_context=session.keep_context,
        spent_carried_usd=sessions.context_spend(record),
        # The same timer the wake_after tool sets: bound to the run's loop
        # here, or every wake-up answers "can't wake you yet".
        alarm=alarm,
        wake_on=wake_on,
        recover=recover,
        latest_note=lambda: handoff_mod.latest_note(session.folder / sessions.HANDOFF),
        ceiling=handoff_mod.Ceiling(
            playbook.session.context_suggest,
            playbook.session.context_ceiling,
            playbook.session.compact_window,
        ),
        about={
            "harness": "fibsem-agent",
            "code": work is not None and code,
            "files": work is not None and not code,
            "workdir": str(work) if work is not None else None,
            "effort": args.effort,
            "resumed": args.resume is not None,
        },
    )

    def on_interrupt(signum, frame):
        # A second Ctrl-C ends it at once.
        signal.signal(signal.SIGINT, signal.default_int_handler)
        harness.stop()

    previous = signal.signal(signal.SIGINT, on_interrupt)
    # A manager stops it with a file, which works where a signal can't reach.
    sessions.watch_for_stop(session, harness.stop)
    outcome = None
    try:
        code = asyncio.run(harness.run())
    except KeyboardInterrupt:
        code = 130
    except Exception as error:
        log.exception("The agent failed: %s", error)
        if agent.session_id:
            log.error("--resume %s carries the session on.", agent.session_id)
        code, outcome = 1, {"reason": f"the agent failed: {error}"}
    finally:
        signal.signal(signal.SIGINT, previous)
    session.end(code, **(outcome or harness.outcome()))
    return code


def _too_large_to_resume(
    record: dict,
    folder: Path,
    limit: Optional[int],
    words: instruments.Texts,
) -> Optional[str]:
    """Why a resumed session's last conversation is not reloaded, or None to
    reload it: its context was over *limit* tokens as it stopped (its usage
    file's last call)."""
    if not record or not limit or not words.handoff_recovered:
        return None
    used = usage.last_context(folder / usage.FILE)
    if used is None or used < limit:
        return None
    return handoff_mod.TOO_LARGE.format(
        used=usage.short(used), limit=usage.short(limit)
    )


def _budget(args, record: dict) -> dict:
    """This run's budget, as the record keeps it (`sessions.RUN_BUDGET`): the
    run it carries on's (``--carry-on``), else the one given now, counted
    from what the session has spent so far."""
    kept = record.get(sessions.RUN_BUDGET) or {}
    if getattr(args, "carry_on", False) and "usd" in kept:
        return {"usd": kept["usd"], "spent_before_usd": kept.get("spent_before_usd")}
    spent = _spent_before(record) if args.resume else 0.0
    return {"usd": args.max_budget_usd, "spent_before_usd": spent}


def _spent_before(record: dict) -> Optional[float]:
    """What a resumed session had spent when its last run ended (the CLI's
    running total, from its record); None when no run says."""
    spent = [
        run["spent_usd"]
        for run in (record.get("runs") or [])[:-1]
        if isinstance(run.get("spent_usd"), (int, float))
    ]
    return max(spent) if spent else None


def _session_id(text: str) -> str:
    try:
        return str(uuid.UUID(text))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a UUID: {text}") from None


def _run_folder(resume: Optional[str], folder: Path, checkout: Path) -> Path:
    """Where a session without a work folder runs: its folder's run/, or for
    one resumed from before run/ the folder its record says it ran in."""
    if resume:
        ran = sessions.read_json(folder / sessions.RECORD).get("cwd")
        if ran and Path(ran) == checkout:
            return checkout
    return folder / sessions.RUN


def _about(
    args,
    checkout: Path,
    work: Optional[Path],
    code: bool,
    playbook: Optional[playbooks.Playbook] = None,
    run: Optional[Path] = None,
) -> dict:
    """What a session runs with, for its record."""
    from fibsem import __version__

    return {
        "fibsem": __version__,
        "cwd": str(work or run or checkout),
        "url": args.url,
        "host": getattr(args, "host", None),
        "goal": args.goal,
        "model": args.model,
        "effort": args.effort,
        "max_budget_usd": args.max_budget_usd,
        "max_turns": args.max_turns,
        "mode": ("code" if code else "files") if work is not None else "none",
        "read": list(getattr(args, "read", None) or []),
        "sites": list(getattr(args, "allow_site", None) or []),
        "connectors": list(getattr(args, "connector", None) or []),
        "checkout": str(checkout),
        "playbook": playbook.name if playbook else None,
        "playbook_hash": playbook.hash if playbook else None,
    }


# What a session can't start without; the shipped base playbook sets each.
REQUIRED = (
    "effort",
    "max_budget_usd",
    "max_turns",
    "wake_max_min",
    "deadline_warn_min",
    "quiet_min",
    "wake_on_watch",
    "wake_on_assist",
    "wake_on_drive",
    "digest_min",
    "digest_lines",
)

# In a session's folder: the skills and specialists it started with.
PINNED = "pinned"

# What a resume takes from the session's record, not from its command line.
FROM_RECORD = ("goal", "model", "effort", "max_turns")


def _from_record(args) -> None:
    """A resume of a known session carries on as the session is: its playbook
    as it keeps it (a change mid-session included) and what it started with
    (`FROM_RECORD`), whatever the command line says, which is only where to
    connect. A launch value that differs is logged and not used."""
    if not args.resume or args.resume == LAST:
        return
    folder = sessions.find_folder(args.resume)
    record = sessions.read_json(folder / sessions.RECORD) if folder else {}
    if not record:
        return
    kept = record.get("playbook")
    name = kept.get("name") if isinstance(kept, dict) else kept
    if "playbook" in record:
        if args.playbook and args.playbook != name:
            log.warning(
                "--playbook %s is not used: session %s carries on with %s.",
                args.playbook,
                args.resume,
                name or "no playbook",
            )
        args.playbook = name
    for key in FROM_RECORD:
        value = record.get(key)
        if value is None:
            continue
        given = getattr(args, key, None)
        if given is not None and given != value:
            log.warning(
                "--%s %s is not used: session %s carries on with %s.",
                key.replace("_", "-"),
                given,
                args.resume,
                value,
            )
        setattr(args, key, value)


def _resolve(args, given: playbooks.SessionSettings) -> None:
    """Fill what the command line left out from the playbook's session
    settings, which carry the base playbook's defaults."""
    if args.model is None:
        args.model = given.model
    if args.effort is None:
        args.effort = given.effort
    if args.max_turns is None:
        args.max_turns = given.max_turns
    if args.max_budget_usd is None:
        args.max_budget_usd = given.max_budget_usd
    if not (args.code or args.files) and given.mode not in (None, "none"):
        folder = str(Path(given.folder).expanduser()) if given.folder else IN_SESSION
        if given.mode == "code":
            args.code = folder
        else:
            args.files = folder
