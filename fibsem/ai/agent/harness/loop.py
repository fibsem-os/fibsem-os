"""`Harness`: the session's loop, with its recovery, reports, budget and transcript."""

import asyncio
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from fibsem.ai.agent import (
    aside,
    instruments,
    usage,
    wake_lines,
    wake_policy,
)
from fibsem.ai.agent import background as background_mod
from fibsem.ai.agent import handoff as handoff_mod
from fibsem.ai.agent import watch as watch_mod
from fibsem.ai.agent.harness import clock as clock_mod
from fibsem.ai.agent.harness import watchdog as dog_mod
from fibsem.ai.agent.harness.prompts import (
    CLI_SAID,
    _last_said,
    _reload_failed,
    cannot_load,
    defaults,
    kickoff,
    texts,
)
from fibsem.ai.agent.harness.settings import (
    ALARM,
    API_KEY,
    BASE_SKILL,
    BUSY_POLL_S,
    CARRY_ON_KIND,
    CHECK_KIND,
    FATAL_ERRORS,
    PICTURES_WAITING,
    REPORT_EVERY_S,
    RETRY_MAX_S,
    SERVER,
    SERVER_ABOUT,
    SERVER_WAIT_S,
    STEP_ENDED,
    TRANSCRIPT_BATCH,
    TRANSCRIPT_EVERY_S,
    TRANSCRIPT_KEEP,
    TRANSCRIPT_SOON_S,
    TURN_QUIET_S,
    WATCHDOG_MIN,
    WATCHDOG_POLL_S,
    log,
)
from fibsem.ai.agent.harness.show import _line, _one_picture
from fibsem.ai.agent.harness.wakes import (
    BUDGET_LOW,
    CARRY_ON,
    INTERRUPTED,
    Alarm,
    Deadlines,
    Idle,
    PlaybookControl,
    Wakes,
    is_urgent,
)
from fibsem.ai.agent.harness.watcher import (
    TurnEnd,
    Watcher,
    _close,
    _Cursor,
    _last_line,
    _level_of,
    _reachable,
    _Seeded,
    _Stopped,
    _WatchEnded,
)
from fibsem.ai.agent.session import BUDGET_WARNING
from fibsem.api.discovery import ApiMismatch
from fibsem.api.report import SessionReport, plain
from fibsem.client.transport import (
    unreachable_why,
)
from fibsem.codec import decode


def _time_line_on(control: Optional[PlaybookControl]) -> bool:
    """Whether the session's playbook ends each prompt with the time."""
    playbook = control.reminders.playbook if control is not None else None
    return playbook is not None and playbook.session.time_line == "on"


class Harness:
    """The wake loop: the kickoff, then one turn per batch of watcher lines,
    until the operator stops it, the budget is spent or the app is gone.

    ``agent`` is the seam: ``start()``, ``turn(prompt) -> TurnEnd``,
    ``interrupt()`` and ``close()``. ``connect`` gives the watch's client,
    or None while no server is known. ``run()`` returns the exit code: 0
    when stopped, 1 when the app or the agent is gone, 2 when the budget is.

    After every turn, and as it ends, the harness reports the session to the
    App Server (``POST /app/agent/session``): its id, model, goal, budget and
    spend, so the operator sees them in the app. While a turn goes on, its
    tokens and the context's fill are reported every ``report_every_s``; the
    spend is known only as a turn ends.

    The budget is the harness's to keep, not the CLI's: a turn that ends with
    this run's spend at or over it ends the run, so that last turn can go
    over. The operator may set a new budget at the App Server
    (``PUT /app/agent/budget``); the harness takes it from the answer to a
    report, and asks again before it ends the run. *spent_before_usd* is the
    session's spend when this run started (its record's, on a resume): the
    CLI's running total carries earlier runs on, the budget counts this one.

    With *handoff*, the agent may start a fresh context (`handoff`): when the
    turn that asked for one ends, the agent's ``new_context()`` starts a new
    CLI conversation under the same session id, *keep_context* records it,
    and the next turn starts with the handoff prompt. Lines that came in
    meanwhile wait in the queue for that turn. The CLI's running total starts
    again with each conversation: *spent_carried_usd* is the session's spend
    before the current one, added to it.

    A watchdog (`watchdog`) cuts short a turn owed with nothing from the CLI
    for *watchdog_s*, then restarts the CLI in a fresh context, at most
    `RESTARTS_MAX` times a run, then tells the operator.
    """

    # Set by the watchdog to end the turn going on, and restart the CLI with
    # this why (`_agent_turn`).
    _restart_now: Optional[asyncio.Event] = None
    _restart_why: Optional[str] = None
    # The time each prompt ends with, when the playbook's ``time_line`` is on
    # (`clock`); None says none.
    time_line: Optional[clock_mod.TimeLine] = None
    # The workflow's questions waiting behind a turn (`watchdog.Questions`).
    _questions: Optional[dog_mod.Questions] = None
    # The operator was told the model declined a turn (`_declined`).
    _declined_told = False

    def __init__(
        self,
        agent,
        connect: Callable[[], Optional[object]],
        resumed: bool = False,
        server_wait_s: float = SERVER_WAIT_S,
        poll_s: float = watch_mod.POLL_S,
        retry_s: Optional[float] = None,
        goal: Optional[str] = None,
        budget_usd: Optional[float] = None,
        spent_before_usd: Optional[float] = None,
        keep_budget: Optional[Callable[..., None]] = None,
        about: Optional[dict] = None,
        alarm: Optional[Alarm] = None,
        playbook: Optional[PlaybookControl] = None,
        words: Optional[instruments.Texts] = None,
        deadline_warn_s: Optional[float] = None,
        quiet_s: Optional[float] = None,
        url: Optional[str] = None,
        after: Optional[str] = None,
        keep_cursor: Optional[Callable[[str], None]] = None,
        keep_where: Optional[Callable[[dict], None]] = None,
        report_every_s: float = REPORT_EVERY_S,
        handoff: Optional[handoff_mod.Handoff] = None,
        keep_context: Optional[Callable[[str, float], None]] = None,
        spent_carried_usd: float = 0.0,
        wake_on: Optional[wake_policy.WakeOn] = None,
        recover: Optional[str] = None,
        latest_note: Optional[Callable[[], Optional[str]]] = None,
        ceiling: Optional[handoff_mod.Ceiling] = None,
        watchdog_s: Optional[float] = None,
    ) -> None:
        self._agent = agent
        # Fresh contexts (`handoff`); None for a session that can't start one.
        self._handoff = handoff
        # A resume that starts in a fresh context, and why (`_recover`); a
        # resume whose reload fails starts one too, once.
        self._recover_why = recover
        self._recovery_tried = recover is not None
        # Reads the session's latest handoff note, for a fresh context
        # fibsem-agent starts itself.
        self._latest_note = latest_note or (lambda: None)
        # What the agent is told about its context's size, at natural points.
        self._ceiling = ceiling
        # The backstop for an agent gone silent with a turn owed (`watchdog`).
        self._dog = dog_mod.Watchdog(watchdog_s or WATCHDOG_MIN * 60)
        # The last "Where you are" block said this context: it is said again
        # only when it changes (`_where_you_are`).
        self._where_said: Optional[str] = None
        self._keep_context = keep_context
        self._carried_usd = spent_carried_usd
        # What wakes the agent; with none given, every line does.
        self._wake_on = wake_on if wake_on is not None else wake_policy.WakeOn()
        if self._wake_on.context is None:
            self._wake_on.context = self._idle_and_context
        # When the agent's last turn ended (monotonic), for the wake policy.
        self._turn_ended_at: Optional[float] = None
        self._report_every_s = report_every_s
        # A turn is going on: its tokens so far are the agent's to say.
        self._in_turn = False
        # The end of a turn the CLI started itself, being taken
        # (`_after_own_turn`): a wake waits for it.
        self._own_ending: Optional[asyncio.Future] = None
        # Reports go one at a time, in order: (its loop, the lock).
        self._reporting: Optional[Tuple[Any, asyncio.Lock]] = None
        # The tokens and context last reported while a turn went on.
        self._live_sent: Optional[tuple] = None
        # Stores the instrument and experiment the App Server names in its
        # answer to a report, in the session's own record.
        self._keep_where = keep_where
        # The App Server's address when given (--url): a waiting line says
        # what to check there, such as an SSH tunnel.
        self._url = url
        # A resumed session's first watch starts after the last event its
        # agent was given (*after*); *keep_cursor* stores that id after each
        # turn, for the next resume.
        self._after = after
        self._keep_cursor = keep_cursor
        self._cursor_given: Optional[str] = None
        # The newest cursor given before the wake policy's first held line:
        # what a resume may start after while lines wait for a digest.
        self._cursor_unheld: Optional[str] = None
        self._cursor_kept: Optional[str] = after
        # From a turn's end until the next batch is taken: every line read so
        # far was that turn's, so a cursor coming now is kept at once.
        self._after_turn = False
        # What the agent is told, for the session's instrument kind.
        self._words = words or texts()
        self._quiet_s = quiet_s
        # The session's playbook: sent again when it or its skills change.
        self._playbook = playbook
        self._playbook_sent: Optional[dict] = None
        # The playbook's hash last sent whole (`Playbook.about`), and the
        # servers last sent.
        self._about_sent: Optional[str] = None
        self._servers_sent: Optional[List[dict]] = None
        # The agent's wake-up timer: it rings into the watcher's lines.
        self._alarm = alarm
        self._deadlines = Deadlines(deadline_warn_s)
        # Wakes the agent once when the session has gone still (`Idle`).
        self._idle = Idle(
            quiet_s if quiet_s is not None else defaults().quiet_min * 60,
            self._is_still,
        )
        # The transcript's sends go one at a time: (its loop, the lock).
        self._sending: Optional[Tuple[Any, asyncio.Lock]] = None
        self._goal = goal
        self._goal_sent = False
        # The kinds of answer a refused session report gave, each said once.
        self._refusals_said: set = set()
        # The skills read, as last reported: sent again when the agent reads one.
        self._skills_sent: List[str] = []
        # What it can do (code mode, effort, skills), sent with the first report.
        self._about = dict(about or {})
        self._budget_usd = budget_usd
        # Writes a budget the operator sets to the session's record.
        self._keep_budget = keep_budget or (lambda **budget: None)
        # The CLI's running total when this run started: 0 for a new session;
        # None for a resume whose record doesn't say, and then this run's
        # first turn is not counted (`_count_spend`).
        self._run_from_usd: Optional[float] = spent_before_usd if resumed else 0.0
        # `BUDGET_LOW` is said once per crossing; it waits here for a turn.
        self._budget_warned = False
        self._budget_note: Optional[str] = None
        # What the operator told a running subagent, for the lead's next wake.
        self._runs_told: List[str] = []
        # The App Server's client, once one answers: the session is reported on it.
        self._client = None
        self._turns = 0
        self._spent_usd: Optional[float] = None
        self._tokens: Optional[Dict[str, int]] = None
        self._context: Optional[Dict[str, int]] = None
        self._end_reason = "stopped at fibsem-agent"
        # False when resuming can't help: the model can't answer.
        self._resumable = True
        self._connect = connect
        self._resumed = resumed
        self._server_wait_s = server_wait_s
        self._poll_s = poll_s
        self._retry_s = retry_s
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stopping: Optional[asyncio.Event] = None
        # (watch, item): an item from a watch that has been replaced is dropped.
        self._items: Optional[asyncio.Queue] = None
        self._watcher: Optional[Watcher] = None
        # Set when an urgent line arrives; cleared as the lines are taken.
        self._urgent: Optional[asyncio.Event] = None
        # The last turn was cut short by an urgent line.
        self._cut_short = False
        # Held while a fresh context starts: a turn waits for the new client
        # (`_swap_lock`, made on the loop that runs).
        self._swapping = None
        self._wakes = self._new_wakes()
        # The operator's side questions (/btw): answered beside the turns.
        self._asides = aside.Asides(agent, lambda: self._client)
        self._code = 0
        self._stop_requested = False

    def _new_wakes(self) -> Wakes:
        playbook = self._playbook
        remind = playbook.reminders.for_lines if playbook is not None else None

        def waking():
            # The playbook now: playbook_set may change it mid session.
            current = playbook.reminders.playbook if playbook is not None else None
            return wake_lines.waking(current.wakes if current is not None else None)

        def sizes_said():
            return self._handoff is not None and self._handoff.has_lines

        return Wakes(remind, self._words, waking, self._wake_on, sizes_said)

    def _idle_and_context(self) -> Tuple[Optional[float], Optional[int]]:
        """Seconds since the agent's last turn ended, and its context's size."""
        idle = (
            None
            if self._busy or self._turn_ended_at is None
            else time.monotonic() - self._turn_ended_at
        )
        return idle, (self._context or {}).get("used")

    async def _is_still(self) -> bool:
        """Whether nothing is going on that will wake the agent: no turn, no
        wake-up set, a level it acts at, and no workflow running (a running
        one has its QUIET line)."""
        if self._busy or self._wakes.off or self._client is None:
            return False
        if self._alarm is not None and self._alarm.set_for is not None:
            return False
        if self._wake_on.level in ("off", "watch"):
            return False
        live = await asyncio.get_running_loop().run_in_executor(
            None, watch_mod._run_is_live, self._client
        )
        # A turn may have started while the App Server answered.
        return live is False and not self._busy

    @property
    def _busy(self) -> bool:
        """Whether the agent is in a turn: one the harness sent, or one the
        CLI started itself (a background run's answer)."""
        return self._in_turn or bool(getattr(self._agent, "busy", False))

    def outcome(self) -> dict:
        """How the run ended, for its session's record."""
        return {
            "reason": self._end_reason,
            "spent_usd": self._spent_usd,
            "tokens": self._tokens,
            "turns": self._turns,
            "resumable": self._resumable,
        }

    def stop(self) -> None:
        """Interrupt the agent's turn and end the run. Safe from a signal
        handler or another thread."""
        self._stop_requested = True
        if self._loop is not None and self._stopping is not None:
            try:
                self._loop.call_soon_threadsafe(self._stopping.set)
            except RuntimeError:  # the loop has closed
                pass

    async def run(self) -> int:
        self._loop = asyncio.get_running_loop()
        self._stopping = asyncio.Event()
        self._urgent = asyncio.Event()
        self._items = asyncio.Queue()
        if self.time_line is None and _time_line_on(self._playbook):
            self.time_line = clock_mod.TimeLine()
        self._questions = dog_mod.Questions()

        def ring(line: str) -> None:
            self._put(self._watcher, line)

        if self._alarm is not None:
            self._alarm.bind(self._loop, ring)
        self._deadlines.bind(self._loop, ring)
        runs = getattr(self._agent, "background", None)
        if runs is not None:
            runs.on_delivered = self._run_read
            runs.on_unread = self._run_missed
            runs.on_overdue = lambda run: self._put(
                self._watcher, background_mod.overdue(run, runs.veto_wait_s)
            )
        if hasattr(self._agent, "on_own_turn"):
            self._agent.on_own_turn = self._own_turn_ended
        self._wake_on.bind(self._loop, ring)
        self._idle.bind(self._loop, ring)
        if self._stop_requested:
            return 0
        # The kickoff's own actions are news: the watch starts at the tail, so
        # it has to hold its place before the agent acts.
        if not await self._watch():
            return self._code
        asides = dog = None
        try:
            recovered = False
            try:
                await self._agent.start()
            except Exception as error:
                said = "\n".join(CLI_SAID)
                if not cannot_load(str(error), said) or not self._may_recover():
                    raise
                # The reload failed: a fresh context in the same session.
                await self._recover(_reload_failed(error), reconnect=True)
                recovered = True
            if not recovered and self._recover_why is not None:
                # `main` chose a fresh context before the start.
                await self._recover(self._recover_why, reconnect=False)
                recovered = True
            asides = asyncio.ensure_future(self._asides.run())
            dog = asyncio.ensure_future(self._watchdog())
            # The session's id is known before its first turn: reporting it
            # now lets that turn already write the plan.
            await self._report()
            if recovered:
                prompt = self._handoff.into(handoff_mod.RECOVERED_WAKE)
            else:
                prompt = kickoff(
                    self._resumed, self._goal, self._words, self._has_skills()
                )
            prompt = self._timed(prompt)
            while prompt is not None and await self._turn(prompt):
                prompt = await self._next_prompt()
        except Exception:
            # Ctrl-C reaches the CLI as well, which may end before its turn.
            if not self._stopping.is_set():
                raise
            log.debug("The agent's process ended as it stopped.", exc_info=True)
        finally:
            for task in (asides, dog):
                if task is not None:
                    task.cancel()
            if self._alarm is not None:
                self._alarm.cancel()
            self._deadlines.cancel()
            self._idle.cancel()
            # Before the watcher stops: stopping it closes the client.
            await self._keep_unstarted_handoff()
            # Sent with the last report: no step of this run still runs.
            end_steps = getattr(self._agent, "end_open_steps", None)
            if end_steps is not None:
                end_steps(STEP_ENDED)
            await self._report(ended=True)
            if self._watcher is not None:
                self._watcher.stop()
            try:
                await self._agent.close()
            except Exception:
                log.debug("Closing the session failed.", exc_info=True)
        return self._code

    def _put(self, watcher, item) -> None:
        """An item for the next turn, on the loop; an urgent line from the
        current watch cuts the turn going on short. A side question is never
        a turn's: it is answered beside them (`aside`)."""
        if isinstance(item, watch_mod.Aside):
            if watcher is self._watcher:
                self._asides.add(item)
            return
        to_run = getattr(item, "facts", {}).get("run")
        runs = getattr(self._agent, "background", None)
        if to_run is not None and runs is not None and watcher is self._watcher:
            ids = getattr(item, "message_ids", ())
            said = item.facts.get("said", "")
            if ids and runs.write(to_run, ids[0], said):
                # For a subagent still running: it reads it after its next
                # call (`background.deliver_hook`), not the lead.
                log.info("The operator's message %s waits for its subagent.", ids[0])
                return
        if self._questions is not None and watcher is self._watcher:
            kind = getattr(item, "kind", None)
            if kind == watch_mod.PROPOSAL:
                self._questions.came(item, time.monotonic())
            elif kind == watch_mod.PROPOSAL_RELEASED:
                self._questions.given()
        if isinstance(item, _Cursor) and self._items.empty():
            # Its lines come before it and have all been taken, by the turn
            # going on or an earlier one: it is that turn's to keep. Queued, it
            # would wait for the next turn, and a stop before then would give
            # those lines again on a resume.
            if watcher is self._watcher:
                self._cursor_given = item.event_id
                if self._after_turn and not self._in_turn:
                    # That turn is over already: no later turn need come
                    # for its lines to be kept.
                    self._keep_given_cursor()
            return
        self._items.put_nowait((watcher, item))
        if (
            watcher is self._watcher
            and isinstance(item, str)
            and not (getattr(item, "facts", None) or {}).get("idle")
        ):
            self._idle.heard()
        if watcher is self._watcher and is_urgent(item):
            self._urgent.set()

    def _start_watcher(self, client) -> None:
        loop = self._loop
        if self._watcher is not None:
            self._watcher.stop()
        watcher = None

        def deliver(item):
            try:
                loop.call_soon_threadsafe(self._put, watcher, item)
            except RuntimeError:  # the loop has closed
                raise _Stopped from None

        watcher = Watcher(
            client,
            deliver,
            poll_s=self._poll_s,
            retry_s=self._retry_s,
            quiet_s=self._quiet_s,
            after=self._after,
            # The session's instrument kind's own lines: it can't switch kind.
            lines=wake_lines.for_kind(self._words.kind),
        )
        self._watcher = watcher
        watcher.start()

    async def _watch(self) -> bool:
        """Watch the app until the watch holds its place: True then, False
        when that hasn't happened within ``server_wait_s`` or the run was
        stopped. While the level is Off it waits for the level, not a time."""
        deadline = time.monotonic() + self._server_wait_s
        delay = self._retry_s or watch_mod.RETRY_DELAY_S
        while True:
            client = await self._wait_for_server(deadline)
            if client is None:
                return False
            self._client = client
            self._start_watcher(client)
            while True:
                item = await self._get()
                if item is None:
                    return False
                if isinstance(item, _Seeded):
                    # Only the first watch resumes: a later one starts at the tail.
                    self._after = None
                    level = await asyncio.get_running_loop().run_in_executor(
                        None, _level_of, client
                    )
                    self._wake_on.at_level(level, initial=True)
                    return True
                if isinstance(item, _WatchEnded):
                    break
            # The server answers, but its events can't be read yet.
            self._watcher.stop()
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not await self._pause(min(delay, remaining)):
                if not self._stopping.is_set():
                    log.error(
                        "The App Server's events could not be read within "
                        "%.0f s; fibsem-agent stops.",
                        self._server_wait_s,
                    )
                    self._code = 1
                return False
            delay = min(delay * 2, RETRY_MAX_S)

    async def _turn(self, prompt: str) -> bool:
        """One turn, interrupted if the run is stopped; False when the run is
        over."""
        if self._stopping.is_set():
            return False
        await self._report_read()
        if getattr(self._agent, "compacted", False):
            # The context was compacted during the last turn: the plan and the
            # playbook's rules may be all that is left of the intake.
            self._agent.compacted = False
            prompt += "\n\nYour context was compacted. " + self._words.reread_plan
        interrupter = asyncio.ensure_future(self._interrupt_on_stop())
        cutter = asyncio.ensure_future(self._interrupt_on_urgent())
        sender = asyncio.ensure_future(self._send_transcript_every())
        self._idle.cancel()
        self._in_turn, self._live_sent = True, None
        reporter = asyncio.ensure_future(self._report_every())
        try:
            async with self._swap_lock():
                end = await self._agent_turn(prompt)
        finally:
            self._in_turn = False
            self._turn_ended_at = time.monotonic()
            self._idle.restart()
            interrupter.cancel()
            cutter.cancel()
            sender.cancel()
            reporter.cancel()
        self._turns += 1
        self._keep_given_cursor()
        self._after_turn = True
        if not await self._turn_ended(end):
            return False
        session = end.session_id or getattr(self._agent, "session_id", None)
        if (
            end.subtype == "no_result"
            and self._turns == 1
            and cannot_load(end.error or "", "\n".join(CLI_SAID))
            and self._may_recover()
        ):
            # The resumed conversation died on its first turn: carry the
            # session on in a fresh context instead of stopping.
            try:
                await self._recover(
                    handoff_mod.RELOAD_FAILED.format(
                        why=_last_said()
                        or "the agent's process ended on its first turn"
                    ),
                    reconnect=True,
                )
            except Exception as error:  # noqa: BLE001 - it stops as before
                log.warning("A fresh context could not start: %s", error)
            else:
                self._put(
                    self._watcher, watch_mod.Wake(ALARM, handoff_mod.RECOVERED_WAKE)
                )
                return True
        if end.subtype == dog_mod.RESTART_DUE:
            await self._restart(self._restart_why or "")
            return not self._stopping.is_set()
        if end.subtype == "no_result" and await self._restart_crashed(end):
            return True
        if end.subtype == "no_result":
            self._end_reason = "the agent's process ended"
            log.error(
                "The agent's process ended without finishing its turn; "
                "fibsem-agent stops. --resume %s carries the session on.",
                session,
            )
            self._code = 1
            return False
        fresh = self._handoff is not None and self._handoff.pending is not None
        if end.subtype == "error_max_turns" and not fresh:
            # The limit is a checkpoint, not a stop: the next turn starts at
            # once, with any lines that came in. Waiting for a line instead
            # stalls a run nobody is watching.
            log.warning(
                "The turn hit --max-turns before it finished; a new one starts."
            )
            self._put(self._watcher, watch_mod.Wake(CARRY_ON_KIND, CARRY_ON))
        elif end.subtype != "success":
            log.warning("The turn ended with %s.", end.subtype)
        if fresh:
            await self._fresh_context()
        await self._report()
        return True

    def _run_read(self, run, message_id: str, text: str) -> None:
        """A running subagent read the operator's message: on its run's
        lines, marked read, and told to the lead with its next wake."""
        _line(self._agent, "context", f"The operator: {text}", run=run.seq)
        self._runs_told.append(
            background_mod.TOLD_RUN.format(name=run.subagent, id=message_id, text=text)
        )
        client = self._client
        if client is not None:
            self._loop.run_in_executor(
                None, watch_mod.report_read, client, [message_id]
            )

    def _run_missed(self, run, message_id: str, text: str) -> None:
        """A subagent ended before it read the operator's message: the lead
        reads it, as a message of its own."""
        self._put(
            self._watcher,
            watch_mod.Wake(
                watch_mod.MESSAGE,
                background_mod.MISSED_RUN.format(
                    name=run.subagent, id=message_id, text=text
                ),
                [message_id],
            ),
        )

    async def _turn_ended(self, end: TurnEnd) -> bool:
        """What every turn's end does, one the harness sent or one the CLI
        started itself: its spend, tokens and context's size count, and a
        model that can't answer or a spent budget ends the run. False when
        the run is over."""
        spent_before = self._spent_usd
        if end.cost_usd is not None:
            self._count_spend(end.cost_usd + self._carried_usd)
        if end.tokens is not None:
            self._tokens = usage.add(self._tokens or usage.zero(), end.tokens)
        if end.context is not None:
            self._context = end.context
        if self._handoff is not None:
            known = end.cost_usd is not None and spent_before is not None
            cost = self._spent_usd - spent_before if known else None
            self._handoff.measure(end.context, cost)
        if self._stopping.is_set():
            return False
        session = end.session_id or getattr(self._agent, "session_id", None)
        if end.error in FATAL_ERRORS:
            self._end_reason = f"the model can't answer ({end.error})"
            self._resumable = False
            log.error(
                "The model can't answer (%s); fibsem-agent stops. Store a Claude "
                "API key with fibsem-cli key set %s (or configure Bedrock or "
                "Vertex), then start it again.",
                end.error,
                API_KEY,
            )
            self._code = 1
            return False
        if self._over_budget():
            # The operator may have raised it since the last report.
            await self._reread_budget()
        if self._over_budget():
            self._end_reason = "its budget is spent"
            log.error(
                "The budget is spent ($%.2f of $%g this run, --max-budget-usd); "
                "fibsem-agent stops. Raise it and --resume %s to carry on.",
                self._run_spent(),
                self._budget_usd,
                session,
            )
            self._code = 2
            return False
        if end.stop_reason == "refusal":
            await self._declined()
        self._warn_budget()
        return True

    def _own_turn_ended(self, end: TurnEnd) -> None:
        """The CLI ended a turn of its own (a background run's answer): it
        ends as any turn does (`_turn_ended`), after the CLI's reader has
        moved on."""
        self._own_ending = asyncio.ensure_future(self._after_own_turn(end))

    async def _after_own_turn(self, end: TurnEnd) -> None:
        if not await self._turn_ended(end):
            self._stopping.set()
            return
        if not self._in_turn:
            # The agent's stillness counts from this turn's end too.
            self._turn_ended_at = time.monotonic()
            self._idle.restart()
        fresh = self._handoff is not None and self._handoff.pending is not None
        if fresh and not self._in_turn and not self._stopping.is_set():
            # The agent asked for a fresh context in a turn the CLI started
            # itself: no turn of the harness's ends to start it.
            await self._fresh_context()
        await self._report()

    async def _until_cli_idle(self) -> bool:
        """Wait while the CLI runs a turn of its own, and until its end is
        taken: a wake goes into an idle CLI, never into its turn. An urgent
        line cuts that turn short. False once the run is stopped."""
        began, told = time.monotonic(), False
        while getattr(self._agent, "busy", False):
            if not told:
                log.info("The agent is in a turn of its own: the wake waits for it.")
                told = True
            if self._urgent.is_set() and not self._cut_short:
                log.info("An urgent line: interrupting the agent's own turn.")
                self._cut_short = True
                try:
                    await self._agent.interrupt()
                except Exception:
                    log.debug("Interrupting the turn failed.", exc_info=True)
            if time.monotonic() - began > TURN_QUIET_S:
                log.warning(
                    "The agent's own turn has gone on for %.0f min: the wake "
                    "goes in anyway.",
                    TURN_QUIET_S / 60,
                )
                break
            if not await self._pause(BUSY_POLL_S):
                return False
        ending, self._own_ending = self._own_ending, None
        if ending is not None:
            await asyncio.gather(ending, return_exceptions=True)
        return not self._stopping.is_set()

    async def _agent_turn(self, prompt: str) -> TurnEnd:
        """The agent's turn, unless the watchdog ends it first to restart the
        CLI (`dog_mod.RESTART_DUE`)."""
        self._restart_now = asyncio.Event()
        turn = asyncio.ensure_future(self._agent.turn(prompt))
        restart = asyncio.ensure_future(self._restart_now.wait())
        try:
            done, _ = await asyncio.wait(
                {turn, restart}, return_when=asyncio.FIRST_COMPLETED
            )
        except BaseException:
            turn.cancel()
            raise
        finally:
            restart.cancel()
        if turn in done:
            return turn.result()
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        return TurnEnd(subtype=dog_mod.RESTART_DUE)

    def _owed(self) -> bool:
        """Whether the agent owes a turn: one is going on, or lines wait."""
        return self._busy or not self._items.empty()

    async def _watchdog(self) -> None:
        """The backstop for an agent gone silent with a turn owed, outside the
        turn loop: it reads only whether a turn is owed and when the CLI last
        said anything (`watchdog`)."""
        while await self._pause(WATCHDOG_POLL_S):
            try:
                await self._watch_over()
            except Exception:  # noqa: BLE001 - the backstop must not end the run
                log.warning("The watchdog's look failed.", exc_info=True)

    async def _watch_over(self) -> None:
        now = time.monotonic()
        said = self._questions.due(now) if self._questions is not None else None
        runs = getattr(self._agent, "background", None)
        if said and runs is not None:
            log.info("A workflow question waits behind the turn; telling the agent.")
            runs.tell_foreground(said)
        heard = getattr(self._agent, "last_heard", None) or 0.0
        step = self._dog.step(now, self._owed(), heard)
        if step == dog_mod.CHECK:
            await self._check(now)
        elif step == dog_mod.RESTART:
            why = dog_mod.STUCK.format(
                n=self._dog.restarts + 1,
                max=self._dog.restarts_max,
                minutes=self._dog.after_s / 60,
                checked=dog_mod.clock(self._dog.checked_at),
                facts=self._facts(),
            )
            if self._in_turn and self._restart_now is not None:
                # The turn ends (`_agent_turn`), and restarts the CLI.
                self._restart_why = why
                self._restart_now.set()
            else:
                await self._restart(why)
        elif step == dog_mod.TELL:
            await self._tell(
                self._silent(), dog_mod.USED_UP.format(max=self._dog.restarts_max)
            )

    async def _check(self, now: float) -> None:
        """Cut the silent turn short; the CHECK line wakes the agent next."""
        minutes = self._dog.after_s / 60
        log.warning(
            "Watchdog: nothing from the agent's CLI for %g min with a turn owed; "
            "interrupting it.",
            minutes,
        )
        self._dog.checked(now)
        if self._busy:
            self._cut_short = True
            try:
                await self._agent.interrupt()
            except Exception:
                log.debug("Interrupting the turn failed.", exc_info=True)
        self._put(
            self._watcher,
            watch_mod.Wake(CHECK_KIND, dog_mod.CHECK_LINE.format(minutes=minutes)),
        )

    def _facts(self) -> str:
        return dog_mod.facts(
            getattr(self._agent, "transcript", None) or [], self._items.qsize()
        )

    async def _restart_crashed(self, end: TurnEnd) -> bool:
        """The CLI's process ended mid-turn: restart it, while restarts are
        left; False when none is. One that ends on the run's first turn is
        most likely set up wrong, and the run stops as it always has."""
        if self._turns <= 1:
            return False
        if not self._dog.may_restart:
            await self._tell(
                dog_mod.ENDED, dog_mod.USED_UP.format(max=self._dog.restarts_max)
            )
            return False
        why = dog_mod.CRASHED.format(
            n=self._dog.restarts + 1,
            max=self._dog.restarts_max,
            why=_last_said() or end.error or "it said nothing",
            facts=self._facts(),
        )
        return await self._restart(why, dog_mod.ENDED)

    def _silent(self) -> str:
        return dog_mod.SILENT.format(minutes=self._dog.after_s / 60)

    async def _restart(self, why: str, what: str = "") -> bool:
        """A new CLI conversation in the same session, its first turn
        rebuilding from the record with *why*, the facts the harness saw;
        the operator is told when it can't. False when it didn't start."""
        what = what or self._silent()
        if self._handoff is None or not self._dog.may_restart:
            await self._tell(what, dog_mod.USED_UP.format(max=self._dog.restarts_max))
            return False
        n = self._dog.restarted()
        log.warning(
            "Watchdog: restarting the agent's CLI (%d of %d).",
            n,
            self._dog.restarts_max,
        )
        try:
            async with self._swap_lock():
                await self._recover(why, reconnect=True, restarted=True)
        except Exception as error:  # noqa: BLE001 - told, and the run goes on
            log.warning("The CLI could not restart: %s", error, exc_info=True)
            await self._tell(what, dog_mod.FAILED.format(error=error))
            return False
        self._put(self._watcher, watch_mod.Wake(ALARM, handoff_mod.RECOVERED_WAKE))
        return True

    async def _tell(self, what: str, why: str) -> None:
        """Tell the operator the agent is stuck (*what*, *why* no restart
        helps), once until it is heard again. A running workflow is left to
        wait at its next question."""
        if self._dog.told:
            return
        self._dog.told = True
        text = dog_mod.TOLD.format(what=what, why=why)
        log.error("Watchdog: %s", text)
        await self._message_operator(text)

    async def _declined(self) -> None:
        """The model declined a turn: the operator is told once a run, and the
        run goes on."""
        log.warning("The model declined its turn (refusal); the run goes on.")
        if self._declined_told:
            return
        self._declined_told = True
        await self._message_operator(dog_mod.DECLINED)

    async def _message_operator(self, text: str) -> None:
        """*text* to the operator, as a message on the record."""
        client = self._client
        if client is None:
            return

        def post() -> None:
            try:
                client.request(
                    "POST",
                    "/app/experiment/messages",
                    json={"text": text},
                    timeout=10.0,
                )
            except Exception:  # noqa: BLE001 - logged above; the run goes on
                log.warning("Telling the operator failed.", exc_info=True)

        await asyncio.get_running_loop().run_in_executor(None, post)

    async def _keep_unstarted_handoff(self) -> None:
        """A handoff note the agent wrote in the turn the run ended on: kept
        with the others, though no fresh context started from it."""
        note = self._handoff.take() if self._handoff is not None else None
        if note is None:
            return
        self._handoff.keep(note)
        session_id = getattr(self._agent, "session_id", None)
        if self._client is not None and session_id:
            await asyncio.get_running_loop().run_in_executor(
                None, handoff_mod.post, self._client, session_id, note.markdown()
            )

    def _ceiling_line(self, lines: List[str]) -> Optional[str]:
        """The context's size, for a wake at a natural point past the
        playbook's suggestion or ceiling (`handoff.Ceiling`); None otherwise."""
        if self._ceiling is None or self._handoff is None:
            return None
        if not self._words.handoff_start:
            return None
        used = (self._context or {}).get("used")
        kinds = [getattr(line, "kind", None) for line in lines]
        said = self._ceiling.line(used, [kind for kind in kinds if kind])
        if said:
            log.info(
                "Context %s: the agent is told at a natural point.", usage.short(used)
            )
        return said

    def _has_skills(self) -> bool:
        """Whether the session loads any skill: only an isolated playbook
        can leave it none."""
        playbook = (
            self._playbook.reminders.playbook if self._playbook is not None else None
        )
        if playbook is None or not playbook.session.isolated:
            return True
        return bool(playbook.all_skills())

    def _skills_to_read(self) -> Tuple[List[str], List[str]]:
        """(The skills a fresh context reads, the others read before.)"""
        playbook = self._playbook.reminders if self._playbook is not None else None
        return handoff_mod.skills_to_read(
            playbook.playbook if playbook is not None else None,
            playbook.skills if playbook is not None else {},
            list(getattr(self._agent, "skills_read", None) or []),
            # Every instrument's session reads the base skill first, if it has it.
            None
            if self._words.kind == instruments.NONE or not self._has_skills()
            else BASE_SKILL,
        )

    def _may_recover(self) -> bool:
        """Whether a resume whose reload failed may start a fresh context:
        once, and only with the words for one."""
        if (
            not self._resumed
            or self._recovery_tried
            or self._handoff is None
            or not self._words.handoff_recovered
            or (self._stopping is not None and self._stopping.is_set())
        ):
            return False
        self._recovery_tried = True
        return True

    async def _recover(
        self, why: str, reconnect: bool, restarted: bool = False
    ) -> None:
        """Carry the session on in a fresh context fibsem-agent starts itself,
        *why* (a resume that can't reload the last conversation): with *reconnect*, start a new
        conversation now; without, the agent started in one `main` chose.
        Its first turn rebuilds from the plan, the latest handoff note and
        the record."""
        self._recover_why = why
        # Its spend so far: the new conversation's running total starts at 0.
        if self._spent_usd is not None:
            spent = self._spent_usd
        elif self._run_from_usd is not None:
            spent = self._run_from_usd
        else:
            spent = self._carried_usd
        if reconnect:
            conversation = await self._agent.new_context()
        else:
            conversation = getattr(self._agent, "conversation_id", None)
        self._carried_usd = spent
        self._run_from_usd = spent
        if self._keep_context is not None and conversation:
            try:
                self._keep_context(conversation, spent)
            except Exception:  # noqa: BLE001 - the session goes on
                log.debug("Keeping the new context failed.", exc_info=True)
        skills, _ = self._skills_to_read()
        try:
            note = self._latest_note()
        except Exception:  # noqa: BLE001 - the record is read without it
            log.debug("Reading the latest handoff note failed.", exc_info=True)
            note = None
        self._handoff.recovered(why, skills, note, restarted=restarted)
        if self._ceiling is not None:
            self._ceiling.fresh()
        # The earlier context's size is not this one's, nor what it was told.
        self._context = None
        self._where_said = None
        calls = getattr(self._agent, "calls", None)
        if calls is not None and not reconnect:
            # `new_context` counts its own; one chosen before the start is here.
            calls.segment = self._handoff.contexts
        log.warning(
            "Fresh context %d: %s The agent rebuilds from its plan, the latest "
            "handoff note and the experiment's record, and asks before it acts.",
            self._handoff.contexts,
            why[:1].upper() + why[1:],
        )
        _line(
            self._agent,
            "context",
            f"Fresh context {self._handoff.contexts}, started by fibsem-agent: {why}",
        )

    async def _fresh_context(self) -> None:
        """The agent asked for a fresh context this turn: keep its note, start
        a new conversation under the same session, and wake it with the note.
        If the new conversation can't start, the agent carries on in this one."""
        async with self._swap_lock():
            await self._start_fresh_context()

    def _swap_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._swapping is None or self._swapping[0] is not loop:
            self._swapping = (loop, asyncio.Lock())
        return self._swapping[1]

    async def _start_fresh_context(self) -> None:
        handoff = self._handoff
        note = handoff.take()
        # The ids and states it can read itself, so the agent needn't copy them.
        note.facts = await asyncio.get_running_loop().run_in_executor(
            None, self._handoff_facts
        )
        skills, read = self._skills_to_read()
        handoff.keep(note)
        session_id = getattr(self._agent, "session_id", None)
        kept = None
        if self._client is not None and session_id:
            kept = await asyncio.get_running_loop().run_in_executor(
                None, handoff_mod.post, self._client, session_id, note.markdown()
            )
        spent = self._spent_usd or 0.0
        try:
            conversation = await self._agent.new_context()
        except Exception as error:  # noqa: BLE001 - the old context carries on
            log.warning("The fresh context could not start: %s", error, exc_info=True)
            handoff.failed(str(error) or type(error).__name__)
            return
        # The new conversation's running total starts at 0.
        self._carried_usd = spent
        if self._ceiling is not None:
            self._ceiling.fresh()
        # The earlier context's size is not this one's, nor what it was told.
        self._context = None
        self._where_said = None
        if self._keep_context is not None:
            try:
                self._keep_context(conversation, spent)
            except Exception:  # noqa: BLE001 - the session goes on
                log.debug("Keeping the new context failed.", exc_info=True)
        where = (
            f"{kept} in the session's folder on the App Server's PC"
            if kept
            else "handoff.md in the session's folder on the agent's PC"
        )
        handoff.started(note, skills, read, where)
        log.info(
            "Fresh context %d (conversation %s): the agent carries on from its "
            "handoff note.",
            handoff.contexts,
            conversation,
        )
        _line(
            self._agent,
            "context",
            f"Fresh context: the agent started context {handoff.contexts} of "
            f"this session here, from its plan and its handoff note ({where})",
        )
        self._put(self._watcher, watch_mod.Wake(ALARM, handoff_mod.WAKE))

    def _timed(self, prompt: str) -> str:
        """*prompt* with the time line at its end, when it is on (`clock`)."""
        if self.time_line is None:
            return prompt
        return f"{prompt}\n\n{self.time_line.line(self._deadlines.times)}"

    def _where_you_are(self) -> str:
        """The block that ends a wake (`handoff.where_you_are`), when it says
        something the last one this context didn't: an unchanged block is
        still near the end of the context, and saying it again every wake
        would fill it. After a compaction it is said again. A failure costs
        the wake only that block."""
        seen = self.time_line.saw_step if self.time_line is not None else None
        try:
            said = handoff_mod.where_you_are(self._client, seen)
        except Exception:  # noqa: BLE001 - the wake goes on without it
            log.debug("Reading the wake's Where-you-are block failed.", exc_info=True)
            return ""
        if not said:
            self._where_said = None
            return ""
        if said == self._where_said and not getattr(self._agent, "compacted", False):
            return ""
        self._where_said = said
        return said

    def _handoff_facts(self) -> str:
        """What the harness reads as a context ends (`handoff.facts`); a
        failure costs the note only its facts."""
        try:
            return handoff_mod.facts(
                self._client,
                runs=self._handoff.runs.running if self._handoff else (),
                wake_up=self._alarm.set_for if self._alarm is not None else None,
                budget_usd=self._budget_usd,
                spent_usd=self._run_spent(),
            )
        except Exception:  # noqa: BLE001 - the note goes on without them
            log.warning("Reading the handoff facts failed.", exc_info=True)
            return ""

    async def _report(self, ended: bool = False) -> None:
        """The session as it stands, to the App Server; a refusal or a server
        that is gone costs nothing."""
        client = self._client
        if client is None:
            return
        body = {
            "session_id": getattr(self._agent, "session_id", None),
            "model": getattr(self._agent, "model", None),
            # Once: after that the goal is the agent's to report, when the
            # operator explicitly gives it a new one.
            "goal": None if self._goal_sent else self._goal,
            "budget_usd": self._budget_usd,
            "spent_usd": self._spent_usd,
            **self._usage_now(),
            "turns": self._turns,
            **({} if self._goal_sent else self._about),
        }
        if self._handoff is not None and self._handoff.contexts > 1:
            body["contexts"] = self._handoff.contexts
        skills = list(getattr(self._agent, "skills_read", None) or [])
        if skills != self._skills_sent:
            body["skills"] = skills
            self._skills_sent = skills
        if self._playbook is not None:
            state = self._playbook.reminders.state()
            if state != self._playbook_sent:
                body["playbook"] = state["playbook"] or {}
                body["hooks"] = self._playbook.hooks()
                self._playbook_sent = state
            current = self._playbook.reminders.playbook
            if current is not None and current.hash != self._about_sent:
                body["playbook_about"] = current.about()
                self._about_sent = current.hash
        servers = self._servers()
        if servers and servers != self._servers_sent:
            body["servers"] = servers
            self._servers_sent = servers
        if ended:
            body.update(ended=True, reason=self._end_reason)
        try:
            body = plain(decode(SessionReport, body, strict=True))
        except ValueError as error:
            # Never silent, and never the whole report: without it the App
            # Server holds no session and refuses the plan. Sent again with
            # only the fields that always read.
            log.error(
                "The session report did not read, sent without its extras: %s", error
            )
            body = {
                key: body[key]
                for key in ("session_id", "model", "budget_usd", "spent_usd", "ended")
                if body.get(key) is not None
            }
            try:
                body = plain(decode(SessionReport, body, strict=True))
            except ValueError:
                log.error("The session report did not read at all.", exc_info=True)
                return
        self._goal_sent = True

        def post():
            try:
                response = client.request(
                    "POST", "/app/agent/session", json=body, timeout=10.0
                )
                if response.status_code == 200:
                    return response.json().get("session")
                # A refused report leaves the App Server without the session
                # (the plan refuses no_session): said once for each answer.
                self._report_refused(
                    f"{response.status_code}: {getattr(response, 'text', '')[:200]}"
                )
            except Exception as error:
                self._report_refused(type(error).__name__)
                log.debug("Reporting the session failed.", exc_info=True)
            return None

        loop = asyncio.get_running_loop()
        if self._reporting is None or self._reporting[0] is not loop:
            self._reporting = (loop, asyncio.Lock())
        lock = self._reporting[1]

        async def send():
            # In order: a report made while a turn went on never lands after
            # the one made as it ended. Shielded, so a report that has started
            # holds the lock until its answer, even when its turn ends.
            async with lock:
                return await loop.run_in_executor(None, post)

        reported = await asyncio.shield(send())
        self._adopt_budget(reported)
        if isinstance(reported, dict) and self._keep_where is not None:
            self._keep_where(reported)
        if isinstance(reported, dict) and not ended:
            self._deadlines.set(reported.get("deadlines"))
        await self._send_transcript()

    def _servers(self) -> List[dict]:
        """The agent's MCP servers, each with what it is."""
        about = {
            SERVER: SERVER_ABOUT,
            **(getattr(self._agent, "server_about", None) or {}),
        }
        return [
            {
                **row,
                **(
                    {"about": about[row["name"]][:400]}
                    if about.get(row["name"])
                    else {}
                ),
            }
            for row in getattr(self._agent, "mcp_servers", None) or []
        ]

    def _count_spend(self, total_usd: float) -> None:
        """The CLI's running total after a turn: the session's spend."""
        if self._run_from_usd is None:
            # A resume whose earlier spend is unknown counts from here.
            self._run_from_usd = total_usd
        elif total_usd < self._run_from_usd:
            # The CLI's total did not carry the earlier runs on: it starts
            # from the spend carried into the current context.
            self._run_from_usd = self._carried_usd
        self._spent_usd = total_usd

    def _run_spent(self) -> Optional[float]:
        """What this run has spent, as the last turn ended."""
        if self._spent_usd is None:
            return None
        return self._spent_usd - (self._run_from_usd or 0.0)

    def _over_budget(self) -> bool:
        spent = self._run_spent()
        return (
            bool(self._budget_usd) and spent is not None and spent >= self._budget_usd
        )

    def _warn_budget(self) -> None:
        """`BUDGET_LOW` for the next turn, once the spend first reaches
        `BUDGET_WARNING` of the budget; again after a new budget takes it
        back under."""
        spent, budget = self._run_spent(), self._budget_usd
        if spent is None or not budget:
            return
        low = spent >= BUDGET_WARNING * budget
        if low and not self._budget_warned:
            self._budget_note = BUDGET_LOW.format(
                spent=spent, budget=budget, used=100 * spent / budget
            )
        elif not low:
            self._budget_note = None
        self._budget_warned = low

    def _adopt_budget(self, reported) -> None:
        """The budget the operator set at the App Server for this session
        (``budget_set_usd``), if it set one."""
        if not isinstance(reported, dict):
            return
        session_id = getattr(self._agent, "session_id", None)
        if reported.get("session_id") not in (None, session_id):
            return
        budget = reported.get("budget_set_usd")
        if isinstance(budget, (int, float)) and budget > 0:
            if budget != self._budget_usd:
                log.info(
                    "The operator set this run's budget to $%g (it was $%g).",
                    budget,
                    self._budget_usd or 0,
                )
                self._budget_usd = float(budget)
                try:
                    self._keep_budget(usd=self._budget_usd)
                except OSError:
                    log.warning("The new budget wasn't kept.", exc_info=True)

    def _report_refused(self, why: str) -> None:
        """A session report the App Server didn't take: a warning the first
        time for each kind of answer, then quiet (it reports every 30 s)."""
        said = self._refusals_said
        kind = why.split(":", 1)[0]
        if kind in said:
            return
        said.add(kind)
        log.warning("The App Server didn't take the session report (%s).", why)

    async def _reread_budget(self) -> None:
        """Ask the App Server for the session's budget, in case the operator
        set a new one; a server that can't say leaves it as it is."""
        client = self._client
        if client is None:
            return

        def get():
            try:
                response = client.request("GET", "/app/agent/session", timeout=10.0)
                if response.status_code == 200:
                    return response.json().get("session")
            except Exception:
                log.debug("Reading the session's budget failed.", exc_info=True)
            return None

        self._adopt_budget(await asyncio.get_running_loop().run_in_executor(None, get))

    def _usage_now(self) -> dict:
        """The run's tokens and the context's fill: as the last turn ended,
        or, while a turn goes on, with what it has used so far."""
        tokens, context = self._tokens, self._context
        calls = getattr(self._agent, "calls", None)
        if self._busy and calls is not None:
            tokens = usage.add(tokens or usage.zero(), calls.so_far())
            used = calls.reading()
            if used:
                # The window and where it compacts, as the CLI last said.
                context = {**(context or {}), "used": used}
        ceiling = self._ceiling
        if context and ceiling is not None:
            # Where the agent is told a fresh context is worth it, then due:
            # the page colours its context bar from them.
            marks = {"suggest_at": ceiling.suggest, "due_at": ceiling.ceiling}
            context = {**context, **{k: v for k, v in marks.items() if v}}
        return {"tokens": tokens, "context": context}

    async def _report_every(self) -> None:
        """While a turn goes on: the session, every `REPORT_EVERY_S` that its
        tokens or the context's fill changed."""
        while True:
            await asyncio.sleep(self._report_every_s)
            now = self._usage_now()
            seen = (now["tokens"], now["context"])
            if seen == self._live_sent or seen == (self._tokens, self._context):
                continue
            self._live_sent = seen
            await self._report()

    async def _report_read(self) -> None:
        """The operator's messages this turn carries are read: the web page
        stops showing them as waiting."""
        ids, client = self._wakes.read(), self._client
        if ids and client is not None:
            await asyncio.get_running_loop().run_in_executor(
                None, watch_mod.report_read, client, ids
            )

    async def _send_transcript(self) -> None:
        """The lines printed since the last send, to the App Server for the web
        page (``POST /app/agent/transcript``). Kept for the next send when it
        can't take them (no experiment open); the oldest go past
        `TRANSCRIPT_KEEP`. One send at a time, and a send that has started
        finishes even when the turn ends under it: the lines it took are not
        sent twice."""
        loop = asyncio.get_running_loop()
        if self._sending is None or self._sending[0] is not loop:
            self._sending = (loop, asyncio.Lock())
        lock = self._sending[1]

        async def send() -> None:
            async with lock:
                await self._send_transcript_now()

        await asyncio.shield(send())

    async def _send_transcript_now(self) -> None:
        # A send carries one picture at most: the rest go straight after.
        for _ in range(PICTURES_WAITING + 1):
            if not await self._send_some_transcript():
                return

    async def _send_some_transcript(self) -> bool:
        """One send of the waiting lines; whether it sent and more wait."""
        client, lines = self._client, getattr(self._agent, "transcript", None)
        session_id = getattr(self._agent, "session_id", None)
        if client is None or not lines or not session_id:
            return False
        now = time.monotonic()
        batch = _one_picture(lines[:TRANSCRIPT_BATCH])
        entries = [
            {**{k: v for k, v in line.items() if k != "at"}, "age_s": now - line["at"]}
            for line in batch
        ]

        def send(some) -> int:
            response = client.request(
                "POST",
                "/app/agent/transcript",
                json={"session_id": session_id, "entries": some},
                timeout=10.0,
            )
            return getattr(response, "status_code", 200)

        def post():
            try:
                status = send(entries)
                if status < 400:
                    return True
                if status != 422:
                    if status in (409, 429) or status >= 500:
                        # It may take them later: kept for the next send.
                        log.debug(
                            "The App Server can't take the transcript yet (%d).", status
                        )
                        return False
                    log.warning(
                        "The App Server refused the transcript (%d): %d line(s) dropped.",
                        status,
                        len(entries),
                    )
                    return True
                if len(entries) == 1:
                    log.warning(
                        "The App Server refused a transcript line: %s %.80r",
                        entries[0].get("kind"),
                        entries[0].get("text"),
                    )
                    return True
                # The server refuses a whole send for one line it can't take:
                # the rest go one at a time, so a step's end isn't lost with it
                # and the page doesn't show the step running for ever.
                for entry in entries:
                    if send([entry]) == 422:
                        log.warning(
                            "The App Server refused a transcript line: %s %.80r",
                            entry.get("kind"),
                            entry.get("text"),
                        )
                return True
            except Exception:
                log.debug("Sending the transcript failed.", exc_info=True)
                return False

        sent = await asyncio.get_running_loop().run_in_executor(None, post)
        if sent:
            del lines[: len(batch)]
        if len(lines) > TRANSCRIPT_KEEP:
            log.warning(
                "The App Server hasn't taken the transcript: %d older line(s) dropped.",
                len(lines) - TRANSCRIPT_KEEP,
            )
            del lines[:-TRANSCRIPT_KEEP]
        return sent and bool(lines)

    async def _send_transcript_every(self) -> None:
        """While a turn runs: the transcript `TRANSCRIPT_SOON_S` after a line
        is printed, and every `TRANSCRIPT_EVERY_S` for what the server could not
        take, so the web page shows a step while it runs."""
        printed = asyncio.Event()
        agent = self._agent
        listens = hasattr(agent, "on_line")
        if listens:
            agent.on_line = printed.set
        try:
            while True:
                try:
                    await asyncio.wait_for(printed.wait(), TRANSCRIPT_EVERY_S)
                    await asyncio.sleep(TRANSCRIPT_SOON_S)
                except asyncio.TimeoutError:
                    pass
                printed.clear()
                await self._send_transcript()
        finally:
            if listens:
                agent.on_line = None

    async def _interrupt_on_stop(self) -> None:
        await self._stopping.wait()
        log.info("Stopping: interrupting the agent's turn.")
        try:
            await self._agent.interrupt()
        except Exception:
            # The CLI may have had the Ctrl-C too, and be gone.
            log.debug("Interrupting the turn failed.", exc_info=True)

    async def _interrupt_on_urgent(self) -> None:
        await self._urgent.wait()
        if self._stopping.is_set():
            return
        if getattr(self._agent, "cli_state", None) == "idle":
            # Nothing to cut short: an interrupt into an idle CLI gets no
            # answer, and the line goes in as the next turn's prompt.
            log.info("An urgent line while the agent is idle: it is the next turn.")
            return
        log.info("An urgent line: interrupting the agent's turn.")
        self._cut_short = True
        try:
            await self._agent.interrupt()
        except Exception:
            log.debug("Interrupting the turn failed.", exc_info=True)

    async def _pause(self, seconds: float) -> bool:
        """Wait, unless the run is stopped; False when it was."""
        try:
            await asyncio.wait_for(self._stopping.wait(), timeout=max(seconds, 0))
        except asyncio.TimeoutError:
            return True
        return False

    async def _get(self):
        """The current watch's next item, or None once the run is stopped."""
        while not self._stopping.is_set():
            get = asyncio.ensure_future(self._items.get())
            stop = asyncio.ensure_future(self._stopping.wait())
            done, _ = await asyncio.wait(
                {get, stop}, return_when=asyncio.FIRST_COMPLETED
            )
            stop.cancel()
            if get not in done:
                get.cancel()
                return None
            watcher, item = get.result()
            if watcher is self._watcher:
                return item
        return None

    def _keep_given_cursor(self) -> None:
        """Store the newest event id whose lines a finished turn carried."""
        given = self._cursor_given
        if self._keep_cursor is None or given is None or given == self._cursor_kept:
            return
        if self._wake_on.held:
            # Lines before it wait for a digest: a resume must give them
            # again, so it keeps the newest cursor before the first was held.
            given = self._cursor_unheld
            if given is None or given == self._cursor_kept:
                return
        try:
            self._keep_cursor(given)
        except Exception:
            log.debug("Keeping the event cursor failed.", exc_info=True)
            return
        self._cursor_kept = given

    def _drain(self) -> list:
        items = []
        while not self._items.empty():
            watcher, item = self._items.get_nowait()
            if watcher is self._watcher:
                items.append(item)
        return items

    async def _next_prompt(self) -> Optional[str]:
        """The next turn: every line that arrived since the last one, held
        while the agent is Off. None when the run is over. Meanwhile the CLI
        is read: a background run's lines go on the transcript, and its
        answer may start a turn of the CLI's own."""
        between = getattr(self._agent, "between_turns", None)
        if between is None:
            return await self._wait_for_prompt()
        reader = asyncio.ensure_future(between())
        sender = asyncio.ensure_future(self._send_transcript_every())
        try:
            return await self._wait_for_prompt()
        finally:
            reader.cancel()
            sender.cancel()
            await asyncio.gather(reader, sender, return_exceptions=True)
            await self._send_transcript()

    async def _wait_for_prompt(self) -> Optional[str]:
        while True:
            item = await self._get()
            self._after_turn = False
            if item is None or not await self._until_cli_idle():
                return None
            # Everything waiting is taken now: an urgent line after this
            # cuts the next turn short.
            self._urgent.clear()
            batch = [item] + self._drain()
            if self._questions is not None:
                self._questions.given()
            ended = any(isinstance(line, _WatchEnded) for line in batch)
            if not ended and _last_line(batch):
                # Its end comes right after: one turn, not two.
                item = await self._get()
                if item is None:
                    return None
                batch.append(item)
                ended = isinstance(item, _WatchEnded)
            lines = [line for line in batch if isinstance(line, str)]
            held_before, before = bool(self._wake_on.held), self._cursor_given
            for item in batch:
                if isinstance(item, _Cursor):
                    self._cursor_given = item.event_id
            prompt = self._wakes.add(lines)
            if not self._wake_on.held:
                self._cursor_unheld = None
            elif not held_before:
                # This batch's lines are the first held: a resume starts
                # no later than before them.
                self._cursor_unheld = before
            if ended:
                prompt = await self._rewatch(prompt)
                if prompt is None:
                    return None
            if prompt is not None:
                if self._cut_short:
                    self._cut_short = False
                    prompt = f"{INTERRUPTED}\n\n{prompt}"
                if self._budget_note:
                    prompt, self._budget_note = (
                        f"{prompt}\n\n{self._budget_note}",
                        None,
                    )
                if self._runs_told:
                    told, self._runs_told = self._runs_told, []
                    prompt = "\n".join([prompt, *told])
                said = self._ceiling_line(lines)
                if said:
                    prompt = f"{prompt}\n\n{said}"
                if self._handoff is not None:
                    prompt = self._handoff.into(prompt)
                # Last, where the agent attends most: where it is in its plan.
                said = await asyncio.get_running_loop().run_in_executor(
                    None, self._where_you_are
                )
                if said:
                    prompt = f"{prompt}\n\n{said}"
                return self._timed(prompt)

    async def _rewatch(self, prompt: Optional[str]) -> Optional[str]:
        """The watch gave up: wait for the app to come back and watch again,
        or end the run. The turn says what the agent missed."""
        self._watcher.stop()
        self._end_reason = "the app could not be watched"
        log.warning("The watcher stopped: the app can't be watched.")
        started = time.monotonic()
        if not await self._watch():
            return None
        self._end_reason = "stopped at fibsem-agent"
        # A restarted app starts its own session, at Watch. The messages in
        # *prompt* are still to be read.
        unread = self._wakes.read()
        self._wakes = self._new_wakes()
        self._wakes.unread = unread
        back = (
            f"The app could not be watched for {time.monotonic() - started:.0f} s "
            "and the harness is watching it again: events in between were not "
            "seen. " + self._words.reread_level
        )
        return f"{prompt}\n\n{back}" if prompt else back

    async def _wait_for_server(self, deadline: float):
        """The watch's client once the App Server answers; None when it has
        not by ``deadline`` or the run was stopped."""
        delay = self._retry_s or watch_mod.RETRY_DELAY_S
        said = False
        while not self._stopping.is_set():
            client = self._connect()
            if client is not None:
                try:
                    answers = await asyncio.get_running_loop().run_in_executor(
                        None, _reachable, client
                    )
                except ApiMismatch as mismatch:
                    # Waiting can't help: the two installs differ.
                    _close(client)
                    log.error("%s fibsem-agent stops.", mismatch)
                    self._end_reason = "the App Server is another version"
                    self._resumable = False
                    self._code = 1
                    return None
                if answers:
                    if said:
                        log.info("The App Server answers.")
                    return client
                _close(client)
            remaining = deadline - time.monotonic()
            check = (
                unreachable_why(self._url)
                if self._url
                else "Start the App Server (Tools -> App Server in the app)."
            )
            if remaining <= 0:
                log.error(
                    "No App Server answered within %.0f s; fibsem-agent stops. %s",
                    self._server_wait_s,
                    check,
                )
                self._code = 1
                return None
            if not said:
                log.warning(
                    "Waiting up to %.0f s for the App Server. %s", remaining, check
                )
                said = True
            if not await self._pause(min(delay, remaining)):
                return None
            delay = min(delay * 2, RETRY_MAX_S)
        return None
