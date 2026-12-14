"""`SdkAgent`: the one place that talks to the Claude Agent SDK."""

import asyncio
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fibsem.ai.agent import (
    aside,
    mirror,
    usage,
)
from fibsem.ai.agent import background as background_mod
from fibsem.ai.agent.harness.prompts import context_parts
from fibsem.ai.agent.harness.settings import (
    CONTEXT_WAIT_S,
    IDLE_GRACE_S,
    STEP_ENDED,
    TRANSCRIPT_TEXT,
    TURN_QUIET_S,
    log,
)
from fibsem.ai.agent.harness.show import _origin, _short, _show
from fibsem.ai.agent.harness.watcher import TurnEnd

# A turn's end when the CLI went idle without answering its prompt, or sent
# nothing for `TURN_QUIET_S`: the run carries on, waiting for the next wake.
IDLE_UNANSWERED = "idle_unanswered"
QUIET_TOO_LONG = "quiet_too_long"

# What the CLI says while a turn goes on (``session_state_changed``).
BUSY_STATES = ("running", "requires_action")


class SdkAgent:
    """The agent: one ``ClaudeSDKClient`` session, its messages logged."""

    def __init__(
        self,
        options,
        usage_path: Optional[Path] = None,
        session_id: Optional[str] = None,
        client_factory: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self._options = options
        self._client = None
        # Makes the ClaudeSDKClient for *options*; the SDK's own when None.
        self._client_factory = client_factory
        # Each model call's tokens, a line each in the session's usage file.
        self.calls = usage.Calls(usage_path)
        self._cost_usd: Optional[float] = None
        # The CLI conversation now: the session's id until a fresh context
        # (`new_context`) starts another.
        self.conversation_id: Optional[str] = options.resume or options.session_id
        # The fibsem session's id, which a fresh context keeps.
        self.session_id: Optional[str] = session_id or self.conversation_id
        self.model: Optional[str] = options.model
        self.introduced = False
        # The context was compacted: the next turn asks for the plan again.
        self.compacted = False
        # The skills it has read, in order: the session reports them.
        self.skills_read: List[str] = []
        # The lines printed, until the harness sends them (`Harness._send_transcript`).
        self.transcript: List[dict] = []
        self._seq = 0
        # A tool call's line and when it was made, by the call's id: its
        # result says it is done, or that it failed.
        self._steps: dict = {}
        # While the CLI compacts the context: its line and when it began.
        self._compacting: Optional[tuple] = None
        # Called after each line is kept (`Harness._send_transcript_every`).
        self.on_line: Optional[Callable[[], None]] = None
        self.cwd = Path(options.cwd) if options.cwd else None
        # Its MCP servers as the CLI last said (`_servers_now`), and what
        # each lab's server is (`extra_mcp.Server.about`): the session
        # reports them for the Agent page.
        self.mcp_servers: List[dict] = []
        self.server_about: Dict[str, str] = {}
        # The session's subagent runs (`background.Runs`), when some may run
        # in the background.
        self.background: Optional[background_mod.Runs] = None
        # The CLI's messages as they come, read between turns too: a
        # background run prints, and answers, while the harness waits.
        self._inbox: Optional[asyncio.Queue] = None
        self._reader: Optional[asyncio.Future] = None
        # Told when a turn the CLI started itself ends (a background run's
        # answer), with its `TurnEnd`.
        self.on_own_turn: Optional[Callable[[TurnEnd], None]] = None
        # What the CLI last said it is doing: "running" a turn, "idle" owing
        # none, or "requires_action"; None until it says (an older CLI never
        # does).
        self.cli_state: Optional[str] = None
        self._states_said = False
        self._states_missing_told = False
        # When the CLI last sent anything (monotonic), for the watchdog.
        self.last_heard: Optional[float] = None

    def line(self, kind: str, text: str, **extra) -> int:
        """Keep a printed line for the transcript; its number."""
        self._seq += 1
        if len(text) > TRANSCRIPT_TEXT:
            text = text[: TRANSCRIPT_TEXT - 1] + "…"
        self.transcript.append(
            {
                "seq": self._seq,
                "kind": kind,
                "text": text,
                "at": time.monotonic(),
                **extra,
            }
        )
        if self.on_line is not None:
            self.on_line()
        return self._seq

    def end_open_steps(self, why: str) -> None:
        """Say each step still open has ended unanswered (*why*): the run is
        over, so the web page shows it stopped, not running for ever."""
        steps, self._steps = self._steps, {}
        now = time.monotonic()
        for seq, began, _name, run in steps.values():
            extra = {"run": run} if run is not None else {}
            self.line("failed", why, step=seq, took_s=round(now - began, 1), **extra)

    async def start(self) -> None:
        self._client = await self._connect(self._options)

    async def _connect(self, options):
        if self._client_factory is not None:
            client = self._client_factory(options)
        else:
            from claude_agent_sdk import ClaudeSDKClient

            client = ClaudeSDKClient(options)
        await client.connect()
        return client

    async def new_context(self) -> str:
        """A new CLI conversation under the same session, between turns: the
        new client is connected before the old one goes, so a side question
        always has one, and a new one that can't start leaves the old one.
        Its id."""
        conversation = str(uuid.uuid4())
        options = replace(
            self._options,
            resume=None,
            continue_conversation=False,
            session_id=conversation,
        )
        store = options.session_store
        mirrored = isinstance(store, mirror.TranscriptMirror)
        if mirrored:
            # Its lines go on in transcript.jsonl, after the earlier context's.
            before, store.session_id = store.session_id, conversation
        try:
            client = await self._connect(options)
        except BaseException:
            if mirrored:
                store.session_id = before
            raise
        old, self._client, self._options = self._client, client, options
        self._stop_reading()
        self.conversation_id = conversation
        self.introduced = False
        self.compacted = False
        self.skills_read = []
        # The old conversation's steps never answer now.
        self.end_open_steps(STEP_ENDED)
        self._compacting = None
        self._cost_usd = None
        self.cli_state = None
        self.calls.new_context()
        if old is not None:
            try:
                await old.disconnect()
            except Exception:  # noqa: BLE001 - the old CLI is done with
                log.debug("Closing the earlier context failed.", exc_info=True)
        return conversation

    def _messages(self) -> asyncio.Queue:
        """The queue the CLI's messages come in on, read from its stream from
        the first turn on (`_read`)."""
        if self._inbox is None:
            self._inbox = asyncio.Queue()
            self._reader = asyncio.ensure_future(self._read(self._client, self._inbox))
        return self._inbox

    @staticmethod
    async def _read(client, inbox: asyncio.Queue) -> None:
        """Every message *client* gives, onto *inbox*; then None, or the error
        that ended the stream."""
        receive = getattr(client, "receive_messages", None) or client.receive_response
        ended: Any = None
        try:
            async for message in receive():
                inbox.put_nowait(message)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - the turn reading raises it
            ended = error
        inbox.put_nowait(ended)

    def _stop_reading(self) -> None:
        if self._reader is not None:
            self._reader.cancel()
        self._reader, self._inbox = None, None

    async def _next(self):
        """The CLI's next message; None once its stream has ended."""
        message = await self._messages().get()
        self.last_heard = time.monotonic()
        if message is None or isinstance(message, Exception):
            # Read again from the start next time: a CLI that is gone says so.
            self._stop_reading()
        if isinstance(message, Exception):
            raise message
        return message

    def _take(self, message) -> Optional[str]:
        """One message of the CLI's, shown and counted; its error, if an
        assistant message said one."""
        from claude_agent_sdk import AssistantMessage, ToolUseBlock

        self._note_state(message)
        _show(message, self)
        if not isinstance(message, AssistantMessage):
            return None
        self.calls.seen(
            message.message_id,
            message.model,
            message.usage,
            [
                _short(block.name)
                for block in message.content
                if isinstance(block, ToolUseBlock)
            ],
            message.parent_tool_use_id,
        )
        return message.error

    def _note_state(self, message) -> Optional[str]:
        """The state a ``session_state_changed`` message says, kept; None for
        any other message."""
        state = _state_of(message)
        if state is None:
            return None
        if not self._states_said:
            self._states_said = True
            log.info(
                "The CLI says when it is idle: a turn it never answers ends once it is."
            )
        self.cli_state = state
        return state

    def _wait_s(self) -> float:
        """How long a turn waits for the CLI's next message: not long once
        the CLI says it is idle."""
        return IDLE_GRACE_S if self.cli_state == "idle" else TURN_QUIET_S

    @property
    def busy(self) -> bool:
        """Whether the CLI says it is in a turn, the harness's or its own: a
        prompt sent now would be merged into it. False while it says nothing
        (an older CLI)."""
        return self.cli_state in BUSY_STATES

    async def _own_turn_ended(
        self, result, error: Optional[str] = None, measured: bool = True
    ) -> None:
        """A turn the CLI started itself ended: the harness is told as after
        any turn. *measured*: its tokens and the context's size are its own,
        not shared with a turn of the harness's still going on."""
        log.info("The agent's own turn ended (%s): %s", _origin(result), result.subtype)
        if result.total_cost_usd is not None:
            self._cost_usd = result.total_cost_usd
        end = TurnEnd(result.subtype, result.total_cost_usd, result.session_id)
        end.error, end.stop_reason = error, result.stop_reason
        if measured:
            end.context = await self._context()
            end.tokens = self.calls.end_turn()
        if self.on_own_turn is not None:
            self.on_own_turn(end)

    async def between_turns(self) -> None:
        """Read the CLI while no turn of the harness's runs, until cancelled:
        a background run's lines and the turn its answer starts."""
        from claude_agent_sdk import ResultMessage

        error = None
        while True:
            message = await self._next()
            if message is None:
                return
            error = self._take(message) or error
            if isinstance(message, ResultMessage):
                await self._own_turn_ended(message, error)
                error = None

    async def turn(self, prompt: str) -> TurnEnd:
        from claude_agent_sdk import AssistantMessage, ResultMessage

        self._messages()
        await self._client.query(prompt)
        end, error, result = TurnEnd(subtype="no_result"), None, None
        # The end of a turn the CLI started itself, while ours waits: ours
        # too when the CLI merged our prompt into it, which only its going
        # idle straight after says. Another turn starting says it wasn't.
        held = None
        while True:
            try:
                message = await asyncio.wait_for(self._next(), self._wait_s())
            except asyncio.TimeoutError:
                if self.cli_state != "idle" and self._steps:
                    # A call still runs: its own limit ends it, with a
                    # message (`CALL_LIMIT_MIN`).
                    continue
                if held is not None and not self._states_said:
                    # A CLI that doesn't say its state: the turn it ended
                    # last most likely took our prompt in.
                    result, held = held, None
                    end = self._merged(result)
                    break
                end = self._unanswered()
                break
            if message is None:
                break
            state = self._note_state(message)
            if held is not None:
                if state == "idle":
                    result, held = held, None
                    end = self._merged(result)
                    break
                if state == "running" or isinstance(
                    message, (AssistantMessage, ResultMessage)
                ):
                    # The CLI's own turn was its own: ours runs after it.
                    await self._own_turn_ended(held, measured=False)
                    held = None
            if state is not None:
                continue
            error = self._take(message) or error
            if isinstance(message, ResultMessage):
                if _origin(message) is not None:
                    # A turn the CLI started itself, before this one or with
                    # this one's prompt in it.
                    held, error = message, None
                    continue
                result = message
                end = TurnEnd(
                    message.subtype, message.total_cost_usd, message.session_id
                )
                end.stop_reason = message.stop_reason
                break
        if held is not None:
            await self._own_turn_ended(held, measured=False)
        if not self._states_said and not self._states_missing_told:
            self._states_missing_told = True
            log.warning(
                "The CLI doesn't say when it is idle (an older version?): a "
                "turn it never answers ends only after %.0f min with nothing.",
                TURN_QUIET_S / 60,
            )
        end.error = error
        # The context first: while the CLI is asked, the turn's tokens are
        # still its own, for a report made meanwhile (`Harness._usage_now`).
        end.context = await self._context()
        end.tokens = self.calls.end_turn()
        if result is not None:
            log.info("%s", self._turn_line(result, end))
            if result.duration_ms:
                # How long the turn took and the model's share, for the
                # session's time use (`fibsem.server.agent.time_use`).
                self.line(
                    "turn",
                    "",
                    took_s=round(result.duration_ms / 1000, 1),
                    model_s=round((result.duration_api_ms or 0) / 1000, 1),
                )
            if result.total_cost_usd is not None:
                self._cost_usd = result.total_cost_usd
        return end

    def _merged(self, result) -> TurnEnd:
        """The CLI took the turn's prompt into a turn of its own: that turn's
        result answers it."""
        log.info(
            "The CLI took the prompt into its own turn (%s); its end is this turn's.",
            _origin(result),
        )
        end = TurnEnd(result.subtype, result.total_cost_usd, result.session_id)
        end.stop_reason = result.stop_reason
        return end

    def _unanswered(self) -> TurnEnd:
        """No result will come for the turn: the CLI is idle, or has sent
        nothing for `TURN_QUIET_S`."""
        if self.cli_state == "idle":
            log.warning(
                "The CLI is idle and never answered the turn; it ends, and "
                "the next wake starts a new one."
            )
            return TurnEnd(subtype=IDLE_UNANSWERED)
        log.warning(
            "The CLI sent nothing for %.0f min (%s); the turn ends, and the "
            "next wake starts a new one.",
            TURN_QUIET_S / 60,
            self.cli_state or "no state said",
        )
        return TurnEnd(subtype=QUIET_TOO_LONG)

    async def _context(self) -> Optional[Dict[str, int]]:
        """How full the context is, from the CLI; the last call's size, if
        the CLI can't say."""
        used = self.calls.reading()
        context = {"used": used} if used else None
        try:
            reply = await asyncio.wait_for(
                self._client.get_context_usage(), CONTEXT_WAIT_S
            )
        except Exception:  # noqa: BLE001 - the figure is a nicety
            log.debug("The context's size couldn't be read.", exc_info=True)
            return context
        found = {
            "used": reply.get("totalTokens"),
            "window": reply.get("rawMaxTokens") or reply.get("maxTokens"),
            "compact_at": reply.get("autoCompactThreshold"),
        }
        found = {key: int(value) for key, value in found.items() if value}
        if "used" not in found:
            return context
        parts = context_parts(reply.get("categories"))
        return {**found, "parts": parts} if parts else found

    def _turn_line(self, result, end: TurnEnd) -> str:
        """ "Turn ended: success, 12 steps, $0.41 ($12.30 so far). ..." """
        line = f"Turn ended: {result.subtype}, {result.num_turns} steps"
        cost = result.total_cost_usd
        if cost is not None and self._cost_usd is not None:
            line += f", ${cost - self._cost_usd:.4f} (${cost:.4f} so far)"
        elif cost is not None:
            line += f", ${cost:.4f} so far"
        counts = end.tokens or usage.zero()
        line += (
            f". Tokens: {usage.short(counts['input'])} in, "
            f"{usage.short(counts['cache_read'])} cached, "
            f"{usage.short(counts['cache_write'])} written, "
            f"{usage.short(counts['output'])} out"
        )
        if result.duration_ms:
            line += (
                f". {result.duration_ms / 1000:.0f} s, "
                f"{result.duration_api_ms / 1000:.0f} s of it the model"
            )
        context = usage.context_text(end.context)
        return f"{line}. {context}." if context else f"{line}."

    async def interrupt(self) -> None:
        if self._client is not None:
            await self._client.interrupt()

    async def side_question(
        self, question: str, history: List[dict], timeout_s: float
    ) -> Optional[str]:
        """The CLI's answer to a side question on this session, mid-turn or
        not: no tools, and nothing added to the conversation (`aside.ask`)."""
        if self._client is None:
            raise aside.Unavailable("the session hasn't started")
        return await aside.ask(self._client, question, history, timeout_s)

    async def close(self) -> None:
        self._stop_reading()
        if self._client is not None:
            await self._client.disconnect()
            self._client = None
        if self.session_id:
            log.info(
                "Session %s: --resume %s carries it on.",
                self.session_id,
                self.session_id,
            )


def _state_of(message) -> Optional[str]:
    """The state a CLI's ``session_state_changed`` message says; None for any
    other message."""
    if getattr(message, "subtype", None) != "session_state_changed":
        return None
    data = getattr(message, "data", None) or {}
    state = data.get("state")
    return state if isinstance(state, str) else None
