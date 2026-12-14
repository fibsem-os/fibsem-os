"""Subagents in the background: which may run there, what they may do, the
operator's messages to a running one, and the CLI's messages between turns."""

import asyncio
import shutil
import time
from pathlib import Path

import pytest

from fibsem.ai.agent import background
from fibsem.ai.agent import harness as harness_mod
from fibsem.ai.agent import watch as watch_mod

AGENTS = Path(__file__).resolve().parents[2] / ".claude" / "agents"
READERS = (
    "autolamella-verifier",
    "autolamella-investigator",
    "autolamella-auditor",
    "autolamella-site-finder",
    "autolamella-correlator",
)


@pytest.fixture
def runs(tmp_path):
    shutil.copytree(AGENTS, tmp_path / ".claude" / "agents")
    return background.Runs(tmp_path)


def _call(hook, tool, arguments, call_id="toolu_1", agent_id=None, agent_type=None):
    given = {"tool_name": tool, "tool_input": arguments}
    if agent_id:
        given["agent_id"] = agent_id
    if agent_type:
        given["agent_type"] = agent_type
    return asyncio.run(hook(given, call_id, None))


def _refused(answer) -> bool:
    out = answer.get("hookSpecificOutput") or {}
    return out.get("permissionDecision") == "deny"


@pytest.mark.parametrize("name", READERS)
def test_the_subagents_that_only_read_may_run_in_the_background(runs, name):
    assert runs.may_run_in_background(name)


def test_the_worker_and_a_subagent_with_no_tools_line_may_not(runs, tmp_path):
    assert not runs.may_run_in_background("fibsem-worker")
    (tmp_path / ".claude" / "agents" / "any.md").write_text(
        "---\nname: any\ndescription: every tool\n---\n\nDo it.\n"
    )
    assert not runs.may_run_in_background("any")
    assert not runs.may_run_in_background("not-there")


def test_a_background_call_is_refused_for_an_acting_subagent_a_third_or_a_nested_one(
    runs,
):
    hook = background.agent_hook(runs)
    worker = {"subagent_type": "fibsem-worker", "run_in_background": True}
    assert _refused(_call(hook, "Agent", worker))
    # Blocking, it goes as before.
    assert _call(hook, "Agent", {"subagent_type": "fibsem-worker"}, "w1") == {}
    finder = {"subagent_type": "autolamella-site-finder", "run_in_background": True}
    assert _call(hook, "Agent", finder, "b1") == {}
    assert _call(hook, "Agent", finder, "b2") == {}
    third = _call(hook, "Agent", finder, "b3")
    assert _refused(third) and "2 subagents" in str(third)
    # One answered: room again.
    runs.ended("b1")
    assert _call(hook, "Agent", finder, "b4") == {}
    # A subagent's own call runs in its turn.
    verifier = {"subagent_type": "autolamella-verifier", "run_in_background": True}
    assert _refused(_call(hook, "Agent", verifier, "n1", agent_id="worker-task"))
    # Code mode's shell never runs in the background.
    assert _refused(_call(hook, "Bash", {"command": "ls", "run_in_background": True}))
    assert _call(hook, "Bash", {"command": "ls"}) == {}


def test_a_background_run_only_reads(runs):
    runs.called("b1", "autolamella-site-finder", True)
    runs.started("b1", "task-b")
    runs.called("w1", "fibsem-worker", False)
    runs.started("w1", "task-w")
    hook = background.lease_hook(runs)
    move = "mcp__fibsem__stage_move_absolute"
    assert _refused(_call(hook, move, {}, agent_id="task-b"))
    assert _call(hook, "mcp__fibsem__grid_get_markers", {}, agent_id="task-b") == {}
    # Code mode's shell has no network: the fibsem tools are the only way.
    assert _call(hook, "Bash", {"command": "ls"}, agent_id="task-b") == {}
    assert _refused(_call(hook, "mcp__lab-notebook__write", {}, agent_id="task-b"))
    # The blocking worker and the lead keep the microscope.
    assert _call(hook, move, {}, agent_id="task-w") == {}
    assert _call(hook, move, {}) == {}


def test_the_lease_refuses_a_call_it_cant_place(runs):
    hook = background.lease_hook(runs)
    move = "mcp__fibsem__stage_move_absolute"
    # A run whose task id never came: a subagent that only looks is refused
    # by its name, a worker isn't.
    runs.called("b1", "autolamella-verifier", True)
    assert _refused(
        _call(hook, move, {}, agent_id="task-x", agent_type="autolamella-verifier")
    )
    assert _call(hook, move, {}, agent_id="task-y", agent_type="fibsem-worker") == {}
    # Without a name, any background run still unplaced refuses it.
    assert _refused(_call(hook, move, {}, agent_id="task-x"))
    runs.started("b1", "task-b")
    assert _call(hook, move, {}, agent_id="task-y") == {}
    # Reading is never refused.
    assert _call(hook, "mcp__fibsem__item_get", {}, agent_id="task-x") == {}


def test_the_operators_message_goes_to_its_run_after_its_next_call(runs):
    read, missed = [], []
    runs.on_delivered = lambda run, i, text: read.append((run.subagent, i, text))
    runs.on_unread = lambda run, i, text: missed.append((run.subagent, i, text))
    runs.called("b1", "autolamella-site-finder", True)
    runs.started("b1", "task-b")
    assert not runs.write("nope", "m0", "lost")
    assert runs.write("b1", "m1", "look at square C too")
    hook = background.deliver_hook(runs)
    # Another run's call, or the lead's, doesn't take it.
    assert _call(hook, "Read", {}, agent_id="task-other") == {}
    assert _call(hook, "Read", {}) == {}
    said = _call(hook, "mcp__fibsem__grid_get", {}, agent_id="task-b")
    context = said["hookSpecificOutput"]["additionalContext"]
    assert "look at square C too" in context and "id=m1" in context
    assert read == [("autolamella-site-finder", "m1", "look at square C too")]
    # Taken once.
    assert _call(hook, "Read", {}, agent_id="task-b") == {}
    # One it never reads goes to the lead as it ends.
    runs.write("b1", "m2", "and D")
    runs.ended("b1")
    assert missed == [("autolamella-site-finder", "m2", "and D")]


def test_the_harness_says_its_note_at_the_next_foreground_call(runs):
    runs.called("b1", "autolamella-site-finder", True)
    runs.started("b1", "task-b")
    runs.called("w1", "fibsem-worker", False)
    runs.started("w1", "task-w")
    hook = background.deliver_hook(runs)
    runs.tell_foreground("QUESTION WAITING: x")
    # A background run's call doesn't take it.
    assert _call(hook, "Read", {}, agent_id="task-b") == {}
    # The lead's or a foreground worker's does, once.
    said = _call(hook, "mcp__fibsem__grid_get", {}, agent_id="task-w")
    assert said["hookSpecificOutput"]["additionalContext"] == "QUESTION WAITING: x"
    assert _call(hook, "Read", {}) == {}
    runs.tell_foreground("QUESTION WAITING: y")
    said = _call(hook, "Read", {})
    assert "QUESTION WAITING: y" in said["hookSpecificOutput"]["additionalContext"]


def test_the_message_line_to_a_run_carries_it():
    line = watch_mod._message_line({"id": "ab12", "text": "hurry", "run": "toolu_9"})
    assert line.kind == watch_mod.MESSAGE
    assert line.facts == {"run": "toolu_9", "said": "hurry"}
    assert line.message_ids == ("ab12",)
    assert "ended before it read it" in line


# --- the CLI's messages, read between turns ----------------------------------


class _Cli:
    """The SDK's client stood in: what each query answers, and messages the
    test puts on its stream while no turn runs."""

    def __init__(self):
        self.stream: asyncio.Queue = asyncio.Queue()
        self.turns = []

    async def query(self, prompt):
        for message in self.turns.pop(0):
            self.stream.put_nowait(message)

    async def receive_messages(self):
        while True:
            yield await self.stream.get()

    async def get_context_usage(self):
        raise RuntimeError("not said")


def _result(cost, origin=None):
    from claude_agent_sdk import ResultMessage

    return ResultMessage(
        subtype="success",
        duration_ms=1000,
        duration_api_ms=800,
        is_error=False,
        num_turns=1,
        session_id="s",
        total_cost_usd=cost,
        origin=origin,
    )


def _agent(runs):
    agent = harness_mod.SdkAgent(harness_mod.build_options(harness_mod.find_checkout()))
    agent.background = runs
    agent._client = cli = _Cli()
    return agent, cli


def test_a_background_run_stays_open_until_its_answer_and_its_turn_counts(runs):
    pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk import (
        AssistantMessage,
        SystemMessage,
        TextBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )

    agent, cli = _agent(runs)
    own = []
    agent.on_own_turn = own.append
    call = ToolUseBlock(
        "b1",
        "Agent",
        {
            "subagent_type": "autolamella-site-finder",
            "description": "find sites",
            "prompt": "Grid 1's overviews.",
            "run_in_background": True,
        },
    )
    runs.called("b1", "autolamella-site-finder", True)
    started = ToolResultBlock("b1", "Async agent launched successfully. agentId: t1")
    cli.turns.append(
        [
            AssistantMessage([call], "opus"),
            SystemMessage("task_started", {"task_id": "t1", "tool_use_id": "b1"}),
            UserMessage([started]),
            AssistantMessage([TextBlock("Screening grid 2 meanwhile.")], "opus"),
            _result(1.0),
        ]
    )

    async def main():
        end = await agent.turn("go")
        kinds = [line["kind"] for line in agent.transcript]
        # The run's lines and its answer come while no turn of ours runs.
        reader = asyncio.ensure_future(agent.between_turns())
        cli.stream.put_nowait(
            AssistantMessage([TextBlock("Square 4 looks good.")], "opus", "b1")
        )
        cli.stream.put_nowait(
            SystemMessage(
                "task_notification",
                {
                    "task_id": "t1",
                    "tool_use_id": "b1",
                    "status": "completed",
                    "summary": "Sites 4 and 9.",
                },
            )
        )
        cli.stream.put_nowait(AssistantMessage([TextBlock("Read the sites.")], "opus"))
        cli.stream.put_nowait(_result(1.5, {"kind": "task-notification"}))
        for _ in range(50):
            if own:
                break
            await asyncio.sleep(0.01)
        reader.cancel()
        return end, kinds

    end, kinds = asyncio.run(main())
    assert end.cost_usd == 1.0
    # The call's step was not answered by its start.
    assert kinds.count("done") == 0
    step = next(line for line in agent.transcript if line["kind"] == "step")
    assert step["background"] is True and step["call"] == "b1"
    said = [line for line in agent.transcript if line.get("run") == step["seq"]]
    assert [line["text"] for line in said] == ["Square 4 looks good."]
    (done,) = [line for line in agent.transcript if line["kind"] == "done"]
    assert done["step"] == step["seq"] and done["text"] == "Sites 4 and 9."
    assert runs.get("b1") is None
    assert [turn.cost_usd for turn in own] == [1.5]


def test_a_turn_skips_the_end_of_one_the_cli_started_itself(runs):
    pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk import AssistantMessage, TextBlock

    agent, cli = _agent(runs)
    own = []
    agent.on_own_turn = own.append
    cli.turns.append([AssistantMessage([TextBlock("Mine.")], "opus"), _result(2.0)])
    # The CLI's own turn ended just before ours was read.
    cli.stream.put_nowait(_result(1.5, {"kind": "task-notification"}))
    end = asyncio.run(agent.turn("go"))
    assert end.cost_usd == 2.0
    assert [turn.cost_usd for turn in own] == [1.5]


def _state(name):
    from claude_agent_sdk import SystemMessage

    return SystemMessage("session_state_changed", {"state": name})


def test_the_cli_is_busy_while_it_says_a_turn_runs(runs):
    pytest.importorskip("claude_agent_sdk")
    agent, _ = _agent(runs)
    assert not agent.busy
    for state, busy in (("running", True), ("requires_action", True), ("idle", False)):
        agent.cli_state = state
        assert agent.busy is busy


def test_the_clis_own_turn_ends_with_its_tokens_context_and_error(runs):
    pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk import AssistantMessage, TextBlock

    agent, cli = _agent(runs)
    own = []
    agent.on_own_turn = own.append
    counts = {"input_tokens": 10, "output_tokens": 5}

    async def main():
        reader = asyncio.ensure_future(agent.between_turns())
        cli.stream.put_nowait(
            AssistantMessage(
                [TextBlock("Read the sites.")],
                "opus",
                error="rate_limit",
                usage=counts,
                message_id="m1",
            )
        )
        cli.stream.put_nowait(_result(1.5, {"kind": "task-notification"}))
        for _ in range(50):
            if own:
                break
            await asyncio.sleep(0.01)
        reader.cancel()

    asyncio.run(main())
    (end,) = own
    assert end.cost_usd == 1.5 and end.error == "rate_limit"
    assert end.tokens["input"] == 10 and end.tokens["output"] == 5
    # Counted with that turn, not carried into the next of the harness's.
    assert agent.calls.so_far()["input"] == 0


def test_a_prompt_the_cli_merged_into_its_own_turn_ends_with_that_turn(runs):
    # A real CLI's order: our prompt, sent while a turn the CLI started itself
    # ran a tool, was answered inside that turn, with one result, and no
    # other; the CLI went idle at once.
    pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk import AssistantMessage, TextBlock, ToolUseBlock

    agent, cli = _agent(runs)
    own = []
    agent.on_own_turn = own.append
    agent.cli_state = "running"
    cli.turns.append(
        [
            AssistantMessage(
                [ToolUseBlock("t2", "Bash", {"command": "sleep 8"})], "opus"
            ),
            AssistantMessage([TextBlock("MERGED-OK")], "opus"),
            _result(2.0, {"kind": "task-notification"}),
            _state("idle"),
        ]
    )
    end = asyncio.run(asyncio.wait_for(agent.turn("go"), 5))
    assert end.subtype == "success" and end.cost_usd == 2.0
    # Its spend is the turn's, not counted again as the CLI's own.
    assert own == []


def test_a_prompt_queued_after_the_clis_own_turn_waits_for_its_own_result(runs):
    # The CLI ran our prompt as a turn after its own: it stayed running
    # between the two results, and idle came only after ours.
    pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk import AssistantMessage, SystemMessage, TextBlock

    agent, cli = _agent(runs)
    own = []
    agent.on_own_turn = own.append
    agent.cli_state = "idle"
    cli.turns.append(
        [
            _state("running"),
            AssistantMessage([TextBlock("DONE")], "opus"),
            _result(1.5, {"kind": "task-notification"}),
            SystemMessage("init", {}),
            AssistantMessage([TextBlock("MERGED-OK")], "opus"),
            _result(2.0),
            _state("idle"),
        ]
    )
    end = asyncio.run(asyncio.wait_for(agent.turn("go"), 5))
    assert end.cost_usd == 2.0
    assert [turn.cost_usd for turn in own] == [1.5]


def test_a_turn_the_idle_cli_never_answers_ends(runs, monkeypatch):
    # An interrupt into an idle CLI, or a prompt it took without a word:
    # nothing comes back, and the turn may not wait for ever.
    pytest.importorskip("claude_agent_sdk")
    monkeypatch.setattr(harness_mod.sdk_agent, "IDLE_GRACE_S", 0.05)
    agent, cli = _agent(runs)
    agent.cli_state = "idle"
    cli.turns.append([])
    end = asyncio.run(asyncio.wait_for(agent.turn("go"), 5))
    assert end.subtype == harness_mod.sdk_agent.IDLE_UNANSWERED


def test_a_running_cli_is_waited_for_until_it_is_quiet_too_long(runs, monkeypatch):
    pytest.importorskip("claude_agent_sdk")
    monkeypatch.setattr(harness_mod.sdk_agent, "IDLE_GRACE_S", 0.05)
    monkeypatch.setattr(harness_mod.sdk_agent, "TURN_QUIET_S", 0.3)
    agent, cli = _agent(runs)
    cli.turns.append([_state("running")])
    start = time.monotonic()
    end = asyncio.run(asyncio.wait_for(agent.turn("go"), 5))
    took = time.monotonic() - start
    assert end.subtype == harness_mod.sdk_agent.QUIET_TOO_LONG
    # Running is not idle: the short wait doesn't apply.
    assert took >= 0.3


def test_a_quiet_turn_with_a_call_running_waits_for_the_call(runs, monkeypatch):
    pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk import AssistantMessage, ToolUseBlock

    monkeypatch.setattr(harness_mod.sdk_agent, "TURN_QUIET_S", 0.05)
    agent, cli = _agent(runs)
    cli.turns.append(
        [AssistantMessage([ToolUseBlock("c1", "Bash", {"command": "sleep"})], "opus")]
    )

    async def main():
        turn = asyncio.ensure_future(agent.turn("go"))
        await asyncio.sleep(0.3)
        assert not turn.done()
        cli.stream.put_nowait(_result(1.0))
        return await asyncio.wait_for(turn, 5)

    assert asyncio.run(main()).cost_usd == 1.0


def test_without_states_a_held_turn_of_the_clis_is_taken_as_this_ones(
    runs, monkeypatch
):
    # A CLI that never says its state: once it is quiet too long, the turn
    # of its own that ended last is the one that took the prompt.
    pytest.importorskip("claude_agent_sdk")
    monkeypatch.setattr(harness_mod.sdk_agent, "TURN_QUIET_S", 0.05)
    agent, cli = _agent(runs)
    own = []
    agent.on_own_turn = own.append
    cli.turns.append([_result(2.0, {"kind": "task-notification"})])
    end = asyncio.run(asyncio.wait_for(agent.turn("go"), 5))
    assert end.subtype == "success" and end.cost_usd == 2.0
    assert own == []


def test_without_runs_the_cli_runs_no_subagent_in_the_background(tmp_path):
    pytest.importorskip("claude_agent_sdk")
    checkout = harness_mod.find_checkout()
    off = harness_mod.build_options(checkout)
    assert off.env[harness_mod.BACKGROUND_OFF] == "1"
    on = harness_mod.build_options(checkout, runs=background.Runs(tmp_path))
    assert harness_mod.BACKGROUND_OFF not in on.env
    matchers = [m.matcher for m in on.hooks["PreToolUse"]]
    assert "Agent|Task|Bash" in matchers
    assert "TaskStop" in on.allowed_tools and "TaskStop" in on.tools


def test_the_operators_message_to_a_running_run_skips_the_leads_queue(runs):
    pytest.importorskip("claude_agent_sdk")
    agent = harness_mod.SdkAgent(harness_mod.build_options(harness_mod.find_checkout()))
    agent.background = runs
    harness = harness_mod.Harness(agent, lambda: None)
    harness._items = asyncio.Queue()
    harness._urgent = asyncio.Event()
    runs.called("b1", "autolamella-site-finder", True)
    line = watch_mod._message_line({"id": "ab12", "text": "hurry", "run": "b1"})
    harness._put(harness._watcher, line)
    assert harness._items.empty()
    assert runs.get("b1").waiting == [("ab12", "hurry")]
    # A run that has gone: the lead reads it.
    gone = watch_mod._message_line({"id": "cd34", "text": "late", "run": "b9"})
    harness._put(harness._watcher, gone)
    assert harness._items.get_nowait()[1] is gone


def test_nothing_mills_while_the_verifier_runs_in_the_background(runs):
    hook = background.wait_hook(runs)
    mill = "mcp__fibsem__milling_run_stage"
    start = "mcp__fibsem__workflow_start"
    assert _call(hook, mill, {}) == {}
    runs.called("v1", "autolamella-verifier", True)
    runs.started("v1", "task-v")
    # The lead and its worker wait; looking and deciding go on.
    assert _refused(_call(hook, mill, {}))
    assert _refused(_call(hook, start, {}, agent_id="task-w"))
    assert _call(hook, "mcp__fibsem__proposal_decide", {}) == {}
    assert _call(hook, "mcp__fibsem__beam_acquire_image", {}) == {}
    # A site finder in the background doesn't hold milling up.
    runs.ended("v1")
    runs.called("b1", "autolamella-site-finder", True)
    assert _call(hook, mill, {}) == {}


def test_milling_waits_for_the_verifier_only_so_long(runs):
    told = []
    runs.on_overdue = told.append
    runs.veto_wait_s = 0.05
    hook = background.wait_hook(runs)
    mill = "mcp__fibsem__milling_run_stage"

    async def go():
        runs.called("v1", "autolamella-verifier", True)
        refused = await hook({"tool_name": mill, "tool_input": {}}, "t1", None)
        await asyncio.sleep(0.1)
        after = await hook({"tool_name": mill, "tool_input": {}}, "t2", None)
        return refused, after

    refused, after = asyncio.run(go())
    assert _refused(refused)
    assert "TaskStop" in refused["hookSpecificOutput"]["permissionDecisionReason"]
    # Past its wait the gate lifts, and the lead is told once.
    assert after == {}
    assert [run.subagent for run in told] == ["autolamella-verifier"]
    runs.overdue("v1")
    assert len(told) == 1


def test_a_run_whose_end_never_came_is_let_go(runs):
    runs.called("b1", "autolamella-site-finder", True)
    runs.called("b2", "autolamella-auditor", True)
    assert runs.running_in_background() == 2
    # Below zero, so it holds even where the clock hasn't ticked (Windows).
    runs.run_gone_s = -1.0
    assert runs.running_in_background() == 0
    assert runs.get("b1") is None


def test_what_cant_be_undone_comes_from_the_catalog():
    from fibsem.api.catalog import CATALOG

    irreversible = {spec.name for spec in CATALOG if spec.irreversible}
    assert background.IRREVERSIBLE == irreversible
    runs_mill = {s.name for s in CATALOG if s.name.startswith("milling_run_")}
    assert (
        runs_mill
        | {
            "workflow_start",
            "device_call_command",
            "coating_deposit",
            "coating_sputter",
        }
        <= irreversible
    )
    undone = {"milling_stop", "milling_pause", "proposal_decide", "stage_move_absolute"}
    assert not undone & irreversible
    # What a background subagent may not change is its tool's to say.
    assert background.RUN_RECORDS == {"grid_set_sites"}


def test_what_holds_milling_is_the_subagent_file_s_veto_not_its_name(runs, tmp_path):
    agents = tmp_path / ".claude" / "agents"
    text = (agents / "autolamella-verifier.md").read_text(encoding="utf-8")
    assert runs.checks("autolamella-verifier") == ["veto", "second-look"]
    (agents / "lab-checker.md").write_text(
        text.replace("name: autolamella-verifier", "name: lab-checker"),
        encoding="utf-8",
    )
    hook = background.wait_hook(runs)
    mill = "mcp__fibsem__milling_run_stage"
    runs.called("v1", "lab-checker", True)
    refused = _call(hook, mill, {})
    assert _refused(refused)
    assert "lab-checker" in refused["hookSpecificOutput"]["permissionDecisionReason"]
    runs.ended("v1")
    # The reviewer is a second look, not a veto.
    assert runs.checks("autolamella-reviewer") == ["second-look"]
    runs.called("r1", "autolamella-reviewer", True)
    assert _call(hook, mill, {}) == {}


def _notebook():
    from fibsem.ai.agent import extra_mcp

    return extra_mcp._server(
        "notebook",
        {
            "url": "https://notebook.example/mcp",
            "tools": [{"search": "watch"}, {"read_page": "watch"}, "append_entry"],
            "subagents": ["search", "read_page", "append_entry"],
        },
    )


def test_a_lab_servers_watch_tools_count_as_reads(tmp_path):
    from fibsem.ai.agent import subagents

    shutil.copytree(AGENTS, tmp_path / ".claude" / "agents")
    notebook = _notebook()
    reads = ["mcp__notebook__search", "mcp__notebook__read_page"]
    # The harness puts the lab's subagent tools on each copy it starts with.
    subagents.add_tools(tmp_path, ["autolamella-site-finder"], reads)
    runs = background.Runs(tmp_path, labs={"notebook": notebook})
    assert runs.may_run_in_background("autolamella-site-finder")
    # Without the server's settings, a lab tool may act: no background.
    assert not background.Runs(tmp_path).may_run_in_background(
        "autolamella-site-finder"
    )
    # A tool that needs Drive on it, or one it doesn't offer, still may act.
    subagents.add_tools(
        tmp_path, ["autolamella-auditor"], ["mcp__notebook__append_entry"]
    )
    assert not runs.may_run_in_background("autolamella-auditor")
    assert not background.off_microscope("mcp__notebook__tidy", runs.labs)
    assert not background.off_microscope("mcp__other__search", runs.labs)


def test_a_background_run_may_call_a_lab_servers_reads_only(tmp_path):
    runs = background.Runs(tmp_path, labs={"notebook": _notebook()})
    runs.called("b1", "autolamella-site-finder", True)
    runs.started("b1", "task-b")
    hook = background.lease_hook(runs)
    assert _call(hook, "mcp__notebook__search", {}, agent_id="task-b") == {}
    assert _refused(_call(hook, "mcp__notebook__append_entry", {}, agent_id="task-b"))
