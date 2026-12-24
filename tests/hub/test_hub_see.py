"""The Hub's read-only MCP server for agents the Hub runs: what it asks the Hub,
with which token, and what it answers when the Hub refuses or is away."""

import asyncio

import httpx
import pytest

from fibsem.hub import see
from fibsem.hub.see_mcp import HubReader, build_server


def _reader(answer, status=200, seen=None):
    def handle(request):
        if seen is not None:
            seen.append(request)
        return httpx.Response(status, json=answer)

    return HubReader("http://hub/", "tok", httpx.MockTransport(handle))


def test_it_asks_the_hub_with_the_agents_token():
    seen = []
    reader = _reader({"sessions": []}, seen=seen)
    assert reader.session_list(5) == {"sessions": []}
    assert reader.session_get("abc") == {"sessions": []}
    reader.instruments()
    reader.history(7)
    assert [r.url.path for r in seen] == [
        "/hub/agent-sessions",
        "/hub/agent-sessions/abc",
        "/hub/agent-instruments",
        "/hub/agent-history",
    ]
    assert seen[3].url.params["limit"] == "7"
    assert seen[0].url.params["limit"] == "5"
    assert all(r.headers["Authorization"] == "Bearer tok" for r in seen)


def test_a_refusal_is_said_in_the_hubs_words():
    detail = {"error_type": "not_granted", "message": "Not for this playbook."}
    reader = _reader({"detail": detail}, status=403)
    assert reader.session_list() == {"error": "Not for this playbook."}


def test_a_hub_that_doesnt_answer_is_said():
    def fail(request):
        raise httpx.ConnectError("refused")

    reader = HubReader("http://hub", "tok", httpx.MockTransport(fail))
    assert reader.session_list()["error"].startswith("The Hub didn't answer")
    assert "No Hub address" in HubReader("", "tok").session_list()["error"]


def test_it_offers_the_four_reads_and_the_question():
    pytest.importorskip("mcp")
    server = build_server(_reader({}))
    tools = asyncio.run(server.list_tools())
    assert sorted(t.name for t in tools) == [
        "agent_session_answer",
        "agent_session_ask",
        "agent_session_get",
        "agent_session_list",
        "hub_history",
        "hub_instruments",
    ]
    # Only the question changes anything: a line in the other agent's chat.
    assert [t.name for t in tools if not t.annotations.read_only_hint] == [
        "agent_session_ask"
    ]


def test_a_row_says_only_its_fields():
    row = {name: name for name in see.FIELDS}
    row.update(settings={"data": "/x"}, runs=[{}], output="o")
    assert see._row(row) == {name: name for name in see.FIELDS}


def test_a_long_plan_is_cut(tmp_path):
    from fibsem.ai.agent.manager import folder_name

    folder = tmp_path / folder_name("s1") / "agent"
    folder.mkdir(parents=True)
    (folder / "plan-s1.md").write_text("x" * (see.PLAN_MAX + 5))
    plan = see._plan(tmp_path, "s1")
    assert plan.endswith(see.CUT) and len(plan) == see.PLAN_MAX + len(see.CUT)
