"""The harness names which agent makes each of fibsem's calls."""

import asyncio

from fibsem.ai.agent.harness import options


def test_the_hook_names_the_lead_or_the_subagent(monkeypatch):
    sent = []
    monkeypatch.setattr(
        options, "_name_call", lambda url, token, body: sent.append((url, body))
    )
    hook = options.call_names_hook("http://gateway", "t")
    asyncio.run(hook({"tool_name": "mcp__fibsem__item_get"}, "tu_1", None))
    asyncio.run(
        hook(
            {"agent_id": "a1", "agent_type": "fibsem-worker"},
            "tu_2",
            None,
        )
    )
    asyncio.run(hook({"agent_id": "a2"}, "tu_3", None))
    # No call id, nothing to name.
    assert asyncio.run(hook({}, None, None)) == {}
    assert [body for _, body in sent] == [
        {"call_id": "tu_1", "agent": "lead"},
        {"call_id": "tu_2", "agent": "fibsem-worker", "agent_id": "a1"},
        {"call_id": "tu_3", "agent": "subagent", "agent_id": "a2"},
    ]
    assert all(url == "http://gateway" for url, _ in sent)


def test_no_app_server_no_hook():
    assert options._with_call_names(None, None, None) is None
