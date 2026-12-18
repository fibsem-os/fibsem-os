"""The gateway's Agent Server follows the app through the gateway, paired as a
Hub is: reads, and the agent's Stop, nothing else; paired afresh each start."""

import pytest

from fibsem.gateway.agent_link import NAME, TOKEN_ENV, AgentLink
from fibsem.gateway.hub_remote import HubRefused, HubRemote
from fibsem.server.pairing import HUB, STOP_AGENT, PairedTokens


def test_each_start_pairs_the_agent_server_afresh(tmp_path):
    tokens = PairedTokens(tmp_path / "paired.json")
    link = AgentLink(tokens, "http://127.0.0.1:8010")
    assert link.args() == [
        "--instrument",
        "http://127.0.0.1:8010",
        "--instrument-name",
        "the app",
        "--instrument-token",
        TOKEN_ENV,
    ]
    first = link.environment()[TOKEN_ENV]
    second = link.environment()[TOKEN_ENV]
    assert not link.is_link(first), "the pairing before is removed"
    assert link.is_link(second)
    (paired,) = tokens.computers()
    assert (paired.name, paired.role, paired.grants) == (NAME, HUB, (STOP_AGENT,))
    # A Hub of the same name is no link.
    _, hub = tokens.add(NAME, role=HUB)
    assert not link.is_link(hub) and not link.is_link(None)


def test_the_link_reads_and_stops_the_agent_and_nothing_else(tmp_path):
    tokens = PairedTokens(tmp_path / "paired.json")
    token = AgentLink(tokens, "http://g").environment()[TOKEN_ENV]
    remote = HubRemote(tokens.match, lambda: "operator", limit=lambda: "off")
    link = remote.found(token)
    assert remote.check(link, "GET", "/app/events") is False
    # Stop goes through even with remote control off at this computer.
    assert remote.check(link, "POST", "/app/agent/stop") is False
    for method, path in (
        ("PUT", "/app/agent/level"),
        ("POST", "/app/agent/messages"),
        ("POST", "/app/workflow/start"),
    ):
        with pytest.raises(HubRefused):
            remote.check(link, method, path)
