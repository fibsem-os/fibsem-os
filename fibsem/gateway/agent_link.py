"""How the gateway's Agent Server follows this computer's app.

The Agent Server keeps the record of an agent the gateway starts
(`fibsem.gateway.agent`, ``--host``), and follows the App Server's events
and level, and presses its Stop, through its link
(`fibsem.server.agent.host.InstrumentLink`), as the Hub's does over the
network. Its link reaches the App Server through the gateway, paired as a Hub
is: it reads what a Hub reads and may press the agent's Stop
(`fibsem.server.pairing.STOP_AGENT`), nothing else. Each start of the Agent
Server is paired afresh, the pairing before it removed, and its token goes to
it in its environment alone. The gateway passes its calls to the App Server
only, never back to the Agent Server.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from fibsem.server.pairing import HUB, STOP_AGENT, PairedTokens

__all__ = ["NAME", "TOKEN_ENV", "AgentLink"]

# How the pairing shows in the gateway's Pairing list.
NAME = "This computer's Agent Server"
# Where the Agent Server finds its token (``--instrument-token``).
TOKEN_ENV = "FIBSEM_LINK_TOKEN"


class AgentLink:
    """The Agent Server's pairing with this computer's gateway."""

    def __init__(self, tokens: PairedTokens, own_url: str) -> None:
        self._tokens = tokens
        self._own_url = own_url

    def args(self) -> List[str]:
        """The Agent Server's flags: the app, through the gateway."""
        return [
            "--instrument",
            self._own_url,
            "--instrument-name",
            "the app",
            "--instrument-token",
            TOKEN_ENV,
        ]

    def environment(self) -> Dict[str, str]:
        """A fresh pairing for an Agent Server about to start, the one before
        removed: its token, for its environment."""
        for computer in self._tokens.computers():
            if self._is_link(computer):
                self._tokens.remove(computer.id)
        _, token = self._tokens.add(NAME, role=HUB, grants=(STOP_AGENT,))
        return {TOKEN_ENV: token}

    def is_link(self, token: Optional[str]) -> bool:
        """Whether *token* is the Agent Server's link's."""
        computer = self._tokens.match(token) if token else None
        return computer is not None and self._is_link(computer)

    @staticmethod
    def _is_link(computer) -> bool:
        return (
            computer.role == HUB
            and computer.name == NAME
            and STOP_AGENT in computer.grants
        )
