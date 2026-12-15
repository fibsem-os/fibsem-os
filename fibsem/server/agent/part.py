"""The agent's part of the App Server (`fibsem.server.agent_part.AgentPart`):
what it serves for an agent, handed to it when it starts.

Whoever starts the App Server hands `agent_part()` to ``build_server``: the
app's session (`fibsem.applications.session`), a test or an eval run. The
routes are the ones the Agent Server serves too (`fibsem.server.agent.host`),
over the app context in place of the host.
"""

from fibsem.server.agent.operator import build_operator_router
from fibsem.server.agent.record import build_evidence_router, cited_evidence
from fibsem.server.agent.routes import mount_agent_routes
from fibsem.server.agent.unchecked import flag_unchecked_decision, second_looks
from fibsem.server.agent_part import AgentPart

__all__ = ["AgentRoutes", "agent_part"]


class AgentRoutes:
    """The agent's routes, the evidence its calls cite and the second look."""

    def mount(self, app, app_context, auth, mounted, refused_path) -> None:
        mount_agent_routes(app, app_context, auth, mounted, refused_path)

    def operator_router(self, operator):
        return build_operator_router(operator)

    def evidence_router(self, source, route_class):
        return build_evidence_router(source, route_class)

    def cited_evidence(self, source, request=None):
        return cited_evidence(source, request)

    def second_looks(self, auth) -> list:
        return second_looks(auth)

    def flag_unchecked_decision(
        self, request, experiment_path, item_name, task_name, asked_at, emit=None
    ) -> None:
        flag_unchecked_decision(
            request, experiment_path, item_name, task_name, asked_at, emit
        )


def agent_part() -> AgentPart:
    """The agent's part of the App Server, to hand to ``build_server``."""
    return AgentRoutes()
