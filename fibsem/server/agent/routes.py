"""Mount the agent's routes on the App Server, through the part handed to it
(`fibsem.server.agent.part`)."""

from typing import TYPE_CHECKING, Any, Callable, FrozenSet, Mapping, Optional

from fastapi import FastAPI

from fibsem.ai.agent.files import AgentFiles
from fibsem.server.agent.call_names import build_call_names_router
from fibsem.server.agent.handoff import build_agent_handoff_router
from fibsem.server.agent.notify import build_agent_notify_router
from fibsem.server.agent.plan import PlanStore, build_agent_plan_router
from fibsem.server.agent.record import cited_evidence
from fibsem.server.agent.requests import RequestStore, build_request_router
from fibsem.server.agent.review import (
    build_agent_review_router,
    reached_in,
    resolve_review_item,
)
from fibsem.server.agent.session import build_agent_session_router
from fibsem.server.agent.transcript import build_agent_transcript_router
from fibsem.server.app_context import _positions

if TYPE_CHECKING:
    from fibsem.server.app_context import AppContext


def mount_agent_routes(
    app: FastAPI,
    app_context: "AppContext",
    auth,
    mounted: FrozenSet[str],
    refused_path: Callable[[Mapping[str, Any]], Optional[str]],
) -> None:
    """The agent's requests, session, plan and transcript, over
    *app_context*. *mounted* are the server's parts a request may call;
    *refused_path* says why a request's path argument is refused."""

    def experiment_path() -> Optional[str]:
        return app_context.experiment_path

    emit = app_context.record_event
    # The agent's requests: actions the operator approves in the app, run
    # through the server's own routes. The app decides them through
    # app.state.requests.
    app.state.requests = RequestStore(
        app,
        auth,
        mounted,
        emit=emit,
        describe=app_context.describe_action,
        check=app_context.check_action,
        proposal_pending=app_context.proposal_pending,
        not_allowed=app.state.blocked_route,
        experiment_path=experiment_path,
        experiment=app_context.recording_experiment,
        path_refused=refused_path,
    )
    app.include_router(build_request_router(app.state.requests))
    # The agent's own report of its session: model, goal, budget, spend.
    app.include_router(build_agent_session_router(emit, app_context.set_agent_session))
    # Its notification to the operator, on Slack: the one way its words go there.
    app.include_router(
        build_agent_notify_router(
            app_context.notify_operator,
            emit,
            lambda request: cited_evidence(app_context, request),
        )
    )
    # Where each session's plan and transcript go: its own folder, linked
    # both ways to the experiment it works on.
    app.state.agent_files = AgentFiles(
        experiment_path,
        joined=emit,
        experiment_id=lambda: getattr(app_context._experiment, "id", None),
    )
    app.state.agent_plan = PlanStore(
        experiment_path,
        lambda: app_context.experiment_sample,
        app_context.set_experiment_sample,
        files=app.state.agent_files,
    )
    app.include_router(build_agent_plan_router(experiment_path, emit))

    # Its review list: finished work, checks and waits for the operator,
    # scored on what the session's playbook scores.
    def items():
        experiment = app_context._experiment
        return _positions(experiment) if experiment is not None else []

    app.include_router(
        build_agent_review_router(
            experiment_path,
            emit,
            reached=lambda since, kinds: reached_in(items(), kinds, since),
            resolve=lambda item, task, task_types: resolve_review_item(
                app_context._experiment, item, task, task_types
            ),
        )
    )
    # What fibsem-agent printed, and the agent's handoff notes.
    app.include_router(build_agent_transcript_router(experiment_path, emit))
    app.include_router(build_agent_handoff_router(experiment_path))
    # Which agent makes each call, for the record of it.
    app.include_router(build_call_names_router())
    # The agent's playbooks, skills and subagents: shipped and the lab's.
