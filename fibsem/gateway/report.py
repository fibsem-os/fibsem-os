"""``POST /app/report``: the operator's Report an Issue from the web page.

The bundle describes this PC (its logs, error records, settings and the agent's
newest session), so the gateway builds it, with or without an app running.
When one runs it adds the app's part, which the App Server answers at
``GET /app/report/context``: the microscope and the open experiment. The
bundle is the operator's to save and email; nothing is sent, and no image data
goes in.
"""

import os
import tempfile
from typing import Any, Awaitable, Callable, Dict, Optional

from fastapi import APIRouter, Depends, Request, Response
from fastapi.concurrency import run_in_threadpool

from fibsem.ai.agent import manager as agent_sessions
from fibsem.server.auth import require_operator
from fibsem.tools import bug_report

# The App Server's answer to GET *path* with the caller's authorization: None
# with no app, {} when it didn't answer (`fibsem.gateway.passthrough.PassThrough.ask_app`).
AskApp = Callable[[str, str], Awaitable[Optional[dict]]]

CONTEXT = "/app/report/context"
# Said in the report when an app runs but didn't answer for its part: a report
# is often made because the app hangs.
NO_ANSWER = (
    "The app was running but didn't answer, so the microscope and the open "
    "experiment are not in this report."
)


def _bundle(body: Dict[str, Any], app: Optional[dict]) -> tuple:
    """The bundle's file name and bytes."""
    description = str(body.get("description") or "")
    if app == {}:
        description = f"{description}\n\n{NO_ANSWER}".strip()
    app = app or {}
    system = app.get("system")
    experiment = app.get("experiment")
    if experiment is not None and not os.path.isdir(str(experiment)):
        experiment = None
    content = bug_report.BugReportContent(
        title=str(body.get("title") or ""),
        description=description,
        include_screenshots=bool(body.get("screenshots")),
        agent_files=agent_sessions.newest_files() if body.get("agent_log") else [],
        system_context=(
            system if isinstance(system, dict) else bug_report.collect_system_context()
        ),
    )
    with tempfile.TemporaryDirectory() as folder:
        path = bug_report.build_bug_report_bundle(content, experiment, folder)
        with open(path, "rb") as f:
            return os.path.basename(path), f.read()


def build_report_router(ask_app: Optional[AskApp] = None) -> APIRouter:
    """The operator's only."""
    router = APIRouter(dependencies=[Depends(require_operator())])

    @router.post("/app/report", responses={200: {"content": {"application/zip": {}}}})
    async def bug_report_bundle(
        request: Request, body: Optional[Dict[str, Any]] = None
    ) -> Response:
        app = None
        if ask_app is not None:
            app = await ask_app(CONTEXT, request.headers.get("authorization", ""))
        name, data = await run_in_threadpool(_bundle, body or {}, app)
        return Response(
            data,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    return router
