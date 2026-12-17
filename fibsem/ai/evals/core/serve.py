"""``python -m fibsem.ai.evals serve``: the evals page (``/ui/evals``) and
the routes it reads, on this computer only. No App Server or microscope.

Cases: every case under the cases folder, each viewed and its key edited in
its task's own editor (``fibsem.ai.evals.core.casebook``). Runs: run folders
(what ``run --out`` wrote), each case scored with its key as it is now
(``fibsem.ai.evals.core.runview``).
Score: a real run's agent session, its scored items answered after the run
(``fibsem.ai.evals.core.runscores``).
"""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import RedirectResponse, Response
from pydantic import BaseModel

from fibsem.ai.evals.core import (
    ablations,
    casebook,
    casesets,
    folders,
    labruns,
    launch,
    review,
    runlog,
    runscores,
    runview,
    scan,
)
from fibsem.ai.evals.core.cases import Case, find_cases
from fibsem.ai.evals.core.runner import RunnerError, checkout
from fibsem.server.app_routes import build_files_router
from fibsem.server.web_app import web_app_router

log = logging.getLogger(__name__)

HOST = "127.0.0.1"
PORT = 8765


class KeyEdit(BaseModel):
    key: Dict[str, Any]
    by: str = ""


class StatusChange(BaseModel):
    status: str
    by: str = ""


class Park(BaseModel):
    reason: str
    by: str = ""


class Unpark(BaseModel):
    by: str = ""


class ScoreAnswer(BaseModel):
    choice: str
    note: str = ""
    # {image, marks, channels?}: marks on one of the item's pictures.
    evidence: Optional[Dict[str, Any]] = None


class ScoreAdd(ScoreAnswer):
    kind: str
    name: str


def build_app(
    runs: Optional[Path],
    cases: Optional[Path] = None,
    lab: Optional[Path] = None,
    folder_list: Optional[Path] = None,
    fresh: float = scan.FRESH,
) -> FastAPI:
    """The evals server: the saved folder list (*folder_list*, else the
    default file) read again on every request, with *runs*, *cases* and *lab*
    added to it for this server only. Every folder is searched for runs,
    cases and lab runs alike; a folder's walk is kept *fresh* seconds
    (`scan`)."""
    listed = folders.Folders([f for f in (runs, cases, lab) if f], folder_list)
    app = FastAPI(title="fibsem evals")
    app.add_middleware(_Walks, fresh=fresh)

    app.include_router(folders_router(listed))
    app.include_router(cases_router(listed.all))
    app.include_router(sets_router(listed))
    app.include_router(ablations_router(listed))
    app.include_router(launch.router(listed.all))
    app.include_router(lab_router(listed.all))
    app.include_router(all_runs_router(listed.all, listed.all))
    app.include_router(runview.runs_router(runview.Runs(listed.all, listed.all)))
    scoring = runscores.Sessions(listed.all)
    app.include_router(score_router(scoring))
    # The opened session's pictures, read as the App Server serves them.
    app.include_router(
        build_files_router(scoring.experiment_root, lambda *_: None), prefix="/app"
    )

    app.include_router(web_app_router())

    @app.get("/")
    def home():
        return RedirectResponse("/ui/evals")

    return app


class _Walks:
    """Each request walks a folder once, and uses a walk at most *fresh*
    seconds old (`scan.request`); a request that changes files walks again
    next time."""

    def __init__(self, app, fresh: float):
        self.app = app
        self.fresh = fresh

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        token = scan.request(self.fresh)
        try:
            await self.app(scope, receive, send)
        finally:
            scan.done(token)
            if scope.get("method") not in ("GET", "HEAD"):
                scan.forget()


def _answer(given: Any) -> Callable[[], List[Path]]:
    """*given* (a folder, folders, or a function that answers them on each
    request) as that function."""
    if callable(given):
        return given
    return lambda: folders.paths(given)


def _named(name: str, listed: folders.Folders) -> Path:
    """`folders.named`, its refusal a set's."""
    try:
        return folders.named(name, listed)
    except folders.FolderError as e:
        raise casesets.SetError(str(e)) from e


class FolderChange(BaseModel):
    path: str


def holds(folder: Path) -> Dict[str, int]:
    """What the server finds in *folder*: eval runs, cases, lab runs, agent
    sessions and experiments (the Score tab's)."""
    if not folder.is_dir():
        return {"runs": 0, "cases": 0, "lab": 0, "sessions": 0, "experiments": 0}
    return {
        "runs": len(runlog.run_folders(folder)),
        "cases": len(scan.found(folder).cases),
        "lab": len(labruns.list_runs(folder)),
        "sessions": runscores.session_count(folder),
        "experiments": runscores.experiment_count(folder),
    }


def folders_router(listed: folders.Folders) -> APIRouter:
    """The folder list: each folder and what it holds; add one, take one
    off."""
    api = APIRouter(prefix="/evals/folders")

    def listing():
        rows = [{**row, **holds(Path(row["path"]))} for row in listed.rows()]
        return {"file": str(listed.path or folders.list_file()), "folders": rows}

    def changing(do):
        try:
            do()
        except folders.FolderError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        return listing()

    @api.get("")
    def get():
        return listing()

    @api.post("/add")
    def add(body: FolderChange):
        return changing(lambda: folders.add(body.path, listed.path))

    @api.post("/remove")
    def remove(body: FolderChange):
        return changing(lambda: folders.remove(body.path, listed.path))

    return api


def all_runs_router(roots: Any, cases: Any) -> APIRouter:
    """Every eval run under the runs folders, across folders and matrices,
    scored on the keys as they are now; and each setup's hits over time."""
    api = APIRouter(prefix="/evals/all-runs")
    roots, cases = _answer(roots), _answer(cases)

    @api.get("")
    def all_runs():
        return {"runs": runlog.list_runs(roots(), cases())}

    @api.get("/compare")
    def compare(ids: str):
        return runlog.compare(roots(), [i for i in ids.split(",") if i], cases())

    @api.get("/over-time")
    def over_time():
        return {"setups": runlog.by_setup(runlog.list_runs(roots(), cases()))}

    return api


def lab_router(roots: Any) -> APIRouter:
    """The Lab runs tab's one route: every lab run under the lab folders."""
    api = APIRouter(prefix="/evals/lab")
    roots = _answer(roots)

    @api.get("/runs")
    def lab_runs():
        found = roots()
        runs = [run for root in found for run in labruns.list_runs(root)]
        runs.sort(key=lambda r: r.get("date") or "", reverse=True)
        return {"folder": ", ".join(str(r) for r in found), "runs": runs}

    return api


class SetChange(BaseModel):
    name: str = ""
    folder: str = ""
    case: str = ""


def sets_router(listed: folders.Folders) -> APIRouter:
    """Pinned case sets: list them, make one, add a ready case or take one
    out. A set is found by its name in the listed folders."""
    api = APIRouter(prefix="/evals/sets")
    roots = listed.all

    def listing():
        found = roots()
        cases = [c for root in found for c in find_cases(root)]
        return {
            "sets": [casesets.summary(s, cases) for s in casesets.find_sets(found)],
            "folders": [str(r) for r in found],
        }

    def changing(do):
        try:
            do()
        except casebook.NotFound as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except casesets.SetError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        return listing()

    @api.get("")
    def get():
        return listing()

    @api.post("/new")
    def new(body: SetChange):
        return changing(
            lambda: casesets.create(
                roots(),
                Path(body.folder) if body.folder else _named("sets", listed),
                body.name,
            )
        )

    @api.post("/{name}/add")
    def add(name: str, body: SetChange):
        return changing(
            lambda: casesets.add(
                casesets.find(roots(), name), casebook.find(roots(), body.case)
            )
        )

    @api.post("/{name}/remove")
    def remove(name: str, body: SetChange):
        return changing(
            lambda: casesets.remove(casesets.find(roots(), name), body.case)
        )

    return api


def ablations_router(listed: folders.Folders) -> APIRouter:
    """The Ablations tab's routes: every ablation in the listed folders, what
    it changes and the runs that used it; saving, renaming and deleting one."""
    api = APIRouter(prefix="/evals/ablations")
    roots = listed.all

    @api.get("")
    def listing():
        found = roots()
        try:
            root = checkout()
        except RunnerError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        runs = runlog.list_runs(found, found)
        out = []
        for ablation in ablations.find_ablations(found):
            one = ablations.about(ablation, root)
            one["runs"] = [
                {
                    "id": run["id"],
                    "label": run["label"],
                    "started": run["started"],
                    "model": setup["setup"].get("model"),
                    "commit": setup["setup"].get("commit"),
                    "runs": setup["runs"],
                    "hits": setup["hits"],
                    "spent_usd": setup["spent_usd"],
                    "file_changed": bool(setup["setup"].get("ablation_hash"))
                    and setup["setup"].get("ablation_hash") != ablation.hash,
                }
                for run in runs
                for setup in run["setups"]
                if setup["setup"].get("ablation") == ablation.name
            ]
            out.append(one)
        return {"ablations": out, "folders": [str(r) for r in found]}

    @api.get("/options")
    def options(playbook: str):
        try:
            return ablations.options(playbook, checkout())
        except (ablations.AblationError, RunnerError) as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    @api.get("/{name}/file")
    def file(name: str):
        try:
            ablation = ablations.find(roots(), name)
        except ablations.AblationError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        assert ablation.path is not None
        text = ablation.path.read_text()
        return {"text": text, "data": yaml.safe_load(text) or {}}

    @api.post("/save")
    def save(body: AblationSave):
        found = roots()
        try:
            if body.was:
                folder = ablations.find(found, body.was).path.parent
            else:
                folder = folders.named("ablations", listed)
        except (ablations.AblationError, folders.FolderError) as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        if body.name != body.was and any(
            a.name == body.name for a in ablations.find_ablations(found)
        ):
            raise HTTPException(
                status_code=409, detail=f"there is already an ablation {body.name}"
            )
        try:
            saved = ablations.save(folder, body.name, body.data, checkout())
        except (ablations.AblationError, RunnerError) as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        if body.was and body.was != body.name:
            ablations.find(found, body.was).path.unlink()
        return {"name": saved.name}

    @api.delete("/{name}")
    def delete(name: str):
        # Runs that used it keep their own copy in their run folder.
        try:
            ablation = ablations.find(roots(), name)
        except ablations.AblationError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        assert ablation.path is not None
        ablation.path.unlink()
        return {"name": name}

    return api


class AblationSave(BaseModel):
    name: str
    # the ablation's name before this edit; empty for a new one
    was: str = ""
    data: Dict[str, Any] = {}


def score_router(sessions: runscores.Sessions) -> APIRouter:
    """The Score tab: the agent sessions on this computer, one opened, and
    its scored items answered after the run."""
    api = APIRouter(prefix="/evals/score")

    def doing(do):
        try:
            return do()
        except runscores.ScoreRefused as refusal:
            raise HTTPException(refusal.status, str(refusal)) from refusal

    @api.get("/sessions")
    def listing():
        return {
            "folders": [str(f) for f in sessions.roots()],
            "sessions": sessions.list(),
        }

    @api.get("/sessions/{session_id}")
    def opened(session_id: str):
        return doing(lambda: sessions.open(session_id))

    @api.post("/sessions/{session_id}/items/{item_id}/answer")
    def answer(session_id: str, item_id: str, body: ScoreAnswer):
        return doing(
            lambda: sessions.answer(
                session_id, item_id, body.choice, body.note, body.evidence
            )
        )

    @api.post("/sessions/{session_id}/items")
    def add(session_id: str, body: ScoreAdd):
        return doing(
            lambda: sessions.add(
                session_id, body.kind, body.name, body.choice, body.note, body.evidence
            )
        )

    return api


def cases_router(roots: Any) -> APIRouter:
    """The cases page's routes: list, one case, its images, key edits and
    undo. A case is named by its id, or ``id@tag`` when two cases folders
    hold that id."""
    api = APIRouter(prefix="/evals/cases")
    roots = _answer(roots)

    def case(case_id: str) -> Case:
        if not roots():
            raise HTTPException(
                status_code=404, detail="no cases folder: add one under Folders"
            )
        try:
            return casebook.find(roots(), case_id)
        except casebook.NotFound as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

    def doing(do):
        try:
            return do()
        except casebook.NotFound as e:
            raise HTTPException(status_code=404, detail=str(e)) from e
        except (casebook.CaseBookError, review.SettleError) as e:
            raise HTTPException(status_code=409, detail=str(e)) from e

    @api.get("")
    def listing():
        found = roots()
        return {
            "root": ", ".join(str(r) for r in found),
            "roots": [str(r) for r in found],
            "cases": casebook.listing(found),
        }

    @api.get("/{case_id}")
    def detail(case_id: str):
        return casebook.detail(case(case_id))

    @api.get("/{case_id}/image.png")
    def image(case_id: str, path: str, width: int = casebook.LARGEST):
        found = case(case_id)
        return Response(
            doing(lambda: casebook.image_png(found, path, width)),
            media_type="image/png",
        )

    @api.get("/{case_id}/text")
    def text(case_id: str, path: str):
        found = case(case_id)
        return Response(
            doing(lambda: casebook.file_text(found, path)),
            media_type="text/plain; charset=utf-8",
        )

    @api.post("/{case_id}/key")
    def save_key(case_id: str, body: KeyEdit):
        found = case(case_id)
        return casebook.detail(
            doing(lambda: casebook.save_key(found, body.key, body.by))
        )

    @api.post("/{case_id}/status")
    def status(case_id: str, body: StatusChange):
        found = case(case_id)
        changed = doing(lambda: casebook.set_status(found, body.status, body.by))
        casesets.pin(roots(), changed)
        return casebook.detail(changed)

    @api.post("/{case_id}/park")
    def park(case_id: str, body: Park):
        found = case(case_id)
        return casebook.detail(
            doing(lambda: casebook.park(found, body.reason, body.by))
        )

    @api.post("/{case_id}/unpark")
    def unpark(case_id: str, body: Unpark):
        found = case(case_id)
        return casebook.detail(doing(lambda: casebook.unpark(found, body.by)))

    @api.post("/{case_id}/undo")
    def undo(case_id: str):
        found = case(case_id)
        return casebook.detail(doing(lambda: review.undo(found)))

    return api


def serve(
    runs: Optional[Path],
    cases: Optional[Path] = None,
    port: int = PORT,
    lab: Optional[Path] = None,
    folder_list: Optional[Path] = None,
) -> None:
    import uvicorn

    app = build_app(runs, cases, lab, folder_list)
    print(f"Evals: http://{HOST}:{port}/ui/evals  (Ctrl+C to stop)")
    uvicorn.run(app, host=HOST, port=port, log_level="warning")
