"""``python -m fibsem.ai.evals serve``: the evals page (``/ui/evals``) and
the routes it reads, on this computer only. No App Server or microscope.

Cases: every case under the cases folder, each viewed and its key edited in
its task's own editor (``fibsem.ai.evals.core.casebook``). Results: run folders (what ``run --out``
wrote) under one folder, each case scored with its key as it is now; settling
a disagreement writes the case's key (``fibsem.ai.evals.core.review``).
Score: a real run's agent session, its scored items answered after the run
(``fibsem.ai.evals.core.runscores``).
"""

import base64
import io
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import RedirectResponse, Response
from PIL import Image
from pydantic import BaseModel

from fibsem.ai.evals import tasks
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
    trace,
    visual,
)
from fibsem.ai.evals.core.cases import Case, case_brief, find_cases, pixel_size_um
from fibsem.ai.evals.core.runner import RESULT, RunnerError, checkout
from fibsem.ai.evals.core.scoring import score_case
from fibsem.ai.evals.tasks.grid_selection import task as selection_task
from fibsem.server.app_routes import build_files_router
from fibsem.server.web_app import web_app_router

log = logging.getLogger(__name__)

HOST = "127.0.0.1"
PORT = 8765


class Settle(BaseModel):
    item: str
    action: str
    # For "place": the point clicked, in the image's px.
    x_px: Optional[float] = None
    y_px: Optional[float] = None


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


class Reviewer:
    """The run folders under *runs* and the cases under *cases*."""

    def __init__(self, runs: Optional[Path], cases: Optional[Path] = None):
        self.runs = Path(runs).expanduser().resolve() if runs else None
        self.cases_root = Path(cases).expanduser().resolve() if cases else None

    # --- finding things ---------------------------------------------------

    def run_folders(self) -> List[Path]:
        """Folders holding results: *runs* itself when it is one run, else
        each folder under it that is one. Newest first."""
        if self.runs is None or not self.runs.is_dir():
            return []
        if any(self.runs.glob(f"*/r*/{RESULT}")):
            return [self.runs]
        found = [
            p
            for p in self.runs.iterdir()
            if p.is_dir() and any(p.glob(f"*/r*/{RESULT}"))
        ]
        return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)

    def run_folder(self, name: str) -> Path:
        for folder in self.run_folders():
            if folder.name == name:
                return folder
        raise HTTPException(status_code=404, detail=f"no run {name!r}")

    def _cases(self) -> Dict[str, Case]:
        return {c.id: c for c in find_cases(self.cases_root)} if self.cases_root else {}

    def case_runs(
        self, run: str, case_id: str
    ) -> Tuple[Case, List[Tuple[Path, visual.Run]]]:
        items = visual.load_runs(self.run_folder(run)).get(case_id)
        if not items:
            raise HTTPException(status_code=404, detail=f"no case {case_id!r} in {run}")
        case = visual._find_case(case_id, [r for _, r in items], self._cases())
        if case is None:
            raise HTTPException(
                status_code=404,
                detail=f"case {case_id!r} is not in {self.cases_root}"
                if self.cases_root
                else f"case {case_id!r} not found: start serve with --cases",
            )
        return case, items

    # --- answers ------------------------------------------------------------

    def runs_list(self) -> List[Dict[str, Any]]:
        out = []
        for folder in self.run_folders():
            results = list(folder.glob(f"*/r*/{RESULT}"))
            out.append(
                {
                    "name": folder.name,
                    "results": len(results),
                    "cases": len({p.parent.parent.name for p in results}),
                    "modified": folder.stat().st_mtime,
                }
            )
        return out

    def run_summary(self, run: str) -> Dict[str, Any]:
        folder = self.run_folder(run)
        cases = self._cases()
        rows = []
        all_results = []
        for case_id, items in sorted(visual.load_runs(folder).items()):
            pairs = [r for _, r in items]
            all_results += [r for r, _ in pairs]
            case = visual._find_case(case_id, pairs, cases)
            row: Dict[str, Any] = {"id": case_id, "repeats": len(pairs)}
            if case is None:
                row.update(task="?", now=[], open=0, found=False)
            else:
                row.update(
                    task=case.task,
                    found=True,
                    now=[_now(case, answer) for _, answer in pairs],
                    open=len(review.disagreements(case, pairs)),
                )
            rows.append(row)
        return {
            "name": folder.name,
            "ran_with": visual.ran_with(all_results),
            "cases_root": str(self.cases_root or ""),
            "cases": rows,
        }

    def case_detail(self, run: str, case_id: str) -> Dict[str, Any]:
        case, items = self.case_runs(run, case_id)
        pairs = [r for _, r in items]
        captions = []
        if case.parts:
            captions = [f"part {n}: {p.get('task')}" for n, p in case.parts.items()]
        else:
            captions = [case.task]
        repeats = []
        for _folder, (result, answer) in items:
            scores = _now_scores(case, answer)
            repeats.append(
                {
                    "repeat": result.get("repeat"),
                    "did": "; ".join(
                        ((s["part"] + ": ") if s.get("part") else "") + did(s)
                        for s in scores
                        if did(s)
                    ),
                    "then": [s["result"] for s in result.get("scores", [])],
                    "now": _now(case, answer),
                    "status": result.get("status"),
                    "cost_usd": float(result.get("spent_usd") or 0),
                    "seconds": float(result.get("seconds") or 0),
                    "reason": visual._reason(answer),
                }
            )
        return {
            "id": case.id,
            "task": case.task,
            "task_text": getattr(tasks.get(case.task), "title", case.task),
            "key_text": _key_text(case),
            "brief": case_brief(case),
            "figures": captions,
            "repeats": repeats,
            "live": visual.live_rows(case, pairs),
            "items": [
                dict(i, view=_view(case, i, pairs))
                for i in review.disagreements(case, pairs)
            ],
            "settled": [
                {k: e.get(k) for k in ("at", "run", "id", "action")}
                for e in review.read_log(case)
            ],
            "last": _last(case),
            "can_settle": review.can_settle(case),
        }

    def figure(self, run: str, case_id: str, n: int) -> bytes:
        case, items = self.case_runs(run, case_id)
        figures = visual.case_figures(case, [r for _, r in items])
        if n >= len(figures) or not figures[n][1]:
            raise HTTPException(status_code=404, detail="no figure")
        return base64.b64decode(figures[n][1])

    def item_image(self, run: str, case_id: str, item_id: str) -> bytes:
        case, items = self.case_runs(run, case_id)
        item = next(
            (
                i
                for i in review.disagreements(case, [r for _, r in items])
                if i["id"] == item_id
            ),
            None,
        )
        if item is None:
            raise HTTPException(status_code=404, detail=f"no open {item_id!r}")
        png = _item_png(case, item, [r for _, r in items])
        if png is None:
            raise HTTPException(status_code=404, detail="no picture")
        return png

    def settle(self, run: str, case_id: str, body: Settle) -> Dict[str, Any]:
        case, items = self.case_runs(run, case_id)
        try:
            at = None if body.x_px is None else (body.x_px, body.y_px)
            review.settle(
                case, [r for _, r in items], body.item, body.action, run=run, at=at
            )
        except review.SettleError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        return self.case_detail(run, case_id)

    def traces(self, run: str, case_id: str) -> List[Dict[str, Any]]:
        """What each repeat did, from its agent log: skills read, what it
        looked at, tool calls, what it said and what was refused."""
        _, items = self.case_runs(run, case_id)
        out = []
        for folder, (result, _) in items:
            got = trace.read_run(folder)
            out.append(
                {
                    "repeat": result.get("repeat"),
                    "skills": got.skills,
                    "looked_at": got.looked_at,
                    "tools": got.tools.most_common(),
                    "said": got.said,
                    "failed": got.failed,
                    "has_log": (folder / trace.AGENT_LOG).is_file(),
                }
            )
        return out

    def undo(self, run: str, case_id: str) -> Dict[str, Any]:
        case, _ = self.case_runs(run, case_id)
        try:
            review.undo(case, run=run)
        except review.SettleError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e
        return self.case_detail(run, case_id)


def _last(case: Case) -> Optional[Dict[str, Any]]:
    last = review.last_settled(case)
    return {k: last.get(k) for k in ("id", "action")} if last else None


def did(score: Dict[str, Any]) -> str:
    """What one repeat did, in a few words, from its score's details."""
    task = tasks.get(score.get("task"))
    return task.summary(score.get("details") or {}) if task else ""


def _now_scores(case: Case, answer: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [s.to_dict() for s in score_case(case, answer or {})]


def _now(case: Case, answer: Optional[Dict[str, Any]]) -> List[str]:
    """A repeat's results, scored with the case's key as it is now."""
    return [s.result for s in score_case(case, answer or {})]


def _key_text(case: Case) -> str:
    task = tasks.get(case.task)
    return task.key_text(case.key) if task and task.key_text else ""


# Disagreements drawn in the page: a plain crop, the marks laid over it in
# the browser, and a click on it places the key.
POINT_KINDS = ("point", "usable", "extra", "missed", "square")


def _view(
    case: Case, item: Dict[str, Any], runs: List[visual.Run]
) -> Optional[Dict[str, Any]]:
    """The crop (image px) the item's picture shows and the marks on it."""
    if item["kind"] not in POINT_KINDS:
        return None
    marks: List[Dict[str, Any]] = []
    if case.task == "grid-squares-static":
        pitch = float(case.key.get("pitch_px") or 100)
        half, radius = pitch * 1.5, pitch / 3
        for sq in case.key.get("squares") or []:
            marks.append(
                {
                    "x": sq["x_px"],
                    "y": sq["y_px"],
                    "kind": "optional" if sq.get("optional") else "key",
                    "r": radius,
                }
            )
        for _result, answer in runs:
            for x, y in review._squares_found(answer):
                marks.append({"x": x, "y": y, "kind": "agent"})
    else:
        size = float(pixel_size_um(case) or 1)
        tol = float(
            case.scoring.get("xy_tolerance_um")
            or case.scoring.get("across_tolerance_um")
            or 1.0
        )
        radius = max(tol / size, 5)
        half = max(radius * 6, 80 if case.task == "site-fm-target-static" else 150)
        key_xy = review.key_point(case)
        if key_xy:
            marks.append({"x": key_xy[0], "y": key_xy[1], "kind": "key", "r": radius})
        for result, answer in runs:
            xy = review._xy(answer or {})
            if xy:
                marks.append(
                    {
                        "x": xy[0],
                        "y": xy[1],
                        "kind": "agent",
                        "repeat": result.get("repeat"),
                    }
                )
    centre = (item.get("x_px"), item.get("y_px"))
    if centre[0] is None:
        centre = review.key_point(case) or next(((m["x"], m["y"]) for m in marks), None)
    if centre is None:
        return None
    x0, y0 = int(centre[0] - half), int(centre[1] - half)
    side = int(2 * half)
    return {"x0": x0, "y0": y0, "x1": x0 + side, "y1": y0 + side, "marks": marks}


def _crop_png(case: Case, view: Dict[str, Any]) -> Optional[bytes]:
    """The view's crop as a grey PNG, padded where it runs off the image."""
    x0, y0, x1, y1 = view["x0"], view["y0"], view["x1"], view["y1"]
    if case.task == "site-fm-target-static":
        mid = ((x0 + x1) / 2, (y0 + y1) / 2)
        crop, extent = visual._stack_crop(case, mid[0], mid[1], (x1 - x0) // 2)
        cx0, cy0 = extent[0], extent[3]
    else:
        name = "fib_image" if case.task == "site-correlation-static" else "overview"
        image = visual._read_image(visual._input(case, name))
        h, w = image.shape
        cx0, cy0 = max(0, x0), max(0, y0)
        crop = image[cy0 : min(h, y1), cx0 : min(w, x1)]
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    if crop.size:
        out[
            cy0 - y0 : cy0 - y0 + crop.shape[0], cx0 - x0 : cx0 - x0 + crop.shape[1]
        ] = visual._stretch(crop)
    picture = Image.fromarray((out * 255).astype(np.uint8))
    if picture.width > 800:
        picture = picture.resize((800, 800))
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG")
    return buffer.getvalue()


def _item_png(
    case: Case, item: Dict[str, Any], runs: List[visual.Run]
) -> Optional[bytes]:
    """A close look at one disagreement: the site or square with the key and
    the agent's picks drawn, the pass the agent stopped after, or the plain
    crop of a point the page draws on."""
    if item["kind"] in POINT_KINDS:
        view = _view(case, item, runs)
        return _crop_png(case, view) if view else None
    if item["kind"] == "site":
        image = visual._read_image(visual._input(case, "overview"))
        x, y = item["x_px"], item["y_px"]
        across, up = selection_task._scale(case)
        tolerance = selection_task.tolerance_um(case, case.key)
        reach = tolerance / across if across else 100
        half = int(max(reach * 3, 250))
        h, w = image.shape
        x0, x1 = max(0, int(x) - half), min(w, int(x) + half)
        y0, y1 = max(0, int(y) - half), min(h, int(y) + half)
        fig, ax = visual._figure(6, 6)
        visual._show(ax, image[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
        if item["kind"] == "site":
            from matplotlib.patches import Ellipse

            for s in case.key.get("good") or []:
                ax.add_patch(
                    Ellipse(
                        (s["x_px"], s["y_px"]),
                        2 * reach,
                        2 * reach * (across / up if up else 1),
                        fill=False,
                        color=visual.KEY,
                        lw=1.5,
                    )
                )
            for _result, answer in runs:
                for pick in (answer or {}).get("picks") or []:
                    try:
                        ax.plot(
                            float(pick["x_px"]),
                            float(pick["y_px"]),
                            "x",
                            color="#b07cff",
                            ms=9,
                            mew=2,
                        )
                    except (KeyError, TypeError, ValueError):
                        continue
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        return base64.b64decode(visual._png(fig))
    if item["kind"] == "stop":
        entry = next(
            (p for p in case.data.get("passes") or [] if p.get("name") == item["pass"]),
            None,
        )
        path = entry and (entry.get("sem") or entry.get("fib"))
        if not path or not (case.path / path).is_file():
            return None
        image, _ = visual._shrink(visual._read_image(case.path / path), 800)
        fig, ax = visual._figure(5, 4)
        visual._show(ax, image)
        ax.set_title(f"after {item['pass']}", fontsize=9)
        return base64.b64decode(visual._png(fig))
    return None


def build_app(
    runs: Optional[Path],
    cases: Optional[Path] = None,
    lab: Optional[Path] = None,
    folder_list: Optional[Path] = None,
) -> FastAPI:
    """The evals server: the saved folder list (*folder_list*, else the
    default file) read again on every request, with *runs*, *cases* and *lab*
    added to it for this server only. Every folder is searched for runs,
    cases and lab runs alike."""
    reviewer = Reviewer(runs, cases)
    listed = folders.Folders([f for f in (runs, cases, lab) if f], folder_list)
    app = FastAPI(title="fibsem evals")
    api = APIRouter(prefix="/evals")

    @api.get("/runs")
    def runs_list():
        return reviewer.runs_list()

    @api.get("/runs/{run}")
    def run_summary(run: str):
        return reviewer.run_summary(run)

    @api.get("/runs/{run}/cases/{case_id}")
    def case_detail(run: str, case_id: str):
        return reviewer.case_detail(run, case_id)

    @api.get("/runs/{run}/cases/{case_id}/figures/{n}.png")
    def figure(run: str, case_id: str, n: int):
        return Response(reviewer.figure(run, case_id, n), media_type="image/png")

    @api.get("/runs/{run}/cases/{case_id}/items/{item_id}.png")
    def item_image(run: str, case_id: str, item_id: str):
        return Response(
            reviewer.item_image(run, case_id, item_id), media_type="image/png"
        )

    @api.post("/runs/{run}/cases/{case_id}/settle")
    def settle(run: str, case_id: str, body: Settle):
        return reviewer.settle(run, case_id, body)

    @api.get("/runs/{run}/cases/{case_id}/traces")
    def traces(run: str, case_id: str):
        return reviewer.traces(run, case_id)

    @api.post("/runs/{run}/cases/{case_id}/undo")
    def undo(run: str, case_id: str):
        return reviewer.undo(run, case_id)

    app.include_router(api)
    app.include_router(folders_router(listed))
    app.include_router(cases_router(listed.all))
    app.include_router(sets_router(listed.all))
    app.include_router(ablations_router(listed.all))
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


def _answer(given: Any) -> Callable[[], List[Path]]:
    """*given* (a folder, folders, or a function that answers them on each
    request) as that function."""
    if callable(given):
        return given
    return lambda: folders.paths(given)


class FolderChange(BaseModel):
    path: str


def holds(folder: Path) -> Dict[str, int]:
    """What the server finds in *folder*: eval runs, cases, lab runs, agent
    sessions and experiments (the Score tab's)."""
    if not folder.is_dir():
        return {"runs": 0, "cases": 0, "lab": 0, "sessions": 0, "experiments": 0}
    return {
        "runs": len(runlog.run_folders(folder)),
        "cases": sum(1 for _ in find_cases(folder)),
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


def sets_router(roots: Any) -> APIRouter:
    """Pinned case sets: list them, make one, add a ready case or take one
    out. A set is found by its name in the listed folders."""
    api = APIRouter(prefix="/evals/sets")
    roots = _answer(roots)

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
                roots(), casesets.home(roots(), body.folder), body.name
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


def ablations_router(roots: Any) -> APIRouter:
    """The Ablations tab's one route: every ablation in the listed folders,
    what it changes, and the runs that used it."""
    api = APIRouter(prefix="/evals/ablations")
    roots = _answer(roots)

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
        folder = next((r for r in found if r.name == "ablations"), None)
        if body.was:
            folder = ablations.find(found, body.was).path.parent
        if folder is None:
            raise HTTPException(
                status_code=409,
                detail="no folder named ablations in the list: add one under Folders",
            )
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
    def image(case_id: str, path: str):
        found = case(case_id)
        return Response(
            doing(lambda: casebook.image_png(found, path)), media_type="image/png"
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
        return casebook.detail(
            doing(lambda: casebook.set_status(found, body.status, body.by))
        )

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
