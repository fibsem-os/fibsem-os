"""The Runs pages of ``python -m fibsem.ai.evals serve``: each run, its cases
with every setup side by side, one case with every repeat drawn on its
picture, and one repeat's whole log. Read only: a key is changed in the
Cases page, never here.

A run is what ``runlog`` lists (a run or matrix folder), named in links by
its id; its repeats are grouped by setup (``runlog.setup_of``) and scored on
the keys as they are now (``runlog.now``).
"""

import base64
import functools
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from fibsem.ai.evals import tasks
from fibsem.ai.evals.core import folders, review, runlog, scan, trace, visual
from fibsem.ai.evals.core.cases import Case, case_brief, input_paths
from fibsem.ai.evals.core.runner import ANSWER, RESULT
from fibsem.ai.evals.sim import live_runs as live
from fibsem.ai.evals.tasks.milling_polishing.task import stop_board
from fibsem.util import timestamps

# One repeat: its folder and its (result, answer).
Repeat = Tuple[Path, visual.Run]
# How long the cases read for a page are kept before they are read again.
CASES_FOR = 5.0  # s
# A tool result's text and a said line are cut to this many characters.
CUT = 400


def _names(setups: List[Dict[str, Any]]) -> List[str]:
    """Each setup's name, with its commit only when the setups differ in it."""
    commits = {one.get("commit") for one in setups}
    return [runlog.setup_name(one, version=len(commits) > 1) for one in setups]


def outcome(results: List[str]) -> str:
    """A repeat's result in a word: pass when every part hit, else the first
    part's miss as scored (miss is shown as fail)."""
    if results and all(r == "hit" for r in results):
        return "pass"
    first = next((r for r in results if r != "hit"), "fail")
    return "fail" if first == "miss" else first


class Runs:
    """The runs under the runs folders and the cases they were scored on.
    *roots* and *cases* are folders, or functions that answer them on each
    call (the server's folder list)."""

    def __init__(self, roots: Any, cases: Any):
        self._roots = roots if callable(roots) else (lambda: roots)
        self._case_roots = cases if callable(cases) else (lambda: cases)
        self._read: Tuple[float, List[Path], Optional[runlog.Cases]] = (0.0, [], None)

    @property
    def cases(self) -> runlog.Cases:
        """The cases, read again when the folders change or after a few
        seconds, so a key edited on the Cases page shows here too."""
        at, roots, cases = self._read
        now = folders.paths(self._case_roots())
        if cases is None or now != roots or time.monotonic() - at > CASES_FOR:
            cases = runlog.Cases(now)
            self._read = (time.monotonic(), now, cases)
        return cases

    def folders(self) -> List[Path]:
        return runlog.run_folders_in(self._roots())

    def save_rescored(self, run: str) -> Dict[str, Any]:
        """Write the run's scores on today's keys into its results."""
        changed = runlog.rescore(
            self.folder(run), folders.paths(self._case_roots()), write=True
        )
        self._read = (0.0, [], None)
        return {"saved": len(changed)}

    def folder(self, run: str) -> Path:
        """The run named *run*: its id, or its folder's name."""
        for folder in self.folders():
            if folder.name == run or runlog.run_id(folder) == run:
                return folder
        raise HTTPException(status_code=404, detail=f"no run {run!r}")

    def setups(self, run: Path) -> List[Tuple[str, Dict[str, List[Repeat]]]]:
        """(name, each case's repeats) per setup of *run*, in a fixed order."""
        groups: Dict[str, Tuple[Dict[str, Any], Dict[str, List[Repeat]]]] = {}
        for case_id, items in visual.load_runs(run).items():
            for item in items:
                setup = runlog.setup_of(item[1][0])
                key = json.dumps(setup, sort_keys=True, default=str)
                groups.setdefault(key, (setup, {}))[1].setdefault(case_id, []).append(
                    item
                )
        ordered = [groups[k] for k in sorted(groups)]
        return list(zip(_names([s for s, _ in ordered]), [g for _, g in ordered]))

    def titles(self, runs: List[str]) -> Dict[str, str]:
        """Each run's label from its run.json, else its folder's name."""
        out = {}
        for run in runs:
            folder = self.folder(run)
            try:
                record = json.loads((folder / runlog.RUN).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                record = {}
            out[run] = record.get("label") or folder.name
        return out

    def scored(self, folder: Path, result: Dict[str, Any]) -> Dict[str, Any]:
        return runlog.now(folder, result, self.cases)

    # --- the pages ----------------------------------------------------------

    def run(self, name: str) -> Dict[str, Any]:
        folder = self.folder(name)
        setups = self.setups(folder)
        ids = sorted({c for _, g in setups for c in g})
        rows = []
        for case_id in ids:
            cells, flagged, task = [], False, "?"
            for _, group in setups:
                items = group.get(case_id, [])
                case = self.cases.find(items[0][1][0]) if items else None
                if case is None:
                    cells.append([])
                    continue
                task = case.task
                cells.append([self.outcome(f, r) for f, (r, _) in items])
                pairs = [r for _, r in items]
                flagged = flagged or bool(review.disagreements(case, pairs))
            rows.append({"id": case_id, "task": task, "cells": cells, "flag": flagged})
        results = [r for _, g in setups for items in g.values() for _, (r, _) in items]
        record = runlog.summarise(folder, self.cases)
        return {
            "id": record["id"],
            "folder": folder.name,
            "label": record["label"],
            "started": record["started"],
            "setups": [n for n, _ in setups],
            "cost_usd": round(sum(float(r.get("spent_usd") or 0) for r in results), 2),
            "seconds": round(sum(float(r.get("seconds") or 0) for r in results)),
            "cases": rows,
        }

    def outcome(self, folder: Path, result: Dict[str, Any]) -> str:
        return outcome(
            [s.get("result", "") for s in self.scored(folder, result)["scores"]]
        )

    def repeats(
        self, runs: List[str], case_id: str
    ) -> Tuple[Case, List[Tuple[str, str, Repeat]]]:
        """(run, setup, repeat) for every repeat of *case_id* in *runs*, and
        the case."""
        found = []
        for name in runs:
            for setup, group in self.setups(self.folder(name)):
                found += [(name, setup, item) for item in group.get(case_id, [])]
        if not found:
            raise HTTPException(status_code=404, detail=f"no case {case_id!r}")
        case = self.cases.find(found[0][2][1][0])
        if case is None:
            raise HTTPException(
                status_code=404,
                detail=f"case {case_id!r} not found: start serve with --cases",
            )
        return case, found

    def case_detail(self, runs: List[str], case_id: str) -> Dict[str, Any]:
        case, found = self.repeats(runs, case_id)
        titles = self.titles(runs)
        setups = list(dict.fromkeys(_label(r, s, runs, titles) for r, s, _ in found))
        rows = []
        for run, setup, (folder, (result, _)) in found:
            read = self.scored(folder, result)
            scores = read["scores"]
            rows.append(
                {
                    "run": run,
                    "setup": _label(run, setup, runs, titles),
                    "colour": setups.index(_label(run, setup, runs, titles)),
                    "repeat": result.get("repeat"),
                    "folder": folder.relative_to(self.folder(run)).as_posix(),
                    "result": outcome([s["result"] for s in scores]),
                    "answer": "; ".join(d for d in (_did(s) for s in scores) if d),
                    "cost_usd": float(result.get("spent_usd") or 0),
                    "seconds": float(result.get("seconds") or 0),
                    "turns": result.get("turns"),
                    "tokens": _tokens(result),
                    "status": result.get("status"),
                    "key_changed": bool(read.get("key_changed")),
                }
            )
        pairs = [item[1] for _, _, item in found]
        return {
            "id": case.id,
            "task": case.task,
            "task_text": getattr(tasks.get(case.task), "title", case.task),
            "key_text": _key_text(case),
            "brief": case_brief(case),
            "setups": setups,
            "repeats": rows,
            "flag": len(review.disagreements(case, pairs)),
            "live": visual.live_rows(case, pairs),
            "figures": [str(name) for name in case.parts]
            if case.parts
            else [case.task],
            "board": _board(case, [item[1][1] for _, _, item in found]),
        }

    def figure(
        self, runs: List[str], case_id: str, n: int, only: Optional[int] = None
    ) -> bytes:
        """Figure *n* of the case with every repeat, or with repeat *only*
        (its row on the case page) in its setup's colour."""
        case, found = self.repeats(runs, case_id)
        titles = self.titles(runs)
        name = (
            "figures",
            tuple(runs),
            case_id,
            only,
            tuple(titles.items()),
            _drawn_from(case, [item[0] for _, _, item in found]),
        )
        figures = scan.picture(
            name, lambda: self._figures(case, found, runs, titles, only)
        )
        if n >= len(figures) or not figures[n]:
            raise HTTPException(status_code=404, detail="no figure")
        return figures[n]

    def _figures(self, case, found, runs, titles, only) -> List[bytes]:
        """Every figure of the case, as PNGs (empty for one not drawn)."""
        labels = [_label(r, s, runs, titles) for r, s, _ in found]
        order = list(dict.fromkeys(labels))
        groups = [order.index(label) for label in labels]
        names = order
        if only is not None:
            if not 0 <= only < len(found):
                raise HTTPException(status_code=404, detail="no such repeat")
            group = groups[only]
            names = [""] * len(order)
            names[group] = f"{labels[only]} r{found[only][2][1][0].get('repeat')}"
            found, groups = [found[only]], [group]
        figures = visual.case_figures(
            case,
            [item[1] for _, _, item in found],
            groups=groups,
            names=names,
            strip=_board(case, []) is None,
        )
        return [base64.b64decode(png) if png else b"" for _, png in figures]

    def pass_image(self, run: str, case_id: str, n: int, beam: str, most: int) -> bytes:
        """Pass *n*'s *beam* image of the case, at most *most* px wide."""
        case, _ = self.repeats([run], case_id)
        passes = case.data.get("passes") or []
        if beam not in ("sem", "fib") or not 0 <= n < len(passes):
            raise HTTPException(status_code=404, detail="no such pass image")
        path = (case.path / str(passes[n].get(beam) or "")).resolve()
        if case.path.resolve() not in path.parents or not path.is_file():
            raise HTTPException(status_code=404, detail="no such pass image")
        most = max(64, min(most, 2000))
        return scan.picture(
            ("pass", scan.stamp(path), most), lambda: _pass_png(path, most)
        )

    def repeat_folder(self, run: str, path: str) -> Path:
        base = self.folder(run)
        folder = (base / path).resolve()
        if base not in folder.parents or not (folder / RESULT).is_file():
            raise HTTPException(status_code=404, detail=f"no repeat {path!r}")
        return folder

    def trace(self, run: str, path: str) -> Dict[str, Any]:
        folder = self.repeat_folder(run, path)
        got = trace.read_run(folder)
        result = json.loads((folder / RESULT).read_text())
        return {
            "skills": list(dict.fromkeys(got.skills)),
            "tools": got.tools.most_common(),
            "images": len(got.looked_at),
            "said": got.said[-1] if got.said else "",
            "failed": got.failed,
            "turns": result.get("turns"),
            "tokens": _tokens(result),
            "has_log": (folder / trace.TRANSCRIPT).is_file(),
        }

    def log(self, run: str, path: str) -> Dict[str, Any]:
        folder = self.repeat_folder(run, path)
        result = json.loads((folder / RESULT).read_text())
        entries = [
            {k: v for k, v in entry.items() if k != "_images"}
            for entry in _log_of(scan.stamp(folder / trace.TRANSCRIPT))
        ]
        return {
            "repeat": result.get("repeat"),
            "status": result.get("status"),
            "cost_usd": float(result.get("spent_usd") or 0),
            "seconds": float(result.get("seconds") or 0),
            "turns": result.get("turns"),
            "tokens": _tokens(result),
            "commit": (result.get("version") or {}).get("commit"),
            "entries": entries,
        }

    def log_image(self, run: str, path: str, n: int) -> Response:
        folder = self.repeat_folder(run, path)
        entries = _log_of(scan.stamp(folder / trace.TRANSCRIPT))
        images = [image for entry in entries for image in entry.get("_images", [])]
        if n >= len(images):
            raise HTTPException(status_code=404, detail="no image")
        media, data = images[n]
        return Response(base64.b64decode(data), media_type=media)


@functools.lru_cache(maxsize=8)
def _log_of(stamp: Tuple[str, int, int]) -> List[Dict[str, Any]]:
    """`full_log` of the transcript *stamp* names, read once while it is
    unchanged: the log and each of its images are asked for one by one.
    Shared between callers: never change it in place."""
    return list(full_log(Path(stamp[0])))


def _pass_png(path: Path, most: int) -> bytes:
    from PIL import Image

    image, _ = visual._shrink(visual._read_shown(path), most)
    pixels = (visual._stretch(image) * 255).astype("uint8")
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def _drawn_from(case: Case, repeats: List[Path]) -> Tuple:
    """What a case's figure is drawn from, each file with when it changed:
    the case and its inputs, and each repeat's result, answer and record."""
    files = [case.path / "case.yaml"]
    files += [case.path / rel for rel in input_paths(case)]
    for folder in repeats:
        files += [folder / RESULT, folder / "work" / ANSWER, folder / live.RECORD]
    return tuple(scan.stamp(f) for f in files)


def _board(case: Case, answers: List[Optional[Dict[str, Any]]]) -> Optional[Dict]:
    """The polishing board of a whole-case polishing stop: its passes, the
    key's stop, and where each answer stopped; else None."""
    if case.task != "milling-polishing-static" or case.parts:
        return None
    return stop_board(case, answers)


def _label(run: str, setup: str, runs: List[str], titles: Dict[str, str]) -> str:
    """A setup's name, and its run's label when more than one run is shown."""
    return setup if len(runs) == 1 else f"{setup} ({titles.get(run, run)})"


def _did(score: Dict[str, Any]) -> str:
    task = tasks.get(score.get("task"))
    text = task.summary(score.get("details") or {}) if task else ""
    return (f"{score['part']}: " if score.get("part") and text else "") + text


def _tokens(result: Dict[str, Any]) -> Optional[int]:
    """A repeat's tokens in all: the result keeps them by kind (input,
    output, cache reads and writes)."""
    tokens = result.get("tokens")
    if isinstance(tokens, dict):
        return sum(int(v or 0) for v in tokens.values())
    return int(tokens) if isinstance(tokens, (int, float)) else None


def _key_text(case: Case) -> str:
    task = tasks.get(case.task)
    return task.key_text(case.key) if task and task.key_text else ""


def _cut(text: str, lines: bool = False) -> str:
    """*text* on one line (or, with *lines*, its line breaks kept), cut to
    CUT characters."""
    text = str(text).strip() if lines else " ".join(str(text).split())
    return text if len(text) <= CUT else text[: CUT - 3] + "..."


def _arguments(value: Any) -> str:
    if not isinstance(value, dict):
        return ""
    return _cut(
        ", ".join(f"{k}={json.dumps(v, default=str)}" for k, v in value.items())
    )


def full_log(path: Path) -> Iterator[Dict[str, Any]]:
    """A repeat's transcript as one timeline: what the agent said and each
    tool call with its result, a subagent's steps marked as such. Each
    entry's time is seconds from the first; its images (media type, base64)
    are under ``_images``, numbered across the log."""
    if not path.is_file():
        return
    start = None
    calls: Dict[str, Dict[str, Any]] = {}
    pending: List[Dict[str, Any]] = []
    image_count = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        message = entry.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        at = timestamps.to_datetime(entry.get("timestamp"))
        if at is not None and start is None:
            start = at
        seconds = (at - start).total_seconds() if at and start else None
        side = bool(entry.get("isSidechain"))
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if entry.get("type") == "assistant" and kind == "text":
                text = str(block.get("text", "")).strip()
                if text:
                    pending.append(
                        {
                            "at": seconds,
                            "kind": "said",
                            "text": _cut(text, lines=True),
                            "side": side,
                        }
                    )
            elif entry.get("type") == "assistant" and kind == "tool_use":
                step = {
                    "at": seconds,
                    "kind": "call",
                    "text": f"{trace.tool_name(str(block.get('name', '')))}({_arguments(block.get('input'))})",
                    "detail": "",
                    "images": [],
                    "side": side,
                    "_images": [],
                }
                calls[str(block.get("id"))] = step
                pending.append(step)
            elif entry.get("type") == "user" and kind == "tool_result":
                step = calls.get(str(block.get("tool_use_id")))
                if step is None:
                    continue
                result = block.get("content")
                parts = result if isinstance(result, list) else [result]
                texts = []
                for part in parts:
                    if isinstance(part, dict) and part.get("type") == "image":
                        source = part.get("source") or {}
                        if source.get("type") == "base64" and source.get("data"):
                            step["_images"].append(
                                (source.get("media_type", "image/png"), source["data"])
                            )
                            step["images"].append(image_count)
                            image_count += 1
                    elif isinstance(part, dict):
                        texts.append(str(part.get("text", "")))
                    elif part:
                        texts.append(str(part))
                step["detail"] = _cut(" ".join(texts))
                if block.get("is_error"):
                    step["kind"] = "refused"
        yield from pending
        pending = []


def runs_router(runs: Runs) -> APIRouter:
    router = APIRouter(prefix="/evals/results")

    def names(run: str, also: Optional[str]) -> List[str]:
        return [run, *[n for n in (also or "").split(",") if n and n != run]]

    @router.get("/{run}")
    def run(run: str):
        return runs.run(run)

    @router.post("/{run}/rescore")
    def save_rescored(run: str):
        return runs.save_rescored(run)

    @router.get("/{run}/cases/{case_id}")
    def case(run: str, case_id: str, also: Optional[str] = Query(None)):
        return runs.case_detail(names(run, also), case_id)

    @router.get("/{run}/cases/{case_id}/figures/{n}.png")
    def figure(
        run: str,
        case_id: str,
        n: int,
        also: Optional[str] = Query(None),
        only: Optional[int] = Query(None),
    ):
        png = runs.figure(names(run, also), case_id, n, only)
        return Response(png, media_type="image/png")

    @router.get("/{run}/cases/{case_id}/passes/{n}/{beam}.png")
    def pass_image(run: str, case_id: str, n: int, beam: str, width: int = 400):
        png = runs.pass_image(run, case_id, n, beam, width)
        return Response(png, media_type="image/png")

    @router.get("/{run}/repeat/trace")
    def repeat_trace(run: str, path: str):
        return runs.trace(run, path)

    @router.get("/{run}/repeat/log")
    def repeat_log(run: str, path: str):
        return runs.log(run, path)

    @router.get("/{run}/repeat/log/images/{n}")
    def repeat_image(run: str, path: str, n: int):
        return runs.log_image(run, path, n)

    return router
