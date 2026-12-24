"""Starting a matrix from the eval server's page.

The page's New run dialog names a pinned case set, the models, the ablations,
the repeats, each run's spending cap and time limit; `plan` says what that would run and
the most it could spend, and `start` runs the same ``python -m fibsem.ai.evals
matrix`` command a person would type, as a process of its own, so it carries
on if the server stops. The run goes in a new folder in the listed folder
named ``runs``, and shows on the Runs tab as it fills. Its ``launch.json``
keeps the process and the command, so the page can say whether it still runs
and stop it. The agent finds its key as it does from a terminal; the page never
sees it.
"""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from fibsem import paths as fibsem_paths
from fibsem.ai.agent.harness.settings import EFFORTS
from fibsem.ai.evals.core import ablations, casesets
from fibsem.ai.evals.core.cases import find_cases
from fibsem.ai.evals.core.folders import Roots, paths
from fibsem.ai.evals.core.matrix import MATRIX
from fibsem.ai.evals.core.runner import API_ERROR, RESULT, RunConfig, code_version
from fibsem.util import process, timestamps

LAUNCH = "launch.json"
LOG = "launch.log"
RUNS_FOLDER = "runs"
# Full ids, not aliases: an alias moves to the next model when one ships, and
# a run should record the model that ran.
MODELS = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-2",
)
# The matrix's report, written when every run has ended.
DONE = "matrix.md"
# Runs this server started, kept so an ended one is reaped and not taken
# for running.
_started: Dict[int, subprocess.Popen] = {}


class LaunchError(ValueError):
    """A run the page can't start, said why."""


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def runs_home(roots: Roots) -> Path:
    """Where a new run's folder goes: the listed folder named ``runs``."""
    for root in paths(roots):
        if root.name == RUNS_FOLDER:
            return root
    raise LaunchError("add a folder named runs to the list: new runs go there")


def _cases_root(roots: Roots, case_set: casesets.CaseSet, drafts: bool) -> tuple:
    """The listed folder holding every case of *case_set*, the cases that
    run, and the drafts left out."""
    wanted = set(case_set.ids)
    for root in paths(roots):
        cases = [c for c in find_cases(root) if c.id in wanted]
        if {c.id for c in cases} >= wanted:
            left = [] if drafts else casesets.drafts_in(case_set, cases)
            return root, casesets.choose(case_set, cases, drafts), left
    raise LaunchError(f"no listed folder holds every case of the set {case_set.name}")


# Each run at once has its own App Server and agent, so the computer and the
# API rate limit set the ceiling.
MOST_JOBS = 8


def plan(roots: Roots, ask: Dict[str, Any]) -> Dict[str, Any]:
    """What *ask* would run: its cases, cells, runs and the most it could
    spend, the command, and its folder; refused with the reason when it
    can't start."""
    models = [m for m in ask.get("models") or [] if m]
    if not models:
        raise LaunchError("pick a model")
    repeats = int(ask.get("repeats") or 3)
    budget = float(ask.get("budget_usd") or 3.0)
    jobs = int(ask.get("jobs") or 1)
    # 0 or none: the matrix's own default (its --timeout-min)
    timeout_min = float(ask.get("timeout_min") or 0)
    effort = str(ask.get("effort") or "")
    drafts = bool(ask.get("drafts"))
    if effort and effort not in EFFORTS:
        raise LaunchError(f"effort is one of {', '.join(EFFORTS)}")
    if repeats < 1 or budget <= 0:
        raise LaunchError("repeats and the cap must be above nothing")
    if not 1 <= jobs <= MOST_JOBS:
        raise LaunchError(f"runs at once go from 1 to {MOST_JOBS}")
    if timeout_min < 0:
        raise LaunchError("the time limit must be above nothing")
    try:
        case_set = casesets.find(roots, str(ask.get("set") or ""))
        root, cases, left_out = _cases_root(roots, case_set, drafts)
        if not cases:
            raise LaunchError(
                f"the set {case_set.name} has no ready cases: include drafts"
            )
        chosen = [ablations.find(roots, n) for n in ask.get("ablations") or []]
    except (casesets.SetError, ablations.AblationError) as e:
        raise LaunchError(str(e)) from e
    columns = max(len(chosen), 1)
    each = sum(float(c.data.get("budget_usd") or budget) for c in cases)
    label = str(ask.get("label") or "").strip()
    name = _slug(label) or f"{case_set.name}-{timestamps.now():%Y%m%d-%H%M}"
    out = runs_home(roots) / name
    if out.exists():
        raise LaunchError(f"there is already a run folder {name}: give another name")
    command = [
        sys.executable,
        "-m",
        "fibsem.ai.evals",
        "matrix",
        str(root),
        "--out",
        str(out),
        "--set",
        case_set.name,
        "--models",
        ",".join(models),
        "--repeats",
        str(repeats),
        "--budget-usd",
        f"{budget:g}",
    ]
    if jobs > 1:
        command += ["--jobs", str(jobs)]
    if effort:
        command += ["--effort", effort]
    if timeout_min:
        command += ["--timeout-min", f"{timeout_min:g}"]
    if drafts:
        command += ["--drafts"]
    if chosen:
        command += ["--ablations", ",".join(a.name for a in chosen)]
    if label:
        command += ["--label", label]
    changed = code_version(fibsem_paths.state_root() / "knowledge").get("changed")
    return {
        "set": case_set.name,
        "cases": len(cases),
        "left_out": len(left_out),
        "cells": len(models) * columns,
        "runs": len(cases) * len(models) * columns * repeats,
        "most_usd": round(each * len(models) * columns * repeats, 2),
        "out": str(out),
        "command": command,
        "refused": "the checkout has uncommitted changes: commit or stash them"
        if changed
        else None,
    }


def _group() -> Dict[str, Any]:
    """Start the run in a process group of its own, so it and the App Servers
    and agents it starts stop together."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def start(roots: Roots, ask: Dict[str, Any]) -> Dict[str, Any]:
    """Start the run *ask* plans, unless it is refused; its plan."""
    planned = plan(roots, ask)
    if planned["refused"]:
        raise LaunchError(planned["refused"])
    out = Path(planned["out"])
    out.mkdir(parents=True)
    with open(out / LOG, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            planned["command"],
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            **_group(),
        )
    _started[proc.pid] = proc
    record = {
        "pid": proc.pid,
        "started_at": process.process_started(proc.pid),
        "started": timestamps.now_iso(),
        "runs": planned["runs"],
        "most_usd": planned["most_usd"],
        "jobs": int(ask.get("jobs") or 1),
        "command": planned["command"],
    }
    (out / LAUNCH).write_text(json.dumps(record, indent=2), encoding="utf-8")
    return planned


def _last_line(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return next((x.strip() for x in reversed(lines) if x.strip()), "")


def _runs(record: Dict[str, Any]) -> bool:
    pid = record.get("pid")
    if pid in _started:
        return _started[pid].poll() is None
    return process.same_process(pid, record.get("started_at"))


# A run's folder in a matrix: <setup>/<case>/r<repeat>; one set aside to run
# again is r1.stopped or r1.api-error, and isn't counted.
_REPEAT = re.compile(r"r(\d+)")


def _repeats(out: Path) -> List[Path]:
    return [p for p in out.glob("*/*/r*") if p.is_dir() and _REPEAT.fullmatch(p.name)]


def _result(folder: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads((folder / RESULT).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _since(folder: Path) -> float:
    """When the run in *folder* started: the folder's birth where the system
    keeps it, else the oldest of the files it starts with."""
    stat = folder.stat()
    born = getattr(stat, "st_birthtime", None)
    if born:
        return float(born)
    times = [stat.st_mtime]
    for name in ("home", "work", "server.log"):
        try:
            times.append((folder / name).stat().st_mtime)
        except OSError:
            pass
    return min(times)


def _columns(out: Path) -> Dict[str, str]:
    """Each setup folder's ablation (or playbook), from the matrix record's
    ``setups`` (its ``cells`` lists only their names)."""
    try:
        setups = json.loads((out / MATRIX).read_text(encoding="utf-8"))["setups"]
        return {name: str(c.get("column") or name) for name, c in setups.items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _progress(out: Path, record: Dict[str, Any], running: bool) -> Dict[str, Any]:
    """What the runs have spent, their API errors, the time left at the pace
    so far, and the runs going now with how long each has run."""
    results, going = [], []
    for folder in _repeats(out):
        result = _result(folder)
        if result is not None:
            results.append(result)
        elif running:
            going.append(folder)
    jobs = int(record.get("jobs") or _jobs(record.get("command") or []) or 1)
    seconds = [float(r["seconds"]) for r in results if r.get("seconds")]
    left = max(int(record.get("runs") or 0) - len(results), 0)
    eta = (
        round(sum(seconds) / len(seconds) * left / jobs)
        if running and seconds and left
        else None
    )
    columns, now = _columns(out), time.time()
    going.sort(key=_since)
    return {
        "finished": len(results),
        "spent_usd": round(sum(float(r.get("spent_usd") or 0) for r in results), 2),
        "api_errors": sum(1 for r in results if r.get("status") == API_ERROR),
        "left_s": eta,
        "now": [
            {
                "case": f.parent.name,
                "column": columns.get(f.parent.parent.name, f.parent.parent.name),
                "repeat": int(f.name[1:]),
                "for_s": round(now - _since(f)),
            }
            for f in going[-jobs:]
        ],
    }


def _jobs(command: List[str]) -> Optional[int]:
    if "--jobs" in command:
        try:
            return int(command[command.index("--jobs") + 1])
        except (IndexError, ValueError):
            return None
    return None


def state(out: Path) -> Optional[Dict[str, Any]]:
    """A run started from the page: running, done or ended early, how far it
    has got, and the log's last line; None for a run started elsewhere."""
    try:
        record = json.loads((out / LAUNCH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    running = _runs(record)
    done = (out / DONE).is_file()
    return {
        "out": str(out),
        "name": out.name,
        "state": "running" if running else "done" if done else "ended",
        "runs": record.get("runs"),
        "most_usd": record.get("most_usd"),
        "started": record.get("started"),
        "said": _last_line(out / LOG),
        **_progress(out, record, running),
    }


def running(roots: Roots) -> List[Dict[str, Any]]:
    """Every run started from the page that still runs, newest first."""
    try:
        home = runs_home(roots)
    except LaunchError:
        return []
    found = [state(p) for p in home.iterdir() if (p / LAUNCH).is_file()]
    live = [s for s in found if s and s["state"] == "running"]
    return sorted(live, key=lambda s: s["started"] or "", reverse=True)


def stop(roots: Roots, name: str) -> Dict[str, Any]:
    """Stop the page-started run *name* and everything it started."""
    out = runs_home(roots) / name
    try:
        record = json.loads((out / LAUNCH).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise LaunchError(f"no run {name} started from this page") from e
    pid = record.get("pid")
    if _runs(record):
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        else:
            try:
                os.killpg(pid, signal.SIGTERM)
            except OSError:
                pass
    return state(out) or {}


class Ask(BaseModel):
    set: str = ""
    models: List[str] = []
    ablations: List[str] = []
    repeats: int = 3
    budget_usd: float = 3.0
    jobs: int = 1
    timeout_min: float = 0.0  # 0: the matrix's default time limit
    effort: str = ""  # empty: the model's own default
    drafts: bool = False  # run cases not yet ready, scored once keyed
    label: str = ""


def router(roots: Callable[[], Roots]) -> APIRouter:
    """The New run dialog's routes: plan, start, the runs still running, and
    stop."""
    api = APIRouter(prefix="/evals/launch")

    def refused(do):
        try:
            return do()
        except LaunchError as e:
            raise HTTPException(status_code=409, detail=str(e)) from e

    @api.get("")
    def listing():
        return {
            "running": running(roots()),
            "models": list(MODELS),
            "efforts": list(EFFORTS),
            # the time limit a run gets when the dialog leaves it empty
            "timeout_min": RunConfig.timeout_s / 60,
        }

    @api.post("/plan")
    def planned(ask: Ask):
        return refused(lambda: plan(roots(), ask.model_dump()))

    @api.post("/start")
    def started(ask: Ask):
        return refused(lambda: start(roots(), ask.model_dump()))

    @api.post("/{name}/stop")
    def stopped(name: str):
        return refused(lambda: stop(roots(), name))

    return api
