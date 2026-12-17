"""Eval runs kept and compared across runs, not only within one matrix.

Every ``run`` and ``matrix`` writes ``run.json`` in its folder: its id (random,
never changed: what links name), its label (a readable name, changed at will), when
it started, its setups and the cases it ran. A **setup** is what an agent ran
with: model, effort, ablation, playbook, and the version of the code, skills
and knowledge. Each result carries the hash of the key it was scored on, so a
result is read against its case's key as it is now: rescored when the key has
changed since, with its first score kept beside.

A folder of runs from before ``run.json`` still lists: what it ran is read
from its results.
"""

import hashlib
import json
import secrets
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from fibsem.ai.evals.core import scan
from fibsem.ai.evals.core.cases import Case, find_cases, key_hash, load_case
from fibsem.ai.evals.core.folders import Roots, paths
from fibsem.ai.evals.core.runner import run_answer, run_scores
from fibsem.util.files import write_atomic

__all__ = ["key_hash"]

RUN = "run.json"
RESULT = "result.json"
VERSION_KEYS = ("commit", "skills", "knowledge")


def setup_of(result: Dict[str, Any]) -> Dict[str, Any]:
    """What a result's agent ran with."""
    version = result.get("version") or {}
    ablation = result.get("ablation") or {}
    # Runs from before ablation files named theirs as a "variant", base for none.
    old = (result.get("variant") or {}).get("variant")
    return {
        "model": result.get("model") or "default",
        "effort": result.get("effort"),
        "ablation": ablation.get("name") or (old if old != "base" else None),
        "ablation_hash": ablation.get("hash"),
        "playbook": result.get("playbook"),
        **{key: version.get(key) for key in VERSION_KEYS},
    }


def setup_name(setup: Dict[str, Any], version: bool = True) -> str:
    """A setup as one line: what differs between setups reads first; without
    the commit when *version* is False, to follow one setup across commits."""
    parts = [setup.get("model") or "default"]
    if setup.get("effort"):
        parts.append(str(setup["effort"]))
    if setup.get("ablation"):
        parts.append(str(setup["ablation"]))
    if setup.get("playbook"):
        parts.append(str(setup["playbook"]))
    if version and setup.get("commit"):
        parts.append(f"@{setup['commit']}")
    if version and setup.get("ablation_hash"):
        parts.append(f"#{setup['ablation_hash']}")
    return " ".join(parts)


def start(
    out: Path,
    kind: str,
    label: Optional[str],
    setups: Iterable[Dict[str, Any]],
    cases: Iterable[Case],
    repeats: int,
    case_set: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Write *out*'s run.json, or bring it up to date when the run carries on
    in the same folder: its label (a new one replaces the old), each time it
    was started, and the pinned case set it ran (``set``: name and file)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / RUN
    record: Dict[str, Any] = (
        json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    )
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    record.setdefault("id", secrets.token_hex(4))
    record.setdefault("kind", kind)
    record.setdefault("started", now)
    record.setdefault("label", out.name)
    if label:
        record["label"] = label
    record.setdefault("starts", []).append(now)
    record["setups"] = list(setups)
    record["cases"] = sorted({case.id for case in cases})
    record["repeats"] = repeats
    if case_set:
        record["set"] = case_set
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def results(folder: Path) -> Iterable[Tuple[Path, Dict[str, Any]]]:
    """Every result under *folder*, with its run folder."""
    for path in scan.found(Path(folder)).results:
        try:
            yield path.parent, scan.read_json(path)
        except (OSError, ValueError):
            continue


def _answer(run_folder: Path) -> Dict[str, Any]:
    return run_answer(run_folder) or {}


class Cases:
    """The cases results are read against: those under the cases folders
    (the first folder's, when two hold the same id), else each one where its
    result says it was."""

    def __init__(self, roots: Roots = None):
        self.by_id: Dict[str, Case] = {}
        for root in paths(roots):
            for case in find_cases(root):
                self.by_id.setdefault(case.id, case)

    def find(self, result: Dict[str, Any]) -> Optional[Case]:
        if result.get("case") in self.by_id:
            return self.by_id[result["case"]]
        path = result.get("case_path")
        if path and (Path(path) / "case.yaml").is_file():
            case = load_case(Path(path))
            self.by_id[case.id] = case
            return case
        return None


def now(run_folder: Path, result: Dict[str, Any], cases: Cases) -> Dict[str, Any]:
    """A result read against its case's key as it is now: its scores, and
    whether the key changed since it was scored (``then`` keeps the first
    scores). A run that spent its cap keeps its misses."""
    case = cases.find(result)
    then = result.get("scores") or []
    if case is None:
        return {"scores": then, "key_changed": None, "case_found": False}
    current = key_hash(case)
    scored_on = result.get("key_hash")
    if scored_on == current or result.get("status") == "out_of_budget":
        return {"scores": then, "key_changed": False, "case_found": True}
    scores = [s.to_dict() for s in run_scores(case, _answer(run_folder), result)]
    return {
        "scores": scores,
        # an old result has no hash: it is read again, and only marked when
        # its scores change
        "key_changed": scored_on is not None or _results(scores) != _results(then),
        "then": then,
        "case_found": True,
    }


def _results(scores: List[Dict[str, Any]]) -> List[str]:
    return [s.get("result", "") for s in scores]


def rescore(
    folder: Path, cases_root: Optional[Path] = None, write: bool = False
) -> List[Dict[str, Any]]:
    """Every result under *folder* whose scores differ on its case's key as
    it is now. With *write*, each result scored on another key than its
    case's now is scored on it in its result.json, the scores it had kept
    under ``rescored`` with when and on which key."""
    cases = Cases(cases_root)
    changed = []
    for run_folder, result in results(folder):
        read = now(run_folder, result, cases)
        if read.get("key_changed"):
            changed.append(
                {
                    "case": result.get("case"),
                    "repeat": result.get("repeat"),
                    "setup": setup_name(setup_of(result)),
                    "then": _results(read["then"]),
                    "now": _results(read["scores"]),
                    "folder": str(run_folder),
                }
            )
        if write and "then" in read:
            _write_scores(run_folder, result, read["scores"], cases.find(result))
    return changed


def _write_scores(
    run_folder: Path,
    result: Dict[str, Any],
    scores: List[Dict[str, Any]],
    case: Case,
) -> None:
    before = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "key_hash": result.get("key_hash"),
        "scores": result.get("scores") or [],
    }
    result = {
        **result,
        "scores": scores,
        "key_hash": key_hash(case),
        "rescored": [*(result.get("rescored") or []), before],
    }
    write_atomic(run_folder / RESULT, json.dumps(result, indent=2))


def _headline_hit(scores: List[Dict[str, Any]]) -> bool:
    heads = [s for s in scores if s.get("headline", True)] or scores
    return bool(heads) and all(s.get("result") == "hit" for s in heads)


def run_id(folder: Path, record: Optional[Dict[str, Any]] = None) -> str:
    """A run's id: its run.json's, else (an older folder) one from where it is."""
    if record is None:
        record = _record(Path(folder))
    return (
        record.get("id")
        or hashlib.sha256(str(Path(folder).resolve()).encode()).hexdigest()[:8]
    )


def summarise(folder: Path, cases: Cases) -> Dict[str, Any]:
    """One run folder: its record, and per setup its runs, hits (on the keys
    as they are now), cost and time."""
    folder = Path(folder)
    record = _record(folder)
    by_setup: Dict[str, Dict[str, Any]] = {}
    case_ids = set()
    first = None
    for run_folder, result in results(folder):
        setup = setup_of(result)
        name = setup_name(setup)
        one = by_setup.setdefault(
            name,
            {
                "setup": setup,
                "runs": 0,
                "hits": 0,
                "key_changed": 0,
                "spent_usd": 0.0,
                "seconds": 0.0,
                "tasks": {},
            },
        )
        read = now(run_folder, result, cases)
        hit = _headline_hit(read["scores"])
        one["runs"] += 1
        one["hits"] += hit
        task = one["tasks"].setdefault(
            f"{result.get('task') or '?'}|{result.get('tier') or 'real'}",
            {
                "task": result.get("task"),
                "tier": result.get("tier") or "real",
                "runs": 0,
                "hits": 0,
            },
        )
        task["runs"] += 1
        task["hits"] += hit
        one["key_changed"] += bool(read.get("key_changed"))
        one["spent_usd"] += float(result.get("spent_usd") or 0)
        one["seconds"] += float(result.get("seconds") or 0)
        case_ids.add(result.get("case"))
        stamp = run_folder.joinpath(RESULT).stat().st_mtime
        first = stamp if first is None else min(first, stamp)
    for one in by_setup.values():
        one["tasks"] = sorted(
            one["tasks"].values(), key=lambda t: (t["task"] or "", t["tier"])
        )
        one["spent_usd"] = round(one["spent_usd"], 2)
        one["seconds"] = round(one["seconds"])
    started = record.get("started") or (
        datetime.fromtimestamp(first, timezone.utc).isoformat(timespec="seconds")
        if first
        else None
    )
    return {
        # an older folder has no run.json: its id comes from where it is
        "id": run_id(folder, record),
        "folder": folder.name,
        "path": str(folder),
        "kind": record.get("kind") or "run",
        "label": record.get("label") or folder.name,
        "started": started,
        "cases": sorted(c for c in case_ids if c),
        "repeats": record.get("repeats"),
        "setups": list(by_setup.values()),
        "runs": sum(s["runs"] for s in by_setup.values()),
        "hits": sum(s["hits"] for s in by_setup.values()),
        "spent_usd": round(sum(s["spent_usd"] for s in by_setup.values()), 2),
        "seconds": sum(s["seconds"] for s in by_setup.values()),
        "key_changed": sum(s["key_changed"] for s in by_setup.values()),
        "commits": sorted({s["setup"].get("commit") or "?" for s in by_setup.values()}),
        "tiers": sorted({t["tier"] for s in by_setup.values() for t in s["tasks"]}),
    }


def run_folders(root: Path) -> List[Path]:
    """The runs under *root*: each folder with a run.json, and each older
    folder of results with none above it."""
    root = Path(root)
    if not root.is_dir():
        return []
    return list(scan.derived(root, "run_folders", lambda walked: _runs(root, walked)))


def _runs(root: Path, walked: scan.Found) -> List[Path]:
    marked = {p.parent for p in walked.runs if _is_eval(p)}
    matrices = set(walked.matrices)
    found = set(marked)
    for path in walked.results:
        if any(parent in marked for parent in path.parents):
            continue
        # case/rN/result.json, or cell/case/rN/result.json in an old matrix
        top = path.parents[2]
        if top != root and top.parent / scan.MATRIX in matrices:
            top = top.parent
        found.add(top)
    return sorted(found)


def _is_eval(path: Path) -> bool:
    try:
        return scan.read_json(path).get("kind") != "lab"
    except (OSError, ValueError, AttributeError):
        return False


def _record(folder: Path) -> Dict[str, Any]:
    """*folder*'s run.json, or nothing for an older folder without one."""
    path = folder / RUN
    try:
        return scan.read_json(path) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def run_folders_in(roots: Roots) -> List[Path]:
    """The runs under each of *roots*, each once."""
    found: List[Path] = []
    for root in paths(roots):
        found += [f for f in run_folders(root) if f not in found]
    return found


def list_runs(roots: Roots, cases_roots: Roots = None) -> List[Dict[str, Any]]:
    """Every eval run under *roots*, newest first."""
    cases = Cases(cases_roots)
    runs = [summarise(folder, cases) for folder in run_folders_in(roots)]
    return sorted(runs, key=lambda r: r.get("started") or "", reverse=True)


def by_setup(runs: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Each setup's results across runs and commits, oldest first: a run's
    label, when, its commit, runs and hits, for one setup's trend."""
    found: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for run in runs:
        for one in run["setups"]:
            found[setup_name(one["setup"], version=False)].append(
                {
                    "label": run["label"],
                    "started": run["started"],
                    "commit": one["setup"].get("commit"),
                    "runs": one["runs"],
                    "hits": one["hits"],
                    "tasks": one["tasks"],
                }
            )
    for points in found.values():
        points.sort(key=lambda p: p.get("started") or "")
    return dict(found)


def compare(
    roots: Roots, ids: Iterable[str], cases_roots: Roots = None
) -> Dict[str, Any]:
    """The results of the runs *ids*, pooled by setup, on the keys as they
    are now: per setup its commit, cost and time per case, and per task and
    tier its hits; per case each repeat's pass or fail, with the run it was
    in. Setups in the order their runs were asked for."""
    wanted = list(ids)
    folders = {run_id(f): f for f in run_folders_in(roots)}
    cases = Cases(cases_roots)
    setups: Dict[str, Dict[str, Any]] = {}
    for one_id in wanted:
        folder = folders.get(one_id)
        if folder is None:
            continue
        for run_folder, result in results(folder):
            setup = setup_of(result)
            one = setups.setdefault(
                setup_name(setup),
                {
                    "name": setup_name(setup),
                    "setup": setup,
                    "runs": 0,
                    "spent_usd": 0.0,
                    "seconds": 0.0,
                    "tasks": {},
                    "cases": {},
                },
            )
            read = now(run_folder, result, cases)
            hit = _headline_hit(read["scores"])
            one["runs"] += 1
            one["spent_usd"] += float(result.get("spent_usd") or 0)
            one["seconds"] += float(result.get("seconds") or 0)
            tier = result.get("tier") or "real"
            task = one["tasks"].setdefault(
                f"{result.get('task')}|{tier}",
                {"task": result.get("task"), "tier": tier, "runs": 0, "hits": 0},
            )
            task["runs"] += 1
            task["hits"] += hit
            case = one["cases"].setdefault(
                result.get("case"),
                {
                    "case": result.get("case"),
                    "task": result.get("task"),
                    "tier": tier,
                    "repeats": [],
                },
            )
            case["repeats"].append(
                {
                    "run": one_id,
                    "repeat": result.get("repeat"),
                    "hit": hit,
                    "key_changed": bool(read.get("key_changed")),
                }
            )
    out = []
    for one in setups.values():
        n_cases = len(one["cases"]) or 1
        out.append(
            {
                **{k: one[k] for k in ("name", "setup", "runs")},
                "spent_per_case_usd": round(one["spent_usd"] / n_cases, 2),
                "seconds_per_run": round(one["seconds"] / (one["runs"] or 1)),
                "tasks": sorted(
                    one["tasks"].values(), key=lambda t: (t["tier"], t["task"] or "")
                ),
                "cases": sorted(one["cases"].values(), key=lambda c: c["case"] or ""),
            }
        )
    commits = sorted({s["setup"].get("commit") or "?" for s in out})
    return {
        "runs": [i for i in wanted if i in folders],
        "setups": out,
        "commits": commits,
    }
