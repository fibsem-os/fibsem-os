"""Lab runs: real AutoLamella runs on a microscope, each made into one folder
holding ``run.json`` (what ran and its numbers) and ``review.jsonl`` (the
review list it was graded on). The numbers come from the experiment's task
history and that list, so nothing new is recorded during a run.

- **A site tried** is one whose Setup started. An experiment written before
  tasks carried their type counts any site with a task run.
- **A good site** is one whose ``site-outcome`` item was accepted; a rejected
  one failed; one with no answer is not graded yet.
- **Time** is task time only: each run's start to end, added up. The grid's
  own tasks are screening; a site's are its own. Hand grid swaps and pauses
  between tasks do not count.

An agent run's list is the session's (``review-<session id>.jsonl``). A run
with no agent has no list: its grades come from a small YAML file of site
name to ``good`` or ``failed: why``, turned into ``site-outcome`` items in the
same format, so every run is read one way.
"""

import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

from fibsem.ai.evals.core import scan
from fibsem.applications.autolamella.structures import Experiment
from fibsem.server.agent.review import same, scores

RUN = "run.json"
REVIEW = "review.jsonl"
OUTCOME = "site-outcome"
SETUP = "SELECT_MILLING_POSITION"
VERDICTS = ("good", "rework", "failed")


class LabRunError(RuntimeError):
    pass


def _seconds(runs: Iterable[Any]) -> float:
    total = 0.0
    for run in runs:
        start, end = run.start_timestamp, run.end_timestamp
        if isinstance(start, datetime) and isinstance(end, datetime) and end > start:
            total += (end - start).total_seconds()
    return total


def tried(sites: List[Any]) -> List[Any]:
    """The sites whose Setup started; any site with a run when no run in the
    experiment names its task type."""
    typed = any(run.task_type for site in sites for run in site.task_history)
    if not typed:
        return [site for site in sites if site.task_history]
    return [
        site
        for site in sites
        if any(run.task_type == SETUP for run in site.task_history)
    ]


def replay(lines: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """A review list's items from its lines: added, answered, closed."""
    items: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for change in lines:
        op = change.get("op")
        if op == "add":
            item = {k: v for k, v in change.items() if k != "op"}
            items.append(item)
            by_id[item.get("id", "")] = item
            continue
        item = by_id.get(change.get("id", ""))
        if item is None:
            continue
        if op == "answer":
            if item.get("answer"):
                item.setdefault("earlier", []).append(item["answer"])
            item["answer"] = change.get("answer")
        elif op == "close":
            item["closed"] = change.get("reason") or True
    return items


def session_lines(session: Path) -> List[Dict[str, Any]]:
    """Every line of the review lists in an agent session's folder."""
    lines: List[Dict[str, Any]] = []
    for path in sorted(Path(session).rglob("review-*.jsonl")):
        for text in path.read_text(encoding="utf-8").splitlines():
            if text.strip():
                lines.append(json.loads(text))
    return lines


def grade_lines(grades: Path, sites: List[Any]) -> List[Dict[str, Any]]:
    """``site-outcome`` items, added and answered, from a grades file:
    ``site name: good`` or ``site name: "failed: why"``."""
    raw = yaml.safe_load(Path(grades).read_text(encoding="utf-8")) or {}
    known = {same(site.name): site for site in sites}
    lines: List[Dict[str, Any]] = []
    for n, (name, grade) in enumerate(raw.items()):
        site = known.get(same(str(name)))
        if site is None:
            raise LabRunError(f"{grades}: no site named {name!r} in the experiment")
        verdict, _, why = str(grade).partition(":")
        verdict = verdict.strip().lower()
        if verdict not in ("good", "failed"):
            raise LabRunError(f"{grades}: {name} is {grade!r}, not good or failed")
        item_id = f"grade-{n + 1}"
        lines.append(
            {
                "op": "add",
                "id": item_id,
                "score": OUTCOME,
                "item_id": site.id,
                "about": site.name,
                "title": "Outcome, graded after the run",
            }
        )
        choice = "Accept" if verdict == "good" else "Reject"
        lines.append(
            {
                "op": "answer",
                "id": item_id,
                "answer": {"choice": choice, "note": why.strip()},
            }
        )
    return lines


def agent_verdict(item: Dict[str, Any]) -> Optional[str]:
    """What the agent said of a site's outcome: the first of good, rework or
    failed in its item's title or text."""
    found = re.search(
        r"\b(good|rework|failed)\b",
        f"{item.get('title', '')} {item.get('text', '')}".lower(),
    )
    return found.group(1) if found else None


def outcomes(items: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per site (its id, else its name as compared): good, failed or
    ungraded, why, and the agent's verdict. The latest answer counts, so a
    grade can be corrected by answering again."""
    found: Dict[str, Dict[str, Any]] = {}
    for item in items:
        if item.get("score") != OUTCOME:
            continue
        key = item.get("item_id") or same(item.get("about", ""))
        one = found.setdefault(
            key, {"outcome": "ungraded", "why": "", "agent": agent_verdict(item)}
        )
        answer = item.get("answer")
        if answer:
            one["outcome"] = "good" if answer.get("choice") == "Accept" else "failed"
            one["why"] = answer.get("note", "")
    return found


def _site_row(site: Any, outcome: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    outcome = outcome or {"outcome": "ungraded", "why": "", "agent": None}
    by_task: Dict[str, float] = defaultdict(float)
    for run in site.task_history:
        by_task[run.name or run.task_type] += _seconds([run])
    return {
        "name": site.name,
        "id": site.id,
        "seconds": round(_seconds(site.task_history)),
        "by_task": {k: round(v) for k, v in by_task.items()},
        **outcome,
    }


def _agreement(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    """Graded sites where the agent's verdict matched: good with good, rework
    or failed with failed."""
    judged = [r for r in rows if r["outcome"] != "ungraded" and r["agent"]]
    agreed = [r for r in judged if (r["agent"] == "good") == (r["outcome"] == "good")]
    return {"agreed": len(agreed), "of": len(judged)}


def _decisions(items: List[Dict[str, Any]]) -> Dict[str, int]:
    """The run's other scored items: passed out of answered."""
    counts = scores([i for i in items if i.get("score") != OUTCOME])
    passed = sum(c["passed"] for c in counts.values())
    failed = sum(c["failed"] for c in counts.values())
    return {"passed": passed, "of": passed + failed}


def _mean_by_task(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    totals: Dict[str, float] = defaultdict(float)
    for row in rows:
        for task, seconds in row["by_task"].items():
            totals[task] += seconds
    return (
        {task: round(total / len(rows)) for task, total in totals.items()}
        if rows
        else {}
    )


def _first_start(experiment: Any) -> Optional[str]:
    starts = [
        run.start_timestamp
        for item in [*experiment.positions, *experiment.grids]
        for run in item.task_history
        if isinstance(run.start_timestamp, datetime)
    ]
    return min(starts).isoformat() if starts else None


def _instrument(experiment: Any) -> str:
    system = getattr(experiment.session, "system", None)
    name = getattr(system, "name", "") if system else ""
    return name if name and name != "Unknown" else "unknown"


def summarise(
    experiment: Any, items: List[Dict[str, Any]], ran_by: str
) -> Dict[str, Any]:
    """A lab run's record: what ran, its sites and its numbers."""
    sites = tried(list(experiment.positions))
    graded = outcomes(items)
    rows = [_site_row(s, graded.get(s.id) or graded.get(same(s.name))) for s in sites]
    screened = [g for g in experiment.grids if g.task_history]
    screening = _seconds(r for g in screened for r in g.task_history)
    total = screening + sum(r["seconds"] for r in rows)
    good = sum(r["outcome"] == "good" for r in rows)
    return {
        "kind": "lab",
        "experiment": {
            "name": experiment.name,
            "id": experiment.id,
            "path": str(experiment.path),
        },
        "ran_by": ran_by,
        "date": _first_start(experiment),
        "instrument": _instrument(experiment),
        "sample": experiment.metadata.get("sample") or "unknown",
        "grids": len(screened),
        "tried": len(rows),
        "good": good,
        "graded": sum(r["outcome"] != "ungraded" for r in rows),
        "yield": round(good / len(rows), 3) if rows else None,
        "total_s": round(total),
        "per_good_site_s": round(total / good) if good else None,
        "screening_per_grid_s": round(screening / len(screened)) if screened else None,
        "agreement": _agreement(rows),
        "decisions": _decisions(items),
        "time_by_task_s": _mean_by_task(rows),
        "sites": rows,
    }


def import_run(
    experiment_dir: Path,
    out: Path,
    session: Optional[Path] = None,
    grades: Optional[Path] = None,
    label: Optional[str] = None,
) -> Path:
    """Make a lab run's folder under *out* from an experiment, with the agent
    session's review list or a grades file (or both: the grades come after
    the session's answers, so the session's count first). Its path."""
    path = Path(experiment_dir).expanduser()
    found = path if path.suffix == ".yaml" else path / "experiment.yaml"
    if not found.is_file():
        raise LabRunError(f"no experiment.yaml in {path}")
    experiment = Experiment.load(found)
    lines = session_lines(session) if session else []
    if grades:
        lines += grade_lines(grades, list(experiment.positions))
    record = summarise(experiment, replay(lines), "agent" if session else "AutoLamella")
    record["label"] = label or experiment.name
    record["session"] = str(session) if session else None
    folder = Path(out).expanduser() / _folder_name(record)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RUN).write_text(
        json.dumps(record, indent=2, default=str), encoding="utf-8"
    )
    (folder / REVIEW).write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )
    return folder


def _folder_name(record: Dict[str, Any]) -> str:
    day = (record.get("date") or "undated")[:10]
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", record["experiment"]["name"]).strip("-")
    return f"{day}-{name or record['experiment']['id'][:8]}"


def list_runs(root: Optional[Path]) -> List[Dict[str, Any]]:
    """Every lab run under *root*, newest first, each with its folder name."""
    if root is None or not Path(root).is_dir():
        return []
    runs = []
    for path in scan.found(Path(root)).runs:
        try:
            record = scan.read_json(path)
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and record.get("kind") == "lab":
            runs.append({**record, "folder": path.parent.name})
    return sorted(runs, key=lambda r: r.get("date") or "", reverse=True)
