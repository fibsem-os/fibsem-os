"""A grid's candidate sites for lamellae: ``grids/<name>/sites.yaml`` in the
experiment, beside the grid's other outputs.

One list per grid, every candidate in it, rejected ones too, so the file says
why a cell wasn't taken. Whoever finds sites writes it: the agent picking by
eye, a site-finding task, the operator. Each site says who by its ``source``.
A site is kept by name: writing it again updates the fields given and keeps
the rest, and nothing is ever deleted; a site that is no longer wanted is
``status: dropped``.

The App Server's ``grid_set_sites`` / ``grid_get_sites`` and an app task both
go through :func:`set_sites` and :func:`get_sites`, so they share one writer
and one lock.
"""

from __future__ import annotations

import os
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

__all__ = [
    "FIELDS",
    "GRADES",
    "STATUSES",
    "get_sites",
    "set_sites",
    "sites_path",
]

FILENAME = "sites.yaml"

# best first, as get_sites orders them
GRADES = ("high", "medium", "low", "none")
# waiting: not visited yet; visited: looked at up close, not decided;
# kept: taken (a lamella, see item_name); dropped: not taken (see rejection, reason)
STATUSES = ("waiting", "visited", "kept", "dropped")

# name -> what it holds. All but name are optional.
FIELDS: Dict[str, str] = {
    "name": "the site's name, unique on the grid (S1, F3, ...)",
    "source": "who found it: agent, auto-targeting, operator, or a task's name",
    "grade": "high, medium, low or none",
    "score": "0-1, from a scorer",
    "sub_scores": "{name: value}, the scores behind score",
    "overview": "the image it was read on, a path in the experiment",
    "pixel": "[x, y] on that image, source pixels",
    "stage_position": "{x, y, z, r, t}: m and radians",
    "square": "the grid square, as the finder names it (r1c2, an index)",
    "reason": "why it was graded so, in words",
    "status": "waiting, visited, kept or dropped",
    "rejection": "why it was dropped, as a code: on_grid_bar, near_edge, pattern_on_bar, ...",
    "reference": "a crop around the site to align back to, a path in the experiment",
    "item_name": "the lamella made from it",
    "note": "anything else",
}

_LOCK = threading.Lock()


def sites_path(experiment, grid) -> Path:
    """Where *grid*'s sites are kept: ``grids/<name>/sites.yaml``."""
    return Path(experiment.grid_path(grid)) / FILENAME


def _read(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sites = data.get("sites") if isinstance(data, dict) else None
    return [dict(s) for s in sites or [] if isinstance(s, dict) and s.get("name")]


def _write(path: Path, grid_name: str, sites: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(
        {"grid": grid_name, "sites": sites}, sort_keys=False, allow_unicode=True
    )
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".sites-", suffix=".yaml")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} is a number, not {value!r}.")
    return float(value)


def _clean(site: Dict[str, Any]) -> Dict[str, Any]:
    """One site's fields checked and made plain; ValueError says what is wrong."""
    if not isinstance(site, dict):
        raise ValueError(f"A site is a mapping of fields, not {site!r}.")
    name = str(site.get("name") or "").strip()
    if not name:
        raise ValueError("Every site needs a name.")
    unknown = sorted(set(site) - set(FIELDS))
    if unknown:
        raise ValueError(
            f"Site {name}: unknown field(s) {', '.join(unknown)}; "
            f"the fields are {', '.join(FIELDS)}."
        )
    out: Dict[str, Any] = {}
    for key, value in site.items():
        if value is None:
            out[key] = None  # clears the field
            continue
        if key == "grade":
            value = str(value).lower()
            if value not in GRADES:
                raise ValueError(f"Site {name}: grade is one of {', '.join(GRADES)}.")
        elif key == "status":
            value = str(value).lower()
            if value not in STATUSES:
                raise ValueError(
                    f"Site {name}: status is one of {', '.join(STATUSES)}."
                )
        elif key == "score":
            value = _number(value, f"Site {name}: score")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Site {name}: score is from 0 to 1.")
        elif key == "sub_scores":
            if not isinstance(value, dict):
                raise ValueError(f"Site {name}: sub_scores is {{name: value}}.")
            value = {
                str(k): _number(v, f"Site {name}: sub_scores.{k}")
                for k, v in value.items()
            }
        elif key == "pixel":
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"Site {name}: pixel is [x, y].")
            value = [_number(v, f"Site {name}: pixel") for v in value]
        elif key == "stage_position":
            if not isinstance(value, dict):
                raise ValueError(f"Site {name}: stage_position is {{x, y, z, r, t}}.")
            value = {
                k: _number(v, f"Site {name}: stage_position.{k}")
                for k, v in value.items()
                if k in ("x", "y", "z", "r", "t") and v is not None
            }
            if not {"x", "y"} <= set(value):
                raise ValueError(f"Site {name}: stage_position needs at least x and y.")
        else:
            value = str(value)
        out[key] = value
    out["name"] = name
    return out


def set_sites(
    experiment, grid, sites: Iterable[Dict[str, Any]], source: Optional[str] = None
) -> Dict[str, Any]:
    """Add or update *sites* on *grid*'s list, by name; the fields a site
    gives replace those it had (``None`` clears one), the rest stay. Nothing
    is deleted. A new site without a status is ``waiting``; *source* fills a
    site's ``source`` where it gives none. Every site is checked before any is
    written (ValueError). Answers the names added and updated, the counts by
    status and grade, and the file's path."""
    cleaned = [_clean(s) for s in sites]
    names = [s["name"] for s in cleaned]
    doubled = sorted({n for n in names if names.count(n) > 1})
    if doubled:
        raise ValueError(f"Site name(s) given twice: {', '.join(doubled)}.")
    path = sites_path(experiment, grid)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    added: List[str] = []
    updated: List[str] = []
    with _LOCK:
        current = _read(path)
        by_name = {s["name"]: s for s in current}
        for site in cleaned:
            kept = by_name.get(site["name"])
            if kept is None:
                kept = {"name": site["name"]}
                if source and "source" not in site:
                    kept["source"] = source
                kept["status"] = "waiting"
                current.append(kept)
                by_name[site["name"]] = kept
                added.append(site["name"])
            else:
                updated.append(site["name"])
            for key, value in site.items():
                if value is None:
                    kept.pop(key, None)
                else:
                    kept[key] = value
            kept["updated"] = now
        _write(path, grid.name, current)
    return {
        "grid_name": grid.name,
        "path": str(path),
        "added": added,
        "updated": updated,
        **_counts(current),
    }


def _counts(sites: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_status: Dict[str, int] = {}
    by_grade: Dict[str, int] = {}
    for s in sites:
        status = s.get("status") or "waiting"
        by_status[status] = by_status.get(status, 0) + 1
        if s.get("grade"):
            by_grade[s["grade"]] = by_grade.get(s["grade"], 0) + 1
    return {"total": len(sites), "by_status": by_status, "by_grade": by_grade}


def _rank(site: Dict[str, Any]):
    grade = site.get("grade")
    order = GRADES.index(grade) if grade in GRADES else len(GRADES)
    score = site.get("score")
    return (order, -(score if isinstance(score, (int, float)) else -1.0))


def get_sites(
    experiment,
    grid,
    status: Optional[Iterable[str]] = None,
    grade: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """*grid*'s sites, best first (by grade, then score, then the order they
    were added), only those with a *status* or *grade* given, with the counts
    of the whole list."""
    path = sites_path(experiment, grid)
    with _LOCK:
        everything = _read(path)
    statuses = {str(s).lower() for s in status} if status else None
    grades = {str(g).lower() for g in grade} if grade else None
    chosen = [
        s
        for s in everything
        if (statuses is None or (s.get("status") or "waiting") in statuses)
        and (grades is None or s.get("grade") in grades)
    ]
    chosen.sort(key=_rank)  # stable: ties keep file order
    return {
        "grid_name": grid.name,
        "path": str(path),
        "sites": chosen,
        **_counts(everything),
    }
