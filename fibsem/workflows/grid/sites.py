"""A grid's candidate sites for lamellae: ``grids/<name>/sites.yaml`` in the
experiment, beside the grid's other outputs.

One list per grid, every candidate in it, dropped ones too, so the file says
why a site wasn't taken. Whoever finds sites writes it: the agent picking by
eye, a site-finding task, the operator.

A `SiteCandidate` is what every finder shares: its name, where it is, its
status (the state, who set it, a score and why) and the item made from it. What one
finder alone uses (a grade, sub-scores, the overview pixel it was read at) is
in its ``metadata``, which nothing here reads.

A site is kept by name: writing it again updates the fields given and keeps
the rest, and nothing is ever deleted; a site no longer wanted is dropped.

The App Server's ``grid_set_sites`` / ``grid_get_sites`` and an app task both
go through :func:`set_sites`, so they share one writer and one lock.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Union,
    get_args,
)

import yaml
from pydantic import Field, ValidationError

from fibsem.codec import Timestamp, decode, encode
from fibsem.structures.settings import FibsemStagePosition
from fibsem.util.files import write_atomic

__all__ = [
    "STATES",
    "SiteCandidate",
    "CandidateStatus",
    "get_sites",
    "read_sites",
    "set_sites",
    "sites_path",
]

FILENAME = "sites.yaml"

# waiting: not visited yet; visited: looked at up close, not decided;
# kept: taken (an item, see item_name); dropped: not taken (see the reason)
SiteState = Literal["waiting", "visited", "kept", "dropped"]
STATES = get_args(SiteState)


@dataclass
class CandidateStatus:
    """Where a site stands and who said so: the same shape as an item's
    `fibsem.workflows.quality.QualityRecord`, with a candidate's states."""

    state: SiteState = "waiting"
    # who set the state: agent, operator, or a task's name
    actor: str = ""
    # 0-1, best 1, to rank the list
    score: Optional[Annotated[float, Field(ge=0.0, le=1.0)]] = None
    # why, in words, or a code (on_grid_bar, pattern_on_bar, crack, ...)
    reason: str = ""
    updated_at: Timestamp = None


@dataclass
class SiteCandidate:
    """One candidate site on a grid."""

    # unique on the grid (S1, site-03, ...)
    name: str
    stage_position: Optional[FibsemStagePosition] = None
    status: CandidateStatus = field(default_factory=CandidateStatus)
    # the item made from it
    item_name: Optional[str] = None
    # the finder's own fields, kept as given
    metadata: Dict[str, Any] = field(default_factory=dict)


_LOCK = threading.Lock()
_POSITION_KEYS = ("x", "y", "z", "r", "t", "coordinate_system")


def sites_path(experiment, grid) -> Path:
    """Where *grid*'s sites are kept: ``grids/<name>/sites.yaml``."""
    return Path(experiment.grid_path(grid)) / FILENAME


def _with_position(data: Dict[str, Any]) -> Dict[str, Any]:
    """*data* with its stage position's absent axes as unknown: a site's
    position may give only x and y, which a stage position must say."""
    position = data.get("stage_position")
    if isinstance(position, dict):
        if position.get("x") is None or position.get("y") is None:
            raise ValueError(
                f"Site {data.get('name')}: stage_position needs at least x and y."
            )
        data["stage_position"] = {
            **{k: None for k in _POSITION_KEYS},
            **{k: v for k, v in position.items() if v is not None},
        }
    return data


def _tidy(value: Any) -> Any:
    """Plain data without its empty fields, as the file keeps it."""
    if isinstance(value, dict):
        kept = {k: _tidy(v) for k, v in value.items()}
        return {k: v for k, v in kept.items() if v not in (None, "", {}, [])}
    if isinstance(value, list):
        return [_tidy(v) for v in value]
    return value


_SITE_KEYS = {"name", "stage_position", "status", "item_name", "metadata"}
_FLAT_STATUS = {
    "status": "state",
    "source": "actor",
    "score": "score",
    "reason": "reason",
}


def _upgrade(data: Dict[str, Any]) -> Dict[str, Any]:
    """A site written flat (status a word, source/score/reason beside it, the
    finder's fields at the top) in this shape."""
    if not isinstance(data.get("status"), str) and not set(data) - _SITE_KEYS:
        return data
    status = {}
    for old, new in _FLAT_STATUS.items():
        if data.get(old) is not None:
            status[new] = data.pop(old)
    if "rejection" in data and not status.get("reason"):
        status["reason"] = data.pop("rejection")
    if "updated" in data:
        status["updated_at"] = data.pop("updated")
    metadata = dict(data.pop("metadata", None) or {})
    for key in sorted(set(data) - _SITE_KEYS):
        metadata[key] = data.pop(key)
    return {**data, "status": status, "metadata": metadata}


def _read(path: Path) -> List[SiteCandidate]:
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    found = data.get("sites") if isinstance(data, dict) else None
    sites = []
    for raw in found or []:
        if isinstance(raw, dict) and raw.get("name"):
            sites.append(decode(SiteCandidate, _with_position(_upgrade(dict(raw)))))
    return sites


def _write(path: Path, grid_name: str, sites: List[SiteCandidate]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(
        {"grid": grid_name, "sites": [_tidy(encode(s)) for s in sites]},
        sort_keys=False,
        allow_unicode=True,
    )
    write_atomic(path, text)


def _merged(kept: Optional[SiteCandidate], given: Dict[str, Any]) -> Dict[str, Any]:
    """*given*'s fields over *kept*'s. ``status`` and ``metadata`` merge key
    by key; ``None`` clears a field, or a key of those two."""
    out = encode(kept) if kept is not None else {"name": given.get("name")}
    for key, value in given.items():
        if key in ("status", "metadata") and isinstance(value, dict):
            inner = dict(out.get(key) or {})
            for k, v in value.items():
                if v is None:
                    inner.pop(k, None)
                else:
                    inner[k] = v
            out[key] = inner
        elif value is None:
            out.pop(key, None)
        else:
            out[key] = value
    return out


def _site(
    kept: Optional[SiteCandidate],
    given: Union[SiteCandidate, Dict[str, Any]],
    actor: Optional[str],
) -> SiteCandidate:
    """*given* read onto *kept*: a `SiteCandidate` replaces it, a mapping updates the
    fields it names. ValueError says what is wrong."""
    if isinstance(given, SiteCandidate):
        site = copy.deepcopy(given)
        status_given = True
    else:
        if not isinstance(given, dict):
            raise ValueError(f"A site is a mapping of fields, not {given!r}.")
        name = str(given.get("name") or "").strip()
        if not name:
            raise ValueError("Every site needs a name.")
        given = {**given, "name": name}
        status = given.get("status")
        status_given = "status" in given
        if isinstance(status, dict) and actor and "actor" not in status:
            given["status"] = {**status, "actor": actor}
        try:
            site = decode(
                SiteCandidate, _with_position(_merged(kept, given)), strict=True
            )
        except ValidationError as exc:
            raise ValueError(f"Site {name}: {_say(exc)}") from None
    if kept is None or status_given:
        if not site.status.actor and actor:
            site.status.actor = actor
        if kept is None or site.status != kept.status:
            site.status.updated_at = datetime.now(timezone.utc).replace(microsecond=0)
    return site


def _name_of(given: Any) -> str:
    if isinstance(given, SiteCandidate):
        return given.name
    return str(given.get("name") or "").strip() if isinstance(given, dict) else ""


def _say(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'site'}: {e['msg']}"
        for e in exc.errors()
    )


def set_sites(
    experiment,
    grid,
    sites: Iterable[Union[SiteCandidate, Dict[str, Any]]],
    source: Optional[str] = None,
) -> Dict[str, Any]:
    """Add or update *sites* on *grid*'s list, by name. A `SiteCandidate` replaces
    the one of its name; a mapping gives the fields to change (``status``
    and ``metadata`` key by key, ``None`` clears). Nothing is deleted. A new
    site is ``waiting``; *source* is the status's actor where it names none.
    Every site is checked before any is written (ValueError). Answers the
    names added and updated, the counts by state, and the file's path."""
    sites = list(sites)
    names = [_name_of(s) for s in sites]
    doubled = sorted({n for n in names if n and names.count(n) > 1})
    if doubled:
        raise ValueError(f"Site name(s) given twice: {', '.join(doubled)}.")
    path = sites_path(experiment, grid)
    added: List[str] = []
    updated: List[str] = []
    with _LOCK:
        result = _read(path)
        by_name = {s.name: i for i, s in enumerate(result)}
        changed = []
        for given, name in zip(sites, names):
            index = by_name.get(name)
            changed.append(
                (index, _site(None if index is None else result[index], given, source))
            )
        for index, site in changed:  # every site checked before any is kept
            if index is None:
                by_name[site.name] = len(result)
                result.append(site)
                added.append(site.name)
            else:
                result[index] = site
                updated.append(site.name)
        _write(path, grid.name, result)
    return {
        "grid_name": grid.name,
        "path": str(path),
        "added": added,
        "updated": updated,
        **_counts(result),
    }


def _counts(sites: List[SiteCandidate]) -> Dict[str, Any]:
    by_state: Dict[str, int] = {}
    for s in sites:
        by_state[s.status.state] = by_state.get(s.status.state, 0) + 1
    return {"total": len(sites), "by_state": by_state}


def _rank(site: SiteCandidate) -> float:
    # scored sites first, best first; the rest as the finder wrote them
    score = site.status.score
    return -score if score is not None else 1.0


def _chosen(
    sites: List[SiteCandidate], states: Optional[Iterable[str]]
) -> List[SiteCandidate]:
    wanted = {str(s).lower() for s in states} if states else None
    chosen = [s for s in sites if wanted is None or s.status.state in wanted]
    chosen.sort(key=_rank)  # stable: ties keep file order
    return chosen


def read_sites(
    experiment, grid, states: Optional[Iterable[str]] = None
) -> List[SiteCandidate]:
    """*grid*'s sites, scored ones best first, then the rest in the order
    they were added; only those in *states* when given."""
    with _LOCK:
        everything = _read(sites_path(experiment, grid))
    return _chosen(everything, states)


def get_sites(
    experiment, grid, states: Optional[Iterable[str]] = None
) -> Dict[str, Any]:
    """:func:`read_sites` as plain data, with the counts of the whole list."""
    path = sites_path(experiment, grid)
    with _LOCK:
        everything = _read(path)
    return {
        "grid_name": grid.name,
        "path": str(path),
        "sites": [_tidy(encode(s)) for s in _chosen(everything, states)],
        **_counts(everything),
    }
