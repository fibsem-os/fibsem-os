"""Pinned case sets: a named list of cases, each with its key as it was when
it joined, so a set runs exactly the cases and keys it was made with.

A set is one file, ``<name>.set.yaml``, at the top of a listed folder (such as
``evals/sets/``)::

    name: paper-v1
    cases:
    - id: 2026-12-08-hydra-lam03-site-placement-static
      key_hash: 3f9a0c1b2d4e

A draft joins with no key pinned, and marking it ready pins its key then. A
case that isn't ready, never pinned, gone, or whose key changed since it was
pinned keeps the set from running until it is pinned again (added again,
which takes its key as it is now) or taken out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

from fibsem.ai.evals.core.cases import Case, key_hash
from fibsem.ai.evals.core.folders import Roots, paths

SUFFIX = ".set.yaml"
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class SetError(ValueError):
    """A set that can't be made, changed or run as asked."""


@dataclass
class CaseSet:
    name: str
    path: Path
    cases: List[Dict[str, str]] = field(default_factory=list)

    @property
    def ids(self) -> List[str]:
        return [c["id"] for c in self.cases]


def load(path: Path) -> CaseSet:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise SetError(f"can't read the set {path}: {e}") from e
    name = str(data.get("name") or Path(path).name[: -len(SUFFIX)])
    cases = [
        {"id": str(c["id"]), "key_hash": str(c.get("key_hash") or "")}
        for c in data.get("cases") or []
        if isinstance(c, dict) and c.get("id")
    ]
    return CaseSet(name, Path(path), cases)


def save(case_set: CaseSet) -> CaseSet:
    text = "# A pinned case set: python -m fibsem.ai.evals sets\n" + yaml.safe_dump(
        {"name": case_set.name, "cases": case_set.cases}, sort_keys=False
    )
    case_set.path.write_text(text, encoding="utf-8")
    return case_set


def find_sets(roots: Roots) -> List[CaseSet]:
    """Every set at the top of the listed folders, in folder order."""
    found = []
    for root in paths(roots):
        for path in sorted(root.glob(f"*{SUFFIX}")):
            try:
                found.append(load(path))
            except SetError:
                continue
    return found


def find(roots: Roots, name: str) -> CaseSet:
    """The set called *name* in the listed folders, or the set file *name*."""
    if name.endswith(SUFFIX) and Path(name).expanduser().is_file():
        return load(Path(name).expanduser())
    for case_set in find_sets(roots):
        if case_set.name == name:
            return case_set
    raise SetError(f"no set {name!r} in the listed folders")


def home(roots: Roots, folder: str = "") -> Path:
    """Where a new set goes: *folder* when given, else the listed folder
    named ``sets``."""
    if folder:
        return Path(folder)
    for root in paths(roots):
        if root.name == "sets":
            return root
    raise SetError(
        "no folder named sets in the list: add one under Folders, or choose one"
    )


def create(roots: Roots, folder: Path, name: str) -> CaseSet:
    """A new, empty set called *name* in *folder*."""
    if not NAME.match(name):
        raise SetError(f"{name!r}: a set's name is letters, digits, '.', '_' and '-'")
    if any(s.name == name for s in find_sets(roots)):
        raise SetError(f"there is already a set {name!r}")
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise SetError(f"{folder} is not a folder")
    return save(CaseSet(name, folder / f"{name}{SUFFIX}"))


def _ready(case: Case) -> bool:
    return str(case.data.get("status") or "") == "ready"


def add(case_set: CaseSet, case: Case) -> CaseSet:
    """*case* in the set with its key as it is now (again, if it was in); a
    draft's key is left unpinned until it is marked ready."""
    entry = {"id": case.id, "key_hash": key_hash(case) if _ready(case) else ""}
    for n, c in enumerate(case_set.cases):
        if c["id"] == case.id:
            case_set.cases[n] = entry
            return save(case_set)
    case_set.cases.append(entry)
    return save(case_set)


def pin(roots: Roots, case: Case) -> List[CaseSet]:
    """*case*'s key pinned in every set that holds it unpinned: the sets it
    joined as a draft, once it is ready."""
    if not _ready(case):
        return []
    pinned = []
    for case_set in find_sets(roots):
        if any(c["id"] == case.id and not c["key_hash"] for c in case_set.cases):
            pinned.append(add(case_set, case))
    return pinned


def remove(case_set: CaseSet, case_id: str) -> CaseSet:
    if case_id not in case_set.ids:
        raise SetError(f"{case_id} is not in the set {case_set.name}")
    case_set.cases = [c for c in case_set.cases if c["id"] != case_id]
    return save(case_set)


def problem(entry: Dict[str, str], case: Optional[Case]) -> str:
    """Why a set's case can't run as it was pinned, or ''."""
    if case is None:
        return "not found"
    if not _ready(case):
        return "not ready"
    if not entry.get("key_hash"):
        return "not pinned"
    if entry.get("key_hash") != key_hash(case):
        return "key changed"
    return ""


def state(case_set: CaseSet, cases: Sequence[Case]) -> List[Dict[str, Any]]:
    """Each of the set's cases and its problem, if any, among *cases*."""
    by_id: Dict[str, Case] = {}
    for case in cases:
        by_id.setdefault(case.id, case)
    return [
        {"id": c["id"], "problem": problem(c, by_id.get(c["id"]))}
        for c in case_set.cases
    ]


# A case not yet ready, so with no key pinned: left out of a run, or run with
# drafts and its results read against its key once it has one.
DRAFT_PROBLEMS = ("not ready", "not pinned")


def drafts_in(case_set: CaseSet, cases: Sequence[Case]) -> List[str]:
    """The ids of the set's cases not yet ready."""
    return [r["id"] for r in state(case_set, cases) if r["problem"] in DRAFT_PROBLEMS]


def choose(
    case_set: CaseSet, cases: Sequence[Case], drafts: bool = False
) -> List[Case]:
    """The set's cases among *cases*, refused when any can't run as pinned
    (gone, or its key changed); the ones not yet ready left out, or with
    *drafts* run too."""
    rows = state(case_set, cases)
    bad = [
        f"{r['id']}: {r['problem']}"
        for r in rows
        if r["problem"] and r["problem"] not in DRAFT_PROBLEMS
    ]
    if bad:
        raise SetError(
            f"the set {case_set.name} can't run as pinned:\n  " + "\n  ".join(bad)
        )
    wanted = set(case_set.ids) - (set() if drafts else set(drafts_in(case_set, cases)))
    chosen, seen = [], set()
    for case in cases:
        if case.id in wanted and case.id not in seen:
            chosen.append(case)
            seen.add(case.id)
    return chosen


def summary(case_set: CaseSet, cases: Sequence[Case]) -> Dict[str, Any]:
    """The set as the evals page shows it."""
    rows = state(case_set, cases)
    return {
        "name": case_set.name,
        "path": str(case_set.path),
        "cases": rows,
        "problems": sum(1 for r in rows if r["problem"]),
    }
