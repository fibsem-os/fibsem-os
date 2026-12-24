"""Loading and checking eval cases (``case.yaml``, format 0)."""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from fibsem.ai.evals import tasks
from fibsem.ai.evals.core import scan

FORMAT = 0
FILE = "case.yaml"
# Where a case's images come from: a real session, or the simulator. Sim
# cases are scored apart and never count towards the real scores.
TIERS = ("real", "sim")
# A grid square's grade, as the screen-grids skill gives it: good (take
# it), doubtful (potentially usable, but a possible defect such as a crack
# or the cell's position needs a closer look) or
# unusable (never, with its reason). An eval key grades every square.
GRADES = ("good", "doubtful", "unusable")
# Why a square is unusable, or doubtful; free words are kept as given.
REASONS = ("on_bar", "broken", "thick", "no_target", "cell_near_bar", "cell_too_big")


def _word(value: Any) -> str:
    return str(value).strip().lower().replace(" ", "_")


def square_grade(value: Any) -> Dict[str, Any]:
    """A square's key entry or answer as ``{"grade", "reason"}``; the grade
    is None for a square left ungraded, and for a word that isn't a grade."""
    if not isinstance(value, dict):
        return {"grade": None, "reason": ""}
    grade = _word(value.get("grade") or "")
    reason = value.get("reason") or ""
    return {
        "grade": grade if grade in GRADES else None,
        "reason": _word(reason) if reason else "",
    }


@dataclass
class Case:
    path: Path
    data: Dict[str, Any]

    @property
    def id(self) -> str:
        return str(self.data.get("id") or self.path.name)

    @property
    def task(self) -> str:
        return str(self.data.get("task", ""))

    @property
    def key(self) -> Dict[str, Any]:
        return self.data.get("key") or {}

    @property
    def scoring(self) -> Dict[str, Any]:
        return self.data.get("scoring") or {}

    @property
    def parts(self) -> Dict[str, Dict[str, Any]]:
        return self.data.get("parts") or {}

    @property
    def tier(self) -> str:
        return str(self.data.get("tier") or "real")

    @property
    def status(self) -> str:
        """keyed, parked or unkeyed."""
        status = str(self.key.get("status", "")).lower()
        if status.startswith("parked"):
            return "parked"
        if status.startswith("todo") or not self.key:
            return "unkeyed"
        if self.task == "grid-selection-static" and not self.key.get("good"):
            return "unkeyed"
        return "keyed"


@dataclass
class CaseCheck:
    case: Case
    problems: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def load_case(path: Path) -> Case:
    path = Path(path)
    folder = path.parent if path.name == FILE else path
    return Case(path=folder, data=scan.read_yaml(folder / FILE) or {})


def find_cases(root: Path) -> Iterator[Case]:
    """Every case under ``root``, in path order."""
    for path in scan.found(Path(root)).cases:
        try:
            yield load_case(path)
        except FileNotFoundError:
            continue  # removed since the folder was walked


def _input_paths(value: Any) -> Iterator[str]:
    """Strings in a case that name an input file."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _input_paths(item)
    elif isinstance(value, list):
        for item in value:
            yield from _input_paths(item)
    elif isinstance(value, str) and value.startswith(("experiment/", "../")):
        yield value


def input_paths(case: Case) -> List[str]:
    """The input files a case names, relative to its folder: its own under
    experiment/, or another case's (``../``)."""
    keys = ("inputs", "stack", "passes", "views", "inputs_extra")
    return list(_input_paths({k: case.data.get(k) for k in keys}))


def case_brief(case: Case) -> str:
    """What the agent is asked: the case's own brief, else its task's."""
    own = str(case.data.get("brief") or "").strip()
    if own:
        return own
    task = tasks.get(case.task)
    return task.brief if task else ""


def check_case(case: Case) -> CaseCheck:
    """What is missing or wrong in a case. Parked cases are only read."""
    check = CaseCheck(case)
    data = case.data
    for name in ("id", "task"):
        if not data.get(name):
            check.problems.append(f"no {name}")
    if not case_brief(case):
        check.problems.append("no brief, and its task has none")
    if data.get("format") != FORMAT:
        check.problems.append(f"format {data.get('format')!r}, expected {FORMAT}")
    if tasks.get(case.task) is None:
        check.problems.append(f"unknown task {case.task!r}")
    if case.tier not in TIERS:
        check.problems.append(f"unknown tier {case.tier!r}")
    for name, part in case.parts.items():
        if tasks.get(part.get("task")) is None:
            check.problems.append(f"part {name}: unknown task {part.get('task')!r}")
    if "playbook" in data:
        check.problems.append(
            "playbook: a case doesn't choose the playbook, the run does "
            "(--playbook, --playbooks or an ablation's); remove it"
        )
    if case.status == "parked":
        return check
    for rel in input_paths(case):
        if not (case.path / rel).exists():
            check.problems.append(f"missing input {rel}")
    if case.status == "keyed":
        check.problems.extend(_key_problems(case))
    return check


def _key_problems(case: Case) -> List[str]:
    """What is missing or wrong in the case's key, and in each part's own."""
    task = tasks.get(case.task)
    problems = list(task.check_key(case, case.key)) if task else []
    for name, part in case.parts.items():
        if isinstance(part.get("key"), dict) and tasks.get(part.get("task")):
            check = tasks.get(part["task"]).check_key(case, part["key"])
            problems += [f"part {name}: {problem}" for problem in check]
    return problems


def stop_passes(key: Dict[str, Any]) -> List[str]:
    """The passes after which stopping is right: ``stop_after`` names one, or
    a list of them when any in that span will do."""
    stop = key.get("stop_after")
    if stop is None:
        return []
    return [str(s) for s in stop] if isinstance(stop, list) else [str(stop)]


def pass_names(case: Case) -> List[str]:
    return [p.get("name") for p in case.data.get("passes") or []]


def pixel_size_um(case: Case) -> Optional[float]:
    task = tasks.get(case.task)
    return task.pixel_size_um(case) if task and task.pixel_size_um else None


def key_hash(case: Case) -> str:
    """A short hash of everything a case is scored on: its key, its scoring
    overrides and its parts' keys."""
    scored = {
        "key": case.key,
        "scoring": case.scoring,
        "parts": {
            name: {"task": part.get("task"), "key": part.get("key")}
            for name, part in case.parts.items()
        },
    }
    text = json.dumps(scored, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]
