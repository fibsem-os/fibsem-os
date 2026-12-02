"""Ablation variants: a run's playbook with one thing taken out, so the evals
show what that thing is worth.

A variant is not a switch the agent knows about: before each run the runner
writes the run's playbook, and every playbook it extends, into the run's own
lab folder (``home/knowledge/playbooks/``, where a lab's copy wins by name),
each with the variant's one change made. The agent then starts on the playbook
as usual. The files written are kept in the run's folder, so each result
carries the playbook it ran with, and a variant can't drift from the base: it
is made fresh from the current one every run. ``base`` changes nothing.

The shipped base playbook (``fibsem-agent``) is always under a session
(`playbooks.load`), so what it alone names, such as the fibsem-agent and
fibsem-microscope skills, stays in every variant.
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from fibsem.ai.agent import playbooks

BASE = "base"
VERIFIER = "autolamella-verifier"
WORKER = "fibsem-worker"
# The folder, in a run's folder, its playbook files are kept in.
KEPT = "playbook"


class VariantError(ValueError):
    pass


def _without_agent(name: str) -> Callable[[Dict[str, Any], bool], Dict[str, Any]]:
    def change(data: Dict[str, Any], is_base: bool) -> Dict[str, Any]:
        if data.get("agents"):
            data["agents"] = [a for a in data["agents"] if a != name]
        for entry in data.get("optional") or []:
            if isinstance(entry, dict) and entry.get("agents"):
                entry["agents"] = [a for a in entry["agents"] if a != name]
        return data

    return change


def _without_skills(data: Dict[str, Any], is_base: bool) -> Dict[str, Any]:
    # The base's skills are how the agent works at all; the task skills go.
    if not is_base:
        data.pop("skills", None)
        data.pop("optional", None)
    return data


def _session(**settings) -> Callable[[Dict[str, Any], bool], Dict[str, Any]]:
    def change(data: Dict[str, Any], is_base: bool) -> Dict[str, Any]:
        data["session"] = {**(data.get("session") or {}), **settings}
        return data

    return change


# Each variant: what it takes out, and the change it makes to each playbook file.
VARIANTS: Dict[str, tuple] = {
    BASE: ("nothing", lambda data, is_base: data),
    "no-verifier": ("the Verifier", _without_agent(VERIFIER)),
    "no-workers": ("the workers", _without_agent(WORKER)),
    # the optional skills' subagents and reminders go with them
    "no-skills": ("the task skills", _without_skills),
    "no-knowledge": ("the lab's knowledge", _session(knowledge="off")),
    "code": ("the files-only limit: it may write and run code", _session(mode="code")),
}


def check(variant: str) -> None:
    if variant not in VARIANTS:
        raise VariantError(f"no variant {variant!r}: one of {', '.join(VARIANTS)}")


def _source(name: str, lab: Path, checkout: Path) -> Optional[Path]:
    """Where playbook *name* is read from: the run's lab copy, else the
    shipped one."""
    for folder in (lab, checkout / playbooks.PLAYBOOK_DIR):
        path = folder / f"{name}.yaml"
        if path.is_file():
            return path
    return None


def chain(name: str, lab: Path, checkout: Path) -> List[tuple]:
    """Playbook *name* and each it extends, child first: (name, its data)."""
    found, seen = [], set()
    while name and name not in seen:
        seen.add(name)
        path = _source(name, lab, checkout)
        if path is None:
            raise VariantError(f"no playbook {name!r} in {lab} or the checkout")
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise VariantError(f"{path} isn't a mapping")
        found.append((name, data))
        name = data.get("extends")
    return found


def mode(written: List[tuple], checkout: Path) -> str:
    """The session mode the written chain starts in: the nearest playbook
    that sets one, else the shipped base's; files when none does."""
    base = checkout / playbooks.PLAYBOOK_DIR / f"{playbooks.DEFAULT}.yaml"
    datas = [data for _, data in written]
    if base.is_file():
        datas.append(yaml.safe_load(base.read_text(encoding="utf-8")) or {})
    for data in datas:
        found = (data.get("session") or {}).get("mode")
        if found:
            return found
    return "files"


def write(variant: str, playbook: str, home: Path, checkout: Path, keep: Path) -> dict:
    """Write *playbook*'s chain, changed for *variant*, into *home*'s lab
    playbooks, and a copy into *keep*; what was written, for the run's
    result."""
    check(variant)
    removed, change = VARIANTS[variant]
    lab = Path(home) / "knowledge" / "playbooks"
    written = []
    for name, data in chain(playbook, lab, Path(checkout)):
        written.append((name, change(data, name == playbooks.DEFAULT)))
    lab.mkdir(parents=True, exist_ok=True)
    keep = Path(keep)
    keep.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, data in written:
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        for folder in (lab, keep):
            (folder / f"{name}.yaml").write_text(text, encoding="utf-8")
        files[name] = f"{KEPT}/{name}.yaml"
    return {
        "variant": variant,
        "removed": removed,
        "mode": mode(written, Path(checkout)),
        "files": files,
    }
