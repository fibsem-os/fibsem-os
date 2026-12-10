"""Ablations: a playbook with one part left out, so the evals show what that
part is worth.

An ablation is one short file, ``<name>.ablation.yaml``, at the top of a
listed folder (such as ``evals/ablations/``)::

    description: Without the task skills.
    playbook: autolamella
    remove: [skills, optional]

It names the playbook it starts from and its change, in any of:

- ``remove``: fields taken out of every playbook in the chain but the shipped
  base (fibsem-agent), whose skills are how the agent works at all;
- ``set``: fields set on the named playbook, a mapping such as ``session``
  merged into what is there;
- ``remove_agents``: subagents taken out of the whole chain, from ``agents``
  and from each optional skill's.

A file with no change is the full agent on that playbook. Before each run the
runner writes the changed chain into the run's own lab folder, where a lab's
copy wins by name, so the agent starts on the playbook as usual and never
knows. The run folder keeps the ablation file, the playbooks written and a
flat copy of the playbook as the agent loads it, for reading.
"""

import hashlib
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from fibsem.ai.agent import playbooks, sources
from fibsem.ai.evals.core.folders import Roots, paths

SUFFIX = ".ablation.yaml"
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
FIELDS = ("description", "playbook", "remove", "set", "remove_agents")
# The folder, in a run's folder, its playbook files are kept in.
KEPT = "playbook"
FLAT = "flat.yaml"
# Fields an ablation may not take out or set: what the chain is made of.
_FIXED = ("extends",)


class AblationError(ValueError):
    """An ablation that can't be read or built, said why."""


@dataclass(eq=False)
class Ablation:
    """An ablation file; with no name, a plain playbook run with nothing
    changed. Each one read is its own (equal only to itself)."""

    playbook: str
    name: Optional[str] = None
    path: Optional[Path] = None
    description: str = ""
    remove: List[str] = field(default_factory=list)
    set: Dict[str, Any] = field(default_factory=dict)
    remove_agents: List[str] = field(default_factory=list)
    hash: str = ""


def _names(value: Any, key: str, path: Path) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise AblationError(f"{path}: {key} is a list of names")
    return list(value)


def load(path: Path) -> Ablation:
    path = Path(path)
    try:
        raw = path.read_bytes()
        data = yaml.safe_load(raw) or {}
    except (OSError, yaml.YAMLError) as e:
        raise AblationError(f"can't read the ablation {path}: {e}") from e
    if not isinstance(data, dict):
        raise AblationError(f"{path} isn't a mapping")
    unknown = sorted(set(data) - set(FIELDS))
    if unknown:
        raise AblationError(
            f"{path}: unknown field(s) {', '.join(unknown)}; one of {', '.join(FIELDS)}"
        )
    playbook = data.get("playbook")
    if not isinstance(playbook, str) or not playbook:
        raise AblationError(f"{path}: playbook names the playbook it starts from")
    remove = _names(data.get("remove"), "remove", path)
    changes = data.get("set") or {}
    if not isinstance(changes, dict):
        raise AblationError(f"{path}: set is a mapping of playbook fields")
    allowed = set(playbooks.FIELDS) - set(_FIXED)
    bad = sorted(k for k in [*remove, *changes] if k not in allowed)
    if bad:
        raise AblationError(
            f"{path}: {', '.join(bad)} isn't a playbook field it can change"
        )
    session = changes.get("session")
    if session is not None:
        if not isinstance(session, dict):
            raise AblationError(f"{path}: set's session is a mapping")
        bad = sorted(k for k in session if k not in playbooks.SESSION)
        if bad:
            raise AblationError(f"{path}: no session setting {', '.join(bad)}")
    name = path.name[: -len(SUFFIX)] if path.name.endswith(SUFFIX) else path.stem
    return Ablation(
        playbook=playbook,
        name=name,
        path=path,
        description=str(data.get("description") or "").strip(),
        remove=remove,
        set=changes,
        remove_agents=_names(data.get("remove_agents"), "remove_agents", path),
        hash=hashlib.sha256(raw).hexdigest()[:12],
    )


def find_ablations(roots: Roots) -> List[Ablation]:
    """Every ablation at the top of the listed folders, in folder order."""
    found = []
    for root in paths(roots):
        for path in sorted(root.glob(f"*{SUFFIX}")):
            try:
                found.append(load(path))
            except AblationError:
                continue
    return found


def find(roots: Roots, name: str) -> Ablation:
    """The ablation called *name* in the listed folders, or the file *name*."""
    if name.endswith(SUFFIX) and Path(name).expanduser().is_file():
        return load(Path(name).expanduser())
    if not NAME.match(name):
        raise AblationError(f"{name!r} isn't an ablation's name")
    for ablation in find_ablations(roots):
        if ablation.name == name:
            return ablation
    raise AblationError(f"no ablation {name!r} in the listed folders")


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
    found: List[tuple] = []
    seen = set()
    while name and name not in seen:
        seen.add(name)
        path = _source(name, lab, checkout)
        if path is None:
            raise AblationError(f"no playbook {name!r} in {lab} or the checkout")
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise AblationError(f"{path} isn't a mapping")
        found.append((name, data))
        name = str(data.get("extends") or "")
    return found


def _merged(old: Any, new: Any) -> Any:
    if isinstance(old, dict) and isinstance(new, dict):
        return {**old, **{k: _merged(old.get(k), v) for k, v in new.items()}}
    return new


def _without_agents(data: Dict[str, Any], names: List[str]) -> bool:
    """*data* with subagents *names* taken out; whether it named any."""
    found = False
    entries = [data, *(o for o in data.get("optional") or [] if isinstance(o, dict))]
    for entry in entries:
        agents = entry.get("agents") or []
        kept = [a for a in agents if a not in names]
        if len(kept) != len(agents):
            found = True
            entry["agents"] = kept
    return found


def apply(ablation: Ablation, written: List[tuple]) -> List[tuple]:
    """The chain *written* (child first) with *ablation*'s change made; an
    `AblationError` for a change that takes out something the chain lacks."""
    removable = [data for name, data in written if name != playbooks.DEFAULT]
    for key in ablation.remove:
        if not any(key in data for data in removable):
            raise AblationError(f"{ablation.playbook} has no {key} to remove")
        for data in removable:
            data.pop(key, None)
    if ablation.set:
        top = written[0][1]
        for key, value in ablation.set.items():
            top[key] = _merged(top.get(key), value)
    found = [_without_agents(data, ablation.remove_agents) for _, data in written]
    if ablation.remove_agents and not any(found):
        raise AblationError(
            f"{ablation.playbook} has no subagent {', '.join(ablation.remove_agents)}"
        )
    return written


def build(ablation: Ablation, home: Path, checkout: Path, keep: Path) -> Dict[str, Any]:
    """Write *ablation*'s playbook chain into *home*'s lab playbooks, and a
    copy, the ablation file and the flat playbook into *keep*; what was
    written, for the run's result."""
    lab = Path(home) / "knowledge" / "playbooks"
    written = apply(ablation, chain(ablation.playbook, lab, Path(checkout)))
    lab.mkdir(parents=True, exist_ok=True)
    keep = Path(keep)
    keep.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, data in written:
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
        for folder in (lab, keep):
            (folder / f"{name}.yaml").write_text(text, encoding="utf-8")
        files[name] = f"{KEPT}/{name}.yaml"
    try:
        loaded = playbooks.load(ablation.playbook, Path(checkout), lab=lab)
    except playbooks.PlaybookError as error:
        raise AblationError(f"the ablated {ablation.playbook}: {error}") from None
    flat = (
        f"# {ablation.playbook} as the agent loads it, what it extends merged in;\n"
        "# for reading: the agent ran on the files beside this one.\n"
        + yaml.safe_dump(loaded.summary(), sort_keys=False, allow_unicode=True)
    )
    (keep / FLAT).write_text(flat, encoding="utf-8")
    record: Dict[str, Any] = {
        "mode": loaded.session.mode or "files",
        "playbook_hash": loaded.hash,
        "files": files,
        "flat": f"{KEPT}/{FLAT}",
    }
    if ablation.name and ablation.path:
        copy = keep / f"{ablation.name}{SUFFIX}"
        copy.write_bytes(ablation.path.read_bytes())
        record.update(
            name=ablation.name,
            hash=ablation.hash,
            description=ablation.description,
            file=f"{KEPT}/{copy.name}",
        )
    return record


def check(ablation: Ablation, checkout: Path) -> Dict[str, Any]:
    """*ablation* built into a scratch folder, before any run spends on it;
    what `build` would write, or an `AblationError`."""
    with tempfile.TemporaryDirectory() as scratch:
        return build(ablation, Path(scratch) / "home", checkout, Path(scratch) / KEPT)


def _flat(ablation: Ablation, checkout: Path) -> tuple:
    """*ablation*'s playbook as the agent loads it: its text and its data."""
    with tempfile.TemporaryDirectory() as scratch:
        build(ablation, Path(scratch) / "home", checkout, Path(scratch) / KEPT)
        text = (Path(scratch) / KEPT / FLAT).read_text(encoding="utf-8")
    return text, yaml.safe_load(text) or {}


def _change(ablation: Ablation) -> List[str]:
    """What *ablation* does, a line each, in words."""
    lines = []
    if ablation.remove:
        lines.append(
            f"Takes {', '.join(ablation.remove)} out of {ablation.playbook} "
            f"(not {playbooks.DEFAULT})"
        )
    for key, value in ablation.set.items():
        if isinstance(value, dict):
            lines += [f"Sets {key}.{k}: {v}" for k, v in value.items()]
        else:
            lines.append(f"Sets {key}: {value}")
    if ablation.remove_agents:
        lines.append(f"Takes subagent {', '.join(ablation.remove_agents)} out")
    return lines or [f"Nothing: {ablation.playbook} as it is"]


def about(ablation: Ablation, checkout: Path) -> Dict[str, Any]:
    """*ablation* for the Ablations tab: its file, its change in words, each
    field of the loaded playbook that differs from the plain one, and the
    playbook as the agent loads it; or why it can't be built."""
    found: Dict[str, Any] = {
        "name": ablation.name,
        "path": str(ablation.path),
        "description": ablation.description,
        "playbook": ablation.playbook,
        "hash": ablation.hash,
        "change": _change(ablation),
        "differences": [],
        "flat": "",
        "problem": None,
    }
    try:
        text, mine = _flat(ablation, checkout)
        _, plain = _flat(Ablation(playbook=ablation.playbook), checkout)
    except AblationError as error:
        found["problem"] = str(error)
        return found
    found["flat"] = text
    found["differences"] = _differences(plain, mine)
    return found


def _differences(plain: Dict[str, Any], mine: Dict[str, Any]) -> List[dict]:
    """Each field that differs, a mapping's (the session's) by its keys."""
    out = []
    for key in dict.fromkeys([*plain, *mine]):
        before, after = plain.get(key), mine.get(key)
        if key in ("name", "description") or before == after:
            continue
        if isinstance(before, dict) and isinstance(after, dict):
            out += _differences(
                {f"{key}.{k}": v for k, v in before.items()},
                {f"{key}.{k}": v for k, v in after.items()},
            )
        else:
            out.append({"field": key, "before": before, "after": after})
    return out


def options(playbook: str, checkout: Path) -> Dict[str, Any]:
    """What an ablation of *playbook* can change: the fields its chain has
    (fibsem-agent's left out), its subagents and the session settings."""
    written = chain(playbook, Path("/nonexistent"), checkout)
    fields = [
        f
        for f in playbooks.FIELDS
        if f not in (*_FIXED, "description")
        and any(f in data for name, data in written if name != playbooks.DEFAULT)
    ]
    agents: List[str] = []
    for _, data in written:
        entries = [
            data,
            *(o for o in data.get("optional") or [] if isinstance(o, dict)),
        ]
        for entry in entries:
            agents += [a for a in entry.get("agents") or [] if a not in agents]
    holds = {
        f: [
            n
            for name, data in written
            if name != playbooks.DEFAULT
            for n in _entries(data.get(f))
        ]
        for f in fields
    }
    return {
        "playbooks": playbooks.available(checkout),
        "fields": fields,
        "holds": holds,
        "agents": agents,
        "about": {a: _agent_about(a, checkout) for a in agents},
        # each session setting as the playbook loads it; None leaves the
        # harness's own default
        "now": {
            "knowledge": "on",
            **playbooks.load(
                playbook, checkout, lab=Path("/nonexistent")
            ).session.as_dict(),
        },
        "session": {
            "mode": list(playbooks.MODES),
            "knowledge": list(playbooks.KNOWLEDGE),
            "numbers": [k for k in playbooks.NUMBERS],
        },
    }


def _entries(value: Any) -> List[str]:
    """A playbook field's entries by name, for a short listing."""
    if isinstance(value, dict):
        return [str(k) for k in value]
    if isinstance(value, list):
        return [
            str(v.get("skill") or v.get("name") or "an entry")
            if isinstance(v, dict)
            else str(v)
            for v in value
        ]
    return [] if value is None else [str(value)]


def _agent_about(name: str, checkout: Path) -> str:
    """A subagent's description, from its file's front matter."""
    path = sources.agent_file(name, checkout)
    if path is None:
        return ""
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return ""
    head = yaml.safe_load(text.split("---", 2)[1]) or {}
    return str(head.get("description") or "") if isinstance(head, dict) else ""


def text_of(data: Dict[str, Any]) -> str:
    """An ablation file's text from its fields, in the order a person reads
    them; empty changes left out."""
    kept = {k: data[k] for k in FIELDS if data.get(k) not in (None, "", [], {})}
    return yaml.safe_dump(kept, sort_keys=False, allow_unicode=True)


def save(folder: Path, name: str, data: Dict[str, Any], checkout: Path) -> Ablation:
    """*data* written as ablation *name* in *folder*, once it reads and
    builds; the file is replaced only then."""
    if not NAME.match(name or ""):
        raise AblationError(f"{name!r}: a name is letters, digits, '.', '_' and '-'")
    path = Path(folder) / f"{name}{SUFFIX}"
    with tempfile.TemporaryDirectory() as scratch:
        trial = Path(scratch) / path.name
        trial.write_text(text_of(data), encoding="utf-8")
        check(load(trial), checkout)
        path.write_text(trial.read_text(encoding="utf-8"), encoding="utf-8")
    return load(path)
