"""A copied run's record: the experiment, its protocol and events, and the agent
sessions that joined it, found by id wherever they were copied, with the
person's answers from their review lists."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

from fibsem.ai.agent import files
from fibsem.ai.evals import tasks as eval_tasks
from fibsem.ai.evals.sim.create import origin
from fibsem.util import timestamps

SETUP = "Setup Lamella Position"
POLISHING = "Polishing"
# What a review item's score was called before items took the eval task's
# review_item name.
OLD_REVIEW_NAMES = {
    "site-placement-static": ("site-setup",),
    "milling-polishing-static": ("polishing",),
}
DROPPED_WORDS = ("dropped", "not placed", "drop it")


class FromRunError(ValueError):
    """A case that can't be made from this run as asked."""


def seconds(value: Any) -> float:
    """A recorded time as POSIX seconds, 0 when it can't be read."""
    when = timestamps.to_datetime(value)
    return when.timestamp() if when else 0.0


def event_time(event: Dict[str, Any]) -> float:
    return seconds(event.get("t") or event.get("timestamp"))


def review_names(task: str) -> tuple:
    """The review item scores that answer *task*: its review_item and older names."""
    found = eval_tasks.get(task)
    own = (found.review_item,) if found and found.review_item else ()
    return own + OLD_REVIEW_NAMES.get(task, ())


def default_session_roots() -> List[Path]:
    return [files.sessions_root()]


class RunRecord:
    """One experiment folder, read; *session_roots* are where to look for its
    sessions besides the experiment folder itself."""

    def __init__(self, experiment: Path, session_roots: Iterable[Path] = ()):
        self.path = Path(experiment).expanduser().resolve()
        try:
            self.data = (
                yaml.safe_load((self.path / "experiment.yaml").read_text()) or {}
            )
        except OSError as e:
            raise FromRunError(f"{self.path} is not an experiment folder: {e}") from e
        try:
            self.protocol = (
                yaml.safe_load((self.path / "protocol.yaml").read_text()) or {}
            )
        except OSError:
            self.protocol = {}
        self.events = list(_events(self.path / "events.jsonl"))
        self.lamellae = {
            p.get("petname") or p.get("name"): p
            for p in self.data.get("positions") or []
        }
        self.session_roots = [Path(r).expanduser() for r in session_roots]
        self.sessions = self._sessions()
        self.reviews = self._reviews()

    def _sessions(self) -> List[Dict[str, Any]]:
        """The sessions that joined, each with ``copy``: its folder here, found by
        its id (the record names the folder on the microscope computer)."""
        found = origin(self.path).get("agent_sessions") or []
        for session in found:
            for root in [*self.session_roots, self.path]:
                hits = sorted(root.glob(f"*-{session['id']}")) if root.is_dir() else []
                if hits:
                    session["copy"] = str(hits[0])
                    break
        return found

    def _reviews(self) -> Dict[str, Dict[str, Any]]:
        """Every review item, by session and id, with its last answer."""
        items: Dict[str, Dict[str, Any]] = {}
        for session in self.sessions:
            if not session.get("copy"):
                continue
            for path in sorted(Path(session["copy"]).rglob("review-*.jsonl")):
                for entry in _events(path):
                    key = f"{session['id']}:{entry.get('id')}"
                    if entry.get("op") == "add":
                        items[key] = {**entry, "session": session["id"], "answer": None}
                    elif entry.get("op") == "answer" and key in items:
                        items[key]["answer"] = entry.get("answer")
        return items

    def review_for(self, task: str, item: str) -> Optional[Dict[str, Any]]:
        """The last answered review item of *task*'s kind about *item*."""
        scores = review_names(task)
        hits = [
            r
            for r in self.reviews.values()
            if r.get("score") in scores
            and r.get("item_name") == item
            and r.get("answer")
        ]
        return hits[-1] if hits else None

    def decided(self, item: str, task: str, kind: str) -> Optional[Dict[str, Any]]:
        """The last proposal of *kind* that *task* decided for *item*."""
        hits = [
            e
            for e in self.events
            if e.get("kind") == "proposal_decided"
            and (e.get("payload") or {}).get("task") == task
            and (e["payload"].get("item") or {}).get("name") == item
            and e["payload"].get("kind") == kind
        ]
        return hits[-1] if hits else None

    def first_seen(self, item_id: Optional[str]) -> float:
        """When the record first names a lamella: about when it was made."""
        if not item_id:
            return 0.0
        for e in self.events:
            ids = ((e.get("payload") or {}).get("item") or {}, e.get("item") or {})
            if any(isinstance(i, dict) and i.get("id") == item_id for i in ids):
                return event_time(e)
        return 0.0

    def config_at(self, item: str, task_name: str, t: float) -> Dict[str, Any]:
        """*item*'s config of *task_name* as it was at *t*, from the record's
        edits; its final config when it was never edited."""
        edits = [
            (event_time(e), e["payload"])
            for e in self.events
            if e.get("kind") == "edit"
            and ((e.get("payload") or {}).get("item") or {}).get("name") == item
            and e["payload"].get("task") == task_name
        ]
        whole = [x for x in edits if x[1].get("target") == "task_config"]
        before = [x for x in whole if x[0] <= t]
        after = [x for x in whole if x[0] > t]
        if before:
            config = copy.deepcopy(before[-1][1].get("after"))
        elif after and after[0][1].get("before"):
            config = copy.deepcopy(after[0][1]["before"])
        else:
            config = copy.deepcopy(
                (self.lamellae[item].get("task_config") or {}).get(task_name) or {}
            )
        for te, p in edits:  # a milling block edited on its own, up to t
            target = str(p.get("target", ""))
            if (
                target.startswith("milling.")
                and te <= t
                and isinstance(p.get("after"), dict)
            ):
                config.setdefault("milling", {})[target.split(".", 1)[1]] = (
                    copy.deepcopy(p["after"])
                )
        return config

    def task_runs(self, item: str, task_name: str) -> List[Dict[str, Any]]:
        return [
            h
            for h in self.lamellae[item].get("task_history") or []
            if (h.get("name") or h.get("task_name")) == task_name
        ]

    def local(self, item: str, recorded: str) -> Path:
        """A path the record wrote on the microscope (relative to the lamella's
        folder or the experiment's, maybe with backslashes) in this copy."""
        rel = recorded.replace("\\", "/")
        for base in (self.path / item, self.path):
            if (base / rel).exists():
                return base / rel
        return self.path / item / rel

    @property
    def instrument(self) -> Optional[str]:
        """The instrument the experiment ran on, as its session recorded it."""
        system = (self.data.get("session") or {}).get("system") or {}
        name = system.get("name") if isinstance(system, dict) else None
        return name if name and name != "Unknown" else None

    def source(self, item=None, review=None, decision=None) -> Dict[str, Any]:
        """A case's ``source``: the experiment, its sessions, the item, the
        review answer and the decision it was made from."""
        found: Dict[str, Any] = {
            "experiment": {
                "path": str(self.path),
                "id": self.data.get("_id"),
                "name": self.data.get("name"),
                # what a search on the Cases page finds it by, never shown
                # to the agent
                "instrument": self.instrument,
                "sample": (self.data.get("metadata") or {}).get("sample"),
            },
            "agent_sessions": self.sessions,
        }
        if item:
            found["item"] = {"name": item, "id": self.lamellae[item].get("id")}
        if review:
            found["review"] = {
                "session": review["session"],
                "id": review["id"],
                "title": review.get("title"),
                "answer": review["answer"],
            }
        if decision:
            found["decision"] = decision
        return found


def clean_accept(review: Optional[Dict[str, Any]]) -> bool:
    """An Accept with no note: the decision was right. One with a note accepts
    what happened, not that it was right."""
    answer = (review or {}).get("answer") or {}
    return (
        answer.get("choice") == "Accept" and not str(answer.get("note") or "").strip()
    )


def dropped(review: Optional[Dict[str, Any]]) -> bool:
    """A review item about a site the agent dropped at Setup (said in its title)."""
    title = str((review or {}).get("title") or "").lower()
    return any(w in title for w in DROPPED_WORDS)


def _events(path: Path):
    """Each JSON line of *path* (none when it is missing), skipping transcripts
    copied into the record and lines that don't parse."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        if not line.strip() or '"agent_transcript"' in line:
            continue
        try:
            yield json.loads(line)
        except ValueError:
            continue
