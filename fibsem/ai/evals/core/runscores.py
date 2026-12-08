"""Scoring a real run after it: an agent session's review list opened from
disk, with no agent, App Server or microscope, and its scored items answered
here (the evals page's Score tab).

A session is a folder of the agent's sessions (``~/.fibsem/agent/sessions``,
`fibsem.ai.agent.manager`); its review list is ``agent/review-<id>.jsonl``
and its experiment the one its link names (`fibsem.ai.agent.files`). The list
is read as the Agent page reads it (`fibsem.server.agent.review.ReviewStore`),
with the kinds its playbook scores, and an answer given here is a line of that
same file, marked as given after the run: nothing is sent to an agent. A
session still running is scored on its Agent page, so answers here are
refused while it runs. A session copied to another computer may name an
experiment path that isn't there: given an experiments folder, the
experiment is then looked for in it by its folder's name.

A result due with no item filed (a lamella polished with no ``milling-``
item, say) can be scored here too: the item is added, with the newest
pictures of its lamella or grid, and answered at once. A site's outcome is
due for every site the session tried (its Setup started), not only the
polished ones, since a site that failed before polishing is the fail the
outcome counts (`labruns`).
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from fibsem.ai.agent import evidence as evidence_record
from fibsem.ai.agent import manager, playbooks, sources
from fibsem.ai.agent.files import FOLDER, LINK, AgentFiles
from fibsem.ai.agent.review_rules import ScoreKind
from fibsem.ai.evals.core import labruns
from fibsem.analysis.root import FileRefusal
from fibsem.applications.autolamella.structures import Experiment
from fibsem.imaging.evidence import OPERATOR, EvidenceRefused
from fibsem.server.agent import review
from fibsem.util.process import same_process
from fibsem.util.timestamps import to_datetime

# How an answer or an item given here is marked in the list.
AFTER = "after the run"
# The playbook whose kinds a session that names none is scored on.
DEFAULT_PLAYBOOK = "autolamella"
IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


class ScoreRefused(RuntimeError):
    """A request this page won't do: its HTTP status and words."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _started(record: Dict[str, Any]) -> Optional[str]:
    runs = record.get("runs") or []
    return runs[0].get("started") if runs else None


def running(record: Dict[str, Any]) -> bool:
    """Whether the session's last run is still going: not ended, and its
    process alive."""
    runs = record.get("runs") or []
    last = runs[-1] if runs else {}
    if not last or "ended" in last:
        return False
    return same_process(last.get("pid"), last.get("pid_started"))


def _playbook_name(record: Dict[str, Any]) -> str:
    named = record.get("playbook")
    if isinstance(named, dict):
        named = named.get("name")
    return named if isinstance(named, str) and named else DEFAULT_PLAYBOOK


def kinds_of(record: Dict[str, Any]) -> List[ScoreKind]:
    """What the session's playbook scores, as its file is now; the default
    playbook's when the session's is gone or doesn't load."""
    root = sources.find_root()
    for name in (_playbook_name(record), DEFAULT_PLAYBOOK):
        try:
            return list(playbooks.load(name, root).scores)
        except playbooks.PlaybookError:
            continue
    return []


def _newest_images(
    folder: Path, root: Path, most: int = review.MAX_IMAGES
) -> List[str]:
    """The newest images in *folder* (not below it), as paths in *root*."""
    if not folder.is_dir():
        return []
    found = [
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    ]
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.relative_to(root).as_posix() for p in found[:most]]


def _grid_of(experiment: Experiment, item_id: str) -> Optional[str]:
    site = next((p for p in experiment.positions if p.id == item_id), None)
    grid_id = getattr(site, "grid_id", None)
    grid = next((g for g in experiment.grids if g.id == grid_id), None)
    return grid.name if grid is not None else None


def _found(path: Optional[str], experiments: Optional[Path]) -> Optional[str]:
    """The experiment at *path*; else, when *path* isn't on this computer,
    the folder of its name in *experiments*; else None."""
    if path and os.path.isdir(path):
        return path
    if not path or experiments is None:
        return None
    # A Windows path read on another system is one name: split on either slash.
    name = path.replace("\\", "/").rstrip("/").split("/")[-1]
    moved = Path(experiments) / name
    return str(moved) if name and moved.is_dir() else None


class Session:
    """One session's folder, its experiment and its review list."""

    def __init__(self, folder: Path, experiments: Optional[Path] = None) -> None:
        self.folder = folder
        self.record = manager.read_json(folder / manager.RECORD)
        self.id: str = self.record.get("session_id") or folder.name.split("-")[-1]
        self.agent = folder / FOLDER
        link = manager.read_json(self.agent / LINK)
        path = link.get("path")
        self.experiment_path: Optional[str] = _found(path, experiments)
        self.experiment_name: str = link.get("name") or (
            Path(path).name if path else ""
        )
        self.store = review.ReviewStore(
            lambda: self.experiment_path,
            files=AgentFiles(lambda: self.experiment_path, folder=lambda _: self.agent),
        )

    def items(self) -> List[Dict[str, Any]]:
        return self.store.current(self.id)

    def experiment(self) -> Optional[Experiment]:
        if not self.experiment_path:
            return None
        found = Path(self.experiment_path) / "experiment.yaml"
        if not found.is_file():
            return None
        try:
            return Experiment.load(found)
        except Exception as error:  # noqa: BLE001 - scored without the record
            raise ScoreRefused(
                500, f"Could not read the experiment {found}: {error}"
            ) from error

    def summary(self) -> Dict[str, Any]:
        items = self.items()
        scored = [i for i in items if i.get("score")]
        return {
            "id": self.id,
            "folder": self.folder.name,
            "started": _started(self.record),
            "running": running(self.record),
            "playbook": _playbook_name(self.record),
            "goal": (self.record.get("goal") or "").strip()[:200],
            "experiment": {"name": self.experiment_name, "path": self.experiment_path},
            "items": len(items),
            "scored": sum(1 for i in scored if i.get("answer")),
            "to_score": sum(
                1 for i in scored if not i.get("answer") and not i.get("closed")
            ),
        }

    def due(
        self, experiment: Optional[Experiment], kinds: Sequence[ScoreKind]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Per kind, the grids and items the session took through its step
        (`review.reached_in`), every site it tried due its outcome."""
        if experiment is None:
            return {}
        since = _started(self.record)
        found = review.reached_in(list(experiment.positions), kinds, since)
        if any(k.name == labruns.OUTCOME for k in kinds):
            start = to_datetime(since)
            start = start.astimezone() if start is not None else None
            mine = []
            for site in labruns.tried(list(experiment.positions)):
                began = [to_datetime(r.start_timestamp) for r in site.task_history]
                if start is None or any(
                    b is not None and b.astimezone() >= start for b in began
                ):
                    mine.append({"item_id": site.id, "item_name": site.name})
            found[labruns.OUTCOME] = mine
        return found

    def images_for(
        self, experiment: Optional[Experiment], kind: ScoreKind, name: str
    ) -> List[str]:
        """The newest pictures of the lamella or grid a result is about."""
        if experiment is None or not self.experiment_path:
            return []
        root = Path(self.experiment_path)
        folder = root / "grids" / name if kind.per_grid else root / name
        return _newest_images(folder, root)


class Sessions:
    """The agent sessions under *root*, and the one opened last (whose
    experiment the page's pictures are read from)."""

    def __init__(
        self, root: Optional[Path] = None, experiments: Optional[Path] = None
    ) -> None:
        self.root = Path(root).expanduser() if root else manager.sessions_dir()
        self.experiments = Path(experiments).expanduser() if experiments else None
        self.opened: Optional[Session] = None

    def list(self) -> List[Dict[str, Any]]:
        """Every session with a review list or an experiment, newest first."""
        found = []
        for folder in manager.folders(self.root):
            session = Session(folder, self.experiments)
            if not session.experiment_path and not any(
                session.agent.glob("review-*.jsonl")
            ):
                continue
            found.append(session.summary())
        return found

    def find(self, session_id: str) -> Session:
        folder = manager.find_folder(session_id, self.root)
        if folder is None or not (folder / manager.RECORD).is_file():
            raise ScoreRefused(404, f"No session {session_id} in {self.root}.")
        return Session(folder, self.experiments)

    def open(self, session_id: str) -> Dict[str, Any]:
        """Session *session_id*'s list as the Scores window reads it: its
        items, counts and kinds, and for each result due with no item, the
        pictures it would be scored on."""
        session = self.find(session_id)
        self.opened = session
        kinds = kinds_of(session.record)
        experiment = session.experiment()
        reached = session.due(experiment, kinds)
        with session.store.lock:
            items = session.items()
            counts = session.store.counts(reached, kinds)
            shown = [session.store.view(i) for i in items]
        known = {k.name: k for k in kinds}
        missing = [
            {
                "kind": name,
                "name": what,
                "images": session.images_for(experiment, known[name], what),
            }
            for name, tally in counts["scores"].items()
            if name in known
            for what in tally["missing"]
        ]
        return {
            **session.summary(),
            "session_id": session.id,
            "items": shown,
            "counts": counts,
            "kinds": [k.view() for k in kinds],
            "missing": missing,
        }

    def experiment_root(self, experiment: Optional[str] = None) -> str:
        """The folder the page's pictures are read from: the opened session's
        experiment (`fibsem.server.app_routes.build_files_router`)."""
        path = self.opened.experiment_path if self.opened else None
        if experiment or not path:
            raise FileRefusal(
                404, "not_found", "Open a session with an experiment first."
            )
        return path

    def _writable(self, session_id: str) -> Session:
        session = self.find(session_id)
        if running(session.record):
            raise ScoreRefused(
                409, "This session is still running: score it on its Agent page."
            )
        return session

    def _evidence(self, session: Session, marks: Optional[Dict[str, Any]]):
        if not marks:
            return None
        try:
            return evidence_record.save(
                lambda: session.experiment_path,
                image=marks.get("image"),
                marks=marks.get("marks"),
                channels=marks.get("channels"),
                by=OPERATOR,
            )["evidence_id"]
        except EvidenceRefused as refusal:
            raise ScoreRefused(refusal.status_code, refusal.message) from refusal

    @staticmethod
    def _answer(choice: str, note: str, evidence: Optional[str]) -> Dict[str, Any]:
        note = note.strip()
        if len(note) > review.MAX_NOTE:
            raise ScoreRefused(422, f"A note is at most {review.MAX_NOTE} characters.")
        return {
            "choice": choice,
            "note": note,
            "evidence": evidence,
            "message_id": None,
            "at": review.now(),
            "by": AFTER,
        }

    def answer(
        self,
        session_id: str,
        item_id: str,
        choice: str,
        note: str = "",
        marks: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Answer (or change the answer to) item *item_id*, after the run."""
        session = self._writable(session_id)
        with session.store.lock:
            session.items()
            item = session.store.find(item_id)
            if item is None:
                raise ScoreRefused(404, f"No review item {item_id}.")
            if item.get("closed"):
                raise ScoreRefused(409, f"Review item {item_id} is closed.")
            if choice not in item["options"]:
                raise ScoreRefused(422, f"choice is one of {item['options']}.")
            answer = self._answer(choice, note, self._evidence(session, marks))
            return session.store.view(session.store.answer(session.id, item_id, answer))

    def add(
        self,
        session_id: str,
        kind_name: str,
        name: str,
        choice: str,
        note: str = "",
        marks: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Score a result due with no item: the item added for *name* (a
        lamella, or a grid for a kind scored per grid) and answered."""
        session = self._writable(session_id)
        kinds = {k.name: k for k in kinds_of(session.record)}
        kind = kinds.get(kind_name)
        if kind is None:
            raise ScoreRefused(422, f"kind is one of {list(kinds)}.")
        if choice not in review.OPTIONS:
            raise ScoreRefused(422, f"choice is one of {list(review.OPTIONS)}.")
        experiment = session.experiment()
        due = session.due(experiment, [kind]).get(kind.name, [])
        found = next(
            (
                d
                for d in due
                if review.same(d.get("item_name", "")) == review.same(name)
            ),
            None,
        )
        if found is None:
            raise ScoreRefused(404, f"{name!r} is not due a {kind.name} score.")
        name = found["item_name"]
        item: Dict[str, Any] = {
            "level": "done",
            "title": f"{kind.label}: scored after the run",
            "text": "Nothing was filed for this during the run.",
            "about": name,
            "images": session.images_for(experiment, kind, name),
            "facts": [],
            "options": list(review.OPTIONS),
            "score": kind.name,
            "by": AFTER,
        }
        if not kind.per_grid:
            item.update(item_id=found["item_id"], item_name=found["item_name"])
        if kind.grid_in_about and experiment is not None:
            # Its about names the lamella's grid, as the agent's items do.
            item["about"] = _grid_of(experiment, found["item_id"]) or name
        evidence = self._evidence(session, marks)
        with session.store.lock:
            session.items()
            added = session.store.add(session.id, item)
            answer = self._answer(choice, note, evidence)
            answered = session.store.answer(session.id, added["id"], answer)
            return session.store.view(answered)
