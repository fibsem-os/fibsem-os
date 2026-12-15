"""The agent's review list: its finished work, what it wants the operator to
look at, and what it waits on, each with its pictures.

The agent adds an item (``review_add``) at one of three levels: ``done`` (a
record of finished work), ``check`` (it wants a look, and carries on) or
``wait`` (it holds that piece of work until someone answers). The operator
reads the list on the Agent page and answers an item with one of its options
(Accept or Reject unless the agent gave its own), a note and marks on a
picture; the answer reaches the agent as the operator's message
(`fibsem.server.agent.operator`). The agent may close an item it no longer
needs answered. Nothing is enforced: a wait is the agent's own promise.

An item may be a scored result (``score``: one of the kinds the session's
playbook scores, `review_rules.ScoreKind`, with ``item_name`` the item it
scores, or ``about`` the grid for a kind scored per grid): the operator's
Accept is a pass and Reject a fail, with the note saying why. The run's scores
are counted from these. A playbook with no kinds takes no scored items.

An item's pictures may carry the agent's marks (``images`` entries of
``{image, marks}``). Marked pictures are kept as the agent's evidence
(`fibsem.ai.agent.evidence`), a drawn picture the item cites by its path, so
a marked picture is saved one way only; a picture the draw tools drew is
cited as it is. The list shows each drawn picture as the image it was drawn
on, with the marks drawn there.

Kept at ``agent/review-<session id>.jsonl`` beside the plan (`AgentFiles`):
one line per item added, answered or closed, read back in order.
"""

import json
import logging
import os
import re
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

from fastapi import APIRouter, Depends, HTTPException, Request

from fibsem.ai.agent import evidence as evidence_record
from fibsem.ai.agent.files import AgentFiles
from fibsem.ai.agent.review_rules import ScoreKind
from fibsem.imaging import evidence
from fibsem.imaging.marks import drawn_from
from fibsem.server.access.levels import AgentLevel
from fibsem.server.agent.plan import running_session
from fibsem.server.agent.session import running_playbook
from fibsem.server.auth import (
    AuthConfig,
    is_operator_token,
    refusal_error,
    require_level,
)
from fibsem.server.bodies import ReviewAddBody, ReviewCloseBody
from fibsem.util.timestamps import to_datetime
from fibsem.workflows.experiment import find_item as find_experiment_item

logger = logging.getLogger(__name__)

ADDED = "agent_review_added"
ANSWERED = "agent_review_answered"
CLOSED = "agent_review_closed"
LEVELS = ("done", "check", "wait")
OPTIONS = ("Accept", "Reject")
MAX_TITLE = 120
MAX_TEXT = 2000
MAX_ABOUT = 60
MAX_OPTION = 40
MAX_OPTIONS = 4
MAX_IMAGES = 4
MAX_FACTS = 4
MAX_NOTE = 4000
MAX_ITEMS = 10


def _invalid(message: str) -> Exception:
    return refusal_error(422, "invalid", message)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _line(raw: Any, name: str, most: int, required: bool = False) -> str:
    text = raw.strip() if isinstance(raw, str) else ""
    if (required and not text) or len(text) > most or "\n" in text:
        need = "a line" if required else "at most a line"
        raise _invalid(f"{name} is {need} of at most {most} characters.")
    return text


def _relative(path: str) -> str:
    path = path.strip().replace("\\", "/")
    if path.startswith("/") or ".." in path.split("/") or ":" in path:
        raise _invalid(
            f"{path!r}: images are paths inside the experiment, as the "
            "image tools answer them."
        )
    return path


def _marked(entry: Dict[str, Any], root: Optional[str]) -> str:
    """An ``{image, marks?}`` entry as the path the item cites: the image
    itself when unmarked or already a drawn picture; else the marks are kept
    as evidence (checked and drawn as evidence is) and its drawn picture is
    cited."""
    if set(entry) - {"image", "marks"} or not isinstance(entry.get("image"), str):
        raise _invalid("An image with marks is {image, marks?}.")
    path = _relative(entry["image"])
    if not root:
        raise refusal_error(
            409, "no_experiment", "Marks on a picture need an open experiment."
        )
    root = os.path.realpath(root)
    full = os.path.realpath(os.path.join(root, path))
    if os.path.commonpath([root, full]) != root or not os.path.isfile(full):
        raise _invalid(f"No image {path!r} in the experiment.")
    if entry.get("marks") is None or drawn_from(full) is not None:
        return path
    try:
        kept = evidence_record.save(lambda: root, image=path, marks=entry["marks"])
    except evidence.EvidenceRefused as refusal:
        raise refusal_error(
            refusal.status_code, refusal.error_type, refusal.message
        ) from refusal
    return kept["evidence_id"]


def _shown(path: str, root: Optional[str]) -> Tuple[str, Optional[Dict[str, Any]]]:
    """A cited picture as the list shows it: a drawn picture as the image it
    was drawn on, with the marks drawn there; any other as it is."""
    if not root:
        return path, None
    root = os.path.realpath(root)
    drawn = drawn_from(os.path.join(root, path))
    if drawn is None:
        return path, None
    source = os.path.relpath(os.path.realpath(drawn["source"]), root)
    if source.startswith(".."):
        return path, None
    return source.replace(os.sep, "/"), drawn.get("marks") or None


def _images(raw: Optional[List[Any]], root: Optional[str] = None) -> List[str]:
    """The paths the item cites, the key one first."""
    paths: List[str] = []
    for entry in raw or []:
        if isinstance(entry, dict):
            path = _marked(entry, root)
        elif isinstance(entry, str) and entry.strip():
            path = _relative(entry)
        else:
            continue
        if path not in paths:
            paths.append(path)
    if len(paths) > MAX_IMAGES:
        raise _invalid(f"images is at most {MAX_IMAGES} images.")
    return paths


def _view_images(item: Dict[str, Any], root: Optional[str]) -> Dict[str, Any]:
    """*item* with each drawn picture it cites shown as the image it was drawn
    on and the marks there (`_shown`), beside any marks it holds itself."""
    images: List[str] = []
    marks: Dict[str, Any] = dict(item.get("marks") or {})
    for cited in item.get("images", []):
        path, on = _shown(cited, root)
        if path not in images:
            images.append(path)
        if on:
            marks[path] = on
    return {**item, "images": images, "marks": marks}


def _facts(raw: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    found = []
    for fact in raw or []:
        if not isinstance(fact, dict):
            raise _invalid("facts is a list of {label, value}.")
        found.append(
            {
                "label": _line(fact.get("label"), "A fact's label", 30, True),
                "value": _line(fact.get("value"), "A fact's value", 80, True),
            }
        )
    if len(found) > MAX_FACTS:
        raise _invalid(f"facts is at most {MAX_FACTS}.")
    return found


def _options(raw: Optional[List[str]]) -> List[str]:
    if not raw:
        return list(OPTIONS)
    found = [_line(o, "An option", MAX_OPTION, True) for o in raw]
    if not 2 <= len(found) <= MAX_OPTIONS or len(set(found)) < len(found):
        raise _invalid(f"options is 2 to {MAX_OPTIONS} different answers.")
    return found


def state(item: Dict[str, Any]) -> str:
    """waiting, to_check, answered, closed or done."""
    if item.get("answer"):
        return "answered"
    if item.get("closed"):
        return "closed"
    return {"wait": "waiting", "check": "to_check"}.get(item["level"], "done")


class ReviewStore:
    """One session's review list, in memory and in the session's folder."""

    def __init__(
        self,
        experiment_path: Callable[[], Optional[str]],
        files: Optional[AgentFiles] = None,
    ) -> None:
        self._files = files or AgentFiles(experiment_path)
        self._experiment_path = experiment_path
        self.session_id: Optional[str] = None
        self.items: List[Dict[str, Any]] = []
        # The agent adds and the operator answers on different threads: one
        # change at a time, each on disk before it is held.
        self.lock = threading.RLock()

    def _file(self, session_id: str) -> Optional[Path]:
        folder = self._files.folder(session_id)
        return folder / f"review-{session_id}.jsonl" if folder is not None else None

    def current(self, session_id: Optional[str]) -> List[Dict[str, Any]]:
        """The list of *session_id*: what is held, else read from its file."""
        with self.lock:
            return self._current(session_id)

    def _current(self, session_id: Optional[str]) -> List[Dict[str, Any]]:
        if session_id != self.session_id:
            self.session_id, self.items = session_id, []
            path = self._file(session_id) if session_id else None
            if path is not None and path.is_file():
                try:
                    for line in path.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            self._apply(json.loads(line))
                except (OSError, ValueError):
                    logger.warning("could not read the review %s", path, exc_info=True)
        return self.items

    def _apply(self, change: Dict[str, Any]) -> None:
        op = change.get("op")
        if op == "add":
            self.items.append({k: v for k, v in change.items() if k != "op"})
            return
        item = self.find(change.get("id"))
        if item is None:
            return
        if op == "answer":
            # A changed answer replaces the one before, which is kept.
            if item.get("answer"):
                item.setdefault("earlier", []).append(item["answer"])
            item["answer"] = change.get("answer")
        elif op == "close":
            item["closed"] = change.get("closed")
        elif op == "told" and item.get("answer"):
            item["answer"]["message_id"] = change.get("message_id")

    def _write(self, change: Dict[str, Any]) -> None:
        """*change* on disk, then held; refused (503 not_saved) when it can't
        be written, so nothing is held that the file doesn't have."""
        path = self._file(self.session_id) if self.session_id else None
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as out:
                    out.write(json.dumps(change) + "\n")
            except OSError as error:
                logger.warning("could not write the review %s", path, exc_info=True)
                raise refusal_error(
                    503,
                    "not_saved",
                    f"The review list could not be saved ({error}): nothing was changed.",
                ) from error
        self._apply(change)

    def find(self, item_id: Any) -> Optional[Dict[str, Any]]:
        return next((i for i in self.items if i["id"] == item_id), None)

    def add(self, session_id: Optional[str], item: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            self._current(session_id)
            item = {"id": f"r{len(self.items) + 1}", "at": now(), **item}
            self._write({"op": "add", **item})
            # Just written, so it is there (as below).
            return cast(Dict[str, Any], self.find(item["id"]))

    def answer(
        self, session_id: Optional[str], item_id: str, answer: Dict[str, Any]
    ) -> Dict[str, Any]:
        with self.lock:
            answerable_item(self, session_id, item_id)
            self._write({"op": "answer", "id": item_id, "answer": answer})
            return cast(Dict[str, Any], self.find(item_id))

    def told(self, session_id: Optional[str], item_id: str, message_id: str) -> None:
        """The message that told the agent of the answer to *item_id*."""
        with self.lock:
            self._current(session_id)
            self._write({"op": "told", "id": item_id, "message_id": message_id})

    def close(
        self, session_id: Optional[str], item_id: str, reason: str
    ) -> Dict[str, Any]:
        with self.lock:
            open_item(self, session_id, item_id)
            closed = {"reason": reason, "at": now()}
            self._write({"op": "close", "id": item_id, "closed": closed})
            return cast(Dict[str, Any], self.find(item_id))

    def view(self, item: Dict[str, Any]) -> Dict[str, Any]:
        item = {k: v for k, v in item.items() if k != "evidence"}
        item = _view_images(item, self._experiment_path())
        return {**item, "state": state(item)}

    def counts(
        self,
        reached: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        kinds: Sequence[ScoreKind] = (),
    ) -> Dict[str, Any]:
        found: Dict[str, Any] = {
            "waiting": 0,
            "to_check": 0,
            "rejected": 0,
            "all": len(self.items),
            "scores": scores(self.items, reached),
            "by_score": by_score(self.items, reached, kinds),
        }
        for item in self.items:
            said = state(item)
            if said in found:
                found[said] += 1
            choice = (item.get("answer") or {}).get("choice")
            if choice == "Reject":
                found["rejected"] += 1
        return found


# What ties an item to the experiment, filled in by the server from the
# names the agent gave.
TIED = ("item_id", "item_name", "task_id", "task_name")


def _instant(value: Any) -> Optional[datetime]:
    """A recorded time as an aware datetime (a naive one read as this
    machine's zone), or None."""
    found = to_datetime(value)
    return found.astimezone() if found is not None else None


def reached_in(
    items, kinds: Sequence[ScoreKind], since: Any = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Per kind of *kinds* read from the record, the *items* the run took
    through that step since *since* (the session's start): for a kind of new
    items, each item with no run before the session (one with runs from
    earlier was an earlier session's); for a kind of task types, each item
    whose run of one finished or failed in the session. A kind of neither
    isn't read from the record, so only an item filed for it counts."""
    start = _instant(since)
    found: Dict[str, List[Dict[str, Any]]] = {
        kind.name: [] for kind in kinds if kind.new_items or kind.task_types
    }
    for item in items:
        named = {"item_id": getattr(item, "id", None), "item_name": item.name}
        runs = list(getattr(item, "task_history", None) or [])
        began = [_instant(getattr(r, "start_timestamp", None)) for r in runs]
        new = start is None or all(b is not None and b >= start for b in began)
        for kind in kinds:
            if kind.new_items and new:
                found[kind.name].append(named)
            for run, at in zip(runs, began):
                status = getattr(getattr(run, "status", None), "name", "")
                if run.task_type not in kind.task_types:
                    continue
                if status not in ("Completed", "Failed"):
                    continue
                if start is not None and (at is None or at < start):
                    continue
                found[kind.name].append(named)
                break
    return found


def resolve_review_item(
    experiment, item_name: str, task_name: str, task_types: Sequence[str] = ()
) -> Dict[str, Any]:
    """The item named *item_name* and its run named *task_name* in
    *experiment*, as their ids and names: refused (404 not_found, naming the
    ones there are) when the experiment hasn't them. With no task named, the
    item's latest run of one of *task_types* (the scored kind's), if any."""
    if not item_name:
        raise _invalid("task_name goes with the item_name it is a task of.")
    if experiment is None:
        raise refusal_error(409, "no_experiment", "No experiment is loaded.")
    item, why = find_experiment_item(experiment, item_name)
    if item is None:
        # No item comes with why not.
        why = cast(Dict[str, Any], why)
        raise refusal_error(
            404, "not_found", why["error"], item_names=why["item_names"]
        )
    runs = list(getattr(item, "task_history", None) or [])
    if task_name:
        named = [r for r in runs if same(r.name) == same(task_name)]
        if not named:
            raise refusal_error(
                404,
                "not_found",
                f"{item.name} has no task {task_name!r}.",
                task_names=sorted({r.name for r in runs}),
            )
        run = named[-1]
    elif task_types:
        run = next((r for r in reversed(runs) if r.task_type in task_types), None)
    else:
        run = None
    return {
        "item_id": item.id,
        "item_name": item.name,
        "task_id": getattr(run, "task_id", None),
        "task_name": getattr(run, "name", None),
    }


def same(name: str) -> str:
    """A grid's or item's name as compared: letters and digits, lower case
    ("Lamella 01" and "lamella-01" are one)."""
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def _key(item: Dict[str, Any]) -> str:
    """What a scored item scores: its experiment item's id, else (an older item, or a
    grid) its about as compared."""
    return item.get("item_id") or same(item.get("about", ""))


def _results(
    items: List[Dict[str, Any]],
    reached: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[tuple, Dict[str, Any]]:
    """Per (kind, what it scores): its result (passed, failed, open, closed
    or missing), the redos after its first answer, its items and its name.
    Its first answered item is the result; a later answered one for the same
    (a redo after a Reject) is after_help. A name in *reached* (per kind, the
    grids or items the run took through that step) with no item is missing.
    One whose items the agent all closed unanswered is closed."""
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for item in items:
        if item.get("score"):
            groups.setdefault((item["score"], _key(item)), []).append(item)
    found: Dict[tuple, Dict[str, Any]] = {}
    for at, group in groups.items():
        answered = [i for i in group if i.get("answer")]
        if answered:
            choice = answered[0]["answer"].get("choice")
            result = "passed" if choice == "Accept" else "failed"
        elif any(not i.get("closed") for i in group):
            result = "open"
        else:
            result = "closed"
        found[at] = {
            "result": result,
            "after_help": max(len(answered) - 1, 0),
            "items": group,
            "name": group[0].get("about", ""),
        }
    for kind, runs in (reached or {}).items():
        for run in runs:
            name = run.get("item_name") or ""
            if (kind, run.get("item_id")) in groups or (kind, same(name)) in groups:
                continue
            key = run.get("item_id") or same(name)
            found[(kind, key)] = {
                "result": "missing",
                "after_help": 0,
                "items": [],
                "name": name,
            }
    return found


def _tally() -> Dict[str, Any]:
    return {
        "passed": 0,
        "failed": 0,
        "open": 0,
        "after_help": 0,
        "missing": [],
        "closed": [],
    }


def scores(
    items: List[Dict[str, Any]],
    reached: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Per kind (part) scored: passed, failed and still open, one per grid or
    item (`_results`). A missing one and a closed one each count as a fail."""
    found: Dict[str, Dict[str, Any]] = {}
    for (kind, _), one in _results(items, reached).items():
        counts = found.setdefault(kind, _tally())
        result = one["result"]
        counts["after_help"] += one["after_help"]
        if result in ("missing", "closed"):
            counts[result].append(one["name"])
            counts["failed"] += 1
        else:
            counts[result] += 1
    return found


def _unit(kind: Optional[ScoreKind], key: str, one: Dict[str, Any]) -> str:
    """What a part's result is rolled up on: its grid for a score per grid
    (the grid its items name in about), else the item it scores."""
    if kind is not None and kind.grid_unit and one["items"]:
        return same(one["items"][0].get("about", "")) or key
    return key


def by_score(
    items: List[Dict[str, Any]],
    reached: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    kinds: Sequence[ScoreKind] = (),
) -> Dict[str, Dict[str, int]]:
    """Per score of *kinds* (grid, site, milling): passed, failed and open,
    one per grid or lamella. A grid or lamella fails its score when any part
    of it there failed (a Reject, missing or closed), is open while any part
    waits for an answer, and passes when every part there passed. Parts are
    counted on their own first answer, so a redo of one part never hides
    another's fail."""
    known = {kind.name: kind for kind in kinds}
    units: Dict[tuple, List[str]] = {}
    for (name, key), one in _results(items, reached).items():
        kind = known.get(name)
        if kind is None:
            continue
        units.setdefault((kind.score, _unit(kind, key, one)), []).append(one["result"])
    found: Dict[str, Dict[str, int]] = {}
    for kind in kinds:
        found.setdefault(kind.score, {"passed": 0, "failed": 0, "open": 0})
    for (score, _), results in units.items():
        if any(r in ("failed", "missing", "closed") for r in results):
            found[score]["failed"] += 1
        elif "open" in results:
            found[score]["open"] += 1
        else:
            found[score]["passed"] += 1
    return found


def store_of(
    request: Request, experiment_path: Callable[[], Optional[str]]
) -> ReviewStore:
    """The app's review store, made on first use."""
    store = getattr(request.app.state, "agent_review", None)
    if store is None:
        store = request.app.state.agent_review = ReviewStore(
            experiment_path, files=getattr(request.app.state, "agent_files", None)
        )
    return store


def answerable_item(store: ReviewStore, session_id: Optional[str], item_id: str):
    """The item *item_id* as the operator may answer it: open, or answered
    already (a changed answer); refused once the agent closed it."""
    store.current(session_id)
    item = store.find(item_id)
    if item is None:
        raise refusal_error(404, "not_found", f"No review item {item_id}.")
    if item.get("closed"):
        raise refusal_error(409, "not_open", f"Review item {item_id} is closed.")
    return item


def open_item(store: ReviewStore, session_id: Optional[str], item_id: str):
    """The item *item_id* of the session's list, refused when it is not
    there or no longer waits for an answer."""
    store.current(session_id)
    item = store.find(item_id)
    if item is None:
        raise refusal_error(404, "not_found", f"No review item {item_id}.")
    if item.get("answer") or item.get("closed"):
        raise refusal_error(
            409, "not_open", f"Review item {item_id} is already {state(item)}."
        )
    return item


def _score_kind(
    kinds: Sequence[ScoreKind], score: str, body: ReviewAddBody, item_name: str
) -> ScoreKind:
    """The kind an item scores, refused (422) when the playbook scores no such
    kind, or the item doesn't name what it scores."""
    known = {k.name: k for k in kinds}
    kind = known.get(score)
    if kind is None and not known:
        raise _invalid("Your playbook scores nothing: leave score out.")
    if kind is None:
        raise _invalid(f"score is one of {list(known)}.")
    if kind.per_grid:
        if not body.about.strip():
            raise _invalid(f"A {score} score names its grid in about ('Grid 1').")
    elif not item_name:
        raise _invalid(
            f"A {score} score names its {kind.item.split()[0]} in item_name, as "
            f"the experiment names it: one item per {kind.item}."
        )
    if body.options:
        raise _invalid(
            "A scored item is answered Accept (pass) or Reject (fail): "
            "leave options out."
        )
    return kind


def _bodies(body: ReviewAddBody) -> List[ReviewAddBody]:
    """The items *body* adds: itself, or each of its ``items``."""
    if body.items is None:
        return [body]
    if body != ReviewAddBody(items=body.items):
        raise _invalid("Give items, or one item's fields, not both.")
    if not 1 <= len(body.items) <= MAX_ITEMS:
        raise _invalid(f"items is 1 to {MAX_ITEMS} items.")
    bodies = []
    for n, entry in enumerate(body.items, start=1):
        if not isinstance(entry, dict) or "items" in entry:
            raise _invalid(f"Item {n}: each is an item's fields, as one add takes.")
        try:
            bodies.append(ReviewAddBody(**entry))
        except (TypeError, ValueError) as exc:
            raise _invalid(f"Item {n}: {exc}") from None
    return bodies


def _each(
    bodies: List[ReviewAddBody],
    check: Callable[[ReviewAddBody], Dict[str, Any]],
    batched: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Each of *bodies* checked as the item it adds; in a *batched* call a
    refusal names the item it was for."""
    checked = []
    for n, one in enumerate(bodies, start=1):
        try:
            checked.append(check(one))
        except HTTPException as exc:
            if batched is not None and isinstance(exc.detail, dict):
                said = exc.detail.get("message", "")
                exc.detail["message"] = f"Item {n}: {said} Nothing was added."
            raise
    return checked


def _added_record(added: Dict[str, Any], session_id: str) -> Dict[str, Any]:
    return {
        "id": added["id"],
        "level": added["level"],
        "title": added["title"],
        "about": added["about"],
        "score": added.get("score", ""),
        **{k: added[k] for k in TIED if added.get(k)},
        "session_id": session_id,
    }


def build_agent_review_router(
    experiment_path: Callable[[], Optional[str]],
    emit: Optional[Callable[..., None]] = None,
    reached: Optional[Callable[..., Dict[str, List[Dict[str, Any]]]]] = None,
    resolve: Optional[Callable[[str, str, Sequence[str]], Dict[str, Any]]] = None,
    kinds: Optional[Callable[[], Sequence[ScoreKind]]] = None,
) -> APIRouter:
    """``/app/agent/review``: the agent adds and closes items, both read
    them; the operator's answer is on the operator's router. *kinds* are what
    the runs are scored on, else the running session's playbook's; *reached*
    reads, per kind, the items due a score since a time (``reached(since,
    kinds)``); *resolve* ties the names an item gives to the experiment's
    ids."""
    router = APIRouter(
        prefix="/app/agent", dependencies=[Depends(require_level(AgentLevel.WATCH))]
    )

    def _record(kind: str, payload: Dict[str, Any]) -> None:
        if emit is None:
            return
        try:
            emit(kind, payload, actor="agent")
        except Exception:  # noqa: BLE001 - the record never costs the item
            logger.debug("could not record %s", kind, exc_info=True)

    def _agent_session(request: Request) -> str:
        auth: AuthConfig = request.app.state.auth
        if is_operator_token(auth, request.headers.get("Authorization")):
            raise refusal_error(
                403, "agent_only", "The agent adds and closes review items."
            )
        found = running_session(auth)
        if found is None:
            raise refusal_error(
                409,
                "no_session",
                "No agent session is running: the review list is the session's.",
            )
        return found

    def _reached(since: Any, known) -> Dict[str, List[Dict[str, Any]]]:
        if reached is None or not known:
            return {}
        try:
            return reached(since, known)
        except Exception:  # noqa: BLE001 - the counts never cost the list
            logger.debug("could not read which items were scored", exc_info=True)
            return {}

    def _kinds(request: Request) -> Sequence[ScoreKind]:
        if kinds is not None:
            return tuple(kinds())
        playbook = running_playbook(request.app.state.auth.agent_session)
        return tuple(playbook.scores) if playbook is not None else ()

    def _resolve(
        item_name: str, task_name: str, kind: Optional[ScoreKind]
    ) -> Dict[str, Any]:
        """The item and task named, with their ids, as the experiment has
        them: refused, naming the ones there are, when it hasn't."""
        if not item_name and not task_name:
            return {}
        if resolve is None:
            return {"item_name": item_name or None, "task_name": task_name or None}
        return resolve(item_name, task_name, kind.task_types if kind else ())

    def _since(session: Dict[str, Any], items: List[Dict[str, Any]]) -> Any:
        """When the session's work began: its start, or its first item if
        that is earlier (a resumed session reports a new start)."""
        times = (session.get("started"), items[0]["at"] if items else None)
        found = [t for t in map(_instant, times) if t is not None]
        return min(found) if found else None

    @router.get("/review")
    def get_review(request: Request, show: str = "all", about: str = ""):
        session = request.app.state.auth.agent_session or {}
        store = store_of(request, experiment_path)
        with store.lock:
            items = store.current(session.get("session_id"))
            shown = [store.view(i) for i in items]
            since = _since(session, items)
            known = _kinds(request)
            counts = store.counts(_reached(since, known), known)
            session_id = store.session_id
        if show != "all":
            shown = [i for i in shown if i["state"] == show]
        if about:
            shown = [i for i in shown if about.lower() in i.get("about", "").lower()]
        return {
            "session_id": session_id,
            "items": shown,
            "counts": counts,
            "kinds": [kind.view() for kind in known],
        }

    def _checked(request: Request, body: ReviewAddBody) -> Dict[str, Any]:
        """*body* as the item to add, refused (422) when it is not one."""
        if body.level not in LEVELS:
            raise _invalid(f"level is one of {list(LEVELS)}.")
        if len(body.text) > MAX_TEXT:
            raise _invalid(f"text is at most {MAX_TEXT} characters.")
        score = body.score.strip()
        item_name = _line(body.item_name, "item_name", MAX_ABOUT)
        task_name = _line(body.task_name, "task_name", MAX_ABOUT)
        kind = _score_kind(_kinds(request), score, body, item_name) if score else None
        found = _resolve(item_name, task_name, kind)
        about = _line(body.about, "about", MAX_ABOUT) or found.get("item_name") or ""
        images = _images(body.images, experiment_path())
        item = {
            "level": body.level,
            "title": _line(body.title, "title", MAX_TITLE, True),
            "text": body.text.strip(),
            "about": about,
            "images": images,
            "facts": _facts(body.facts),
            "options": _options(body.options),
        }
        if score:
            item["score"] = score
        item.update({k: v for k, v in found.items() if v is not None})
        return item

    @router.post("/review")
    def add_review(request: Request, body: ReviewAddBody):
        session_id = _agent_session(request)
        bodies = _bodies(body)
        # Every item is checked before any is added: a refusal adds none.
        checked = _each(bodies, lambda one: _checked(request, one), body.items)
        store = store_of(request, experiment_path)
        views = []
        for item in checked:
            added = store.add(session_id, item)
            _record(ADDED, _added_record(added, session_id))
            views.append(store.view(added))
        remind_unscored(views, lambda: _scores_due(request, store))
        return views[0] if body.items is None else {"items": views}

    def _scores_due(request: Request, store: ReviewStore):
        session = request.app.state.auth.agent_session or {}
        with store.lock:
            items = store.current(session.get("session_id"))
        known = [k for k in _kinds(request) if k.task_types and not k.per_grid]
        return items, known, _reached(_since(session, items), known)

    @router.post("/review/{item_id}/close")
    def close_review(request: Request, item_id: str, body: ReviewCloseBody):
        session_id = _agent_session(request)
        reason = _line(body.reason, "reason", 300, True)
        store = store_of(request, experiment_path)
        open_item(store, session_id, item_id)
        closed = store.close(session_id, item_id, reason)
        _record(CLOSED, {"id": item_id, "reason": reason, "session_id": session_id})
        return store.view(closed)

    return router


def remind_unscored(
    views: List[Dict[str, Any]],
    read: Callable[[], Tuple[List[Dict[str, Any]], Sequence[ScoreKind], Dict]],
) -> None:
    """On each unscored item of *views* for an experiment item whose placement
    or polish (a kind's task) ended in the session with no scored item filed:
    a ``reminder`` that says which, since only a scored item counts. *read*
    answers the session's items, the kinds with tasks, and per kind the items
    whose task ended; it is called only when an item is unscored."""
    unscored = [v for v in views if not v.get("score") and v.get("item_name")]
    if not unscored:
        return
    items, known, ended = read()
    filed = {(i["score"], _key(i)) for i in items if i.get("score")}
    for view in unscored:
        key = view.get("item_id") or same(view["item_name"])
        due = [
            kind
            for kind in known
            if (kind.name, key) not in filed
            and any(
                (r.get("item_id") or same(r.get("item_name") or "")) == key
                for r in ended.get(kind.name, ())
            )
        ]
        if due:
            view["reminder"] = due_reminder(view["item_name"], due)


def due_reminder(item_name: str, due: Sequence[ScoreKind]) -> str:
    """What the agent is told when it files an unscored item for *item_name*,
    which is due a scored item of each of *due* and has none."""
    named = ", ".join(f"{k.label} (score {k.name})" for k in due)
    first = due[0].name
    return (
        f"{item_name} is due a scored item for {named} and has none yet; this "
        "item has no score, so it doesn't count, and a missing one counts as a "
        f"fail. Add one: review_add with score {first} and item_name {item_name}."
    )


def answered_text(
    item: Dict[str, Any],
    choice: str,
    note: str,
    before: Optional[Dict[str, Any]] = None,
) -> str:
    """The operator's answer as the message the agent reads; a changed one
    (*before*, the answer it replaces) says what it was."""
    before = (before or {}).get("choice")
    if before:
        said = f'Review {item["id"]} "{item["title"]}": changed to {choice} (was {before}).'
    else:
        said = f'Review {item["id"]} "{item["title"]}": {choice}.'
    return f"{said} {note}" if note else said
