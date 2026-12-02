"""What a playbook says of the agent's review list: the kinds of result its
runs are scored on (``scores``), and the decisions that want a second look
(``second_look``). The agent's rules, kept in its playbook beside its hooks;
the server reads them from the running session's playbook
(`fibsem.server.agent.review`, `fibsem.server.agent.unchecked`).

In a playbook::

    scores:
      milling-polishing:
        score: milling                   # the score it is a part of
        label: Polishing                 # its short name on the review page
        item: lamella                    # what one item of it scores
        on_fail: "Say why in the note: too thick, too thin, damaged."
        task_types: [MILL_POLISHING]     # a run of one makes an item due
    second_look:
      - {task: setup, kind: alignment_area}

Each kind is one part of a score (``grid``, ``site``, ``milling``): its name
is the score, a dash, and the part (``milling-polishing``), the same name the
eval task that measures it has (`fibsem.ai.evals.tasks`). A score fails on a
grid or lamella when any of its parts due there fails (`fibsem.server.agent.review.by_score`).
A kind scored per grid says ``per_grid: true`` (its grid in ``about``); one
due for every item new in the session says ``new_items: true``; one whose
item's ``about`` names the item's grid says ``grid_in_about: true``. A kind
with neither ``new_items`` nor ``task_types`` is never due: it counts only
where the agent files it. A second look's
``task`` is a pattern found in the task's name, case aside (as a hook's
``arguments``), and ``kind`` the question's proposal kind.
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

from fibsem.workflows.proposals import PROPOSAL_KINDS

SCORE_FIELDS = (
    "score",
    "label",
    "item",
    "on_fail",
    "per_grid",
    "grid_in_about",
    "new_items",
    "task_types",
)
_KIND = re.compile(r"[a-z][a-z0-9-]*")
_SCORE = re.compile(r"[a-z]+")


class RuleError(ValueError):
    """A playbook's scores or second looks that can't be used, in words."""


@dataclass(frozen=True)
class ScoreKind:
    """One kind of result a run is scored on. Accept is a pass, Reject a
    fail."""

    # As the agent names it in ``score``: the score, a dash, the part.
    name: str
    # The score it is a part of ("grid", "site", "milling").
    score: str
    # Its short name on the review page.
    label: str
    # What one item of it scores, as the agent is told ("lamella", "site picked").
    item: str
    # What a fail asks the operator to mark, so the right answer is kept with it.
    on_fail: str
    # Scored per grid, named in ``about``; else per item, named in ``item_name``.
    per_grid: bool = False
    # Its item's ``about`` names the item's grid, so the review page groups
    # the run's items by grid.
    grid_in_about: bool = False
    # Due for each item new in the session (a pick: an item with no run from
    # before the session).
    new_items: bool = False
    # Due for each item whose run of one of these task types finished or
    # failed in the session; the latest is the run an item names by default.
    task_types: Tuple[str, ...] = ()

    @property
    def part(self) -> str:
        """Its name within its score ("polishing" of "milling-polishing")."""
        return self.name[len(self.score) + 1 :]

    @property
    def grid_unit(self) -> bool:
        """Its score is rolled up per grid: scored per grid, or its item names
        the grid in about."""
        return self.per_grid or self.grid_in_about

    def view(self) -> Dict[str, Any]:
        """As the review page reads it."""
        return {
            "name": self.name,
            "score": self.score,
            "part": self.part,
            "label": self.label,
            "on_fail": self.on_fail,
            "per_grid": self.per_grid,
            "grid_in_about": self.grid_in_about,
        }


@dataclass(frozen=True)
class SecondLook:
    """A decision that wants a second look: a question of *kind* asked by a
    task whose name *task* is found in, case aside, as a hook's arguments."""

    task: str
    kind: str

    def wants(self, task_name: str, kind: str) -> bool:
        return kind == self.kind and bool(re.search(self.task, task_name, re.I))


def _texts(value: Any, key: str) -> Tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(
        isinstance(v, str) and v.strip() for v in value
    ):
        raise RuleError(f"{key} is a list of names")
    return tuple(v.strip() for v in value)


def scores(value: Any) -> List[ScoreKind]:
    """A playbook's ``scores``, checked: a mapping of kind name to its
    settings."""
    if value is None:
        return []
    if not isinstance(value, dict):
        raise RuleError("scores is a mapping of kind name to its settings")
    found = []
    for name, entry in value.items():
        if not isinstance(name, str) or not _KIND.fullmatch(name):
            raise RuleError(f"score kind {name!r} is lower case, digits and '-'")
        if not isinstance(entry, dict):
            raise RuleError(f"score kind {name} is a mapping of {SCORE_FIELDS}")
        unknown = sorted(set(entry) - set(SCORE_FIELDS))
        if unknown:
            raise RuleError(f"score kind {name}: unknown {', '.join(unknown)}")
        texts = {}
        for key in ("score", "label", "item", "on_fail"):
            text = entry.get(key)
            if not isinstance(text, str) or not text.strip():
                raise RuleError(f"score kind {name} needs its {key}")
            texts[key] = text.strip()
        if not _SCORE.fullmatch(texts["score"]):
            raise RuleError(f"score kind {name}: score is one lower case word")
        if not name.startswith(texts["score"] + "-"):
            raise RuleError(
                f"score kind {name} is named for its score and part: "
                f"{texts['score']}-<part>"
            )
        flags = {}
        for key in ("per_grid", "grid_in_about", "new_items"):
            flag = entry.get(key, False)
            if not isinstance(flag, bool):
                raise RuleError(f"score kind {name}: {key} is true or false")
            flags[key] = flag
        found.append(
            ScoreKind(
                name,
                **texts,
                **flags,
                task_types=_texts(entry.get("task_types"), "task_types"),
            )
        )
    return found


def second_looks(value: Any) -> List[SecondLook]:
    """A playbook's ``second_look``, checked: a list of {task, kind}."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise RuleError("second_look is a list of {task, kind}")
    found = []
    for entry in value:
        if not isinstance(entry, dict) or set(entry) != {"task", "kind"}:
            raise RuleError("each second_look is {task, kind}")
        task, kind = entry["task"], entry["kind"]
        if not isinstance(task, str) or not isinstance(kind, str) or not kind:
            raise RuleError("a second_look's task and kind are text")
        if kind not in PROPOSAL_KINDS:
            raise RuleError(
                f"second_look kind {kind!r} is one of {', '.join(PROPOSAL_KINDS)}"
            )
        try:
            re.compile(task)
        except re.error as error:
            raise RuleError(f"second_look task {task!r}: {error}") from None
        found.append(SecondLook(task, kind))
    return found


def merged(parent: Sequence[ScoreKind], own: Sequence[ScoreKind]) -> List[ScoreKind]:
    """The parent's kinds, a kind of the same name replaced by the child's,
    then the child's new ones."""
    mine = {kind.name: kind for kind in own}
    kept = [mine.pop(kind.name, kind) for kind in parent]
    return kept + [kind for kind in own if kind.name in mine]
