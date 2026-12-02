"""Which events a reader wants: a filter over records, for ``/app/events``.

A page wants the live progress; an agent looking back wants what the run and
the operator did, not frames, stage readings or its own calls echoed back. One
`EventFilter` says which, and `select` applies it with a cap on how many.

Folded, a proposal reads as two moments, asked and decided: the run's
``proposal_held`` before an ask and ``proposal_released`` beside its decision
say nothing more, so a reader that folds leaves them out. One with no partner
in the answer stays: a hold still waiting, or one released with no decision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

from fibsem.workflows.events import kinds as k


class FilterRefused(ValueError):
    """A filter that names a group that doesn't exist."""


@dataclass(frozen=True)
class EventFilter:
    # Only these kinds, or the kinds of these groups (`kinds.GROUPS`); both
    # empty for every kind.
    kinds: FrozenSet[str] = frozenset()
    groups: FrozenSet[str] = frozenset()
    # Only the events of this item (or grid), by name or id.
    item: Optional[str] = None
    # Leave out what this actor did ("agent", "operator", "task").
    exclude_actor: Optional[str] = None
    # Live progress (`kinds.LIVE_KINDS`): frames, readings while moving.
    include_live: bool = True
    # Leave out a proposal's hold and release beside its ask and decision.
    fold: bool = False

    @classmethod
    def of(
        cls,
        kinds: Optional[List[str]] = None,
        groups: Optional[List[str]] = None,
        item: Optional[str] = None,
        exclude_actor: Optional[str] = None,
        include_live: bool = True,
        fold: bool = False,
    ) -> "EventFilter":
        unknown = sorted(set(groups or ()) - set(k.GROUPS))
        if unknown:
            raise FilterRefused(
                f"no group {', '.join(unknown)}: one of {', '.join(k.GROUPS)}"
            )
        return cls(
            kinds=frozenset(kinds or ()),
            groups=frozenset(groups or ()),
            item=item or None,
            exclude_actor=exclude_actor or None,
            include_live=include_live,
            fold=fold,
        )

    @property
    def everything(self) -> bool:
        """Whether it lets every record through."""
        return self == EventFilter()

    def matches(self, record: Mapping[str, Any]) -> bool:
        kind = str(record.get("kind") or "")
        if not self.include_live and kind in k.LIVE_KINDS and kind not in self.kinds:
            return False
        if self.kinds or self.groups:
            if kind not in self.kinds and k.group_of(kind) not in self.groups:
                return False
        if self.exclude_actor and record.get("actor") == self.exclude_actor:
            return False
        if self.item and not _about_item(record, self.item):
            return False
        return True


def _about_item(record: Mapping[str, Any], item: str) -> bool:
    """Whether *record* is about the item named (or with the id) *item*."""
    stamped = record.get("item")
    if isinstance(stamped, dict) and item in (stamped.get("name"), stamped.get("id")):
        return True
    payload = record.get("payload")
    if isinstance(payload, dict):
        return item in (payload.get("item_name"), payload.get("item_id"))
    return False


def _proposal_key(record: Mapping[str, Any]) -> Tuple[Any, Any]:
    """The item and task a proposal event is about."""
    p = record.get("payload")
    if not isinstance(p, dict):
        return (None, None)
    if record.get("kind") in (k.PROPOSAL_HELD, k.PROPOSAL_RELEASED):
        return (p.get("item_name"), p.get("task_name"))
    item = p.get("item")
    return (item.get("name") if isinstance(item, dict) else item, p.get("task"))


def fold_proposals(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """*records* without the holds and releases their asks and decisions
    already say, one round of each item's task at a time."""
    dropped = set()
    rounds: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    for i, record in enumerate(records):
        kind = record.get("kind")
        if kind not in _FOLDED:
            continue
        key = _proposal_key(record)
        if kind == k.PROPOSAL_HELD:
            rounds[key] = {"held": i, "decided": False, "released": None}
            continue
        now = rounds.setdefault(key, {"held": None, "decided": False, "released": None})
        if kind == k.PROPOSAL_ASKED and now["held"] is not None:
            dropped.add(now["held"])
            now["held"] = None
        elif kind == k.PROPOSAL_DECIDED:
            now["decided"] = True
            if now["released"] is not None:
                dropped.add(now["released"])
                now["released"] = None
        elif kind == k.PROPOSAL_RELEASED:
            if now["decided"]:
                dropped.add(i)
            else:
                now["released"] = i
    return [r for i, r in enumerate(records) if i not in dropped]


_FOLDED = frozenset(
    {k.PROPOSAL_HELD, k.PROPOSAL_ASKED, k.PROPOSAL_DECIDED, k.PROPOSAL_RELEASED}
)


def select(
    records: List[Dict[str, Any]], chosen: EventFilter, limit: Optional[int] = None
) -> Tuple[List[Dict[str, Any]], int]:
    """The *records* *chosen* lets through, the newest *limit* of them when
    given, and how many more it let through that the limit left out."""
    kept = records if chosen.everything else [r for r in records if chosen.matches(r)]
    if chosen.fold:
        kept = fold_proposals(kept)
    if limit is not None and len(kept) > limit:
        return kept[-limit:], len(kept) - limit
    return kept, 0
