"""Which events a reader wants: a filter over records, for ``/app/events``.

A page wants the live progress; an agent looking back wants what the run and
the operator did, not frames, stage readings or its own calls echoed back. One
`EventFilter` says which, and `select` applies it with a cap on how many.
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

    @classmethod
    def of(
        cls,
        kinds: Optional[List[str]] = None,
        groups: Optional[List[str]] = None,
        item: Optional[str] = None,
        exclude_actor: Optional[str] = None,
        include_live: bool = True,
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


def select(
    records: List[Dict[str, Any]], chosen: EventFilter, limit: Optional[int] = None
) -> Tuple[List[Dict[str, Any]], int]:
    """The *records* *chosen* lets through, the newest *limit* of them when
    given, and how many more it let through that the limit left out."""
    kept = records if chosen.everything else [r for r in records if chosen.matches(r)]
    if limit is not None and len(kept) > limit:
        return kept[-limit:], len(kept) - limit
    return kept, 0
