"""A grid's candidate sites, as ``grids/<name>/sites.yaml`` keeps them
(`fibsem.workflows.grid.sites` reads and writes the file).

A `SiteCandidate` is what every finder shares: its name, where it is, its
status (the state, who set it, a score and why) and the item made from it.
What one finder alone uses is in its ``metadata``, which nothing here reads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Dict, Literal, Optional, get_args

from pydantic import Field

from fibsem.codec import Timestamp
from fibsem.structures.settings import FibsemStagePosition

__all__ = ["STATES", "CandidateStatus", "SiteCandidate", "SiteState"]

# waiting: not visited yet; visited: looked at up close, not decided;
# kept: taken (an item, see item_name); dropped: not taken (see the reason)
SiteState = Literal["waiting", "visited", "kept", "dropped"]
STATES = get_args(SiteState)


@dataclass
class CandidateStatus:
    """Where a site stands and who said so: the same shape as an item's
    `fibsem.workflows.quality.QualityRecord`, with a candidate's states."""

    state: SiteState = "waiting"
    # who set the state: agent, operator, or a task's name
    actor: str = ""
    # 0-1, best 1, to rank the list
    score: Optional[Annotated[float, Field(ge=0.0, le=1.0)]] = None
    # why, in words, or a code (on_grid_bar, pattern_on_bar, crack, ...)
    reason: str = ""
    updated_at: Timestamp = None


@dataclass
class SiteCandidate:
    """One candidate site on a grid."""

    # unique on the grid (S1, site-03, ...)
    name: str
    stage_position: Optional[FibsemStagePosition] = None
    status: CandidateStatus = field(default_factory=CandidateStatus)
    # the item made from it
    item_name: Optional[str] = None
    # the finder's own fields, kept as given
    metadata: Dict[str, Any] = field(default_factory=dict)
