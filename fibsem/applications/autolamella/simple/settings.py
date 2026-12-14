"""The lamella settings, read from and written to the task configs that mill the lamella.

A lamella is milled by several tasks: rough milling (two trench stages and the stress
relief), polishing, and a fiducial. Their sizes are tied together: the second rough
stage is a little narrower than the first, the polishing stage narrower again, the
fiducial sits beside the lamella. The settings name the few sizes a person chooses, and
every other size keeps its offset from those in the protocol the lamella started from.

The stages are found by what they are (the task type and the pattern), not by name,
so a renamed stage still maps. A lamella whose configs no longer match its settings was
edited stage by stage, and is ``customised``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SETUP = "SELECT_MILLING_POSITION"
FIDUCIAL = "MILL_FIDUCIAL"
ROUGH = "MILL_ROUGH"
POLISHING = "MILL_POLISHING"

# Two values this close are the same (configs round-trip through yaml): within a
# millionth of each other, or this far apart near zero. Absolute alone would make
# 60 pA and 740 pA the same.
_TOLERANCE = 1e-12


@dataclass
class LamellaSettings:
    """What a person chooses about a lamella. Lengths in metres, angle in degrees."""

    width: float
    trench_height: float
    rough_thickness: float
    final_thickness: float
    stress_relief: bool = True
    fiducial: bool = True
    milling_angle: float = 15.0
    # Milling: the rough trench's depth and current (stress relief and the
    # fiducial mill at the rough current too), and polishing's. None: as read.
    rough_depth: Optional[float] = None
    polish_depth: Optional[float] = None
    rough_current: Optional[float] = None
    polish_current: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class _Stages:
    """The stages the settings write, found in one set of task configs."""

    rough: List[Any]  # trench stages of rough milling, in order
    stress_relief: Optional[Any]
    polishing: List[Any]  # trench stages of polishing
    fiducial: Optional[Any]
    setup: Optional[Any]  # the setup task config (its milling angle)


def _task_of_type(configs: Mapping[str, Any], task_type: str) -> Optional[Any]:
    for config in configs.values():
        if getattr(config, "task_type", None) == task_type:
            return config
    return None


def _stages(config: Any) -> List[Any]:
    if config is None:
        return []
    return [s for m in (config.milling or {}).values() for s in m.stages]


def _pattern_name(stage: Any) -> str:
    return type(stage.pattern).__name__


def _find(configs: Mapping[str, Any]) -> _Stages:
    rough = _stages(_task_of_type(configs, ROUGH))
    polishing = _stages(_task_of_type(configs, POLISHING))
    fiducials = [
        s
        for s in _stages(_task_of_type(configs, FIDUCIAL))
        if _pattern_name(s) == "FiducialPattern"
    ]
    relief = [s for s in rough if _pattern_name(s) == "MicroExpansionPattern"]
    return _Stages(
        rough=[s for s in rough if _pattern_name(s) == "TrenchPattern"],
        stress_relief=relief[0] if relief else None,
        polishing=[s for s in polishing if _pattern_name(s) == "TrenchPattern"],
        fiducial=fiducials[0] if fiducials else None,
        setup=_task_of_type(configs, SETUP),
    )


def supports_settings(configs: Mapping[str, Any]) -> bool:
    """Whether these task configs have what the settings write: at least the rough
    trench and a polishing trench."""
    found = _find(configs)
    return bool(found.rough) and bool(found.polishing)


def read_settings(configs: Mapping[str, Any]) -> Optional[LamellaSettings]:
    """The settings these task configs mill, or None when they have no rough and
    polishing trench to read it from."""
    found = _find(configs)
    if not found.rough or not found.polishing:
        return None
    first = found.rough[0].pattern
    last = found.rough[-1].pattern
    return LamellaSettings(
        width=float(first.width),
        trench_height=float(first.upper_trench_height),
        rough_thickness=float(last.spacing),
        final_thickness=float(found.polishing[-1].pattern.spacing),
        stress_relief=bool(found.stress_relief and found.stress_relief.enabled),
        fiducial=bool(found.fiducial and found.fiducial.enabled),
        milling_angle=float(getattr(found.setup, "milling_angle", 15.0) or 15.0),
        rough_depth=float(first.depth),
        polish_depth=float(found.polishing[0].pattern.depth),
        rough_current=float(found.rough[0].milling.milling_current),
        polish_current=float(found.polishing[0].milling.milling_current),
    )


@dataclass
class _Offsets:
    """How every other size follows the settings, taken from the protocol."""

    rough_width: List[float]  # each rough stage's width minus the first's
    rough_spacing: List[float]  # each rough stage's spacing minus the last's
    rough_height: List[float]  # each rough stage's trench height over the first's
    polish_width: List[float]  # each polishing stage's width minus the first rough's
    polish_spacing: List[float]  # each polishing stage's spacing minus the last's
    relief_distance: float  # stress relief distance minus the lamella width
    rough_depth: List[float]  # each rough stage's depth minus the first's
    polish_depth: List[float]  # each polishing stage's depth minus the first's


def _offsets(base: Mapping[str, Any]) -> _Offsets:
    found = _find(base)
    if not found.rough or not found.polishing:
        raise ValueError("the protocol has no rough and polishing trench to follow")
    first = found.rough[0].pattern
    last = found.rough[-1].pattern
    polish_last = found.polishing[-1].pattern
    height = float(first.upper_trench_height) or 1.0
    return _Offsets(
        rough_width=[float(s.pattern.width) - first.width for s in found.rough],
        rough_spacing=[float(s.pattern.spacing) - last.spacing for s in found.rough],
        rough_height=[
            float(s.pattern.upper_trench_height) / height for s in found.rough
        ],
        polish_width=[float(s.pattern.width) - first.width for s in found.polishing],
        polish_spacing=[
            float(s.pattern.spacing) - polish_last.spacing for s in found.polishing
        ],
        relief_distance=(
            float(found.stress_relief.pattern.distance) - first.width
            if found.stress_relief is not None
            else 0.0
        ),
        rough_depth=[float(s.pattern.depth) - first.depth for s in found.rough],
        polish_depth=[
            float(s.pattern.depth) - found.polishing[0].pattern.depth
            for s in found.polishing
        ],
    )


def _at(values: Sequence[float], i: int) -> float:
    """The i-th offset, or the last one for a stage the protocol does not have."""
    if not values:
        return 0.0
    return values[min(i, len(values) - 1)]


def _expected(
    settings: LamellaSettings, offsets: _Offsets, found: _Stages
) -> List[Tuple[Any, str, Any]]:
    """Every (object, attribute, value) the settings set on these stages."""
    out: List[Tuple[Any, str, Any]] = []
    for i, stage in enumerate(found.rough):
        p = stage.pattern
        height = settings.trench_height * _at(offsets.rough_height, i)
        out += [
            (p, "width", settings.width + _at(offsets.rough_width, i)),
            (p, "spacing", settings.rough_thickness + _at(offsets.rough_spacing, i)),
            (p, "upper_trench_height", height),
            (p, "lower_trench_height", height),
        ]
        if settings.rough_depth is not None:
            out.append((p, "depth", settings.rough_depth + _at(offsets.rough_depth, i)))
    for i, stage in enumerate(found.polishing):
        p = stage.pattern
        out += [
            (p, "width", settings.width + _at(offsets.polish_width, i)),
            (p, "spacing", settings.final_thickness + _at(offsets.polish_spacing, i)),
        ]
        if settings.polish_depth is not None:
            out.append(
                (p, "depth", settings.polish_depth + _at(offsets.polish_depth, i))
            )
    if found.stress_relief is not None:
        out += [
            (found.stress_relief, "enabled", settings.stress_relief),
            (
                found.stress_relief.pattern,
                "distance",
                settings.width + offsets.relief_distance,
            ),
        ]
    if found.fiducial is not None:
        # Only whether it is milled: where it sits is the placement's (Setup
        # centres it in the alignment area), not the settings.
        out.append((found.fiducial, "enabled", settings.fiducial))
    if found.setup is not None:
        out.append((found.setup, "milling_angle", settings.milling_angle))
    return out


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b)
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=_TOLERANCE)
    except (TypeError, ValueError):
        return a == b


def step_down(current: float, choices: Sequence[float]) -> float:
    """The largest of *choices* below *current*; *current* when none is."""
    lower = [
        float(c) for c in choices if float(c) < float(current) and not _same(c, current)
    ]
    return max(lower) if lower else float(current)


def write_settings(
    configs: Mapping[str, Any],
    settings: LamellaSettings,
    base: Mapping[str, Any],
    currents: Sequence[float] = (),
) -> int:
    """Set *settings* on *configs* (a lamella's task configs, edited in place), with
    every other size keeping its offset in *base* (the protocol's). A chosen
    rough current also sets the later rough passes one step below it in
    *currents* (the FIB's currents; none given: they keep theirs). How many
    values changed."""
    offsets = _offsets(base)
    found = _find(configs)
    before = read_settings(configs)
    changed = 0
    for obj, name, value in _expected(settings, offsets, found):
        if not _same(getattr(obj, name), value):
            setattr(obj, name, value)
            changed += 1
    # Currents are written only when chosen: a protocol's stages may each have
    # their own, and a size change must not flatten them.
    if before is not None:
        rough = [found.rough[0]] if found.rough else []
        rough += [s for s in (found.stress_relief, found.fiducial) if s is not None]
        for stages, new, old in (
            (rough, settings.rough_current, before.rough_current),
            (found.polishing, settings.polish_current, before.polish_current),
        ):
            if new is None or _same(new, old):
                continue
            for stage in stages:
                if not _same(stage.milling.milling_current, new):
                    stage.milling.milling_current = new
                    changed += 1
        new = settings.rough_current
        if currents and new is not None and not _same(new, before.rough_current):
            finer = step_down(new, currents)
            for stage in found.rough[1:]:
                if not _same(stage.milling.milling_current, finer):
                    stage.milling.milling_current = finer
                    changed += 1
    if before is not None and found.fiducial is not None and found.rough:
        # A wider or narrower lamella keeps the fiducial as far from its edge.
        point = found.fiducial.pattern.point
        side = 1.0 if point.x >= found.rough[0].pattern.point.x else -1.0
        grow = (settings.width - before.width) / 2
        if not _same(grow, 0.0):
            point.x = float(point.x) + side * grow
    return changed


def is_customised(configs: Mapping[str, Any], base: Mapping[str, Any]) -> bool:
    """Whether *configs* were edited stage by stage: some size no longer follows
    the settings they read as. A lamella without the stages is customised too."""
    settings = read_settings(configs)
    if settings is None:
        return True
    offsets = _offsets(base)
    return any(
        not _same(getattr(obj, name), value)
        for obj, name, value in _expected(settings, offsets, _find(configs))
    )


def copy_with_settings(
    configs: Mapping[str, Any], settings: LamellaSettings, base: Mapping[str, Any]
) -> Dict[str, Any]:
    """A copy of *configs* with *settings* written: for a preview."""
    out = {k: copy.deepcopy(v) for k, v in configs.items()}
    write_settings(out, settings, base)
    return out


# The steps of a simple run and which of the workflow's tasks each runs.
PLACE, MILL, POLISH = "place", "mill", "polish"
_POLISH_TYPES = (POLISHING, "MILL_COINCIDENT")


def phase_of_tasks(
    workflow: Sequence[str], configs: Mapping[str, Any]
) -> Dict[str, List[str]]:
    """The workflow's tasks (in order) split into the run's three steps: up to and
    including the setup task is placing, from the first polishing task on is
    polishing, the rest is milling. Any task the protocol adds (spot burns,
    fluorescence imaging, correlation) runs in the step its place falls in."""
    types = [getattr(configs.get(n), "task_type", "") for n in workflow]
    setup_at = max((i for i, t in enumerate(types) if t == SETUP), default=-1)
    polish_at = next(
        (i for i, t in enumerate(types) if t in _POLISH_TYPES and i > setup_at),
        len(workflow),
    )
    return {
        PLACE: list(workflow[: setup_at + 1]),
        MILL: list(workflow[setup_at + 1 : polish_at]),
        POLISH: list(workflow[polish_at:]),
    }


def lamella_point(configs: Mapping[str, Any]) -> Tuple[float, float]:
    """Where the lamella sits on its image: the first rough trench's point."""
    found = _find(configs)
    if not found.rough:
        return 0.0, 0.0
    point = found.rough[0].pattern.point
    return float(point.x), float(point.y)


def move_lamella(configs: Mapping[str, Any], dx: float, dy: float) -> int:
    """Move the whole lamella by (dx, dy) metres on its image: rough, polishing
    and stress relief move together. The fiducial stays where the placement put
    it, in the alignment area. How many stages moved."""
    found = _find(configs)
    stages = list(found.rough) + list(found.polishing)
    if found.stress_relief is not None:
        stages.append(found.stress_relief)
    for stage in stages:
        stage.pattern.point.x = float(stage.pattern.point.x) + dx
        stage.pattern.point.y = float(stage.pattern.point.y) + dy
    return len(stages)


def setup_config(configs: Mapping[str, Any]) -> Any:
    """The lamella's Setup task config (its imaging, its milling angle), or None."""
    return _find(configs).setup


def settings_stages(configs: Mapping[str, Any]) -> List[Any]:
    """Every milling stage the settings write, in milling order: rough (stress
    relief with it), polishing, fiducial."""
    found = _find(configs)
    return [
        *found.rough,
        *([found.stress_relief] if found.stress_relief is not None else []),
        *found.polishing,
        *([found.fiducial] if found.fiducial is not None else []),
    ]
