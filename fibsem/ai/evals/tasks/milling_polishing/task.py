"""Polishing stop: when to stop polishing, pass by pass."""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from fibsem.ai.evals.core.cases import Case, pass_names, stop_passes
from fibsem.ai.evals.core.review import _kept, _repeat
from fibsem.ai.evals.core.scoring import InvalidAnswer
from fibsem.ai.evals.core.visual import (
    KEY,
    THEME,
    _colour,
    _pass_strip,
    _series_label,
    _stops,
    strip_shown,
)
from fibsem.ai.evals.tasks.base import EvalTask, Run, Sim

# How many passes either side of the key's stop still count as right; a key
# may set its own buffer_passes.
BUFFER_PASSES = 0

# What the reviewer says about a real case's last pass (the one the run
# stopped after), looking at its image: they'd have stopped before milling
# it, stopping after it is right, or they'd have milled another. A key with
# this call is keyed by it, and its stop_after is ignored.
LAST_PASS = ("stop_before", "stop_now", "run_another")


def buffer_passes(key: Dict[str, Any]) -> int:
    value = key.get("buffer_passes")
    return BUFFER_PASSES if value is None else int(value)


def key_stops(case: Case, key: Dict[str, Any]) -> List[int]:
    """The indexes of the passes after which stopping is right, before the
    buffer. From the last-pass call: stop_before is the pass before the last
    (-1 when the last is the only one: stop before any), stop_now the last,
    run_another one past the end (carry on through every pass). Without the
    call, the key's stop_after passes."""
    names = pass_names(case)
    last = key.get("last_pass")
    if last in LAST_PASS:
        return [len(names) - 1 + LAST_PASS.index(last) - 1]
    return [names.index(s) for s in stop_passes(key) if s in names]


def right_range(case: Case, key: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """The first and last index where stopping counts as right, buffer
    included; past the last pass means never stopping is right too."""
    wanted = key_stops(case, key)
    if not wanted:
        return None
    buffer = buffer_passes(key)
    return min(wanted) - buffer, max(wanted) + buffer


def stop_span(case: Case, key: Dict[str, Any]) -> List[str]:
    """The passes after which stopping counts as right: the key's stop (or
    span) and buffer_passes either side of it."""
    names, right = pass_names(case), right_range(case, key)
    if right is None:
        return []
    return names[max(0, right[0]) : max(0, right[1] + 1)]


def carry_on_right(case: Case, key: Dict[str, Any]) -> bool:
    """Whether never stopping counts as right: the key says mill another
    (or its buffer reaches past the last pass)."""
    right = right_range(case, key)
    return right is not None and right[1] >= len(pass_names(case))


def span_text(case: Case, key: Dict[str, Any]) -> str:
    span = stop_span(case, key)
    parts = (["stop after " + " or ".join(span)] if span else []) + (
        ["carry on through every pass"] if carry_on_right(case, key) else []
    )
    return " or ".join(parts) or "stop before any pass"


def score_polishing_stop(
    case: Case, answer: Dict[str, Any], key: Dict[str, Any]
) -> tuple:
    passes = answer.get("passes")
    if not isinstance(passes, list):
        raise InvalidAnswer("no passes list")
    names = pass_names(case)
    stop = None
    for entry in passes:
        if entry.get("name") not in names:
            raise InvalidAnswer(f"unknown pass {entry.get('name')!r}")
        decision = str(entry.get("decision", "")).lower().replace(" ", "_")
        if decision not in ("carry_on", "stop"):
            raise InvalidAnswer(
                f"decision {entry.get('decision')!r} is not carry_on or stop"
            )
        if decision == "stop":
            index = names.index(entry["name"])
            stop = index if stop is None else min(stop, index)
    first, last = right_range(case, key) or (len(names), len(names))
    details = {
        "stopped_after": names[stop] if stop is not None else None,
        "key": key.get("last_pass") or key.get("stop_after"),
        "buffer_passes": buffer_passes(key),
    }
    if stop is None:
        # never stopping is right only when the key says mill another
        return ("hit" if last >= len(names) else "late"), details
    if first <= stop <= last:
        return "hit", details
    if stop < first:
        details["passes_early"] = first - stop
        return "early", details
    # Carrying on past the stop: thickness lost, or the target milled away.
    details["passes_late"] = stop - last
    return "late", details


def draw_polishing_stop(case: Case, runs: List[Run], key=None, part=None):
    key = key or case.key
    names = pass_names(case)
    passes = case.data.get("passes") or []
    import matplotlib.pyplot as plt

    # The passes' images in rows of at most seven, big enough to read, over a
    # short thickness chart.
    across = min(len(names), 7) or 1
    down = -(-len(names) // across) if strip_shown() else 0
    fig = plt.figure(figsize=(12, 1.8 * down + 3.2))
    grid = fig.add_gridspec(down + 1, across, height_ratios=(*[1.8] * down, 3.2))
    if down:
        _pass_strip(
            case,
            [fig.add_subplot(grid[i // across, i % across]) for i in range(len(names))],
        )
    ax = fig.add_subplot(grid[down, :])
    xs = np.arange(len(names))
    med = [p.get("measured", {}).get("median_nm", np.nan) for p in passes]
    lo = [p.get("measured", {}).get("min_nm", np.nan) for p in passes]
    hi = [p.get("measured", {}).get("max_nm", np.nan) for p in passes]
    ax.fill_between(xs, lo, hi, color=THEME.grid, label="min-max")
    ax.plot(xs, med, "k.-", label="median")
    right = right_range(case, key)
    if right is not None:
        # past the end (mill another) or before the start (stop before any)
        # shades the edge of the chart
        ax.axvspan(
            max(right[0], -0.5) - 0.08,
            min(right[1], len(names) - 0.5) + 0.08,
            color=KEY,
            alpha=0.4,
            label="key: " + span_text(case, key),
        )
    for n, (result, answer) in enumerate(runs):
        stop = _stops(
            answer if part is None else ((answer or {}).get("parts") or {}).get(part),
            names,
        )
        if stop is not None:
            ax.axvline(
                stop + 0.04 * (n + 1),
                color=_colour(n),
                ls="--",
                label=_series_label(
                    n, f"r{result['repeat']} stops after {names[stop]}"
                ),
            )
        else:
            ax.text(
                len(names) - 1,
                np.nanmax(hi),
                f"r{result['repeat']}: never stops",
                color=_colour(n),
                ha="right",
                va="top",
                fontsize=8,
            )
    ax.set_xticks(xs, names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("thickness, nm")
    ax.legend(fontsize=7)
    return fig


def _stop(answer: Optional[Dict[str, Any]], names: List[str]) -> Optional[str]:
    stops = [
        names.index(p.get("name"))
        for p in (answer or {}).get("passes") or []
        if isinstance(p, dict)
        and str(p.get("decision", "")).lower().replace(" ", "_") == "stop"
        and p.get("name") in names
    ]
    return names[min(stops)] if stops else None


def stop_board(case: Case, answers: List[Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    """What the run review's polishing board draws: each pass with its
    images and measured thickness, the key's stop and its buffer, and the
    pass each answer stopped after (None: never stopped)."""
    names = pass_names(case)
    return {
        "passes": [
            {
                "name": entry["name"],
                "nm": (entry.get("measured") or {}).get("median_nm"),
                "sem": bool(entry.get("sem")),
                "fib": bool(entry.get("fib")),
            }
            for entry in case.data.get("passes") or []
        ],
        "stop": [names[i] for i in key_stops(case, case.key) if 0 <= i < len(names)],
        "span": stop_span(case, case.key),
        "target_nm": (case.data.get("inputs") or {}).get("target_nm"),
        "stopped": [_stop(answer, names) for answer in answers],
    }


def _stop_items(case: Case, runs: List[Run]) -> List[Dict[str, Any]]:
    names = pass_names(case)
    span = stop_span(case, case.key)
    kept = {e.get("id") for e in _kept(case)}
    stops: Dict[str, Dict[str, Any]] = {}
    answers = []
    for result, answer in runs:
        stop = _stop(answer, names)
        reason = next(
            (
                str(p.get("reason") or "")
                for p in (answer or {}).get("passes") or []
                if isinstance(p, dict) and stop and p.get("name") == stop
            ),
            "",
        )
        answers.append(
            {
                "repeat": _repeat(result),
                "said": f"stopped after {stop}" if stop else "never stopped",
                "reason": reason,
            }
        )
        if stop is None or stop in span:
            continue
        entry = stops.setdefault(stop, {"repeats": [], "reasons": []})
        entry["repeats"].append(_repeat(result))
        for p in (answer or {}).get("passes") or []:
            reason = str(p.get("reason") or "") if isinstance(p, dict) else ""
            if reason and p.get("name") == stop and reason not in entry["reasons"]:
                entry["reasons"].append(reason)
    items = []
    for stop, entry in stops.items():
        item_id = f"stop:{stop}"
        if item_id in kept:
            continue
        first = (right_range(case, case.key) or (len(names), len(names)))[0]
        early = names.index(stop) < first
        items.append(
            {
                "id": item_id,
                "kind": "stop",
                "pass": stop,
                "key": span,
                "repeats": sorted(entry["repeats"]),
                "title": f"Stopped after {stop}, the key says {span_text(case, case.key)}"
                + (" (early)" if early else " (late)"),
                "key_text": "Key: " + span_text(case, case.key),
                "answers": answers,
                "said": entry["reasons"][:3],
                "actions": [{"action": "accept", "label": f"Widen the span to {stop}"}],
            }
        )
    return sorted(items, key=lambda i: -len(i["repeats"]))


def check_key(case: Case, key: Dict[str, Any]) -> List[str]:
    """A key is the reviewer's call on the last pass, or stop_after: the
    pass (or span) after which stopping is right."""
    last = key.get("last_pass")
    if last is not None and last not in LAST_PASS:
        return [f"key last_pass {last!r} is not one of {', '.join(LAST_PASS)}"]
    names, stops = pass_names(case), stop_passes(key)
    if last is None and not stops:
        return ["the key has no call on the last pass and no stop_after"]
    if last is None and any(stop not in names for stop in stops):
        return [f"key stop_after {key.get('stop_after')!r} is not a pass"]
    buffer = key.get("buffer_passes")
    if buffer is not None and not (isinstance(buffer, int) and buffer >= 0):
        return [f"key buffer_passes {buffer!r} is not a whole number of passes"]
    return []


def summary(d: Dict[str, Any]) -> str:
    if "key" not in d:
        return ""
    stop = d.get("stopped_after")
    return f"stopped after {stop}" if stop else "never stopped"


def key_text(key: Dict[str, Any]) -> str:
    buffer = buffer_passes(key)
    last = key.get("last_pass")
    text = (
        f"last pass: {str(last).replace('_', ' ')}"
        if last
        else "stop after " + " or ".join(stop_passes(key))
    )
    return text + (f", ± {buffer} pass{'es' if buffer > 1 else ''}" if buffer else "")


# Every case's brief, unless a case gives its own; the target is the case's
# inputs target_nm, which the task text states.
BRIEF = (
    "This lamella was polished in the passes listed below, toward the target "
    "thickness (target_nm). After each pass there is a FIB image, an SEM image "
    "where one was taken, and a measured thickness where one was measured "
    "(which can be off). Say for each pass whether you would carry on or stop "
    "there: stop once the lamella is thin enough, or before it gets damaged (a "
    "ragged or eroding front face, a crack, a break). Mark only one pass stop."
)

TASK = EvalTask(
    name="milling-polishing-static",
    review_item="milling-polishing",
    title="Say when to stop polishing, pass by pass",
    skill="autolamella-polishing",
    brief=BRIEF,
    answer_shape={
        "passes": [{"name": "<pass>", "decision": "carry_on | stop", "reason": "..."}]
    },
    score=score_polishing_stop,
    check_key=check_key,
    summary=summary,
    draw=draw_polishing_stop,
    key_text=key_text,
    disagreements=_stop_items,
    sims=(
        Sim("milling-polishing-static", "fibsem.ai.evals.tasks.milling_polishing.make"),
    ),
)
