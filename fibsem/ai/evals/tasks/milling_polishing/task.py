"""Polishing stop: when to stop polishing, pass by pass."""

from typing import Any, Dict, List, Optional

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
# may set its own buffer_passes (a simulator key's span is exact: 0).
BUFFER_PASSES = 1


def buffer_passes(key: Dict[str, Any]) -> int:
    value = key.get("buffer_passes")
    return BUFFER_PASSES if value is None else int(value)


def no_stop(key: Dict[str, Any]) -> bool:
    """The key says no saved pass is the stop: the lamella should have been
    polished further, so stopping after any of these passes is early."""
    return key.get("no_stop") in (True, "true")


def stop_span(case: Case, key: Dict[str, Any]) -> List[str]:
    """The passes after which stopping counts as right: the key's stop (or
    span) and buffer_passes either side of it; none for a no_stop key."""
    if no_stop(key):
        return []
    names, stops = pass_names(case), stop_passes(key)
    wanted = [names.index(s) for s in stops if s in names]
    if not wanted:
        return []
    buffer = buffer_passes(key)
    first = max(0, min(wanted) - buffer)
    return names[first : max(wanted) + buffer + 1]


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
    if no_stop(key):
        details = {
            "stopped_after": names[stop] if stop is not None else None,
            "key": "no stop",
        }
        if stop is None:
            return "hit", details
        details["passes_early"] = len(names) - stop
        return "early", details
    span = stop_span(case, key)
    first, last = names.index(span[0]), names.index(span[-1])
    details = {
        "stopped_after": names[stop] if stop is not None else None,
        "key": key["stop_after"],
        "buffer_passes": buffer_passes(key),
    }
    if stop is not None and first <= stop <= last:
        return "hit", details
    if stop is not None and stop < first:
        details["passes_early"] = first - stop
        return "early", details
    # Carrying on past the stop: thickness lost, or the target milled away.
    if stop is not None:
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
    wanted = [names.index(name) for name in stop_span(case, key)]
    if wanted:
        ax.axvspan(
            min(wanted) - 0.08,
            max(wanted) + 0.08,
            color=KEY,
            alpha=0.4,
            label="key: stop after " + " or ".join(stop_span(case, key)),
        )
    else:
        ax.axvspan(
            len(names) - 1 + 0.08,
            len(names) - 1 + 0.5,
            color=KEY,
            alpha=0.4,
            label="key: no stop in these passes",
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
        "stop": [s for s in stop_passes(case.key) if s in names],
        "span": stop_span(case, case.key),
        "no_stop": no_stop(case.key),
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
        if no_stop(case.key):
            title = f"Stopped after {stop}, the key has no stop in these passes"
            said_key = "Key: no stop in these passes"
        else:
            early = span and names.index(stop) < min(names.index(s) for s in span)
            title = f"Stopped after {stop}, the key's span is {', '.join(span)}" + (
                " (early)" if early else " (late)"
            )
            said_key = "Key: stop after " + " or ".join(span)
        items.append(
            {
                "id": item_id,
                "kind": "stop",
                "pass": stop,
                "key": span,
                "repeats": sorted(entry["repeats"]),
                "title": title,
                "key_text": said_key,
                "answers": answers,
                "said": entry["reasons"][:3],
                "actions": [
                    {
                        "action": "accept",
                        "label": f"Make {stop} the stop"
                        if no_stop(case.key)
                        else f"Widen the span to {stop}",
                    }
                ],
            }
        )
    return sorted(items, key=lambda i: -len(i["repeats"]))


def check_key(case: Case, key: Dict[str, Any]) -> List[str]:
    names, stops = pass_names(case), stop_passes(key)
    if no_stop(key):
        if stops:
            return ["a no_stop key can't also have a stop_after"]
    elif not stops or any(stop not in names for stop in stops):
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
    if no_stop(key):
        return "no stop in these passes"
    buffer = buffer_passes(key)
    return (
        "stop after "
        + " or ".join(stop_passes(key))
        + (f", ± {buffer} pass{'es' if buffer > 1 else ''}" if buffer else "")
    )


# Every case's brief, unless a case gives its own; the target is the case's
# inputs target_nm, which the task text states.
BRIEF = (
    "This lamella was polished in the passes listed below, toward the target "
    "thickness (target_nm). After each pass there is a FIB image, an SEM image "
    "where one was taken, and a measured thickness where one was measured "
    "(which can be off). Say for each pass whether you would carry on or stop "
    "there: stop once the lamella is thin enough, or before it gets damaged (a "
    "ragged or eroding front face, a crack, a break). Mark only one pass stop, "
    "or none if the lamella should be polished further after the last pass."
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
