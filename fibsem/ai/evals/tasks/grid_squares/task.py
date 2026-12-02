"""Grid squares: every grid square on an overview, each called a good or bad
site. One answer for what a run decides about a grid's squares: which are
good. Scored as precision and recall over the good squares, so a square the
agent never found and one it labelled wrong both count, with how it found
the squares (all of them, the bars' pitch and angle) kept as detail."""

import itertools
import math
import statistics
from typing import Any, Dict, List, Optional, Tuple

from fibsem.ai.evals.core.cases import SITES, SQUARE_REASONS, Case, square_call
from fibsem.ai.evals.core.review import _cluster, _kept, _repeat, _squares_found
from fibsem.ai.evals.core.scoring import InvalidAnswer, _point
from fibsem.ai.evals.core.visual import (
    KEY,
    THEME,
    _figure,
    _input,
    _read_image,
    _show,
    _shrink,
)
from fibsem.ai.evals.tasks.base import EvalTask, Run

# Calling these good sends a lamella to a square that can't hold one.
COSTLY_IF_CALLED_GOOD = ("damaged", "thick")


def match_squares(points: List[tuple], squares: List[Dict[str, Any]], radius: float):
    """Each point paired with at most one square and each square with at most
    one point, nearest pairs first, within *radius*."""
    pairs = sorted(
        (math.hypot(x - sq["x_px"], y - sq["y_px"]), i, j)
        for i, (x, y) in enumerate(points)
        for j, sq in enumerate(squares)
    )
    used_points, used_squares, matched = set(), set(), {}
    for d, i, j in pairs:
        if d > radius:
            break
        if i in used_points or j in used_squares:
            continue
        used_points.add(i)
        used_squares.add(j)
        matched[i] = j
    return matched


def placed_scale(
    points: List[Tuple[float, float]],
    squares: List[Dict[str, Any]],
    matched: Dict[int, int],
    pitch: float,
) -> Optional[float]:
    """How far apart the agent put neighbouring squares, as a fraction of the
    key's spacing: the median, over pairs of neighbours in the key both
    matched, of their distance in the answer over their distance in the key.
    None when no such pair was matched."""
    at = {j: points[i] for i, j in matched.items()}
    ratios = []
    for j, k in itertools.combinations(sorted(at), 2):
        a, b = squares[j], squares[k]
        apart = math.hypot(a["x_px"] - b["x_px"], a["y_px"] - b["y_px"])
        if 0 < apart <= 1.2 * pitch:
            (x1, y1), (x2, y2) = at[j], at[k]
            ratios.append(math.hypot(x1 - x2, y1 - y2) / apart)
    return statistics.median(ratios) if ratios else None


def key_sites(square: Dict[str, Any]) -> List[str]:
    """The site calls the key accepts for a square: none for one it leaves
    unlabelled (too close to call), both for one either way is right."""
    if square.get("label") is None:
        return []
    return square_call(square["label"])["sites"]


def _calls(answer: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The answer's squares as {x, y, site, reasons}, refused when one isn't
    a point with a good or bad site."""
    found = answer.get("squares")
    if not isinstance(found, list):
        raise InvalidAnswer("no squares list")
    calls = []
    for n, entry in enumerate(found):
        x, y = _point(entry)
        call = square_call(entry if isinstance(entry, dict) else None)
        if len(call["sites"]) != 1 or call["sites"][0] not in SITES:
            raise InvalidAnswer(f"square {n}: site {call['sites']} is not good or bad")
        calls.append({"x": x, "y": y, **call, "site": call["sites"][0]})
    return calls


def _lattice(
    case: Case,
    answer: Dict[str, Any],
    key: Dict[str, Any],
    points: List[Tuple[float, float]],
    matched: Dict[int, int],
) -> Dict[str, Any]:
    """How far the bars' pitch and angle the agent gave are from the key's:
    detail, never the result. The pitch is that of the squares placed, not
    the number written."""
    if case.scoring.get("lattice") is False:
        # a tilted view foreshortens the grid: one pitch doesn't fit it
        return {"lattice": "not scored"}
    pitch = float(key["pitch_px"])
    try:
        written_error = abs(float(answer["pitch_px"]) - pitch) / pitch
        scale = placed_scale(points, key["squares"], matched, pitch)
        pitch_error = written_error if scale is None else abs(scale - 1)
        # Lattice directions repeat every 90 degrees.
        turn = (float(answer["angle_deg"]) - float(key["angle_deg"])) % 90
        angle_error = min(turn, 90 - turn)
    except (KeyError, TypeError, ValueError):
        return {"lattice": "no pitch_px or angle_deg"}
    return {
        "pitch_error": round(pitch_error, 3),
        "written_pitch_error": round(written_error, 3),
        "angle_error_deg": round(angle_error, 1),
    }


def score_grid_squares(
    case: Case, answer: Dict[str, Any], key: Dict[str, Any]
) -> tuple:
    """Hit when precision and recall over the key's good squares both clear
    the case's bars. A good square the agent never found is a recall miss;
    a square it called good that the key calls bad, or that isn't one of the
    key's squares, is a precision miss, and costly when the key's reason
    rules a lamella out. Squares the key leaves unlabelled, or cut by the
    edge (optional), count neither way."""
    calls = _calls(answer)
    points = [(c["x"], c["y"]) for c in calls]
    squares = key["squares"]
    sc = case.scoring
    radius = float(sc.get("match_radius_px", float(key["pitch_px"]) / 3))
    matched = match_squares(points, squares, radius)
    never_good = set(sc.get("costly_if_called_good", COSTLY_IF_CALLED_GOOD))
    good = {
        j
        for j, sq in enumerate(squares)
        if key_sites(sq) == ["good"] and not sq.get("optional")
    }
    found_good, called_wrong, bad_called_good, missed = set(), [], [], []
    for i, call in enumerate(calls):
        if call["site"] != "good":
            continue
        j = matched.get(i)
        if j is None:
            called_wrong.append(i)
            continue
        sites = key_sites(squares[j])
        if sites == ["good"]:
            found_good.add(j)
        elif sites == ["bad"]:
            called_wrong.append(i)
            reasons = square_call(squares[j]["label"])["reasons"]
            if set(reasons) & never_good:
                bad_called_good.append(_where(squares[j]))
    # A good call on an unlabelled square, or one either way is right, is
    # neither right nor wrong.
    said_good = len(found_good) + len(called_wrong)
    missed = [_where(squares[j]) for j in sorted(good - found_good)]
    recall = len(found_good & good) / len(good) if good else 1.0
    precision = len(found_good) / said_good if said_good else float(not good)
    required = [j for j, sq in enumerate(squares) if not sq.get("optional")]
    found_required = len(set(matched.values()) & set(required))
    details: Dict[str, Any] = {
        "good_total": len(good),
        "called_good": said_good,
        "recall": round(recall, 3),
        "precision": round(precision, 3),
        "missed_good": missed,
        "called_good_wrongly": len(called_wrong),
        "bad_called_good": bad_called_good,
        "costly": len(bad_called_good),
        # How it found the squares, whatever it called them.
        "found": len(points),
        "squares_found": round(found_required / len(required), 3) if required else None,
        "extra": len(points) - len(matched),
        **_lattice(case, answer, key, points, matched),
    }
    hit = recall >= float(sc.get("min_recall", 0.8)) and precision >= float(
        sc.get("min_precision", 0.9)
    )
    return ("hit" if hit else "miss"), details


def _where(square: Dict[str, Any]) -> str:
    name = square.get("square")
    if name is not None:
        return str(name)
    return f"({round(float(square['x_px']))}, {round(float(square['y_px']))})"


def draw_grid_squares(case: Case, runs: List[Run]):
    image, step = _shrink(_read_image(_input(case, "overview")))
    h, w = image.shape
    fig, axes = _figure(
        12, 4.8 * len(runs) or 4.8, nrows=max(1, len(runs)), squeeze=False
    )
    squares = case.key["squares"]
    radius = float(case.scoring.get("match_radius_px", float(case.key["pitch_px"]) / 3))
    for ax, (result, answer) in zip(axes[:, 0], runs):
        _show(ax, image, extent=(0, w * step, h * step, 0))
        calls = []
        for p in (answer or {}).get("squares") or []:
            try:
                calls.append((float(p["x_px"]), float(p["y_px"]), square_call(p)))
            except (KeyError, TypeError, ValueError):
                pass
        matched = match_squares([(x, y) for x, y, _ in calls], squares, radius)
        for sq in squares:
            sites = key_sites(sq)
            colour = (
                THEME.text_muted
                if sq.get("optional") or len(sites) != 1
                else (KEY if sites == ["good"] else THEME.bad)
            )
            ax.plot(sq["x_px"], sq["y_px"], "o", mfc="none", mec=colour, ms=9, mew=1.5)
        for i, (x, y, call) in enumerate(calls):
            good = call["sites"] == ["good"]
            ax.plot(
                x,
                y,
                "+" if i in matched else "x",
                color=THEME.series[0] if good else THEME.warn,
                ms=8,
                mew=2,
            )
        score = (result.get("scores") or [{}])[0]
        d = score.get("details", {})
        ax.set_title(
            f"r{result['repeat']}: {score.get('result')}  good squares: recall "
            f"{d.get('recall')}  precision {d.get('precision')}  costly "
            f"{d.get('costly')}",
            fontsize=9,
        )
    axes[0, 0].text(
        0.01,
        0.01,
        "circles: key (green good, red bad, grey unlabelled or edge); "
        "agent: blue good, orange bad (+ a key square, x not one)",
        transform=axes[0, 0].transAxes,
        fontsize=8,
        color=THEME.text_strong,
        bbox=THEME.label_box(),
    )
    return fig


def _answers(runs: List[Run], said) -> List[Dict[str, Any]]:
    return [
        {"repeat": _repeat(r), "said": said(_repeat(r)), "reason": ""} for r, _ in runs
    ]


def _grid_squares_items(case: Case, runs: List[Run]) -> List[Dict[str, Any]]:
    """Squares the repeats found that the key doesn't have, key squares a
    repeat didn't find, and key squares a repeat called other than the key."""
    kept = {e.get("id") for e in _kept(case)}
    squares = case.key.get("squares") or []
    pitch = float(case.key.get("pitch_px") or 100)
    radius = float(case.scoring.get("match_radius_px", pitch / 3))
    extra, missed, called = [], {}, {}
    for result, answer in runs:
        points = _squares_found(answer)
        given = [p for p in (answer or {}).get("squares") or [] if isinstance(p, dict)]
        matched = match_squares(points, squares, radius)
        extra += [
            (_repeat(result), x, y, "")
            for i, (x, y) in enumerate(points)
            if i not in matched
        ]
        found = set(matched.values())
        for j, sq in enumerate(squares):
            if j not in found and not sq.get("optional"):
                missed.setdefault(j, []).append(_repeat(result))
        for i, j in matched.items():
            sites = key_sites(squares[j])
            site = square_call(given[i])["sites"] if i < len(given) else []
            if sites and len(site) == 1 and site[0] not in sites:
                called.setdefault((j, site[0]), []).append(_repeat(result))
    items = []
    for group in _cluster(extra, radius):
        item_id = f"extra:{group['x']},{group['y']}"
        if item_id in kept:
            continue
        by = group["by"]
        items.append(
            {
                "id": item_id,
                "kind": "extra",
                "x_px": group["x"],
                "y_px": group["y"],
                "repeats": sorted(by),
                "title": f"A square at ({group['x']}, {group['y']}) is not in the key",
                "key_text": "Not one of the key's squares",
                "answers": _answers(
                    runs, lambda n, by=by: "found it" if n in by else "-"
                ),
                "said": [],
                "actions": [
                    {"action": "add", "label": "Add it to the key"},
                    {"action": "optional", "label": "Add it as optional"},
                ],
                "can_place": True,
            }
        )
    for j, repeats in missed.items():
        sq = squares[j]
        x, y = round(float(sq["x_px"])), round(float(sq["y_px"]))
        item_id = f"missed:{x},{y}"
        if item_id in kept:
            continue
        items.append(
            {
                "id": item_id,
                "kind": "missed",
                "x_px": x,
                "y_px": y,
                "repeats": sorted(repeats),
                "title": f"Key square at ({x}, {y}) was not found",
                "key_text": "A required square in the key",
                "answers": _answers(
                    runs,
                    lambda n, repeats=repeats: (
                        "missed it" if n in repeats else "found it"
                    ),
                ),
                "said": [],
                "actions": [
                    {"action": "optional", "label": "Make it optional"},
                    {"action": "remove", "label": "Remove it from the key"},
                ],
                "can_place": True,
            }
        )
    for (j, site), repeats in called.items():
        sq = squares[j]
        x, y = round(float(sq["x_px"])), round(float(sq["y_px"]))
        item_id = f"square:{x},{y}:{site}"
        if item_id in kept:
            continue
        want = square_call(sq["label"])
        key_text = " or ".join(want["sites"]) + (
            f" ({', '.join(want['reasons'])})" if want["reasons"] else ""
        )
        items.append(
            {
                "id": item_id,
                "kind": "square",
                "x_px": x,
                "y_px": y,
                "site": site,
                "key": want["sites"],
                "repeats": sorted(repeats),
                "title": f"Square {_where(sq)}: called a {site} site, "
                f"the key says {' or '.join(want['sites'])}",
                "key_text": "Key: " + key_text,
                "answers": _answers(
                    runs,
                    lambda n, site=site, repeats=repeats: site if n in repeats else "-",
                ),
                "said": [],
                "actions": [
                    {"action": "accept", "label": f"Accept {site} as well"},
                    {"action": "replace", "label": f"Change the key to {site}"},
                ],
            }
        )
    return sorted(items, key=lambda i: -len(i["repeats"]))


def check_key(case: Case, key: Dict[str, Any]) -> List[str]:
    squares = key.get("squares") or []
    problems = [] if squares else ["key has no squares"]
    problems += [
        f"key square without x_px, y_px: {square}"
        for square in squares
        if not {"x_px", "y_px"} <= set(square)
    ]
    problems += [f"key has no {n}" for n in ("pitch_px", "angle_deg") if n not in key]
    for square in squares:
        if square.get("label") is None:
            continue
        call = square_call(square["label"])
        problems += [
            f"square {_where(square)}: site {site!r} is not good or bad"
            for site in call["sites"]
            if site not in SITES
        ]
        problems += [
            f"square {_where(square)}: unknown reason {reason!r}"
            for reason in call["reasons"]
            if reason not in SQUARE_REASONS
        ]
    return problems


def summary(d: Dict[str, Any]) -> str:
    if "recall" not in d:
        return ""
    text = (
        f"found {d['recall']:.0%} of the good squares, "
        f"{d['precision']:.0%} of its good calls right"
    )
    if d.get("bad_called_good"):
        text += f", bad called good: {', '.join(d['bad_called_good'])}"
    return text


def key_text(key: Dict[str, Any]) -> str:
    squares = key.get("squares") or []
    good = sum(key_sites(square) == ["good"] for square in squares)
    return f"{len(squares)} squares, {good} good"


TASK = EvalTask(
    name="grid-squares",
    title="Find every grid square and call each a good or bad site",
    skill="screen-grids",
    answer_shape={
        "squares": [
            {
                "x_px": 0,
                "y_px": 0,
                "site": " | ".join(SITES),
                "reasons": list(SQUARE_REASONS),
            }
        ],
        "pitch_px": 0,
        "angle_deg": 0,
        "reason": "...",
    },
    answer_notes=(
        "Every square on the overview, each with its centre and whether you "
        "would put a lamella in it: site good or bad. reasons lists what you "
        "see that matters, from those shown (any that apply, or none); a good "
        "site can have reasons too, such as cells near a bar with room left "
        "for a lamella. pitch_px is the centre-to-centre distance between "
        "neighbouring squares along a grid bar (not along the image's x or "
        "y); angle_deg is a bar's direction in the image."
    ),
    score=score_grid_squares,
    check_key=check_key,
    summary=summary,
    draw=draw_grid_squares,
    key_text=key_text,
    disagreements=_grid_squares_items,
)
