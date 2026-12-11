"""Grid squares: every grid square on an overview, each graded good,
doubtful or unusable as the screen-grids skill grades them. One answer for
what a run decides about a grid's squares: which are good. Scored as
precision and recall over the key's good squares, so a good square the agent
never found and a square it wrongly called good both count, with how it
found the squares (all of them, the bars' pitch and angle, both sides on a
foreshortened FIB view) kept as detail. A point names the key square it
falls inside, so a point on a cell near a bar still names its square. An
eval key grades every square; one it leaves ungraded counts neither way."""

import itertools
import math
import statistics
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from matplotlib import patheffects

from fibsem.ai.evals.core.cases import GRADES, REASONS, Case, square_grade
from fibsem.ai.evals.core.review import _cluster, _kept, _repeat, _squares_found
from fibsem.ai.evals.core.scoring import InvalidAnswer, _point
from fibsem.ai.evals.core.visual import (
    THEME,
    _figure,
    _input,
    _read_image,
    _show,
    _shrink,
)
from fibsem.ai.evals.tasks.base import EvalTask, Run

# An unusable square for these reasons, called good, sends a lamella to a
# square that can't hold one.
NEVER_GOOD = ("broken", "thick")
# Each grade's colour on the figures: green, amber, red, each mark outlined
# in white so it stands out on a grey image.
GRADE_COLOURS = {"good": THEME.good, "doubtful": THEME.warn, "unusable": THEME.bad}
OUTLINE = [
    patheffects.withStroke(linewidth=4, foreground="white"),
    patheffects.Normal(),
]


def _sides(key: Dict[str, Any]) -> np.ndarray:
    """The grid's two sides as columns, each one square long in px: from the
    key's pitch and angle, and on a tilted view its short side's."""
    pitch = float(key.get("pitch_px") or 100)
    angle = math.radians(float(key.get("angle_deg") or 0))
    short = key.get("short_axis") or {}
    if short:
        # Angles are kept modulo 90; the short side is the one further from
        # the long side's direction.
        s = math.radians(float(short["angle_deg"]))
        s = max((s, s + math.pi / 2), key=lambda t: abs(math.sin(t - angle)))
        b = float(short["pitch_px"]) * np.array([math.cos(s), math.sin(s)])
    else:
        b = pitch * np.array([-math.sin(angle), math.cos(angle)])
    return np.column_stack([pitch * np.array([math.cos(angle), math.sin(angle)]), b])


def match_squares(
    points: List[tuple], squares: List[Dict[str, Any]], key: Dict[str, Any]
):
    """Each point paired with the key square it falls inside, so a point on a
    cell near a bar still names its square: within half a square of the
    square's centre along both sides of the grid. Each square takes at most
    one point, the most central first; a point inside no square pairs with
    none."""
    if not points or not squares:
        return {}
    to_grid = np.linalg.inv(_sides(key))
    centres = np.array([(float(sq["x_px"]), float(sq["y_px"])) for sq in squares])
    pairs = []
    for i, (x, y) in enumerate(points):
        offsets = (np.array([x, y], dtype=float) - centres) @ to_grid.T
        off = np.abs(offsets).max(axis=1)
        pairs += [(float(off[j]), i, int(j)) for j in np.flatnonzero(off < 0.5)]
    used_points, used_squares, matched = set(), set(), {}
    for _off, i, j in sorted(pairs):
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
    sides: List[np.ndarray],
) -> Optional[float]:
    """How far apart the agent put neighbouring squares, as a fraction of the
    key's spacing: the median, over pairs of squares in the key one step
    apart along one of *sides* and both matched, of their distance in the
    answer over their distance in the key. None when no such pair was
    matched."""
    at = {j: points[i] for i, j in matched.items()}
    ratios = []
    for j, k in itertools.combinations(sorted(at), 2):
        a, b = squares[j], squares[k]
        step = np.array([a["x_px"] - b["x_px"], a["y_px"] - b["y_px"]], dtype=float)
        apart = float(np.hypot(*step))
        if apart and any(
            min(np.hypot(*(step - side)), np.hypot(*(step + side)))
            <= 0.2 * np.hypot(*side)
            for side in sides
        ):
            (x1, y1), (x2, y2) = at[j], at[k]
            ratios.append(math.hypot(x1 - x2, y1 - y2) / apart)
    return statistics.median(ratios) if ratios else None


def key_grade(square: Dict[str, Any]) -> Optional[str]:
    """The key's grade for a square; None for one it leaves ungraded."""
    return square_grade(square)["grade"]


def _calls(answer: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The answer's squares as {x, y, grade, reason}, refused when one isn't
    a point with a grade."""
    found = answer.get("squares")
    if not isinstance(found, list):
        raise InvalidAnswer("no squares list")
    calls = []
    for n, entry in enumerate(found):
        x, y = _point(entry)
        call = square_grade(entry)
        if call["grade"] is None:
            raise InvalidAnswer(f"square {n}: grade is not one of {', '.join(GRADES)}")
        calls.append({"x": x, "y": y, **call})
    return calls


def _side_errors(
    given: Dict[str, Any], pitch: float, angle: float, scale: Optional[float]
) -> Dict[str, float]:
    """One side's pitch and angle as given, against the key's: the pitch is
    that of the squares placed (*scale*) when any neighbours were matched."""
    written_error = abs(float(given["pitch_px"]) - pitch) / pitch
    # Lattice directions repeat every 90 degrees.
    turn = (float(given["angle_deg"]) - angle) % 90
    return {
        "pitch_error": round(written_error if scale is None else abs(scale - 1), 3),
        "written_pitch_error": round(written_error, 3),
        "angle_error_deg": round(min(turn, 90 - turn), 1),
    }


def _lattice(
    case: Case,
    answer: Dict[str, Any],
    key: Dict[str, Any],
    points: List[Tuple[float, float]],
    matched: Dict[int, int],
) -> Dict[str, Any]:
    """How far the bars' pitch and angle the agent gave are from the key's:
    detail, never the result. On a tilted view the key holds the short side
    too (``short_axis``) and the answer is checked on both sides."""
    sides = list(_sides(key).T)
    short = key.get("short_axis")
    squares = key["squares"]
    try:
        long_scale = placed_scale(
            points, squares, matched, sides[:1] if short else sides
        )
        details: Dict[str, Any] = _side_errors(
            answer, float(key["pitch_px"]), float(key["angle_deg"]), long_scale
        )
    except (KeyError, TypeError, ValueError):
        return {"lattice": "no pitch_px or angle_deg"}
    if short:
        try:
            errors = _side_errors(
                answer["short_axis"],
                float(short["pitch_px"]),
                float(short["angle_deg"]),
                placed_scale(points, squares, matched, sides[1:]),
            )
        except (KeyError, TypeError, ValueError):
            details["short_axis"] = "no short_axis pitch_px or angle_deg"
        else:
            details.update({f"short_{k}": v for k, v in errors.items()})
    return details


USABLE = ("good", "doubtful")


def score_grid_squares(
    case: Case, answer: Dict[str, Any], key: Dict[str, Any]
) -> tuple:
    """Hit when precision and recall over the key's usable squares (good or
    doubtful) both clear the case's bars, and it called enough of the key's
    good squares good: good and doubtful are one side of the line, since a
    doubtful square gets a closer look, not dropped, but calling everything
    doubtful doesn't pass. A
    usable square the agent never found, or called unusable, is a recall
    miss; a square it called usable that the key calls unusable, or that
    isn't one of the key's squares, is a precision miss, and listed as bad
    called good when it called it good and the key's reason rules a lamella
    out. How far its
    good and doubtful agree with the key's is detail. A square the key
    leaves ungraded, or one cut by the edge (optional), counts neither way."""
    calls = _calls(answer)
    points = [(c["x"], c["y"]) for c in calls]
    squares = key["squares"]
    sc = case.scoring
    matched = match_squares(points, squares, key)
    # older cases name the reasons costly_if_called_good
    never_good = set(
        sc.get("never_good") or sc.get("costly_if_called_good") or NEVER_GOOD
    )

    def required(grades):
        return {
            j
            for j, sq in enumerate(squares)
            if key_grade(sq) in grades and not sq.get("optional")
        }

    usable, good = required(USABLE), required(("good",))
    found_usable, found_good, wrong, bad_called_good = set(), set(), [], []
    said_good, good_lost, same = 0, [], [0, 0]
    for i, call in enumerate(calls):
        j = matched.get(i)
        grade = key_grade(squares[j]) if j is not None else None
        if grade is not None:
            same[0] += call["grade"] == grade
            same[1] += 1
        if call["grade"] == "good":
            said_good += 1
            if j in good:
                found_good.add(j)
        if call["grade"] == "unusable" and j in good:
            good_lost.append(_where(squares[j]))
        if call["grade"] not in USABLE:
            continue
        if j in usable:
            found_usable.add(j)
        elif j is None or grade == "unusable":
            wrong.append(i)
            if (
                call["grade"] == "good"
                and j is not None
                and square_grade(squares[j])["reason"] in never_good
            ):
                bad_called_good.append(_where(squares[j]))
    said_usable = len(found_usable) + len(wrong)
    recall = len(found_usable) / len(usable) if usable else 1.0
    precision = len(found_usable) / said_usable if said_usable else float(not usable)
    every = [j for j, sq in enumerate(squares) if not sq.get("optional")]
    found_required = len(set(matched.values()) & set(every))
    details: Dict[str, Any] = {
        "usable_total": len(usable),
        "called_usable": said_usable,
        "recall": round(recall, 3),
        "precision": round(precision, 3),
        "missed_usable": [_where(squares[j]) for j in sorted(usable - found_usable)],
        "called_usable_wrongly": len(wrong),
        "bad_called_good": bad_called_good,
        # The key's good squares it called unusable: sites lost.
        "good_called_unusable": good_lost,
        # Good against doubtful, detail only: the key's good squares it
        # called good, and the share of its good calls the key calls good.
        "good_total": len(good),
        "good_recall": round(len(found_good) / len(good), 3) if good else None,
        "good_precision": round(len(found_good) / said_good, 3) if said_good else None,
        # every grade: how often it graded a key square the same
        "same_grade": round(same[0] / same[1], 3) if same[1] else None,
        # How it found the squares, whatever it called them.
        "found": len(points),
        "squares_found": round(found_required / len(every), 3) if every else None,
        "extra": len(points) - len(matched),
        **_lattice(case, answer, key, points, matched),
    }
    # Calling every square doubtful must not pass: it has to name some of
    # the good ones good too, a quarter by default, since a good square is
    # often hard to be sure of on an overview.
    good_recall = len(found_good) / len(good) if good else 1.0
    hit = (
        recall >= float(sc.get("min_recall", 0.8))
        and precision >= float(sc.get("min_precision", 0.9))
        and good_recall >= float(sc.get("min_good_recall", 0.25))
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
    for ax, (result, answer) in zip(axes[:, 0], runs):
        _show(ax, image, extent=(0, w * step, h * step, 0))
        calls = []
        for p in (answer or {}).get("squares") or []:
            try:
                calls.append((float(p["x_px"]), float(p["y_px"]), square_grade(p)))
            except (KeyError, TypeError, ValueError):
                pass
        matched = match_squares([(x, y) for x, y, _ in calls], squares, case.key)
        for sq in squares:
            grade = None if sq.get("optional") else key_grade(sq)
            colour = GRADE_COLOURS.get(grade, THEME.text_muted)
            ax.plot(
                sq["x_px"],
                sq["y_px"],
                "+",
                color=colour,
                ms=12,
                mew=2,
                path_effects=OUTLINE,
            )
        for i, (x, y, call) in enumerate(calls):
            ax.plot(
                x,
                y,
                "o" if i in matched else "x",
                color=GRADE_COLOURS.get(call["grade"], THEME.text_muted),
                mfc="none",
                ms=8,
                mew=2,
                path_effects=OUTLINE,
            )
        score = (result.get("scores") or [{}])[0]
        d = score.get("details", {})
        ax.set_title(
            f"r{result['repeat']}: {score.get('result')}  good squares: recall "
            f"{d.get('recall')}  precision {d.get('precision')}  bad called good "
            f"{len(d.get('bad_called_good') or [])}",
            fontsize=9,
        )
    axes[0, 0].text(
        0.01,
        0.01,
        "crosshairs: key, marks: agent (o a key square, x not one); green good, "
        "amber doubtful, red unusable, grey ungraded or cut by the edge",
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


def _disagreements(key: Dict[str, Any], runs: List[Run]):
    """Across the repeats: squares found that aren't in the key, required key
    squares not found, and key squares graded other than the key's."""
    squares = key.get("squares") or []
    extra, missed, called = [], {}, {}
    for result, answer in runs:
        points = _squares_found(answer)
        given = [p for p in (answer or {}).get("squares") or [] if isinstance(p, dict)]
        matched = match_squares(points, squares, key)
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
            want = key_grade(squares[j])
            call = square_grade(given[i]) if i < len(given) else square_grade(None)
            if want and call["grade"] and call["grade"] != want:
                said = called.setdefault((j, call["grade"]), [])
                said.append((_repeat(result), call["reason"]))
    return extra, missed, called


def _at(sq: Dict[str, Any]) -> tuple:
    return round(float(sq["x_px"])), round(float(sq["y_px"]))


def _extra_item(group: Dict[str, Any], runs: List[Run]) -> Dict[str, Any]:
    by = group["by"]
    return {
        "id": f"extra:{group['x']},{group['y']}",
        "kind": "extra",
        "x_px": group["x"],
        "y_px": group["y"],
        "repeats": sorted(by),
        "title": f"A square at ({group['x']}, {group['y']}) is not in the key",
        "key_text": "Not one of the key's squares",
        "answers": _answers(runs, lambda n, by=by: "found it" if n in by else "-"),
        "said": [],
        "actions": [
            {"action": "add", "label": "Add it to the key"},
            {"action": "optional", "label": "Add it as optional"},
        ],
        "can_place": True,
    }


def _missed_item(sq: Dict[str, Any], repeats, runs: List[Run]) -> Dict[str, Any]:
    x, y = _at(sq)
    return {
        "id": f"missed:{x},{y}",
        "kind": "missed",
        "x_px": x,
        "y_px": y,
        "repeats": sorted(repeats),
        "title": f"Key square at ({x}, {y}) was not found",
        "key_text": "A required square in the key",
        "answers": _answers(
            runs,
            lambda n, repeats=repeats: "missed it" if n in repeats else "found it",
        ),
        "said": [],
        "actions": [
            {"action": "optional", "label": "Make it optional"},
            {"action": "remove", "label": "Remove it from the key"},
        ],
        "can_place": True,
    }


def _square_item(sq: Dict[str, Any], grade: str, said, runs) -> Dict[str, Any]:
    """A key square the repeats in *said* (each with its reason) graded
    *grade*: settled by changing the key to it, with their commonest reason."""
    x, y = _at(sq)
    repeats = [n for n, _ in said]
    reasons = [r for _, r in said if r]
    want = square_grade(sq)
    key_text = want["grade"] + (f" ({want['reason']})" if want["reason"] else "")
    return {
        "id": f"square:{x},{y}:{grade}",
        "kind": "square",
        "x_px": x,
        "y_px": y,
        "grade": grade,
        "reason": max(set(reasons), key=reasons.count) if reasons else "",
        "key": want["grade"],
        "repeats": sorted(repeats),
        "title": f"Square {_where(sq)}: graded {grade}, the key says {want['grade']}",
        "key_text": "Key: " + key_text,
        "answers": _answers(
            runs,
            lambda n, grade=grade, repeats=repeats: grade if n in repeats else "-",
        ),
        "said": [],
        "actions": [{"action": "replace", "label": f"Change the key to {grade}"}],
    }


def _grid_squares_items(case: Case, runs: List[Run]) -> List[Dict[str, Any]]:
    """Squares the repeats found that the key doesn't have, key squares a
    repeat didn't find, and key squares a repeat called other than the key."""
    kept = {e.get("id") for e in _kept(case)}
    squares = case.key.get("squares") or []
    # Extra squares the repeats found within a third of a square of each
    # other are one item.
    near = float(case.key.get("pitch_px") or 100) / 3
    extra, missed, called = _disagreements(case.key, runs)
    items = [_extra_item(group, runs) for group in _cluster(extra, near)]
    items += [_missed_item(squares[j], reps, runs) for j, reps in missed.items()]
    items += [
        _square_item(squares[j], grade, reps, runs)
        for (j, grade), reps in called.items()
    ]
    items = [item for item in items if item["id"] not in kept]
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
    ungraded = 0
    for square in squares:
        if square.get("grade") is None:
            ungraded += not square.get("optional")
            continue
        if key_grade(square) is None:
            problems.append(
                f"square {_where(square)}: grade {square['grade']!r} is not one "
                f"of {', '.join(GRADES)}"
            )
        elif key_grade(square) == "unusable" and not square.get("reason"):
            problems.append(f"square {_where(square)}: unusable needs its reason")
    if ungraded:
        problems.append(
            f"{ungraded} of the key's squares ungraded: an eval key grades every square "
            "(those cut by the edge are optional)"
        )
    return problems


def summary(d: Dict[str, Any]) -> str:
    if "recall" not in d:
        return ""
    text = (
        f"found {d['recall']:.0%} of the usable squares, "
        f"{d['precision']:.0%} of its usable calls right"
    )
    if d.get("good_recall") is not None:
        text += f", {d['good_recall']:.0%} of the good ones called good"
    if d.get("bad_called_good"):
        text += f", unusable called good: {', '.join(d['bad_called_good'])}"
    return text


def key_text(key: Dict[str, Any]) -> str:
    squares = key.get("squares") or []
    count = {g: sum(key_grade(square) == g for square in squares) for g in GRADES}
    return f"{len(squares)} squares: " + ", ".join(f"{n} {g}" for g, n in count.items())


TASK = EvalTask(
    name="grid-squares-static",
    review_item="grid-squares",
    title="Find every grid square and grade each good, doubtful or unusable",
    skill="screen-grids",
    answer_shape={
        "squares": [
            {
                "x_px": 0,
                "y_px": 0,
                "grade": " | ".join(GRADES),
                "reason": " | ".join(REASONS),
            }
        ],
        "pitch_px": 0,
        "angle_deg": 0,
        "short_axis": {"pitch_px": 0, "angle_deg": 0},
        "reason": "...",
    },
    answer_notes=(
        "Every square on the overview, each with its centre and its grade, as "
        "screen-grids grades squares: good (take it), doubtful (potentially "
        "usable, but a possible defect such as a crack or the cell's position "
        "needs a closer look) or unusable (never). reason says why "
        "a square is unusable or doubtful, from those shown or in a few words; "
        "a good square needs none. pitch_px is the centre-to-centre distance between "
        "neighbouring squares along a grid bar (not along the image's x or "
        "y); angle_deg is a bar's direction in the image. On a tilted view "
        "(the FIB) the grid is foreshortened: pitch_px and angle_deg are the "
        "longer side's and short_axis the shorter side's; face on, leave "
        "short_axis out."
    ),
    score=score_grid_squares,
    check_key=check_key,
    summary=summary,
    draw=draw_grid_squares,
    key_text=key_text,
    disagreements=_grid_squares_items,
)
