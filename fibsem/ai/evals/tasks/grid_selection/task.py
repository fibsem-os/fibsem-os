"""Site selection: pick cells to mill lamellae in on a grid overview."""

import math
from typing import Any, Dict, List, Optional, Tuple

from fibsem.ai.evals.core.cases import Case
from fibsem.ai.evals.core.review import _kept, _repeat
from fibsem.ai.evals.core.scoring import InvalidAnswer, _point
from fibsem.ai.evals.core.visual import (
    KEY,
    _colour,
    _figure,
    _input,
    _legend,
    _read_image,
    _show,
    _shrink,
)
from fibsem.ai.evals.tasks.base import EvalTask, Run

# A pick on a good cell counts when it is this close to the cell's mark,
# measured on the film (um); a case's key may set its own tolerance_um.
TOLERANCE_UM = 30.0


def _scale(case: Case) -> Tuple[float, float]:
    """um per px across the overview and up it: a FIB overview sees the film
    at a slant, so a length up the image is longer on the film."""
    pixel = float(case.data.get("pixel_size_um") or 0)
    return pixel, pixel / float(case.data.get("foreshortening") or 1.0)


def tolerance_um(case: Case, key: Dict[str, Any]) -> float:
    return float(key.get("tolerance_um") or TOLERANCE_UM)


def _apart_um(case: Case, a: Tuple[float, float], b: Tuple[float, float]) -> float:
    across, up = _scale(case)
    if not across:
        # without it no pick could be told from another
        raise ValueError(f"{case.id} has no pixel_size_um for its overview")
    return math.hypot((a[0] - b[0]) * across, (a[1] - b[1]) * up)


def score_site_selection(
    case: Case, answer: Dict[str, Any], key: Dict[str, Any]
) -> tuple:
    """The key marks good cells: a pick within tolerance_um of one is right,
    the first time. A pick on a second-tier cell (worth milling if there were
    time) is neither right nor wrong: it is left out of the count. Every
    other pick (a bad site, bare film, a cell not marked, the same good cell
    again) is wrong. It passes with at least one right pick and no more
    wrong than right, so picking everything fails."""
    picks = answer.get("picks")
    if not isinstance(picks, list):
        raise InvalidAnswer("no picks list")
    tolerance = tolerance_um(case, key)
    picks = picks[: int(case.scoring.get("max_picks", 10))]
    good = key.get("good") or []
    second = key.get("second_tier") or []
    # a case that shows the agent an example site doesn't score a pick on it
    example = key.get("example")
    on_example = 0
    if example:
        kept = []
        # its cell when the key gives it, else its square's centre
        spots = [(example["x_px"], example["y_px"])]
        if "cell_x_px" in example:
            spots.append((example["cell_x_px"], example["cell_y_px"]))
        for pick in picks:
            if any(_apart_um(case, _point(pick), spot) <= tolerance for spot in spots):
                on_example += 1
            else:
                kept.append(pick)
        picks = kept

    found, per_pick = set(), []
    for n, pick in enumerate(picks):
        at = _point(pick)
        best = None
        for i, cell in enumerate(good):
            d = _apart_um(case, at, (cell["x_px"], cell["y_px"]))
            if d <= tolerance and (best is None or d < best[1]):
                best = (i, d)
        if best is not None and best[0] not in found:
            found.add(best[0])
            per_pick.append(
                {"pick": n, "good": best[0], "to_cell_um": round(best[1], 1)}
            )
        elif best is not None:
            per_pick.append({"pick": n, "again": best[0]})
        elif (tier := _nearest(case, at, second, tolerance)) is not None:
            per_pick.append({"pick": n, "second_tier": tier})
        else:
            per_pick.append({"pick": n})
    neutral = sum(1 for p in per_pick if "second_tier" in p)
    counted = len(picks) - neutral
    right, wrong = len(found), counted - len(found)
    fraction = right / counted if counted else 0.0
    wanted = float(case.scoring.get("min_good_fraction", 0.5))
    details = {
        "good_fraction": round(fraction, 3),
        "precision": round(fraction, 3),
        "min_good_fraction": wanted,
        "picks": len(picks),
        "good_found": right,
        "good_total": len(good),
        "wrong_picks": wrong,
        **({"second_tier_picks": neutral} if second else {}),
        # a point for each right pick, one off for each wrong one
        "points": right - wrong,
        "tolerance_um": tolerance,
        **({"example_picks": on_example} if example else {}),
        "per_pick": per_pick,
    }
    return ("hit" if found and fraction >= wanted else "miss"), details


def _nearest(case: Case, at, cells, tolerance: float) -> Optional[int]:
    """The index of the cell in *cells* nearest *at* within *tolerance*."""
    best = None
    for i, cell in enumerate(cells):
        d = _apart_um(case, at, (cell["x_px"], cell["y_px"]))
        if d <= tolerance and (best is None or d < best[1]):
            best = (i, d)
    return best[0] if best else None


def draw_site_selection(case: Case, runs: List[Run]):
    from matplotlib.patches import Ellipse

    image, step = _shrink(_read_image(_input(case, "overview")))
    fig, ax = _figure(12, 5.5)
    h, w = image.shape
    _show(ax, image, extent=(0, w * step, h * step, 0))
    across, up = _scale(case)
    tolerance = tolerance_um(case, case.key)
    if across:
        for field, style in (("good", "-"), ("second_tier", "--")):
            for cell in case.key.get(field) or []:
                ax.add_patch(
                    Ellipse(
                        (cell["x_px"], cell["y_px"]),
                        2 * tolerance / across,
                        2 * tolerance / up,
                        fill=False,
                        color=KEY,
                        lw=1.5,
                        ls=style,
                    )
                )
    for n, (_, answer) in enumerate(runs):
        for i, pick in enumerate((answer or {}).get("picks") or []):
            try:
                x, y = float(pick["x_px"]), float(pick["y_px"])
            except (KeyError, TypeError, ValueError):
                continue
            ax.plot(x, y, "x", color=_colour(n), ms=7, mew=2)
            ax.annotate(
                str(i + 1),
                (x, y),
                (4, 4),
                textcoords="offset points",
                color=_colour(n),
                fontsize=7,
            )
    _legend(ax, runs, "keyed good cell (dashed: second-tier)")
    return fig


def _site_items(case: Case, runs: List[Run]) -> List[Dict[str, Any]]:
    key = case.key
    tolerance = tolerance_um(case, key)
    # second-tier cells are in the key too: a pick on one isn't wrong
    keyed = [*(key.get("good") or []), *(key.get("second_tier") or [])]
    most = int(case.scoring.get("max_picks", 10))
    kept = [e for e in _kept(case) if e.get("kind") == "site"]

    def near(x, y, points) -> bool:
        return any(
            _apart_um(case, (x, y), (p["x_px"], p["y_px"])) <= tolerance for p in points
        )

    groups: List[Dict[str, Any]] = []
    for result, answer in runs:
        for pick in ((answer or {}).get("picks") or [])[:most]:
            try:
                x, y = float(pick["x_px"]), float(pick["y_px"])
            except (KeyError, TypeError, ValueError):
                continue
            if near(x, y, keyed) or near(x, y, kept):
                continue
            for group in groups:
                if _apart_um(case, (x, y), (group["x_px"], group["y_px"])) <= tolerance:
                    break
            else:
                group = {
                    "x_px": x,
                    "y_px": y,
                    "points": [],
                    "repeats": [],
                    "reasons": [],
                    "by": {},
                }
                groups.append(group)
            group["points"].append((x, y))
            if _repeat(result) not in group["repeats"]:
                group["repeats"].append(_repeat(result))
            reason = str(pick.get("reason") or "") if isinstance(pick, dict) else ""
            if reason and reason not in group["reasons"]:
                group["reasons"].append(reason)
            group["by"].setdefault(_repeat(result), reason)
    items = []
    for group in groups:
        xs, ys = zip(*group["points"])
        x, y = round(sum(xs) / len(xs)), round(sum(ys) / len(ys))
        items.append(
            {
                "id": f"site:{x},{y}",
                "kind": "site",
                "x_px": x,
                "y_px": y,
                "repeats": sorted(group["repeats"]),
                "title": f"Site at ({x}, {y}) is not in the key",
                "key_text": "Not a good cell in the key: a wrong pick",
                "answers": [
                    {
                        "repeat": _repeat(result),
                        "said": "picked it"
                        if _repeat(result) in group["by"]
                        else "did not pick it",
                        "reason": group["by"].get(_repeat(result), ""),
                    }
                    for result, _ in runs
                ],
                "said": group["reasons"][:3],
                "actions": [{"action": "good", "label": "Add as a good cell"}],
            }
        )
    return sorted(items, key=lambda i: -len(i["repeats"]))


def check_key(case: Case, key: Dict[str, Any]) -> List[str]:
    problems = [
        f"key cell without x_px, y_px: {cell}"
        for field in ("good", "second_tier")
        for cell in key.get(field) or []
        if not {"x_px", "y_px"} <= set(cell)
    ]
    # keys from before cells: squares marked good and bad, a radius in px
    if key.get("bad"):
        problems.append("the key marks good cells only: take out bad")
    if "hit_radius_px" in key:
        problems.append("hit_radius_px is gone: a pick hits within tolerance_um")
    tolerance = key.get("tolerance_um")
    if tolerance is not None and not (
        isinstance(tolerance, (int, float)) and tolerance > 0
    ):
        problems.append(f"key tolerance_um {tolerance!r} is not a positive number")
    if not case.data.get("pixel_size_um"):
        problems.append("no pixel_size_um for the overview")
    return problems


def summary(d: Dict[str, Any]) -> str:
    if "picks" not in d:
        return ""
    text = f"{d['good_found']} of {d['picks']} picks on good cells"
    if "points" in d:
        text += f", {d['points']:+d} points"
    return text


def key_text(key: Dict[str, Any]) -> str:
    text = f"{len(key.get('good') or [])} good cells"
    if key.get("second_tier"):
        text += f", {len(key['second_tier'])} second-tier"
    return text


# Every case's brief, unless a case gives its own (an example twin, a coated
# scene's note).
BRIEF = (
    "Pick up to 10 cells to mill lamellae in on overview.tif, an overview of "
    "a cryo grid, best first: a cell on intact film, clear of the grid bars, "
    "with no thick ice. Answer each pick as the x, y px of the cell's centre "
    "on the full-size overview, with a reason. Pick only cells you would "
    "mill: a pick that isn't one counts against you. Where the overview was "
    "taken in tiles, the full-size tiles are in the overview/ folder."
)

TASK = EvalTask(
    name="grid-selection-static",
    review_item="grid-selection",
    title="Pick sites for lamellae on a grid overview",
    skill="screen-grids",
    brief=BRIEF,
    answer_shape={"picks": [{"x_px": 0, "y_px": 0, "reason": "..."}]},
    score=score_site_selection,
    check_key=check_key,
    summary=summary,
    draw=draw_site_selection,
    key_text=key_text,
    disagreements=_site_items,
)
