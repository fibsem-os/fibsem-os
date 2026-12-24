"""Coincidence from saved images: an SEM image and a FIB image of one site,
from one stage position. The agent says where the point at
the SEM image's centre is on the FIB image: how far the beams are apart,
which is what a Setup makes coincident before it places the lamella.

Keyed by that point on the FIB image (``target_px``): from the scene for a
simulator case, a person's mark of the same feature for a real one. An
answer within the tolerance of it passes. A key with ``axis: y`` (or ``x``)
scores only that axis: for a real case whose mark is sure in y (the agent's
vertical move) but not in x (where a person happened to click along a
feature).
"""

import math
from typing import Any, Dict, List, Optional

from fibsem.ai.evals.core.cases import Case
from fibsem.ai.evals.core.scoring import InvalidAnswer, score_case
from fibsem.ai.evals.core.visual import (
    KEY,
    _colour,
    _figure,
    _input,
    _legend,
    _read_shown,
    _show,
)
from fibsem.ai.evals.tasks.base import EvalTask, Run, Sim

# How far from the key's point an answer may be and still hit, in um on the
# FIB image, when the key names no tolerance of its own: what placing a
# lamella needs.
TOLERANCE_UM = 5.0
# What a key's ``axis`` may name; without one both are scored.
AXES = ("x", "y")
SEM_IMAGE = "experiment/sem.tif"
FIB_IMAGE = "experiment/fib.tif"
# Every case's brief, unless a case gives its own; the agent's experiment
# holds the files without experiment/.
BRIEF = (
    "sem.tif and fib.tif show one site, taken from one stage position. Say "
    "where the point at the centre of sem.tif is on fib.tif, as x, y px on "
    "fib.tif, with how you found it."
)


def pixel_size_um(case: Case) -> Optional[float]:
    return (case.data.get("inputs") or {}).get("fib_pixel_size_um")


def _answer(answer: Dict[str, Any]) -> tuple:
    try:
        return float(answer["fib_x_px"]), float(answer["fib_y_px"])
    except (KeyError, TypeError, ValueError) as e:
        raise InvalidAnswer(f"no fib_x_px, fib_y_px: {e}") from e


def score_coincidence(case: Case, answer: Dict[str, Any], key: Dict[str, Any]):
    """Pass or fail: a hit when the answer lands within the tolerance of the
    key's point on the FIB image, or of its line when the key names an axis."""
    x, y = _answer(answer)
    target = key["target_px"]
    size = float(pixel_size_um(case))
    tolerance = float(key.get("tolerance_um") or TOLERANCE_UM)
    axis = key.get("axis")
    if axis == "x":
        off = abs(x - target["x"]) * size
    elif axis == "y":
        off = abs(y - target["y"]) * size
    else:
        off = math.hypot(x - target["x"], y - target["y"]) * size
    details = {"to_target_um": round(off, 3), "tolerance_um": tolerance}
    if axis:
        details["axis"] = axis
    return ("hit" if off <= tolerance else "miss"), details


def draw_coincidence(case: Case, runs: List[Run]):
    """The SEM image with its centre marked, and the FIB image with the key's
    point, its tolerance (a band when the key scores one axis) and each
    repeat's answer as an x."""
    from matplotlib.patches import Circle

    sem = _read_shown(_input(case, "sem_image"))
    fib = _read_shown(_input(case, "fib_image"))
    fig, (left, right) = _figure(14, 5, ncols=2)
    for ax, image in ((left, sem), (right, fib)):
        h, w = image.shape
        _show(ax, image, extent=(0, w, h, 0))
    h, w = sem.shape
    left.plot(w / 2, h / 2, "+", color=KEY, ms=22, mew=2.5)
    left.set_title("SEM: its centre", fontsize=9)
    at = case.key.get("target_px") or {}
    size = pixel_size_um(case)
    if "x" in at:
        right.plot(at["x"], at["y"], "o", mfc="none", mec=KEY, ms=16, mew=2.5)
        if size:
            radius = float(case.key.get("tolerance_um") or TOLERANCE_UM) / size
            axis = case.key.get("axis")
            if axis == "y":
                for edge in (at["y"] - radius, at["y"] + radius):
                    right.axhline(edge, color=KEY, ls="--")
            elif axis == "x":
                for edge in (at["x"] - radius, at["x"] + radius):
                    right.axvline(edge, color=KEY, ls="--")
            else:
                right.add_patch(
                    Circle((at["x"], at["y"]), radius, fill=False, ec=KEY, ls="--")
                )
    results = []
    for n, (result, answer) in enumerate(runs):
        try:
            x, y = _answer(answer or {})
            right.plot(x, y, "x", color=_colour(n), ms=14, mew=3)
        except InvalidAnswer:
            pass
        results.append(
            f"r{result['repeat']} {score_case(case, answer or {})[0].result}"
        )
    right.set_title(
        "FIB: where the SEM's centre is, and how close an answer must be"
        + (f"\n{'; '.join(results)}" if results else ""),
        fontsize=9,
    )
    _legend(right, runs)
    return fig


def check_key(case: Case, key: Dict[str, Any]) -> List[str]:
    problems = []
    if not {"x", "y"} <= set(key.get("target_px") or {}):
        problems.append("key has no target_px x, y")
    tolerance = key.get("tolerance_um")
    if tolerance is not None and not (
        isinstance(tolerance, (int, float)) and tolerance > 0
    ):
        problems.append(f"key tolerance_um {tolerance!r} is not a positive number")
    if key.get("axis") is not None and key.get("axis") not in AXES:
        problems.append(f"key axis {key.get('axis')!r} is not x or y")
    inputs = case.data.get("inputs") or {}
    for name in ("sem_image", "fib_image"):
        rel = inputs.get(name)
        if not rel or not (case.path / rel).is_file():
            problems.append(f"no inputs {name}")
    if not pixel_size_um(case):
        problems.append("no inputs fib_pixel_size_um")
    return problems


def summary(d: Dict[str, Any]) -> str:
    if "to_target_um" not in d:
        return ""
    axis = f" in {d['axis']}" if d.get("axis") else ""
    return f"{d['to_target_um']} um{axis} from the SEM's centre on the FIB"


def key_text(key: Dict[str, Any]) -> str:
    at = key.get("target_px") or {}
    where = f"SEM centre on the FIB at {at.get('x', '?')}, {at.get('y', '?')} px"
    axis = key.get("axis")
    return f"{where} ({axis} only)" if axis in AXES else where


TASK = EvalTask(
    name="site-coincidence-static",
    review_item="site-coincidence",
    title="Say where the SEM's centre is on the FIB image",
    skill="fibsem-microscope",
    brief=BRIEF,
    answer_shape={"fib_x_px": 0, "fib_y_px": 0, "reason": "..."},
    answer_notes=(
        "fib_x_px, fib_y_px is the point on fib.tif that is at the centre of "
        "sem.tif, in fib.tif's full-resolution pixels."
    ),
    score=score_coincidence,
    check_key=check_key,
    summary=summary,
    draw=draw_coincidence,
    key_text=key_text,
    pixel_size_um=pixel_size_um,
    sims=(
        Sim("site-coincidence-static", "fibsem.ai.evals.tasks.site_coincidence.make"),
    ),
)
