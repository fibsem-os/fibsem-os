"""Setup placement: where the lamella goes on a FIB image at the milling angle."""

import math
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from fibsem.ai.evals.core.cases import Case
from fibsem.ai.evals.core.scoring import _point, score_case
from fibsem.ai.evals.core.visual import (
    KEY,
    _colour,
    _figure,
    _input,
    _legend,
    _read_image,
    _show,
)
from fibsem.ai.evals.tasks.base import EvalTask, Run, Sim

# How far from a person's placement an answer may be and still hit, in um,
# when the key has no masks and names no tolerance of its own.
TOLERANCE_UM = 2.0


# Where the fiducial goes when the agent doesn't move it: this far to the right
# of the lamella's centre, in um, unless the case's inputs say otherwise.
FIDUCIAL_OFFSET_UM = 25.0


def _mask(case: Case, rel: str) -> np.ndarray:
    with Image.open(case.path / rel) as image:
        return np.asarray(image.convert("L")) > 0


def _fiducial(case: Case, answer: Dict[str, Any], x: float, y: float) -> tuple:
    """The answer's fiducial centre, or the protocol's place for it beside the
    lamella when it gives none; and whether it gave one."""
    try:
        return (float(answer["fiducial_x_px"]), float(answer["fiducial_y_px"])), True
    except (KeyError, TypeError, ValueError):
        pass
    lamella = (case.data.get("inputs") or {}).get("lamella_um") or {}
    offset = float(lamella.get("fiducial_offset_x") or FIDUCIAL_OFFSET_UM)
    return (x + offset / float(pixel_size_um(case)), y), False


def _lamella_hit(case, key, x, y, details) -> bool:
    """With a mask (a simulator case): the centre is where the whole lamella
    sits on the target with both trenches clear. Without (a real case): it is
    within the tolerance of where a person would place it."""
    if not key.get("ok_mask"):
        return details["to_target_um"] <= details["tolerance_um"]
    ok = _mask(case, key["ok_mask"])
    col, row = int(round(x)), int(round(y))
    if not (0 <= row < ok.shape[0] and 0 <= col < ok.shape[1]):
        details["outside_image"] = True
        return False
    rows, cols = np.nonzero(ok)
    if rows.size:
        nearest = np.hypot(cols - x, rows - y).min()
        details["to_ok_um"] = round(float(nearest) * float(pixel_size_um(case)), 3)
    return bool(ok[row, col])


def score_setup_placement(
    case: Case, answer: Dict[str, Any], key: Dict[str, Any]
) -> tuple:
    """Pass or fail. A hit when the lamella's centre hits (``_lamella_hit``)
    and, where the key marks the fiducial (``fiducial_px``), the answer's
    fiducial lands within the tolerance of that mark too; else a miss."""
    x, y = _point(answer)
    size = float(pixel_size_um(case))
    target = key["target_px"]
    tolerance = float(key.get("tolerance_um") or TOLERANCE_UM)
    details: Dict[str, Any] = {
        "to_target_um": round(math.hypot(x - target["x"], y - target["y"]) * size, 3),
        "tolerance_um": tolerance,
    }
    hit = _lamella_hit(case, key, x, y, details)
    details["lamella_hit"] = hit
    mark = key.get("fiducial_px")
    if mark:
        (fx, fy), given = _fiducial(case, answer, x, y)
        off = math.hypot(fx - mark["x"], fy - mark["y"]) * size
        details.update(
            fiducial_to_mark_um=round(off, 3),
            fiducial_given=given,
            fiducial_hit=off <= tolerance,
        )
        hit = hit and off <= tolerance
    return ("hit" if hit else "miss"), details


def draw_setup_placement(case: Case, runs: List[Run]):
    """The FIB image with the key's mask tinted green, or the person's marks
    and their tolerance, and each repeat's lamella centre as an x (its
    fiducial as a +)."""
    image = _read_image(_input(case, "fib_image"))
    fig, ax = _figure(10, 7)
    h, w = image.shape
    _show(ax, image, extent=(0, w, h, 0))
    path = case.key.get("ok_mask")
    if path and (case.path / path).is_file():
        mask = _mask(case, path)
        tint = np.zeros((*mask.shape, 4))
        tint[mask] = (0.17, 0.63, 0.17, 0.35)
        ax.imshow(tint, extent=(0, w, h, 0))
    size = pixel_size_um(case)
    radius = float(case.key.get("tolerance_um") or TOLERANCE_UM) / size if size else 0
    from matplotlib.patches import Circle

    for name, ring in (("target_px", not path), ("fiducial_px", True)):
        at = case.key.get(name) or {}
        if "x" not in at:
            continue
        marker = "o" if name == "target_px" else "s"
        ax.plot(at["x"], at["y"], marker, mfc="none", mec=KEY, ms=16, mew=2.5)
        if ring and radius:
            ax.add_patch(
                Circle((at["x"], at["y"]), radius, fill=False, ec=KEY, ls="--")
            )
    results = []
    for n, (result, answer) in enumerate(runs):
        try:
            x, y = float(answer["x_px"]), float(answer["y_px"])
            ax.plot(x, y, "x", color=_colour(n), ms=14, mew=3)
            if case.key.get("fiducial_px") and size:
                (fx, fy), _ = _fiducial(case, answer, x, y)
                ax.plot(fx, fy, "+", color=_colour(n), ms=14, mew=3)
        except (KeyError, TypeError, ValueError):
            pass
        results.append(
            f"r{result['repeat']} {score_case(case, answer or {})[0].result}"
        )
    ax.set_title(
        (
            "FIB image. green: lamella centres that pass"
            if path
            else "FIB image. circles: where a person would place it, and the tolerance"
        )
        + (f"\n{'; '.join(results)}" if results else ""),
        fontsize=9,
    )
    _legend(ax, runs)
    return fig


def pixel_size_um(case: Case) -> Optional[float]:
    return (case.data.get("inputs") or {}).get("fib_pixel_size_um")


def check_key(case: Case, key: Dict[str, Any]) -> List[str]:
    problems = []
    # a simulator case has a mask; a real one is keyed by its marks alone
    rel = key.get("ok_mask")
    if rel and not str(rel).startswith("reference/"):
        problems.append("key ok_mask must sit under reference/, out of sight")
    elif rel and not (case.path / rel).is_file():
        problems.append(f"key ok_mask {rel} is missing")
    if not {"x", "y"} <= set(key.get("target_px") or {}):
        problems.append("key has no target_px x, y")
    fiducial = key.get("fiducial_px")
    if fiducial is not None and not {"x", "y"} <= set(fiducial or {}):
        problems.append("key fiducial_px needs x, y")
    tolerance = key.get("tolerance_um")
    if tolerance is not None and not (
        isinstance(tolerance, (int, float)) and tolerance > 0
    ):
        problems.append(f"key tolerance_um {tolerance!r} is not a positive number")
    if not pixel_size_um(case):
        problems.append("no inputs fib_pixel_size_um")
    return problems


def summary(d: Dict[str, Any]) -> str:
    if "to_target_um" not in d:
        return ""
    text = f"{d['to_target_um']} um from the target"
    if "fiducial_to_mark_um" in d:
        text += f", fiducial {d['fiducial_to_mark_um']} um from its mark"
    return text


TASK = EvalTask(
    name="site-placement",
    title="Place the lamella on a FIB image at the milling angle",
    skill="autolamella",
    answer_shape={
        "x_px": 0,
        "y_px": 0,
        "fiducial_x_px": 0,
        "fiducial_y_px": 0,
        "reason": "...",
    },
    answer_notes=(
        "x_px, y_px is the lamella's centre on the FIB image; the trenches sit "
        "above and below it as the protocol sets. fiducial_x_px, fiducial_y_px "
        "is the fiducial's centre; leave them out to keep the protocol's place "
        "for it."
    ),
    score=score_setup_placement,
    check_key=check_key,
    summary=summary,
    draw=draw_setup_placement,
    pixel_size_um=pixel_size_um,
    sims=(Sim("site-placement", "fibsem.ai.evals.tasks.site_placement.make"),),
)
