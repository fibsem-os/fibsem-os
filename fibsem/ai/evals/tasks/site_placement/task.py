"""Setup placement: where the lamella goes on a FIB image at the milling angle."""

import math
from typing import Any, Dict, List, Optional

import numpy as np
import yaml
from PIL import Image

from fibsem.ai.evals.core.cases import Case
from fibsem.ai.evals.core.scoring import InvalidAnswer, _point, score_case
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

# How far from a person's placement an answer may be and still hit, in um,
# when the key names no tolerance of its own.
TOLERANCE_UM = 2.0
# The protocol's stress-relief cuts (micro-expansion joints), in um, for a
# case whose inputs don't give them: two cuts this far either side of the
# lamella's centre.
MICRO_EXPANSION_UM = {"width": 0.5, "height": 18.0, "distance": 10.0}
# A case's files: the FIB image, the protocol's patterns drawn at their
# starting place, and the lamella's task configs as the run's protocol set them.
IMAGE = "experiment/setup_ib.tif"
PATTERNS = "experiment/setup_ib_patterns.png"
TASK_CONFIG = "experiment/task-config.yaml"
# Every case's brief, unless a case gives its own; the agent's experiment
# holds the files without experiment/.
BRIEF = (
    "Place the milling patterns for this lamella and its fiducial on "
    "setup_ib.tif as Setup would, and answer the lamella's and the "
    "fiducial's centres in px. Its task config is task-config.yaml; "
    "setup_ib_patterns.png shows its patterns at their starting place. If "
    "no lamella should be milled here (it would cut a grid bar, the film is "
    "torn or lifting, the cell won't survive), answer reject: true with your "
    "reason instead of a place."
)
LAMELLA_SIZES = (
    "width",
    "spacing",
    "upper_trench_height",
    "lower_trench_height",
    "fiducial_height",
)


def _patterns(config: Dict[str, Any], task_type: str):
    """The patterns of a task's enabled milling stages, in order."""
    for task in (config or {}).values():
        if not isinstance(task, dict) or task.get("task_type") != task_type:
            continue
        for milling in (task.get("milling") or {}).values():
            for stage in (milling or {}).get("stages") or []:
                if stage.get("enabled", True) and stage.get("pattern"):
                    yield stage["pattern"]


def lamella_from_task_config(config: Dict[str, Any]) -> Dict[str, float]:
    """The lamella's sizes in um, from its task configs: the first trench of
    its rough milling, that task's stress-relief cuts (none when it has no
    MicroExpansion stage) and the fiducial and its offset from its own task."""

    def first(task_type: str, name: str) -> Optional[Dict[str, Any]]:
        return next(
            (p for p in _patterns(config, task_type) if p.get("name") == name), None
        )

    um: Dict[str, float] = {}
    trench = first("MILL_ROUGH", "Trench")
    if trench:
        for k in ("width", "spacing", "upper_trench_height", "lower_trench_height"):
            um[k] = float(trench[k]) * 1e6
    micro = first("MILL_ROUGH", "MicroExpansion")
    for k in MICRO_EXPANSION_UM:
        um[f"micro_expansion_{k}"] = float(micro[k]) * 1e6 if micro else 0.0
    fiducial = first("MILL_FIDUCIAL", "Fiducial")
    if fiducial:
        um["fiducial_height"] = float(fiducial["height"]) * 1e6
        um["fiducial_offset_x"] = float((fiducial.get("point") or {}).get("x", 0)) * 1e6
    return {k: round(v, 3) for k, v in um.items()}


def case_lamella(case: Case) -> Dict[str, float]:
    """The case's lamella sizes in um: from its task config when it has one,
    otherwise its ``lamella_um``."""
    inputs = case.data.get("inputs") or {}
    rel = inputs.get("task_config")
    if not rel:
        return inputs.get("lamella_um") or {}
    try:
        config = yaml.safe_load((case.path / rel).read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return lamella_from_task_config(config)


Box = tuple  # (left, top, right, bottom), image px


def milling_boxes(lamella: Dict[str, float], pixel_um: float, x: float, y: float):
    """The lamella's milling patterns as boxes on the image, for a lamella
    centred at x, y px: its two trenches and its two stress-relief cuts, by
    ``case_lamella``."""
    p = 1.0 / pixel_um
    w, gap = lamella["width"] * p, lamella["spacing"] * p
    up, lo = lamella["upper_trench_height"] * p, lamella["lower_trench_height"] * p
    me = {
        k: float(lamella.get(f"micro_expansion_{k}", v)) * p
        for k, v in MICRO_EXPANSION_UM.items()
    }
    boxes = {
        "upper trench": (x - w / 2, y - gap / 2 - up, x + w / 2, y - gap / 2),
        "lower trench": (x - w / 2, y + gap / 2, x + w / 2, y + gap / 2 + lo),
    }
    for side, sign in (("left", -1), ("right", 1)):
        cx = x + sign * me["distance"]
        boxes[f"{side} stress relief"] = (
            cx - me["width"] / 2,
            y - me["height"] / 2,
            cx + me["width"] / 2,
            y + me["height"] / 2,
        )
    return boxes


def bounding(boxes) -> Box:
    """The box around *boxes*: a lamella's whole milling footprint."""
    boxes = list(boxes)
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def fiducial_box(lamella: Dict[str, float], pixel_um: float, x: float, y: float) -> Box:
    """The fiducial's box (its cross is as wide as it is high) centred at x, y."""
    half = lamella["fiducial_height"] / pixel_um / 2
    return (x - half, y - half, x + half, y + half)


# The patterns' colours on a picture, as the overview drawing has them.
PATTERN_COLOURS = {"trench": "yellow", "stress relief": "magenta", "fiducial": "lime"}


def pattern_picture(
    image: np.ndarray,
    lamella: Dict[str, float],
    pixel_um: float,
    x: float,
    y: float,
    neighbours=(),
) -> Image.Image:
    """*image* (2D) as an 8-bit picture with the protocol's patterns drawn for
    a lamella at x, y px, its fiducial where the protocol starts it, and each
    neighbour's patterns: what Setup shows before it is placed. The image is
    filtered as the app's image views show it."""
    from PIL import ImageDraw

    from fibsem.ai.evals.core.visual import displayed

    image = displayed(image)
    lo, hi = np.percentile(image, (1, 99))
    grey = (np.clip((image - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    picture = Image.fromarray(grey).convert("RGB")
    draw = ImageDraw.Draw(picture)
    line = max(1, round(picture.width / 600))
    offset = float(lamella.get("fiducial_offset_x", 0.0)) / pixel_um
    for n, (cx, cy) in enumerate([(x, y), *neighbours]):
        for name, box in milling_boxes(lamella, pixel_um, cx, cy).items():
            kind = "trench" if "trench" in name else "stress relief"
            draw.rectangle(box, outline=PATTERN_COLOURS[kind], width=line)
        if n == 0:
            fid = fiducial_box(lamella, pixel_um, cx + offset, cy)
            draw.line(
                (fid[0], fid[1], fid[2], fid[3]),
                fill=PATTERN_COLOURS["fiducial"],
                width=line,
            )
            draw.line(
                (fid[0], fid[3], fid[2], fid[1]),
                fill=PATTERN_COLOURS["fiducial"],
                width=line,
            )
    return picture


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def fiducial_rules(case: Case, fiducial: Box, lamella_xy: tuple) -> Dict[str, bool]:
    """Where a fiducial may go: wholly inside the image, clear of the
    lamella's milling (trenches and stress-relief cuts, as one box), and clear
    of each neighbouring lamella's milling (``neighbours_px``)."""
    inputs = case.data.get("inputs") or {}
    lamella, size = case_lamella(case), float(pixel_size_um(case))
    width, height = (inputs.get("fib_size_px") or [math.inf, math.inf])[:2]
    own = bounding(milling_boxes(lamella, size, *lamella_xy).values())
    others = [
        bounding(milling_boxes(lamella, size, n["x"], n["y"]).values())
        for n in inputs.get("neighbours_px") or []
    ]
    return {
        "inside_image": fiducial[0] >= 0
        and fiducial[1] >= 0
        and fiducial[2] <= width
        and fiducial[3] <= height,
        "clear_of_lamella": not _overlap(fiducial, own),
        "clear_of_neighbours": not any(_overlap(fiducial, b) for b in others),
    }


def _fiducial(answer: Dict[str, Any]) -> tuple:
    """The answer's fiducial centre."""
    try:
        return float(answer["fiducial_x_px"]), float(answer["fiducial_y_px"])
    except (KeyError, TypeError, ValueError) as e:
        raise InvalidAnswer(f"no fiducial_x_px, fiducial_y_px: {e}") from e


def rejects(value: Dict[str, Any]) -> bool:
    """An answer or key that says no lamella should be milled here."""
    flag = value.get("reject")
    return flag is True or str(flag).strip().lower() == "true"


def score_setup_placement(
    case: Case, answer: Dict[str, Any], key: Dict[str, Any]
) -> tuple:
    """Pass or fail. A hit when the lamella's centre lands within the
    tolerance of the key's mark (``target_px``) and the answer's fiducial
    keeps every rule (``fiducial_rules``); else a miss. A site the key
    rejects (``reject: true``) is a hit only for an answer that rejects it
    too; an answer that rejects a site the key places on is a miss, so
    giving up costs as much as a bad place."""
    if rejects(key) or rejects(answer):
        said: Dict[str, Any] = {"rejected": rejects(answer)}
        if rejects(key) and rejects(answer):
            return "hit", said
        said["wrong"] = (
            "rejected a good site" if rejects(answer) else "placed on a rejected site"
        )
        return "miss", said
    x, y = _point(answer)
    size = float(pixel_size_um(case))
    target = key["target_px"]
    tolerance = float(key.get("tolerance_um") or TOLERANCE_UM)
    details: Dict[str, Any] = {
        "to_target_um": round(math.hypot(x - target["x"], y - target["y"]) * size, 3),
        "tolerance_um": tolerance,
    }
    hit = details["to_target_um"] <= tolerance
    details["lamella_hit"] = hit
    fx, fy = _fiducial(answer)
    lamella = case_lamella(case)
    rules = fiducial_rules(case, fiducial_box(lamella, size, fx, fy), (x, y))
    broken = [name for name, kept in rules.items() if not kept]
    details["fiducial_hit"] = not broken
    if broken:
        details["fiducial_broke"] = broken
    hit = hit and not broken
    return ("hit" if hit else "miss"), details


def draw_setup_placement(case: Case, runs: List[Run]):
    """The FIB image with the key's mark and its tolerance, and each repeat's lamella centre as an x (its
    fiducial as a +)."""
    image = _read_shown(_input(case, "fib_image"))
    fig, ax = _figure(10, 7)
    h, w = image.shape
    _show(ax, image, extent=(0, w, h, 0))
    size = pixel_size_um(case)
    radius = float(case.key.get("tolerance_um") or TOLERANCE_UM) / size if size else 0
    from matplotlib.patches import Circle

    at = {} if rejects(case.key) else case.key.get("target_px") or {}
    if "x" in at:
        ax.plot(at["x"], at["y"], "o", mfc="none", mec=KEY, ms=16, mew=2.5)
        if radius:
            ax.add_patch(
                Circle((at["x"], at["y"]), radius, fill=False, ec=KEY, ls="--")
            )
    fid = case.key.get("fiducial_px") or {}
    if "x" in fid:
        ax.plot(fid["x"], fid["y"], "+", color=KEY, ms=16, mew=2.5)
    results = []
    for n, (result, answer) in enumerate(runs):
        said = score_case(case, answer or {})[0].result
        if rejects(answer or {}):
            # nothing to plot: the title says it
            results.append(f"r{result['repeat']} {said} (rejected)")
            continue
        try:
            x, y = float(answer["x_px"]), float(answer["y_px"])
            ax.plot(x, y, "x", color=_colour(n), ms=14, mew=3)
            if "fiducial_x_px" in answer:
                fx, fy = _fiducial(answer)
                ax.plot(fx, fy, "+", color=_colour(n), ms=14, mew=3)
        except (KeyError, TypeError, ValueError):
            pass
        results.append(f"r{result['repeat']} {said}")
    ax.set_title(
        (
            "FIB image. key: reject site (no lamella should be milled here)"
            if rejects(case.key)
            else "FIB image. circle: the lamella's mark and how close an answer must be"
            + ("; +: the marked fiducial" if "x" in fid else "")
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
    if rejects(key):
        # nothing to place: a mark left beside the reject would contradict it
        problems += [
            f"a reject key has no {name}"
            for name in ("target_px", "fiducial_px")
            if key.get(name) is not None
        ]
    elif not {"x", "y"} <= set(key.get("target_px") or {}):
        problems.append("key has no target_px x, y")
    rel = (case.data.get("inputs") or {}).get("task_config")
    if rel and not (case.path / rel).is_file():
        problems.append(f"inputs task_config {rel} is missing")
    else:
        missing = [n for n in LAMELLA_SIZES if n not in case_lamella(case)]
        if missing:
            where = f"task config {rel}" if rel else "inputs lamella_um"
            problems.append(f"{where} gives no lamella {', '.join(missing)}")
    tolerance = key.get("tolerance_um")
    if tolerance is not None and not (
        isinstance(tolerance, (int, float)) and tolerance > 0
    ):
        problems.append(f"key tolerance_um {tolerance!r} is not a positive number")
    if not pixel_size_um(case):
        problems.append("no inputs fib_pixel_size_um")
    if not rejects(key):
        problems += _check_fiducial(case, key)
    return problems


def _check_fiducial(case: Case, key: Dict[str, Any]) -> List[str]:
    """A marked fiducial (``fiducial_px``, optional) must be a point that
    keeps the fiducial rules with the key's lamella."""
    fid, target = key.get("fiducial_px"), key.get("target_px") or {}
    if fid is None:
        return []
    try:
        fx, fy = float(fid["x"]), float(fid["y"])
    except (KeyError, TypeError, ValueError):
        return ["key fiducial_px has no x, y"]
    size = pixel_size_um(case)
    if not size or not {"x", "y"} <= set(target):
        return []
    try:
        box = fiducial_box(case_lamella(case), float(size), fx, fy)
    except KeyError:
        return []
    broken = [
        r.replace("_", " ")
        for r, ok in fiducial_rules(case, box, (target["x"], target["y"])).items()
        if not ok
    ]
    return [f"key fiducial_px is not {', '.join(broken)}"] if broken else []


def summary(d: Dict[str, Any]) -> str:
    if d.get("wrong"):
        return d["wrong"]
    if d.get("rejected"):
        return "rejected the site, as the key does"
    if "to_target_um" not in d:
        return ""
    text = f"{d['to_target_um']} um from the target"
    if d.get("fiducial_broke"):
        text += ", fiducial not " + ", ".join(
            r.replace("_", " ") for r in d["fiducial_broke"]
        )
    return text


TASK = EvalTask(
    name="site-placement-static",
    review_item="site-placement",
    title="Place the lamella on a FIB image at the milling angle",
    skill="autolamella",
    brief=BRIEF,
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
        "is the fiducial's centre, where Setup's alignment area would put it. "
        'To reject the site, answer {"reject": true, "reason": "..."} in place '
        "of the coordinates."
    ),
    score=score_setup_placement,
    check_key=check_key,
    summary=summary,
    draw=draw_setup_placement,
    pixel_size_um=pixel_size_um,
    sims=(Sim("site-placement-static", "fibsem.ai.evals.tasks.site_placement.make"),),
)
