"""The cases page's side of ``serve``: every case under the cases folder, each
with what its editor needs, and its key edited and saved.

Key edits go on the case's review log beside the settles, with the key as it
was, so Undo covers both.
"""

import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml
from PIL import Image

from fibsem.ai.evals.core import review, visual
from fibsem.ai.evals.core.cases import (
    Case,
    _key_problems,
    case_brief,
    check_case,
    find_cases,
    load_case,
    stop_passes,
)
from fibsem.ai.evals.tasks.grid_selection import task as selection_task
from fibsem.ai.evals.tasks.milling_polishing import task as polishing_task
from fibsem.ai.evals.tasks.site_coincidence import task as coincidence_task
from fibsem.ai.evals.tasks.site_placement import task as placement_task

LARGEST = 2000  # px, the longest side of an image sent to the page
IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
TEXT_SUFFIXES = (".yaml", ".yml", ".json", ".txt", ".md", ".csv")
LONGEST_TEXT = 200_000  # characters of a text file sent to the page


class CaseBookError(ValueError):
    """A request the cases page can't do, in words."""


class NotFound(CaseBookError):
    pass


# --- finding cases -------------------------------------------------------------


def _cases(root: Path) -> Dict[str, Case]:
    return {c.id: c for c in find_cases(root)}


def find(root: Path, case_id: str) -> Case:
    case = _cases(root).get(case_id)
    if case is None:
        raise NotFound(f"no case {case_id!r} under {root}")
    return case


def listing(root: Path) -> List[Dict[str, Any]]:
    """One row per case, in folder order."""
    rows = []
    for case in find_cases(root):
        source = case.data.get("source") or {}
        rows.append(
            {
                "id": case.id,
                "task": case.task,
                "tier": case.tier,
                "folder": str(case.path.relative_to(root)),
                "status": str(case.data.get("status") or ""),
                "key_status": case.status,
                "problems": len(check_case(case).problems),
                # what else a search finds a case by
                "experiment": (source.get("experiment") or {}).get("name") or "",
                "item": (source.get("item") or {}).get("name") or "",
            }
        )
    return rows


# --- one case ------------------------------------------------------------------


def _image_size(path: Path) -> Optional[List[int]]:
    if not path.is_file():
        return None
    if path.suffix.lower() in (".tif", ".tiff"):
        image = visual._read_image(path)
        return [int(image.shape[1]), int(image.shape[0])]
    with Image.open(path) as image:
        return [image.width, image.height]


def _picture(case: Case, rel: Optional[str]) -> Optional[Dict[str, Any]]:
    if not rel:
        return None
    size = _image_size(case.path / rel)
    return {"path": rel, "size": size} if size else None


def _first_image(case: Case) -> Optional[str]:
    for value in (case.data.get("inputs") or {}).values():
        if isinstance(value, str) and value.lower().endswith(IMAGE_SUFFIXES):
            return value
    return None


def _points(entries: Any) -> List[Dict[str, Any]]:
    return [p for p in entries or [] if isinstance(p, dict) and "x_px" in p]


def _pass_truth(case: Case) -> List[Dict[str, Any]]:
    """A simulator case's true thickness and damage after each pass, from
    its reference (for the person keying it; never an input)."""
    path = case.path / "reference" / "passes.yaml"
    try:
        rows = yaml.safe_load(path.read_text()) if path.is_file() else None
    except yaml.YAMLError:
        rows = None
    if not isinstance(rows, list):
        return []
    return [
        {"true_nm": r.get("gap_nm"), "damage": r.get("damage")}
        for r in rows
        if isinstance(r, dict)
    ]


def editor(case: Case) -> Dict[str, Any]:
    """What the task's editor draws: its picture and the key in its own
    terms. ``kind`` is the editor to use; "view" has none yet."""
    key = case.key
    inputs = case.data.get("inputs") or {}
    if case.parts:
        return {"kind": "view", "picture": _picture(case, _first_image(case))}
    if case.task == "grid-selection":
        return {
            "kind": "points",
            "picture": _picture(case, inputs.get("overview") or _first_image(case)),
            "good": _points(key.get("good")),
            # a pick on a good cell counts within this of its mark, on the film
            "tolerance_um": selection_task.tolerance_um(case, key),
            "example": key.get("example"),
            "pixel_size_um": case.data.get("pixel_size_um"),
            # a FIB overview sees the film at a slant: up the image is shorter
            "foreshortening": case.data.get("foreshortening") or 1.0,
            # how the picks are scored: the first max_picks, and at least
            # min_good_fraction of them distinct good cells
            "max_picks": int(case.scoring.get("max_picks", 10)),
            "min_good_fraction": float(case.scoring.get("min_good_fraction", 0.5)),
        }
    if case.task == "site-placement":
        pixel_um = inputs.get("fib_pixel_size_um")
        lamella = placement_task.case_lamella(case)
        return {
            "kind": "target",
            "picture": _picture(case, inputs.get("fib_image") or _first_image(case)),
            "target_px": key.get("target_px"),
            # an answer hits within this of the lamella mark
            "tolerance_um": key.get("tolerance_um") or placement_task.TOLERANCE_UM,
            # other lamellae on the image, whose milling the fiducial must clear
            "neighbours_px": inputs.get("neighbours_px") or [],
            "pixel_size_um": pixel_um,
            "lamella_um": lamella,
        }
    if case.task == "site-coincidence":
        return {
            "kind": "pair",
            # the SEM image whose centre the agent finds on the FIB image
            "sem": _picture(case, inputs.get("sem_image")),
            "picture": _picture(case, inputs.get("fib_image")),
            "target_px": key.get("target_px"),
            "tolerance_um": key.get("tolerance_um") or coincidence_task.TOLERANCE_UM,
            "pixel_size_um": inputs.get("fib_pixel_size_um"),
        }
    if case.task == "milling-polishing":
        truth = _pass_truth(case)
        return {
            "kind": "stop",
            "passes": [
                {
                    "name": p.get("name"),
                    "images": {
                        beam: p[beam]
                        for beam in ("sem", "fib")
                        if p.get(beam) and (case.path / p[beam]).is_file()
                    },
                    "measured_nm": (p.get("measured") or {}).get("median_nm"),
                    **(truth[n] if n < len(truth) else {}),
                }
                for n, p in enumerate(case.data.get("passes") or [])
            ],
            "stop_after": stop_passes(key),
            # passes either side of the stop that still count as right
            "buffer_passes": polishing_task.buffer_passes(key),
            "target_nm": (case.data.get("inputs") or {}).get("target_nm")
            or key.get("target_nm"),
        }
    return {"kind": "view", "picture": _picture(case, _first_image(case))}


def key_edits(case: Case) -> int:
    """Key edits on the review log that haven't been undone."""
    entries = review.read_log(case)
    undone = review._undone(entries)
    return sum(
        1
        for n, e in enumerate(entries)
        if e.get("action") == "edit" and n not in undone
    )


def _runner():
    from fibsem.ai.evals.core import runner

    return runner


def _files(case: Case) -> List[Dict[str, Any]]:
    """The agent's files: each one's name as the agent sees it, its path in
    the case (None for one shared from another case), its size and whether
    the page can show it (image, text)."""
    found = []
    for name, path in _runner().input_files(case).items():
        try:
            size = path.stat().st_size
            rel = path.resolve().relative_to(case.path.resolve()).as_posix()
        except (OSError, ValueError):
            size, rel = None, None
        suffix = path.suffix.lower()
        kind = (
            "image"
            if suffix in IMAGE_SUFFIXES
            else "text"
            if suffix in TEXT_SUFFIXES
            else None
        )
        found.append({"name": name, "path": rel, "bytes": size, "kind": kind})
    return found


def _value(value: Any) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{k} {v}" for k, v in value.items())
    return str(value)


def detail(case: Case) -> Dict[str, Any]:
    last = review.last_settled(case)
    return {
        "id": case.id,
        "task": case.task,
        "tier": case.tier,
        "folder": str(case.path),
        "brief": case_brief(case),
        # the task's brief, or one this case gives itself
        "brief_own": bool(str(case.data.get("brief") or "").strip()),
        "status": str(case.data.get("status") or ""),
        "key_status": case.status,
        "problems": check_case(case).problems,
        "source": case.data.get("source") or {},
        "sample": case.data.get("sample") or "",
        "instrument": case.data.get("instrument") or "",
        "key": case.key,
        "key_text": yaml.safe_dump(case.key, sort_keys=False, width=100),
        "editor": editor(case),
        "edits": key_edits(case),
        # what the agent gets: the files the experiment holds and the values
        # the task text states
        "files": _files(case),
        "values": [[n, _value(v)] for n, v in _runner().input_values(case)],
        "last": {"id": last.get("id"), "action": last.get("action")} if last else None,
    }


# --- files ----------------------------------------------------------------------


def _inside(case: Case, rel: str, suffixes=IMAGE_SUFFIXES) -> Path:
    path = (case.path / rel).resolve()
    if case.path.resolve() not in path.parents:
        raise CaseBookError(f"{rel!r} is not in the case's folder")
    if not path.is_file():
        raise NotFound(f"no file {rel!r} in {case.id}")
    if path.suffix.lower() not in suffixes:
        raise CaseBookError(f"{rel!r} is not a file the page shows")
    return path


def file_text(case: Case, rel: str) -> str:
    """A text file of the case, cut at `LONGEST_TEXT` characters."""
    text = _inside(case, rel, TEXT_SUFFIXES).read_text(errors="replace")
    if len(text) > LONGEST_TEXT:
        text = text[:LONGEST_TEXT] + "\n... (cut)"
    return text


def _png(array: np.ndarray, mode: Optional[str] = None) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(array, mode).save(buffer, format="PNG")
    return buffer.getvalue()


def image_png(case: Case, rel: str) -> bytes:
    """One of the case's images as a PNG at most LARGEST px across; the page
    stretches it over the image's own px. A grey image is stretched to its
    own range; a colour one is sent as drawn."""
    path = _inside(case, rel)
    if path.suffix.lower() not in (".tif", ".tiff"):
        with Image.open(path) as opened:
            if opened.mode not in ("L", "I", "I;16", "F"):
                # a drawn picture (patterns, marks): its colours as they are
                opened = opened.convert("RGB")
                opened.thumbnail((LARGEST, LARGEST))
                buffer = io.BytesIO()
                opened.save(buffer, format="PNG")
                return buffer.getvalue()
            image = np.asarray(opened.convert("L"))
    else:
        image = visual._read_image(path)
    image, _ = visual._shrink(image, LARGEST)
    image = image.astype(np.float32)
    lo, hi = np.percentile(image, (0.5, 99.5))
    scaled = np.clip((image - lo) / max(hi - lo, 1e-9), 0, 1)
    return _png((scaled * 255).astype(np.uint8))


# --- changing a case --------------------------------------------------------------


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


STATUSES = ("draft", "ready")


def set_status(case: Case, status: str, by: str = "") -> Case:
    """Mark the case draft or ready; ready only once its key has no problems.
    The old status goes on the review log so Undo puts it back."""
    if status not in STATUSES:
        raise CaseBookError(f"status {status!r} is not one of {', '.join(STATUSES)}")
    before = str(case.data.get("status") or "")
    if status == before:
        return case
    if status == "ready":
        problems = check_case(case).problems
        if problems:
            raise CaseBookError("not ready: " + "; ".join(problems))
    review._write_status(case, status)
    review._log(
        case,
        {
            "at": _now(),
            "id": "status",
            "kind": "status",
            "action": "status",
            "by": by,
            "status_before": before,
            "status": status,
        },
    )
    return load_case(case.path)


def save_key(case: Case, key: Dict[str, Any], by: str = "") -> Case:
    """Write *key* as the case's key, if its task accepts it; the old key
    goes on the review log so Undo puts it back."""
    if not isinstance(key, dict):
        raise CaseBookError("a key is a mapping")
    try:
        problems = _key_problems(Case(path=case.path, data={**case.data, "key": key}))
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        # a task's checker reads a key of the shape it expects
        raise CaseBookError(f"the key isn't the shape {case.task} reads: {e}") from e
    if problems:
        raise CaseBookError("; ".join(problems))
    if key == case.key:
        return case
    review._write_key(case, key)
    review._log(
        case,
        {
            "at": _now(),
            "id": "key",
            "kind": "edit",
            "action": "edit",
            "by": by,
            "key_before": case.key,
        },
    )
    return load_case(case.path)
