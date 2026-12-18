"""The cases page's side of ``serve``: every case under the cases folder, each
with what its editor needs, and its key edited and saved.

Key edits go on the case's review log beside the settles, with the key as it
was, so Undo covers both.
"""

import functools
import io
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

from fibsem.ai.evals.core import folders, review, runner, scan, visual
from fibsem.ai.evals.core.cases import (
    Case,
    _key_problems,
    case_brief,
    check_case,
    find_cases,
    load_case,
    stop_passes,
)
from fibsem.ai.evals.core.folders import Roots, paths
from fibsem.ai.evals.tasks.grid_selection import task as selection_task
from fibsem.ai.evals.tasks.milling_polishing import task as polishing_task
from fibsem.ai.evals.tasks.site_coincidence import task as coincidence_task
from fibsem.ai.evals.tasks.site_placement import task as placement_task
from fibsem.geometry.saved_images import image_pixel_size, image_shape

LARGEST = 2000  # px, the longest side of an image sent to the page
IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
TEXT_SUFFIXES = (".yaml", ".yml", ".json", ".txt", ".md", ".csv")
LONGEST_TEXT = 200_000  # characters of a text file sent to the page


class CaseBookError(ValueError):
    """A request the cases page can't do, in words."""


class NotFound(CaseBookError):
    pass


# --- finding cases -------------------------------------------------------------


def find(roots: Roots, ref: str) -> Case:
    """The case *ref* names: its id, or ``id@tag`` for the one in the cases
    folder with that tag (two folders can hold the same id). A bare id is the
    first folder's."""
    case_id, _, want = ref.rpartition("@") if "@" in ref else (ref, "", "")
    for root in paths(roots):
        if want and folders.tag(root) != want:
            continue
        for case in find_cases(root):
            if case.id == case_id:
                return case
    where = ", ".join(str(r) for r in paths(roots)) or "no cases folder"
    raise NotFound(f"no case {ref!r} in {where}")


def listing(roots: Roots) -> List[Dict[str, Any]]:
    """One row per case, folder by folder; a case whose id is also in another
    folder is addressed by ``id@tag`` (its *ref*)."""
    found = [(root, case) for root in paths(roots) for case in find_cases(root)]
    seen: Dict[str, int] = {}
    for _, case in found:
        seen[case.id] = seen.get(case.id, 0) + 1
    rows = []
    for root, case in found:
        source = case.data.get("source") or {}
        rows.append(
            {
                "id": case.id,
                "ref": case.id
                if seen[case.id] == 1
                else f"{case.id}@{folders.tag(root)}",
                "root": str(root),
                "task": case.task,
                "tier": case.tier,
                "folder": case.path.relative_to(root).as_posix(),
                "status": str(case.data.get("status") or ""),
                "key_status": case.status,
                "problems": len(check_case(case).problems),
                # what else a search finds a case by
                "experiment": (source.get("experiment") or {}).get("name") or "",
                "item": (source.get("item") or {}).get("name") or "",
                "instrument": case.data.get("instrument")
                or (source.get("experiment") or {}).get("instrument")
                or "",
                "sample": case.data.get("sample")
                or (source.get("experiment") or {}).get("sample")
                or "",
            }
        )
    return rows


# --- one case ------------------------------------------------------------------


def _image_size(path: Path) -> Optional[List[int]]:
    if not path.is_file():
        return None
    if path.suffix.lower() in (".tif", ".tiff"):
        return visual.image_size(path)
    with Image.open(path) as image:
        return [image.width, image.height]


def _picture(case: Case, rel: Optional[str]) -> Optional[Dict[str, Any]]:
    if not rel:
        return None
    size = _image_size(case.path / rel)
    return {"path": rel, "size": size} if size else None


def _image_scale(path: Path) -> Optional[Dict[str, Any]]:
    """An image's own size in px and one px's size in metres [x, y], from
    its metadata (a beam image or a fluorescence stack); None when it has no
    pixel size."""
    if path.suffix.lower() not in (".tif", ".tiff") or not path.is_file():
        return None
    return _scale_of(scan.stamp(path))


@functools.lru_cache(maxsize=4096)
def _scale_of(stamp: Tuple[str, int, int]) -> Optional[Dict[str, Any]]:
    """`_image_scale` of the file *stamp* names, kept while it is unchanged."""
    path = stamp[0]
    try:
        pixel = image_pixel_size(path)
        height, width = image_shape(path)
    except Exception:  # noqa: BLE001 - an image without readable metadata
        return None
    if not pixel:
        return None
    return {"size": [width, height], "pixel_m": [pixel, pixel]}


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
    if case.task == "grid-selection-static":
        return {
            "kind": "points",
            "picture": _picture(case, inputs.get("overview") or _first_image(case)),
            "good": _points(key.get("good")),
            # cells worth milling if there were time: collected, not scored
            "second_tier": _points(key.get("second_tier")),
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
    if case.task == "site-placement-static":
        pixel_um = inputs.get("fib_pixel_size_um")
        lamella = placement_task.case_lamella(case)
        return {
            "kind": "target",
            "picture": _picture(case, inputs.get("fib_image") or _first_image(case)),
            "target_px": key.get("target_px"),
            # no lamella should be milled here: nothing to place
            "reject": placement_task.rejects(key),
            # where the person put the fiducial, when not the protocol's place
            "fiducial_px": key.get("fiducial_px"),
            # an answer hits within this of the lamella mark
            "tolerance_um": key.get("tolerance_um") or placement_task.TOLERANCE_UM,
            # other lamellae on the image, whose milling the fiducial must clear
            "neighbours_px": inputs.get("neighbours_px") or [],
            "pixel_size_um": pixel_um,
            "lamella_um": lamella,
        }
    if case.task == "site-coincidence-static":
        return {
            "kind": "pair",
            # the SEM image whose centre the agent finds on the FIB image
            "sem": _picture(case, inputs.get("sem_image")),
            "picture": _picture(case, inputs.get("fib_image")),
            "target_px": key.get("target_px"),
            "tolerance_um": key.get("tolerance_um") or coincidence_task.TOLERANCE_UM,
            # x or y when the key scores that axis only, else both
            "axis": key.get("axis"),
            "pixel_size_um": inputs.get("fib_pixel_size_um"),
        }
    if case.task == "milling-polishing-static":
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
                    # each image's px size, for the ruler and scale bar
                    "scale": {
                        beam: scale
                        for beam in ("sem", "fib")
                        if p.get(beam) and (scale := _image_scale(case.path / p[beam]))
                    },
                    "measured_nm": (p.get("measured") or {}).get("median_nm"),
                    **(truth[n] if n < len(truth) else {}),
                }
                for n, p in enumerate(case.data.get("passes") or [])
            ],
            "stop_after": stop_passes(key),
            # the key says the stop lies past the saved passes
            "no_stop": polishing_task.no_stop(key),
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


def _files(case: Case) -> List[Dict[str, Any]]:
    """The agent's files: each one's name as the agent sees it, its path in
    the case (None for one shared from another case), its size and whether
    the page can show it (image, text)."""
    found = []
    for name, path in runner.input_files(case).items():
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
        "values": [[n, _value(v)] for n, v in runner.input_values(case)],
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
    Image.fromarray(array, mode).save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def image_png(case: Case, rel: str, most: int = LARGEST) -> bytes:
    """One of the case's images as a PNG at most *most* px across (at most
    LARGEST); the page
    stretches it over the image's own px. A grey image is filtered as the
    app's image views show it and stretched to its own range; a colour one is
    sent as drawn."""
    path = _inside(case, rel)
    most = max(64, min(int(most), LARGEST))
    return scan.picture(
        ("case image", scan.stamp(path), most), lambda: _image_png(path, most)
    )


def _image_png(path: Path, most: int) -> bytes:
    if path.suffix.lower() not in (".tif", ".tiff"):
        with Image.open(path) as opened:
            if opened.mode not in ("L", "I", "I;16", "F"):
                # a drawn picture (patterns, marks): its colours as they are
                opened = opened.convert("RGB")
                opened.thumbnail((most, most))
                buffer = io.BytesIO()
                opened.save(buffer, format="PNG", compress_level=1)
                return buffer.getvalue()
            image = np.asarray(opened.convert("L"))
    else:
        image = visual._read_image(path)
    image, _ = visual._shrink(visual.displayed(image), most)
    image = image.astype(np.float32)
    lo, hi = np.percentile(image, (0.5, 99.5))
    scaled = np.clip((image - lo) / max(hi - lo, 1e-9), 0, 1)
    return _png((scaled * 255).astype(np.uint8))


# --- changing a case --------------------------------------------------------------


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


STATUSES = ("draft", "ready")


def _todo_done(case: Case) -> Optional[Dict[str, Any]]:
    """*case*'s key without its to-do status, or None when it isn't to do."""
    if not str(case.key.get("status", "")).lower().startswith("todo"):
        return None
    return {k: v for k, v in case.key.items() if k != "status"}


def set_status(case: Case, status: str, by: str = "") -> Case:
    """Mark the case draft or ready; ready only once it has a key with no
    problems. Marking ready confirms a key still marked to do, as saving it
    would. The old status (and key) go on the review log so Undo puts them
    back."""
    if status not in STATUSES:
        raise CaseBookError(f"status {status!r} is not one of {', '.join(STATUSES)}")
    before = str(case.data.get("status") or "")
    if status == before:
        return case
    keyed = _todo_done(case) if status == "ready" else None
    if status == "ready":
        judged = case if keyed is None else Case(case.path, {**case.data, "key": keyed})
        problems = check_case(judged).problems
        if judged.status == "parked":
            problems.insert(0, "it is parked")
        elif judged.status == "unkeyed":
            problems.insert(0, "it has no key yet")
        if problems:
            raise CaseBookError("not ready: " + "; ".join(problems))
    if keyed is not None:
        review._write_key(case, keyed)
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
            **({"key_before": case.key} if keyed is not None else {}),
        },
    )
    return load_case(case.path)


def park(case: Case, reason: str, by: str = "") -> Case:
    """Set the case aside: its key's status says parked and why, so runs
    leave it out; a ready case goes back to draft. The old key and status go
    on the review log."""
    reason = " ".join(str(reason or "").split())
    if not reason:
        raise CaseBookError("say why the case is parked")
    return _set_aside(case, {**case.key, "status": f"parked: {reason}"}, "park", by)


def unpark(case: Case, by: str = "") -> Case:
    """Take the case back from parked: its key as it was, without the status."""
    if case.status != "parked":
        raise CaseBookError("the case isn't parked")
    key = {k: v for k, v in case.key.items() if k != "status"}
    return _set_aside(case, key, "unpark", by)


def _set_aside(case: Case, key: Dict[str, Any], action: str, by: str) -> Case:
    before = str(case.data.get("status") or "")
    review._write_key(case, key)
    if action == "park" and before == "ready":
        review._write_status(case, "draft")
    review._log(
        case,
        {
            "at": _now(),
            "id": "key",
            "kind": action,
            "action": action,
            "by": by,
            "key_before": case.key,
            "status_before": before,
        },
    )
    return load_case(case.path)


def save_key(case: Case, key: Dict[str, Any], by: str = "") -> Case:
    """Write *key* as the case's key, if its task accepts it; the old key
    goes on the review log so Undo puts it back. A key still marked to do
    (a draft made with no answer to key it from) is keyed by the save."""
    if not isinstance(key, dict):
        raise CaseBookError("a key is a mapping")
    if str(key.get("status", "")).lower().startswith("todo"):
        # a person saving the key is what the to-do waited for
        key = {k: v for k, v in key.items() if k != "status"}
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
