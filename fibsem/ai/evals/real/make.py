"""One static case per decision of a copied run, written as a draft: keyed from
a clean review Accept or the operator's own decision at the microscope, else
left to do with the agent's own decision prefilled for a person to confirm."""

from __future__ import annotations

import copy
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from fibsem.ai.evals.core.cases import FORMAT
from fibsem.ai.evals.real import inputs
from fibsem.ai.evals.real.record import (
    SETUP,
    FromRunError,
    RunRecord,
    clean_accept,
    dropped,
    event_time,
    seconds,
)
from fibsem.ai.evals.sim.create import copy_tiles
from fibsem.ai.evals.tasks.site_coincidence import task as ct
from fibsem.ai.evals.tasks.site_placement import make as pm
from fibsem.ai.evals.tasks.site_placement import task as pt
from fibsem.geometry.projection import BeamStageProjection, surface_foreshortening
from fibsem.geometry.saved_images import stage_projector
from fibsem.structures.image import FibsemImage

TASKS = (
    "site-placement-static",
    "site-coincidence-static",
    "milling-polishing-static",
    "grid-selection-static",
)
KEEP_TYPES = ("MILL_ROUGH", "MILL_FIDUCIAL")
DEFAULT_TARGET_NM = 200  # a protocol keeps no polishing target
FACE_ON = 0.98  # foreshortening above this is left out: the film is seen face on


@dataclass
class Made:
    folder: Path
    notes: List[str] = field(default_factory=list)


def case_date(run: RunRecord) -> str:
    """The run's date for case names: from its name, its folders or when it was made."""
    for text in (
        run.data.get("name"),
        run.path.name,
        run.path.parent.name,
        run.data.get("created_at"),
    ):
        m = re.search(r"(\d{4}-\d{2}-\d{2})", str(text or ""))
        if m:
            return m.group(1)
    return "run"


def _new(out: Path, task: str, name: str) -> Path:
    folder = out / task / name
    if folder.exists():
        raise FromRunError(f"{folder} exists: remove it first to make it again")
    (folder / "experiment").mkdir(parents=True)
    return folder


def _write(folder: Path, case: Dict[str, Any]) -> Path:
    head = {"id": case.pop("id"), "task": case.pop("task"), "tier": "real"}
    case = {**head, "format": FORMAT, "status": "draft", **case}
    (folder / "case.yaml").write_text(yaml.safe_dump(case, sort_keys=False, width=100))
    return folder


def _scale(image: Path) -> Dict[str, Any]:
    """The saved image's size and pixel size; refused when it records none."""
    block, _ = stage_projector(str(image))
    if not block.get("pixel_size"):
        raise FromRunError(f"{image.name} records no pixel size")
    return block


def _lamella(run: RunRecord, item: str) -> None:
    if item not in run.lamellae:
        raise FromRunError(
            f"no lamella {item!r}; there are: {', '.join(run.lamellae) or 'none'}"
        )


def task_config_at(run: RunRecord, item: str, t: float) -> Dict[str, Any]:
    """The protocol's Rough Milling and Mill Fiducial with each stage's pattern
    sizes from *item*'s config at *t* and the protocol's pattern points: the
    lamella's final points would give its placement away. An older protocol
    calls them ``tasks``; with none saved, the lamella's own configs stand in."""
    tasks = (
        run.protocol.get("task_config")
        or run.protocol.get("tasks")
        or run.lamellae[item].get("task_config")
        or {}
    )
    config = {}
    for name, task in tasks.items():
        if not isinstance(task, dict) or task.get("task_type") not in KEEP_TYPES:
            continue
        out = {
            "task_type": task["task_type"],
            "task_name": task.get("task_name", name),
            "milling": copy.deepcopy(task.get("milling") or {}),
        }
        own = run.config_at(item, name, t)
        for mname, milling in out["milling"].items():
            theirs = ((own.get("milling") or {}).get(mname) or {}).get("stages") or []
            for stage, lam in zip(milling.get("stages") or [], theirs):
                if stage.get("name") != lam.get("name") or not lam.get("pattern"):
                    continue
                point = (stage.get("pattern") or {}).get("point")
                stage["pattern"] = copy.deepcopy(lam["pattern"])
                stage["pattern"]["point"] = point
        config[name] = pm._plain(out)
    return config


def _placement_key(review, poi, target) -> Dict[str, Any]:
    """The placement's key from its review answer, else the operator's decision,
    else the agent's decision prefilled in a to-do key."""
    actor = str((poi or {}).get("payload", {}).get("actor") or "")
    answer = (review or {}).get("answer") or {}
    if review and dropped(review):
        if clean_accept(review):
            return {
                "status": "keyed",
                "reject": True,
                "keyed_by": f"review {review['id']} accepted the agent's drop",
            }
        return {
            "status": f"todo: the agent dropped it at Setup; review {review['id']} answered "
            f"{answer.get('choice')} ('{answer.get('note')}'): reject or mark a placement"
        }
    if target is None:
        return {"status": "todo: mark the lamella's centre on setup_ib.tif"}
    if clean_accept(review):
        return {
            "status": "keyed",
            "keyed_by": f"review {review['id']} (Accept): the agent's placement",
            "target_px": target,
        }
    if review:
        return {
            "status": f"todo: review {review['id']} answered {answer.get('choice')} "
            f"('{answer.get('note')}'): mark where it should go, or Reject the site"
        }
    if actor.startswith("operator"):
        return {"status": "keyed", "keyed_by": f"{actor} at Setup", "target_px": target}
    return {
        "status": f"todo: the agent's placement ({actor or 'unknown'}), no review answer: "
        "confirm it, drag it, or Reject the site",
        "target_px": target,
    }


def _decided_target(run: RunRecord, item: str, image: Path, poi, block):
    """Setup's decided POI as px on *image* (None when *image* isn't the one
    it was picked on), the decision for the case's source, whether *image*
    is a fallback, and notes."""
    w, h, pixel = int(block["width"]), int(block["height"]), float(block["pixel_size"])
    target, decision, notes = None, None, []
    decided_on = (poi or {}).get("payload", {}).get("image")
    # the POI is in metres from the centre of the image it was picked on:
    # on any other image it would land in the wrong place
    fallback = bool(poi) and (not decided_on or run.local(item, decided_on) != image)
    if fallback:
        notes.append(
            f"the decided image ({decided_on or 'not recorded'}) is not in the run: "
            f"used {image.name}, where the decided POI can't be placed; mark it by hand"
        )
    if poi:
        at = poi["payload"]["decided"]["poi"]
        if not fallback:
            target = {
                "x": round(w / 2 + float(at["x"]) / pixel, 1),
                "y": round(h / 2 - float(at["y"]) / pixel, 1),
            }
        decision = {
            "task": SETUP,
            "actor": poi["payload"].get("actor"),
            "at": poi.get("t"),
            "outcome": poi["payload"].get("outcome"),
            "poi_m": at,
        }
    return target, decision, fallback, notes


def make_placement(
    run: RunRecord, item: str, out: Path, reject_site: bool = False
) -> Made:
    """*reject_site*: the review's Reject means the site shouldn't be milled at all."""
    import tifffile

    _lamella(run, item)
    image, poi = inputs.placement_inputs(run, item)
    if image is None:
        raise FromRunError(f"{item}: no Setup FIB image")
    ends = [
        seconds(h.get("end_timestamp") or h.get("end_time"))
        for h in run.task_runs(item, SETUP)
    ]
    t = event_time(poi) if poi else (max([0.0, *ends]) or float("inf"))
    review = run.review_for("site-placement-static", item)
    block = _scale(image)
    w, h, pixel = int(block["width"]), int(block["height"]), float(block["pixel_size"])
    target, decision, fallback, notes = _decided_target(run, item, image, poi, block)
    key = _placement_key(review, poi, target)
    if fallback and key.get("status", "").startswith("todo: mark the lamella"):
        key["status"] += " (the decided image is missing: not drafted from the POI)"
    if reject_site and review and not dropped(review):
        answer = review["answer"]
        if answer.get("choice") == "Reject":
            key = {
                "status": "keyed",
                "reject": True,
                "keyed_by": f"review {review['id']} Reject: '{answer.get('note')}'",
            }
        else:
            notes.append(
                f"--reject-site ignored: review {review['id']} answered "
                f"{answer.get('choice')}, not Reject"
            )
    if key.get("target_px"):
        off_um = (
            ((target["x"] - w / 2) ** 2 + (target["y"] - h / 2) ** 2) ** 0.5
            * pixel
            * 1e6
        )
        if off_um <= pt.TOLERANCE_UM:
            notes.append(
                f"the key is {off_um:.1f} um from the image centre (tolerance "
                f"{pt.TOLERANCE_UM} um): the image was centred on it, so the centre passes"
            )

    config = task_config_at(run, item, t)
    lamella_um = pt.lamella_from_task_config(config)
    neighbours = [
        n
        for n in pm.neighbours_on_image(run.data, item, image, lamella_um)
        if run.first_seen(run.lamellae[n["name"]].get("id")) <= t
    ]
    folder = _new(out, "site-placement-static", f"{case_date(run)}-{item}")
    shutil.copy2(image, folder / pt.IMAGE)
    pm.write_task_config(folder, config)
    pm.write_patterns(
        folder, tifffile.imread(image).astype(float), pixel * 1e6, lamella_um
    )
    case_inputs = {
        "fib_image": pt.IMAGE,
        "fib_patterns": pt.PATTERNS,
        "fib_pixel_size_um": round(pixel * 1e6, 4),
        "fib_size_px": [w, h],
        "milling_angle_deg": round(
            float(run.lamellae[item].get("milling_angle") or 0), 1
        ),
        "task_config": pt.TASK_CONFIG,
    }
    if neighbours:
        case_inputs["neighbours_px"] = neighbours
    _write(
        folder,
        {
            "id": f"{case_date(run)}-{item}-site-placement-static",
            "task": "site-placement-static",
            "source": run.source(item, review, decision),
            "inputs": case_inputs,
            "key": key,
        },
    )
    return Made(folder, notes)


def make_coincidence(run: RunRecord, item: str, out: Path) -> Made:
    """Setup's post-tilt pair, before coincidence was corrected; the key to mark."""

    _lamella(run, item)
    pair = inputs.coincidence_pair(run, item)
    if not pair:
        raise FromRunError(f"{item}: no Setup post-tilt pair")
    sem, fib = pair
    a, b = FibsemImage.load(str(sem)).metadata, FibsemImage.load(str(fib)).metadata
    pa, pb = a.microscope_state.stage_position, b.microscope_state.stage_position
    if any(abs(getattr(pa, k) - getattr(pb, k)) > 1e-8 for k in "xyzrt"):
        raise FromRunError(f"{item}: the pair wasn't taken from one stage position")
    folder = _new(out, "site-coincidence-static", f"{case_date(run)}-{item}")
    shutil.copy2(sem, folder / ct.SEM_IMAGE)
    shutil.copy2(fib, folder / ct.FIB_IMAGE)
    decision = {
        "note": "Setup's post-tilt pair, before coincidence was corrected",
        "folder": str(sem.parent.relative_to(run.path)),
    }
    _write(
        folder,
        {
            "id": f"{case_date(run)}-{item}-site-coincidence-static",
            "task": "site-coincidence-static",
            "source": run.source(item, decision=decision),
            "inputs": {
                "sem_image": ct.SEM_IMAGE,
                "fib_image": ct.FIB_IMAGE,
                "sem_pixel_size_um": round(a.pixel_size.x * 1e6, 4),
                "fib_pixel_size_um": round(b.pixel_size.x * 1e6, 4),
                "milling_angle_deg": round(
                    float(run.lamellae[item].get("milling_angle") or 0), 1
                ),
            },
            "key": {"status": "todo: mark the SEM centre's feature on fib.tif"},
        },
    )
    return Made(folder)


def _polishing_key(review, last: str) -> Dict[str, Any]:
    answer = (review or {}).get("answer") or {}
    note = str(answer.get("note") or "").strip()
    if clean_accept(review):
        return {
            "status": "keyed",
            "keyed_by": f"review {review['id']} (Accept): the agent's stop",
            "stop_after": last,
        }
    if not review:
        return {
            "status": f"todo: the agent stopped after {last}, no review answer: Stop now to "
            "confirm it, Stop before or Stop here for an earlier pass, or Run another "
            "if it stopped too soon",
            "stop_after": last,
        }
    if answer.get("choice") == "Reject":
        return {
            "status": f"todo: review {review['id']} Reject ('{note}'): Stop before or Stop "
            "here for the pass it should have stopped after, or Run another (no_stop) if "
            "it stopped too soon"
        }
    return {
        "status": f"todo: say where it should have stopped (Stop now, Stop before, Stop "
        f"here or Run another); review {review['id']} accepted the stop with '{note}'"
    }


def make_polishing(
    run: RunRecord, item: str, out: Path, target_nm: Optional[int] = None
) -> Made:
    """Each pass's images in order (and its measured thickness), the target, and the stop."""
    _lamella(run, item)
    found = inputs.polishing_passes(run, item)
    if not found:
        raise FromRunError(f"{item}: no polishing passes")
    notes = [] if target_nm else [f"no target given: used {DEFAULT_TARGET_NM} nm"]
    target_nm = target_nm or DEFAULT_TARGET_NM
    review = run.review_for("milling-polishing-static", item)
    folder = _new(out, "milling-polishing-static", f"{case_date(run)}-{item}")
    passes, origins = [], []
    for p in found:
        name = f"P{p['n']:02d}"
        entry: Dict[str, Any] = {"name": name}
        for kind in ("sem", "fib"):
            if kind in p:
                shutil.copy2(p[kind], folder / "experiment" / f"{name}-{kind}.tif")
                entry[kind] = f"experiment/{name}-{kind}.tif"
        if "measured" in p:
            entry["measured"] = p["measured"]
        passes.append(entry)
        origins.append(
            {
                name: {
                    k: str(p[k].relative_to(run.path)) for k in ("sem", "fib") if k in p
                }
            }
        )
    key = {**_polishing_key(review, passes[-1]["name"]), "target_nm": target_nm}
    source = {**run.source(item, review), "passes": origins}
    _write(
        folder,
        {
            "id": f"{case_date(run)}-{item}-milling-polishing-static",
            "task": "milling-polishing-static",
            "source": source,
            "inputs": {"target_nm": target_nm},
            "passes": passes,
            "key": key,
        },
    )
    return Made(folder, notes)


def foreshortening(path: Path) -> Optional[float]:
    """How much shorter the film looks up the image than across (1 face on),
    from the saved image's own geometry; None when it has none."""

    image = FibsemImage.load(str(path))
    projection = BeamStageProjection.from_image(image)
    position = (
        image.metadata.microscope_state.stage_position
        if image.metadata.microscope_state
        else None
    )
    if projection is None or position is None:
        return None
    return float(surface_foreshortening(projection, position))


def make_grid(
    run: RunRecord,
    grid: str,
    out: Path,
    name: Optional[str] = None,
    overview: Optional[Path] = None,
) -> Made:
    """*grid*'s first overview with its tiles, or *overview* (relative to the run)
    in its place; the good cells for a person to mark."""

    if overview is not None:
        image = run.path / overview
        if not image.is_file():
            raise FromRunError(f"no image {image}")
    else:
        found = inputs.grid_overviews(run)
        if grid not in found:
            raise FromRunError(
                f"no overview for grid {grid!r}; there are: {', '.join(found) or 'none'}"
            )
        image = found[grid]
    block = _scale(image)
    name = name or grid
    folder = _new(out, "grid-selection-static", f"{case_date(run)}-{name}")
    shutil.copy2(image, folder / "experiment" / "overview.tif")
    if image.with_suffix("").is_dir():
        copy_tiles(image.with_suffix(""), folder / "experiment" / "overview")
    case: Dict[str, Any] = {
        "id": f"{case_date(run)}-{name}-grid-selection-static",
        "task": "grid-selection-static",
        "source": run.source(decision={"overview": str(image.relative_to(run.path))}),
        "inputs": {"overview": "experiment/overview.tif"},
        "size_px": [int(block["width"]), int(block["height"])],
        "pixel_size_um": round(float(block["pixel_size"]) * 1e6, 4),
    }
    notes = []
    if block.get("beam_type") != "ELECTRON":
        slant = foreshortening(image)
        if slant is None:
            notes.append("a FIB overview with no geometry: set foreshortening by hand")
        elif slant < FACE_ON:
            case["foreshortening"] = round(slant, 3)
            notes.append(
                f"a FIB overview: foreshortening {slant:.3f}, from its geometry"
            )
    _write(folder, {**case, "key": {"good": []}})
    return Made(folder, notes)


def describe(run: RunRecord) -> List[str]:
    """What the run holds for cases: its sessions, grids and each lamella's decisions."""
    lines = [f"{run.data.get('name')}  ({len(run.lamellae)} lamellae)"]
    for s in run.sessions:
        lines.append(
            f"  session {s['id'][:8]}: {s.get('copy') or 'not found (no review answers)'}"
        )
    answered = sum(1 for r in run.reviews.values() if r["answer"])
    lines.append(f"  review items: {len(run.reviews)}, answered {answered}")
    for grid, path in inputs.grid_overviews(run).items():
        lines.append(f"  grid {grid}: {path.relative_to(run.path)}")
    lines.append(f"  {'lamella':22s} {'placement':34s} {'coincidence':12s} polishing")
    for item in run.lamellae:
        lines.append(
            f"  {item:22s} {_placement_row(run, item):34s} "
            f"{'pair' if inputs.coincidence_pair(run, item) else '-':12s} {_polishing_row(run, item)}"
        )
    return lines


def _answer_text(review) -> str:
    note = review["answer"].get("note")
    return f"review {review['id']} {review['answer'].get('choice')}" + (
        f" '{note}'" if note else ""
    )


def _placement_row(run: RunRecord, item: str) -> str:
    image, poi = inputs.placement_inputs(run, item)
    if image is None:
        return "-"
    review = run.review_for("site-placement-static", item)
    if review:
        return f"dropped ({review['id']})" if dropped(review) else _answer_text(review)
    if poi and str(poi["payload"].get("actor", "")).startswith("operator"):
        return "operator decided"
    return "todo"


def _polishing_row(run: RunRecord, item: str) -> str:
    passes = inputs.polishing_passes(run, item)
    if not passes:
        return "-"
    review = run.review_for("milling-polishing-static", item)
    kinds = (
        "+".join(k for k in ("sem", "fib") if all(k in p for p in passes)) or "mixed"
    )
    return f"{len(passes)} passes ({kinds}), " + (
        _answer_text(review) if review else "todo"
    )
