"""Static eval cases from a live run on the simulator, keyed from the
simulator: ``python -m fibsem.ai.evals create <run> --out <cases>``.

A live run's folder holds what the agent saw (its experiment's images) and
what the simulator knows (the grid it drew, and the true gap of every
milling pass). Each decision the run made becomes a case another agent can
be asked again, with the same images:

- grid-selection: the run's grid overview; the key is the grid's square
  labels, each square's centre projected onto the overview
- site-placement: each lamella's last FIB image at the milling angle before
  its first milling pass, as Setup placed it; the key's target is the
  ok centre (from the scene at that image's stage position) nearest the
  image's centre
- milling-polishing: each lamella's polishing passes, with the SEM and FIB
  images taken after each; the key is the stop span from each pass's true gap

No person keys them, so they are made as drafts to look over, not settled.
A real run's cases are made by hand from its record and the review list's
answers; this is only for the simulator.
"""

import json
import logging
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

from fibsem.ai.agent import files as agent_files
from fibsem.ai.evals.core.cases import FORMAT, Case, load_case
from fibsem.ai.evals.sim import live_runs as live
from fibsem.ai.evals.sim import live_sites
from fibsem.ai.evals.sim.grid import TIER
from fibsem.ai.evals.tasks.grid_selection import task_live as live_task
from fibsem.ai.evals.tasks.milling_polishing import make as polishing_make
from fibsem.ai.evals.tasks.site_placement import make as placement_make
from fibsem.ai.evals.tasks.site_placement import task as placement_task
from fibsem.ai.evals.tasks.site_placement.make import _FibMap
from fibsem.geometry.saved_images import stage_projector
from fibsem.image_format import read_metadata_dict
from fibsem.imaging.marks import DRAWN
from fibsem.structures.settings import BeamType, FibsemStagePosition, Point

log = logging.getLogger(__name__)

# A pass drawn this narrow or narrower is polishing; wider is rough milling.
POLISH_FROM = 1.5e-6  # m, planned gap
# in the name of a milling task's alignment reference image
ALIGNMENT = "alignment_reference"
INSTRUMENT = "Demo (simulator), Arctis"
SAMPLE = "simulated rpe cells on a holey film"


# Folders of pictures drawn over saved images (an agent's or a person's
# marks, the app's markers): never a case's input, as they can hold the answer.
MARK_FOLDERS = (DRAWN, "markers")


def copy_tiles(tiles: Path, into: Path) -> None:
    """A tiled overview's own tiles into *into*, without the marks drawn on them."""
    shutil.copytree(
        tiles, into, ignore=shutil.ignore_patterns(*MARK_FOLDERS), dirs_exist_ok=True
    )


class CreateError(ValueError):
    """A run folder that cases can't be made from, in words."""


def _seconds(value: Any) -> Optional[float]:
    """A saved image's time as seconds since the epoch: a number already, or
    an ISO date."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


def _write(folder: Path, case: Dict[str, Any]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "case.yaml").write_text(yaml.safe_dump(case, sort_keys=False, width=100))
    return folder


def origin(experiment: Path) -> Dict[str, Any]:
    """Which experiment a case comes from (its id, name and folder) and the
    agent sessions that worked on it (each one's id and folder, from the
    experiment's record of sessions joining it)."""
    experiment = Path(experiment)
    found: Dict[str, Any] = {"experiment": {"path": str(experiment)}}
    try:
        data = yaml.safe_load((experiment / "experiment.yaml").read_text()) or {}
        found["experiment"].update(id=data.get("_id"), name=data.get("name"))
    except (OSError, yaml.YAMLError):
        log.info("%s: no experiment.yaml to read its id from", experiment)
    sessions: List[Dict[str, Any]] = []
    try:
        lines = (experiment / agent_files.EVENTS).read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("kind") != agent_files.JOINED:
            continue
        payload = event.get("payload") or {}
        session = {"id": payload.get("session_id"), "folder": payload.get("folder")}
        if session["id"] and session not in sessions:
            sessions.append(session)
    found["agent_sessions"] = sessions
    return found


def _common(
    case: Case,
    run: Path,
    seed: Optional[int],
    record: Dict[str, Any],
    item: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    source: Dict[str, Any] = {}
    if record.get("experiment"):
        source.update(origin(Path(record["experiment"])))
    if item:
        source["item"] = {"name": item.get("name"), "id": item.get("id")}
    source["run"] = {"case": case.id, "folder": str(run.resolve())}
    source["simulator"] = {"seed": seed}
    return {
        "tier": TIER,
        "format": FORMAT,
        "sample": SAMPLE,
        "instrument": INSTRUMENT,
        "source": source,
    }


def _item(record: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    return next((i for i in record.get("items") or [] if i.get("name") == name), None)


def _lamella_task_config(record: Dict[str, Any], item: str) -> Dict[str, Any]:
    """The lamella's own task configs from the run's experiment, or the
    shipped protocol's when the experiment doesn't have them."""
    try:
        data = yaml.safe_load(
            (Path(record["experiment"]) / "experiment.yaml").read_text()
        )
        lamella = next(
            p
            for p in data.get("positions") or []
            if item in (p.get("name"), p.get("petname"))
        )
        config = placement_make.lamella_task_config(lamella.get("task_config"))
        if config:
            return config
    except (KeyError, OSError, StopIteration, yaml.YAMLError, AttributeError):
        pass
    log.info("%s: no task config in the experiment; the shipped protocol's", item)
    return placement_make.shipped_task_config()


# --- grid selection ---------------------------------------------------------


def grid_selection(
    case: Case, run: Path, record: Dict[str, Any], out: Path, name: str
) -> Optional[Path]:
    """The run's first overview, with the grid's squares as the key."""

    experiment = Path(record["experiment"])
    names = record.get("overviews") or []
    if not names:
        log.info("%s: no overview, no grid-selection case", run)
        return None
    source = experiment / names[0]
    block, project = stage_projector(str(source))
    at = block["stage_position"]
    at = at if isinstance(at, dict) else at.to_dict()
    w, h, pixel = int(block["width"]), int(block["height"]), float(block["pixel_size"])
    key = case.key
    frame = key["frame"]
    u, v = np.asarray(frame["u"], float), np.asarray(frame["v"], float)

    def px(x: float, y: float) -> Tuple[float, float]:
        point = project(FibsemStagePosition(x=x, y=y, z=at["z"], r=at["r"], t=at["t"]))
        return float(point.x), float(point.y)

    # the key marks good cells only: a cell wholly on the film and clear of
    # the bars, in a square surely good, with no crack by it
    squares = {tuple(q["index"]): q for q in key.get("squares") or []}
    good = []
    for cell in key.get("cells") or []:
        square = squares.get(tuple(cell["square"]))
        if not (square and square["label"] == "good" and square.get("certain", True)):
            continue
        crack = cell.get("crack_um")
        if not (cell["on_film"] and cell["clear"]) or (
            crack is not None and crack <= live_task.CRACK_NEAR_UM
        ):
            continue
        x, y = px(cell["x"], cell["y"])
        if 0 <= x < w and 0 <= y < h:
            good.append(
                {
                    "square": list(cell["square"]),
                    "x_px": round(x, 1),
                    "y_px": round(y, 1),
                }
            )
    # how much shorter the film looks up the image than across (a FIB
    # overview sees it at a slant): the grid's two sides, as the image shows them
    origin = np.asarray(frame["origin"], float)
    sides = [
        math.hypot(*np.subtract(px(*(origin + frame["pitch"] * d)), px(*origin)))
        for d in (u, v)
    ]
    slant = min(sides) / max(sides) if max(sides) else 1.0
    if not good:
        log.info("%s: no good cell on the overview, no grid-selection case", run)
        return None
    folder = out / "grid-selection-static" / name
    (folder / "experiment").mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, folder / "experiment" / "overview.tif")
    tiles = source.with_suffix("")
    if tiles.is_dir():
        # the tiled overview's own tiles, full size, beside the stitched one
        copy_tiles(tiles, folder / "experiment" / "overview")
    seed = (case.data.get("source") or {}).get("simulator", {}).get("seed")
    return _write(
        folder,
        {
            "id": f"{name}-grid-selection-static",
            "task": "grid-selection-static",
            **_common(case, run, seed, record),
            "status": "draft",
            "inputs": {"overview": "experiment/overview.tif"},
            "size_px": [w, h],
            "pixel_size_um": round(pixel * 1e6, 4),
            **({"foreshortening": round(slant, 3)} if slant < 0.98 else {}),
            "key": {"status": "keyed", "keyed_by": "simulator", "good": good},
        },
    )


# --- site placement ---------------------------------------------------------


def _item_images(record: Dict[str, Any], item: str) -> List[Dict[str, Any]]:
    """The run's saved images in *item*'s folder, oldest first, with their
    time in seconds; not a milling task's alignment references, which are
    crops the milling aligns to, not views anyone judges."""
    found = []
    for image in record.get("images") or []:
        path = Path(image["path"])
        if path.parts[0] != item or ALIGNMENT in path.name:
            continue
        found.append({**image, "seconds": _seconds(image.get("time"))})
    return sorted(found, key=lambda i: i["seconds"] or 0.0)


def _setup_image(
    images: List[Dict[str, Any]], first_pass: Optional[float]
) -> Optional[Dict[str, Any]]:
    """The last FIB image at a tilt before the item's first milling pass."""
    found = [
        i
        for i in images
        if i.get("beam") == "ION"
        and abs(float((i.get("stage_position") or {}).get("t") or 0.0)) > 1e-3
        and (first_pass is None or (i["seconds"] or 0.0) < first_pass)
    ]
    return found[-1] if found else None


def _beam_shift(path: Path) -> Tuple[float, float]:
    """The FIB's beam shift when *path* was taken (m); none if unread."""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        metadata = read_metadata_dict(tif) or {}
    shift = ((metadata.get("microscope_state") or {}).get("ion_beam") or {}).get(
        "shift"
    ) or {}
    return float(shift.get("x") or 0.0), float(shift.get("y") or 0.0)


def site_placement(
    case: Case,
    run: Path,
    record: Dict[str, Any],
    out: Path,
    name: str,
    item: str,
    first_pass: Optional[float],
) -> Optional[Path]:
    """*item*'s Setup FIB image and task configs, with the target from the
    scene at the image's stage position."""

    experiment = Path(record["experiment"])
    chosen = _setup_image(_item_images(record, item), first_pass)
    if chosen is None:
        log.info("%s: no Setup FIB image for %s", run, item)
        return None
    source = experiment / chosen["path"]
    import tifffile

    with tifffile.TiffFile(source) as tif:
        shape = tif.pages[0].shape
    resolution = (int(shape[1]), int(shape[0]))
    hfw = float(chosen["hfw"])
    at = chosen["stage_position"]
    config = _lamella_task_config(record, item)
    lamella_um = placement_task.lamella_from_task_config(config)
    microscope = live_sites._session(case.path / case.data["sim_run"]["microscope"])
    try:
        microscope.stage.move_absolute(
            FibsemStagePosition(**{k: float(at[k]) for k in ("x", "y", "z", "r", "t")})
        )
        sx, sy = _beam_shift(source)
        microscope.beams[BeamType.ION].shift.set_value(Point(sx, sy))
        scene = microscope._connection.sample_scene
        fib = _FibMap(microscope, scene, resolution, hfw)
        cell, bars = placement_make._maps(scene, fib)
        ok = placement_make._masks(cell, bars, fib.pixel, lamella_um)
        angle = float(microscope.stage_movement.current_milling_angle())
    finally:
        microscope.disconnect()
    if not ok.any():
        log.info("%s: no ok placement on %s's Setup image", run, item)
        return None
    folder = out / "site-placement-static" / f"{name}-{item}"
    (folder / "experiment").mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, folder / "experiment" / "setup_ib.tif")
    pixel_um = hfw / resolution[0] * 1e6
    placement_make.write_task_config(folder, config)
    placement_make.write_patterns(
        folder, tifffile.imread(source).astype(float), pixel_um, lamella_um
    )
    step = placement_make.STEP
    # the target: the ok centre nearest the image's centre
    rows, cols = np.nonzero(ok)
    ys, xs = rows * step + step / 2, cols * step + step / 2
    nearest = int(
        np.argmin((xs - resolution[0] / 2) ** 2 + (ys - resolution[1] / 2) ** 2)
    )
    seed = (case.data.get("source") or {}).get("simulator", {}).get("seed")
    inputs: Dict[str, Any] = {
        "fib_image": "experiment/setup_ib.tif",
        "fib_patterns": placement_make.PATTERNS,
        "fib_pixel_size_um": round(pixel_um, 4),
        "fib_size_px": list(resolution),
        "milling_angle_deg": round(angle, 1),
        "task_config": placement_make.TASK_CONFIG,
    }
    try:
        data = yaml.safe_load((experiment / "experiment.yaml").read_text()) or {}
    except (OSError, yaml.YAMLError):
        data = {}
    neighbours = placement_make.neighbours_on_image(data, item, source, lamella_um)
    if neighbours:
        inputs["neighbours_px"] = neighbours
    return _write(
        folder,
        {
            "id": f"{name}-{item}-site-placement-static",
            "task": "site-placement-static",
            **_common(case, run, seed, record, _item(record, item)),
            "status": "draft",
            "inputs": inputs,
            "key": {
                "status": "keyed",
                "keyed_by": "simulator",
                "target_px": {"x": float(xs[nearest]), "y": float(ys[nearest])},
            },
        },
    )


# --- polishing --------------------------------------------------------------


def _passes(sim: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The simulator's milling passes that cut a gap, oldest first."""
    return [p for p in sim.get("passes") or [] if p.get("gap") is not None]


def milling_polishing(
    case: Case,
    run: Path,
    record: Dict[str, Any],
    out: Path,
    name: str,
    item: str,
    passes: List[Dict[str, Any]],
) -> Optional[Path]:
    """*item*'s polishing passes, each with the images taken after it, keyed
    from each pass's true gap."""
    polishing = [p for p in passes if (p.get("planned_gap") or 0.0) <= POLISH_FROM]
    if not polishing:
        log.info("%s: no polishing pass for %s", run, item)
        return None
    if any(p.get("time") is None for p in polishing):
        raise CreateError(
            "the simulator's passes carry no time: the run predates timed passes"
        )
    experiment = Path(record["experiment"])
    images = _item_images(record, item)
    folder = out / "milling-polishing-static" / f"{name}-{item}"
    (folder / "experiment").mkdir(parents=True, exist_ok=True)
    entries, records = [], []
    for n, p in enumerate(polishing):
        start = float(p["time"])
        end = float(polishing[n + 1]["time"]) if n + 1 < len(polishing) else math.inf
        after = [i for i in images if i["seconds"] and start < i["seconds"] <= end]
        entry: Dict[str, Any] = {"name": f"P{len(entries) + 1:02d}"}
        for beam, kind in (("ELECTRON", "sem"), ("ION", "fib")):
            shots = [i for i in after if i.get("beam") == beam]
            if shots:
                target = folder / "experiment" / f"{entry['name']}-{kind}.tif"
                shutil.copy2(experiment / shots[-1]["path"], target)
                entry[kind] = f"experiment/{target.name}"
        if "fib" not in entry:
            continue
        entries.append(entry)
        records.append(
            {
                "pass": p["pass"],
                "planned_gap_nm": polishing_make._nm(p.get("planned_gap")),
                "gap_nm": polishing_make._nm(p.get("gap")),
                "gap_mean_nm": polishing_make._nm(p.get("gap_mean")),
                "damage": p.get("damage"),
            }
        )
    if not entries:
        shutil.rmtree(folder)
        log.info("%s: no polishing pass of %s has a FIB image after it", run, item)
        return None
    span, _ = polishing_make.stop_span(records)
    if not span:
        shutil.rmtree(folder)
        log.info("%s: %s was damaged on its first pass", run, item)
        return None
    names = [e["name"] for e in entries]
    target = polishing_make.TARGET
    (folder / "reference").mkdir(exist_ok=True)
    (folder / "reference" / "passes.yaml").write_text(
        yaml.safe_dump(records, sort_keys=False)
    )
    seed = (case.data.get("source") or {}).get("simulator", {}).get("seed")
    return _write(
        folder,
        {
            "id": f"{name}-{item}-milling-polishing-static",
            "task": "milling-polishing-static",
            **_common(case, run, seed, record, _item(record, item)),
            "status": "draft",
            "inputs": {"target_nm": round(target * 1e9)},
            "passes": entries,
            "key": {
                "status": "keyed",
                "keyed_by": "simulator",
                "stop_after": [names[i] for i in span]
                if len(span) > 1
                else names[span[0]],
                "target_nm": round(target * 1e9),
                "damage_started": next(
                    (
                        {"pass": e["name"], "kind": (r["damage"] or {}).get("kind")}
                        for e, r in zip(entries, records)
                        if r.get("damage")
                    ),
                    None,
                ),
                "rules": {
                    "reached_nm": round(polishing_make.REACHED * 1e9),
                    "over_nm": round(polishing_make.OVER * 1e9),
                },
            },
        },
    )


# --- a run ------------------------------------------------------------------


def create(run: Path, out: Path) -> List[Path]:
    """Every case the live run in folder *run* (one repeat, ``.../r1``)
    gives, under *out*; the folders made."""
    run = Path(run)
    result_path = run / "result.json"
    record_path = run / live.RECORD
    if not result_path.is_file() or not record_path.is_file():
        raise CreateError(f"{run} is not a live run's folder (no result or record)")
    result = json.loads(result_path.read_text())
    case = load_case(Path(result["case_path"]))
    if not case.data.get("sim_run"):
        raise CreateError(f"{case.id} is not a live simulator case")
    record = json.loads(record_path.read_text())
    sim = record.get("sim") or {}
    passes = _passes(sim)
    name = f"{case.id.removesuffix('-' + case.task)}-{run.name}"
    made = [grid_selection(case, run, record, out, name)]
    first_pass = float(passes[0]["time"]) if passes and passes[0].get("time") else None
    for item in record.get("items") or []:
        made.append(
            site_placement(case, run, record, out, name, item["name"], first_pass)
        )
    # the simulator's gaps are only true for the one lamella milled
    if passes:
        item = _milled_item(record, passes)
        made.append(milling_polishing(case, run, record, out, name, item, passes))
    return [m for m in made if m is not None]


def _milled_item(record: Dict[str, Any], passes: List[Dict[str, Any]]) -> str:
    """The item whose images were taken while it was being milled: the one
    with the most images after the first pass."""
    first = float(passes[0]["time"])
    counts: Dict[str, int] = {}
    for image in record.get("images") or []:
        seconds = _seconds(image.get("time"))
        if seconds and seconds > first:
            top = Path(image["path"]).parts[0]
            counts[top] = counts.get(top, 0) + 1
    names = {i["name"] for i in record.get("items") or []}
    ranked = sorted(
        ((n, c) for n, c in counts.items() if n in names), key=lambda nc: -nc[1]
    )
    if not ranked:
        raise CreateError("no item has images taken after the first milling pass")
    return ranked[0][0]
