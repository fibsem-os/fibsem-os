"""Where each task's inputs are in a copied run: only what the agent had before
the decision."""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fibsem.ai.evals.real.record import POLISHING, SETUP, RunRecord, event_time
from fibsem.ai.evals.sim.create import MARK_FOLDERS

POI_KINDS = ("point_of_interest", "site_placement")
# A polishing check image: pass N, after it, SEM or FIB at a field of view (um).
CHECK = re.compile(
    r"(?:^|[_-])(?:p|pass)(\d+)[_-]?(?:after[_-])?(sem|fib)(\d+)(?:[_-]li\d+)?_(eb|ib)\.tif$"
)


def setup_folders(run: RunRecord, item: str) -> List[Path]:
    return sorted((run.path / item / SETUP).glob("2*/"))


def placement_inputs(
    run: RunRecord, item: str
) -> Tuple[Optional[Path], Optional[Dict]]:
    """*item*'s Setup decision (the last decided proposal with a POI) and the
    FIB image it was made on; else Setup's last position image and no decision."""
    hits = [
        d
        for d in (run.decided(item, SETUP, k) for k in POI_KINDS)
        if d and (d["payload"].get("decided") or {}).get("poi")
    ]
    poi = max(hits, key=event_time) if hits else None
    if poi and poi["payload"].get("image"):
        image = run.local(item, poi["payload"]["image"])
        if image.is_file():
            return image, poi
    for folder in reversed(setup_folders(run, item)):
        image = folder / f"ref_{SETUP}_position_ib.tif"
        if image.is_file():
            return image, poi
    return None, poi


def coincidence_pair(run: RunRecord, item: str) -> Optional[Tuple[Path, Path]]:
    """Setup's SEM and FIB pair just after tilting, before coincidence was corrected."""
    for folder in reversed(setup_folders(run, item)):
        sem = folder / f"ref_{SETUP}_post_tilt_eb.tif"
        fib = folder / f"ref_{SETUP}_post_tilt_ib.tif"
        if sem.is_file() and fib.is_file():
            return sem, fib
    return None


def polishing_passes(run: RunRecord, item: str) -> List[Dict[str, Any]]:
    """Each pass's SEM and FIB check image (the field of view most passes have)
    with the thickness measured on the FIB one; else Polishing's own FIB images."""
    found: Dict[int, Dict[str, Dict[str, Path]]] = collections.defaultdict(
        lambda: collections.defaultdict(dict)
    )
    folder = run.path / item
    for path in sorted(folder.rglob("*.tif")):
        rel = str(path.relative_to(folder)).replace("\\", "/").lower()
        if "check" not in rel or "before" in path.name.lower():
            continue
        if "/thickness/" in f"/{rel}" or "/drawn/" in f"/{rel}":
            continue
        m = CHECK.search(path.name.lower())
        if m and int(m.group(1)) >= 1:
            fov = m.group(3) + ("li" if "_li" in path.name.lower() else "")
            found[int(m.group(1))][m.group(2)].setdefault(fov, path)
    if not found:
        return _polishing_task_passes(run, item)
    best = {
        kind: [
            f
            for f, _ in collections.Counter(
                f for n in found for f in found[n][kind]
            ).most_common()
        ]
        for kind in ("sem", "fib")
    }
    passes = []
    for n in sorted(found):
        entry: Dict[str, Any] = {"n": n}
        for kind in ("sem", "fib"):
            fov = next((f for f in best[kind] if f in found[n][kind]), None)
            if fov:
                entry[kind] = found[n][kind][fov]
        if "fib" in entry:
            entry.update(_measured(entry["fib"]))
            passes.append(entry)
    return passes


def _measured(fib: Path) -> Dict[str, Any]:
    data = fib.parent / "thickness" / fib.stem / "data.json"
    if not data.is_file():
        return {}
    nm = json.loads(data.read_text())["thickness_nm"]
    return {
        "measured": {
            "median_nm": round(nm["median"]),
            "min_nm": round(nm["min"]),
            "max_nm": round(nm["max"]),
        }
    }


def _polishing_task_passes(run: RunRecord, item: str) -> List[Dict[str, Any]]:
    passes: List[Dict[str, Any]] = []
    for folder in sorted((run.path / item / POLISHING).glob("2*/")):
        images = sorted(
            folder.glob(f"ref_{POLISHING}_pass_*_ib.tif"),
            key=lambda p: int(re.search(r"pass_(\d+)", p.name).group(1)),
        )
        for path in images:
            passes.append({"n": len(passes) + 1, "fib": path})
    return passes


def grid_overviews(run: RunRecord) -> Dict[str, Path]:
    """Each grid's first overview, by grid name: ``grids/<grid>/[<view>/]``,
    ``<grid>/overviews/``, an older ``grid<NN>/`` (its post-GIS one when there
    is one), or the experiment's own ``overview-image-*.tif`` as ``overview``."""
    found: Dict[str, Path] = {}
    for path in sorted(run.path.glob("*/overviews/*overview*.tif")):
        found.setdefault(path.parts[-3], path)
    grids = run.path / "grids"
    for path in sorted(
        [*grids.glob("*/*overview*.tif"), *grids.glob("*/*/*overview*.tif")]
    ):
        rel = path.relative_to(grids).parts
        if "thumbnail" in path.name or rel[1] in MARK_FOLDERS:
            continue
        if rel[0] not in found or path.stat().st_mtime < found[rel[0]].stat().st_mtime:
            found[rel[0]] = path
    for folder in sorted(run.path.glob("grid*/")):
        views = sorted(folder.glob("overview*.tif")) if folder.name != "grids" else []
        post = [v for v in views if "postgis" in v.name.lower()]
        if views:
            found.setdefault(folder.name, (post or views)[0])
    tops = sorted(run.path.glob("overview-image-*.tif"))
    if tops:
        found.setdefault("overview", tops[0])
    return found


def site_folders(run: RunRecord) -> Dict[str, Path]:
    """Each site-check folder before Setup: ``sites/<site>/`` or ``<grid>/sites/<site>/``."""
    found: Dict[str, Path] = {}
    for root in [run.path / "sites", *sorted(run.path.glob("*/sites"))]:
        for folder in sorted(root.glob("*/")) if root.is_dir() else []:
            found[folder.name] = folder
    return found
