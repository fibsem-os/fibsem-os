"""Coincidence cases from a run's site checks before Setup: the first SEM/FIB pair
at a site, at whatever tilt it was taken, with the key drafted from the agent's
own correction when that was a height (z) move alone."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from fibsem.ai.evals.real import inputs
from fibsem.ai.evals.real.make import Made, _new, _write, case_date
from fibsem.ai.evals.real.record import FromRunError, RunRecord

BRIEF = (
    "sem.tif and fib.tif show one site, taken from one stage position at a "
    "stage tilt of {tilt}° (not the milling angle). Say where the point at the "
    "centre of sem.tif is on fib.tif, as x, y px on fib.tif, with how you found it."
)
SEM_MOVED_UM = 1.0  # the SEM view moved more than this: a lateral move too, no draft
MIN_MATCH = 0.2  # correlation of the registered FIB images needed to draft a key
SAME_Z_UM = 0.05


def pairs(folder: Path) -> List[Dict[str, Any]]:
    """The folder's SEM/FIB pairs taken from one stage position, oldest first."""
    from fibsem.structures.image import FibsemImage

    found = []
    for eb in sorted(folder.glob("*_eb.tif")):
        ib = eb.with_name(eb.name[: -len("_eb.tif")] + "_ib.tif")
        if not ib.is_file():
            continue
        a, b = FibsemImage.load(str(eb)).metadata, FibsemImage.load(str(ib)).metadata
        sa, sb = a.microscope_state.stage_position, b.microscope_state.stage_position
        if any(abs(getattr(sa, k) - getattr(sb, k)) > 1e-8 for k in "xyzrt"):
            continue
        found.append(
            {
                "name": eb.name[: -len("_eb.tif")],
                "sem": eb,
                "fib": ib,
                "z_um": sb.z * 1e6,
                "tilt_deg": float(np.degrees(sb.t)),
                "hfw_um": b.image_settings.hfw * 1e6,
                "sem_px_um": a.pixel_size.x * 1e6,
                "fib_px_um": b.pixel_size.x * 1e6,
                "time": float(b.microscope_state.timestamp or ib.stat().st_mtime),
            }
        )
    return sorted(found, key=lambda p: p["time"])


def register(before: Path, after: Path) -> Tuple[Optional[Tuple[float, float]], float]:
    """The shift (x, y px) that puts *after* onto *before*, and how well they then match."""
    import tifffile
    from skimage.filters import difference_of_gaussians
    from skimage.registration import phase_cross_correlation

    def prep(path):
        d = difference_of_gaussians(tifffile.imread(path).astype(float), 1, 20)
        return (d - d.mean()) / (d.std() + 1e-9)

    b, a = prep(before), prep(after)
    if b.shape != a.shape:
        return None, 0.0
    (dy, dx), _, _ = phase_cross_correlation(
        b, a, upsample_factor=10, normalization=None
    )
    iy, ix = int(round(dy)), int(round(dx))
    h, w = b.shape
    bb = b[max(iy, 0) : h + min(iy, 0), max(ix, 0) : w + min(ix, 0)]
    aa = a[max(-iy, 0) : h + min(-iy, 0), max(-ix, 0) : w + min(-ix, 0)]
    if not bb.size:
        return (float(dx), float(dy)), 0.0
    match = float(
        np.mean((bb - bb.mean()) * (aa - aa.mean())) / (bb.std() * aa.std() + 1e-9)
    )
    return (float(dx), float(dy)), match


def plan(folder: Path, draft: bool = True) -> Dict[str, Any]:
    """The site's first pair, the pair after its correction and the drafted key,
    or ``skip`` saying why not; with *draft* False, the pairs and no key."""
    found = pairs(folder)
    if len(found) < 2:
        return {"skip": "fewer than two pairs"}
    before, final_z = found[0], found[-1]["z_um"]
    if abs(before["z_um"] - final_z) < SAME_Z_UM:
        return {"skip": f"no correction (z stayed {final_z:.1f} um)"}
    afters = [p for p in found[1:] if abs(p["z_um"] - final_z) < SAME_Z_UM]
    if not draft:
        return {"before": before, "after": afters[-1]}
    same = [p for p in afters if abs(p["hfw_um"] - before["hfw_um"]) < 1e-3]
    if not same:
        return {"skip": f"no pair after the correction at {before['hfw_um']:.0f} um"}
    after = same[-1]
    sem_shift, _ = register(before["sem"], after["sem"])
    if sem_shift is None:
        return {"skip": "the SEM images differ in size"}
    sem_um = float(np.hypot(*sem_shift)) * before["sem_px_um"]
    if sem_um > SEM_MOVED_UM:
        return {"skip": f"the SEM moved {sem_um:.1f} um (a lateral move too)"}
    fib_shift, match = register(before["fib"], after["fib"])
    if fib_shift is None or match < MIN_MATCH:
        return {"skip": f"the FIB images don't register (match {match:.2f})"}
    import tifffile

    h, w = tifffile.TiffFile(before["fib"]).pages[0].shape[:2]
    x, y = w / 2 + fib_shift[0], h / 2 + fib_shift[1]
    if not (0 <= x < w and 0 <= y < h):
        return {"skip": "the drafted point is off the FIB image"}
    return {
        "before": before,
        "after": after,
        "target_px": {"x": round(x, 1), "y": round(y, 1)},
        "offset_um": round(
            float(np.hypot(x - w / 2, y - h / 2)) * before["fib_px_um"], 1
        ),
        "fib_shift_px": [round(fib_shift[0], 1), round(fib_shift[1], 1)],
        "sem_shift_um": round(sem_um, 2),
        "match": round(match, 2),
    }


def describe(run: RunRecord) -> List[str]:
    lines = []
    for site, folder in inputs.site_folders(run).items():
        found = plan(folder)
        if "skip" in found:
            lines.append(f"  {site:16s} -  {found['skip']}")
            continue
        b, a = found["before"], found["after"]
        lines.append(
            f"  {site:16s} {b['name']} -> {a['name']}  z {b['z_um']:.1f}->{a['z_um']:.1f}  "
            f"key {found['offset_um']} um off centre, match {found['match']}, "
            f"SEM moved {found['sem_shift_um']} um"
        )
    return lines


def make_site_pair(run: RunRecord, site: str, out: Path, draft: bool = True) -> Made:
    """The site's first pair; *draft* False when the agent moved x/y as well as z."""
    from fibsem.ai.evals.tasks.site_coincidence import task as ct

    folder = inputs.site_folders(run).get(site)
    if folder is None:
        raise FromRunError(f"no site check {site!r}")
    found = plan(folder, draft)
    if "skip" in found:
        raise FromRunError(f"{site}: {found['skip']}")
    b, a = found["before"], found["after"]
    case_dir = _new(out, "site-coincidence-static", f"{case_date(run)}-{site}")
    shutil.copy2(b["sem"], case_dir / ct.SEM_IMAGE)
    shutil.copy2(b["fib"], case_dir / ct.FIB_IMAGE)
    tilt = round(b["tilt_deg"], 1) + 0.0  # never -0.0
    decision = {
        "site_check": str(folder.relative_to(run.path)),
        "before": b["name"],
        "after": a["name"],
        "z_um": [round(b["z_um"], 2), round(a["z_um"], 2)],
        **{k: found.get(k) for k in ("fib_shift_px", "sem_shift_um", "match")},
        "note": "the first pair at the site, before the agent corrected coincidence"
        + (
            "; the key is the after pair's FIB centre registered onto this FIB image"
            if "target_px" in found
            else ""
        ),
    }
    if "target_px" in found:
        key = {
            "status": f"todo: drafted from the agent's correction ({b['name']} -> {a['name']}, "
            f"{found['offset_um']} um off centre): confirm or move it",
            "target_px": found["target_px"],
        }
    else:
        key = {
            "status": f"todo: mark the SEM centre's feature on fib.tif (no draft: "
            f"{b['name']} -> {a['name']})"
        }
    _write(
        case_dir,
        {
            "id": f"{case_date(run)}-{site}-site-coincidence-static",
            "task": "site-coincidence-static",
            "brief": BRIEF.format(tilt=tilt),
            "source": run.source(decision=decision),
            "inputs": {
                "sem_image": ct.SEM_IMAGE,
                "fib_image": ct.FIB_IMAGE,
                "sem_pixel_size_um": round(b["sem_px_um"], 4),
                "fib_pixel_size_um": round(b["fib_px_um"], 4),
                "stage_tilt_deg": tilt,
            },
            "key": key,
        },
    )
    return Made(case_dir)
