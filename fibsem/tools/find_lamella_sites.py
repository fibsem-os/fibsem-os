"""Find lamella sites in saved overview tiles, with no microscope.

Each tile is segmented with a model (a folder holding ``model.json``), or a
ready-made class mask is read for it, and the sites are written to
``OUT/sites.json`` with an overlay picture per tile::

    python -m fibsem.tools.find_lamella_sites OUT TILE_OR_FOLDER ... \\
        --model MODEL_FOLDER --milling-angle 15

    python -m fibsem.tools.find_lamella_sites OUT TILES --milling-angle 15 \\
        --masks MASK_FOLDER --classes target=3,grid_bar=2,contamination=7

Tiles are the saved FIB overview tiles at the milling angle (FibsemImage
TIFFs, which carry their pixel size). A mask is ``MASK_FOLDER/<tile name>``
as ``.npy``, ``.png`` or ``.tif``.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from fibsem.analysis.lamella_sites import (
    TOO_SMALL,
    ClassIds,
    TargetingConfig,
    TargetingResult,
    find_targets,
)
from fibsem.inference.runtime import Runtime
from fibsem.structures.image import FibsemImage

OVERLAY_SIDE = 1024
# BGR, for cv2.
BAR_TINT = (40, 160, 230)
KEPT = (3, 255, 118)
REFUSED = (40, 40, 220)


def tile_paths(inputs: Sequence[str]) -> List[str]:
    out: List[str] = []
    for p in inputs:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(p, "*.tif")))
            out += sorted(glob.glob(os.path.join(p, "*.tiff")))
        else:
            out.append(p)
    return out


def parse_classes(text: str) -> ClassIds:
    ids = {}
    for part in text.split(","):
        role, _, value = part.partition("=")
        ids[role.strip()] = int(value)
    unknown = set(ids) - {"target", "grid_bar", "contamination", "crack"}
    if unknown or "target" not in ids or "grid_bar" not in ids:
        raise SystemExit(
            "--classes needs target= and grid_bar=, and may give contamination= "
            f"and crack= (got {text!r})"
        )
    return ClassIds(**ids)


def read_mask(folder: str, tile: str) -> np.ndarray:
    stem = os.path.splitext(os.path.basename(tile))[0]
    for ext in (".npy", ".png", ".tif", ".tiff"):
        p = os.path.join(folder, stem + ext)
        if os.path.isfile(p):
            if ext == ".npy":
                return np.load(p)
            mask = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if mask is not None:
                return mask
    raise SystemExit(
        f"no mask for {tile} in {folder} (looked for {stem}.npy/.png/.tif)"
    )


def read_tile(
    path: str, pixel_size_m: Optional[float]
) -> Tuple[np.ndarray, float, Any]:
    """The tile's data, its pixel size, and its stage position if it has one."""
    image = FibsemImage.load(path)
    meta = image.metadata
    px = pixel_size_m
    if px is None and meta is not None and meta.pixel_size is not None:
        px = float(meta.pixel_size.x)
    if not px:
        raise SystemExit(f"{path}: no pixel size in the file; give --pixel-size")
    stage = None
    if meta is not None and meta.microscope_state is not None:
        stage = meta.microscope_state.stage_position
    return image.data, px, stage


def overlay(
    image: np.ndarray, result: TargetingResult, config: TargetingConfig, px: float
) -> np.ndarray:
    """The tile in grey with the fitted bars tinted, kept sites boxed in green
    and refused ones (other than fragments too small to be cells)
    crossed in red."""
    grey = image.astype(np.float32)
    lo, hi = np.percentile(grey, (1, 99))
    grey = np.clip((grey - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    bars = result.grid_mask > 0
    rgb[bars] = (0.6 * rgb[bars] + 0.4 * np.array(BAR_TINT)).astype(np.uint8)
    bw, bh = config.lamella_width_m / px, config.lamella_height_m / px
    scale = max(1, int(round(max(image.shape) / OVERLAY_SIDE)))
    for c in result.candidates:
        x, y = int(c.pixel.x), int(c.pixel.y)
        if c.accepted:
            p0 = (int(x - bw / 2), int(y - bh / 2))
            p1 = (int(x + bw / 2), int(y + bh / 2))
            cv2.rectangle(rgb, p0, p1, KEPT, 2 * scale)
            cv2.putText(
                rgb,
                f"{c.score:.2f}",
                (p1[0] + 4, p0[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * scale,
                KEPT,
                scale,
                cv2.LINE_AA,
            )
        elif c.rejection != TOO_SMALL:  # fragments would bury the picture
            cv2.drawMarker(
                rgb, (x, y), REFUSED, cv2.MARKER_TILTED_CROSS, 12 * scale, scale
            )
    if scale > 1:
        rgb = cv2.resize(
            rgb,
            (image.shape[1] // scale, image.shape[0] // scale),
            interpolation=cv2.INTER_AREA,
        )
    return rgb


def tile_record(
    path: str,
    px: float,
    stage: Any,
    result: TargetingResult,
    model: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "tile": os.path.basename(path),
        "pixel_size_m": px,
        "stage_position": stage.to_dict() if stage is not None else None,
        "model": model,
        "fit_dice": round(result.fit_dice, 4),
        "fit_rotation_deg": result.fit_rotation_deg,
        "sites": [
            {
                "pixel": [round(c.pixel.x, 1), round(c.pixel.y, 1)],
                "point_m": [c.point.x, c.point.y],
                "square": c.square,
                "score": round(c.score, 4),
                "sub_scores": {k: round(v, 4) for k, v in c.sub_scores.items()},
                "rejection": c.rejection,
            }
            for c in sorted(result.candidates, key=lambda c: (not c.accepted, -c.score))
        ],
    }


def run(
    out: str,
    tiles: Sequence[str],
    milling_angle_deg: float,
    config: TargetingConfig,
    model: Optional[str] = None,
    masks: Optional[str] = None,
    classes: Optional[ClassIds] = None,
    pixel_size_m: Optional[float] = None,
) -> List[Dict[str, Any]]:
    if (model is None) == (masks is None):
        raise SystemExit("give either --model or --masks")
    if masks is not None and classes is None:
        raise SystemExit("--masks needs --classes")
    os.makedirs(out, exist_ok=True)
    records: List[Dict[str, Any]] = []
    runtime = Runtime(idle_s=1.0)
    with runtime.lease(model) if model else contextlib.nullcontext() as loaded:
        if loaded is not None:
            classes = ClassIds.from_card(loaded.card)
        assert classes is not None
        for path in tiles:
            data, px, stage = read_tile(path, pixel_size_m)
            provenance = None
            if loaded is not None:
                seg = loaded.segment(data, pixel_size_m=px)
                mask, provenance = seg.mask, seg.provenance()
            else:
                mask = read_mask(masks, path)
            if mask.shape != data.shape:
                raise SystemExit(
                    f"{path}: mask shape {mask.shape} is not the tile's {data.shape}"
                )
            result = find_targets(mask, px, milling_angle_deg, classes, config)
            stem = os.path.splitext(os.path.basename(path))[0]
            cv2.imwrite(
                os.path.join(out, f"{stem}_sites.png"),
                overlay(data, result, config, px),
            )
            records.append(tile_record(path, px, stage, result, provenance))
            print(
                f"{stem}: {len(result.accepted)} of {len(result.candidates)} sites kept, "
                f"grid fit Dice {result.fit_dice:.2f}"
            )
    with open(os.path.join(out, "sites.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"milling_angle_deg": milling_angle_deg, "tiles": records}, f, indent=1
        )
        f.write("\n")
    return records


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="folder to write sites.json and the overlays to")
    ap.add_argument("tiles", nargs="+", help="tile TIFFs, or folders of them")
    ap.add_argument("--milling-angle", type=float, required=True, help="degrees")
    ap.add_argument("--model", help="model folder (with model.json)")
    ap.add_argument("--masks", help="folder of ready-made class masks, one per tile")
    ap.add_argument(
        "--classes",
        help="with --masks: target=ID,grid_bar=ID[,contamination=ID][,crack=ID]",
    )
    ap.add_argument("--pixel-size", type=float, help="metres, for tiles without one")
    ap.add_argument("--max-per-square", type=int, default=1, help="0 keeps all")
    ap.add_argument("--max-total", type=int, default=0, help="0 keeps all")
    args = ap.parse_args(argv)
    tiles = tile_paths(args.tiles)
    if not tiles:
        raise SystemExit("no tiles found")
    config = TargetingConfig(
        max_per_square=args.max_per_square, max_total=args.max_total
    )
    run(
        args.out,
        tiles,
        args.milling_angle,
        config,
        model=args.model,
        masks=args.masks,
        classes=parse_classes(args.classes) if args.classes else None,
        pixel_size_m=args.pixel_size,
    )
    print(f"wrote {os.path.join(args.out, 'sites.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
