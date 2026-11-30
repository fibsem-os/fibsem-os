"""Find lamella sites on a grid from its FIB overview tiles, and add them.

A grid task. It reads the tiles an earlier FIB overview at the milling angle
recorded on this grid, segments each with the model at ``model`` (a folder
holding ``model.json``), finds sites with `fibsem.analysis.grid_targets`, and
records them (``lamella_sites``, with an overlay per tile). With
``add_lamellae`` on, each kept site becomes a lamella on this grid, placed so
the cell is in the centre of the view, with a reference crop of the tile
around the cell (``ref_site_ib.tif`` in the lamella's folder) that the
lamella's first task can align to.

Two checks use the experiment's protocol. With ``check_milling_patterns`` on, a
site is refused when more than ``max_pattern_on_bar`` of the protocol's Rough
Milling patterns, drawn around it, land on a grid bar or off the tile. With
``set_alignment_area`` on, each new lamella's alignment area is put on a grid
bar near it, inside the view Setup acquires, so a run with no one confirming
the alignment area aligns on the bar rather than on the default area.

The model stays loaded across grids (the process's shared runtime) and the
grid templates are built once per pixel size and milling angle.
"""

from __future__ import annotations

import json
import logging
import math
import os
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type

import cv2
import numpy as np

from fibsem.alignment.area import box_avoid_mask, grown, suggest_area
from fibsem.analysis.grid_targets import (
    OVER_TOTAL,
    ClassIds,
    GridGeometry,
    TargetingConfig,
    find_targets,
    pattern_offsets,
)
from fibsem.applications.autolamella.poses import add_lamella
from fibsem.inference.runtime import default_runtime
from fibsem.milling.patterning.utils import milling_footprint_mask
from fibsem.structures.image import FibsemImage
from fibsem.structures.params import Display, RangeLimit, param
from fibsem.structures.settings import (
    BeamType,
    FibsemRectangle,
    FibsemStagePosition,
    Point,
)
from fibsem.workflows.grid.base import GridTask, GridTaskConfig
from fibsem.workflows.outputs import recorded_outputs

logger = logging.getLogger(__name__)

TILES_ROLE = "overview_fib_tiles"
SITES_ROLE = "lamella_sites"
OVERLAY_ROLE = "lamella_sites_overlay"
SITE_REFERENCE_FILENAME = "ref_site_ib.tif"
# Two sites closer than this are one cell seen in two overlapping tiles, and a
# site this close to a lamella already on the grid is that lamella.
SAME_SITE_M = 10e-6
# BGR, for cv2.
BAR_TINT = (40, 160, 230)
KEPT = (3, 255, 118)
ROUGH_MILLING = "MILL_ROUGH"
SETUP = "SELECT_MILLING_POSITION"


@dataclass
class FindLamellaSitesGridTaskConfig(GridTaskConfig):
    """Find lamella sites in this grid's FIB overview tiles with a segmentation
    model, and add them as lamellae."""

    task_type: ClassVar[str] = "FIND_LAMELLA_SITES_GRID"
    display_name: ClassVar[str] = "Find lamella sites"

    model: str = param(
        "",
        doc="The segmentation model: a folder holding model.json, whose classes "
        "include the roles target and grid_bar.",
        display=Display("Model"),
    )
    overview_task: str = param(
        "",
        doc="The grid task whose FIB tiles to read. Empty: the latest run on this "
        "grid that recorded FIB tiles.",
        display=Display("Overview task"),
    )
    add_lamellae: bool = param(
        True,
        doc="Add each kept site as a lamella on this grid. Off: record the sites only.",
        display=Display("Add lamellae"),
    )
    max_per_square: int = param(
        1,
        limits=RangeLimit(0, 100),
        doc="Sites kept per grid square, best first; 0 keeps all.",
        display=Display("Sites per square"),
    )
    max_total: int = param(
        0,
        limits=RangeLimit(0, 1000),
        doc="Sites kept on the grid, best first; 0 keeps all.",
        display=Display("Sites per grid"),
    )
    lamella_width: float = param(
        11e-6,
        unit="m",
        doc="Width of the box that must be clear of grid bars.",
        display=Display("Lamella width", scale=1e6),
    )
    lamella_height: float = param(
        8e-6,
        unit="m",
        doc="Height of the box that must be clear of grid bars.",
        display=Display("Lamella height", scale=1e6),
    )
    clearance: float = param(
        0.0,
        unit="m",
        doc="Extra space around the lamella box that must also be clear of bars.",
        display=Display("Clearance", scale=1e6),
    )
    min_cell_diameter: float = param(
        5e-6,
        unit="m",
        doc="Smaller cells are refused.",
        display=Display("Smallest cell", scale=1e6),
    )
    max_cell_diameter: float = param(
        30e-6,
        unit="m",
        doc="Larger cells (often clumps) are refused.",
        display=Display("Largest cell", scale=1e6),
    )
    hole_width: float = param(
        90e-6,
        unit="m",
        doc="The grid's square hole width.",
        display=Display("Hole width", scale=1e6, advanced=True),
    )
    pitch: float = param(
        125e-6,
        unit="m",
        doc="The grid's pitch, hole plus bar.",
        display=Display("Pitch", scale=1e6, advanced=True),
    )
    bar_width: float = param(
        35e-6,
        unit="m",
        doc="The grid's bar width.",
        display=Display("Bar width", scale=1e6, advanced=True),
    )
    check_milling_patterns: bool = param(
        True,
        doc="Refuse a site where the protocol's Rough Milling patterns, drawn "
        "around it, land on a grid bar or off the tile.",
        display=Display("Check milling patterns"),
    )
    max_pattern_on_bar: float = param(
        0.2,
        limits=RangeLimit(0.0, 1.0),
        doc="The share of the milling patterns that may land on a bar or off the "
        "tile before a site is refused.",
        display=Display("Pattern on bar", advanced=True),
    )
    set_alignment_area: bool = param(
        True,
        doc="Put each new lamella's alignment area on a grid bar near it, inside "
        "the view Setup acquires. Off, or with no bar in that view: the default "
        "alignment area.",
        display=Display("Alignment area on a bar"),
    )
    reference_crop: float = param(
        0.25,
        limits=RangeLimit(0.05, 1.0),
        doc="The site reference crop's side, as a fraction of the tile's width.",
        display=Display("Reference crop", advanced=True),
    )

    def targeting(self) -> TargetingConfig:
        return TargetingConfig(
            geometry=GridGeometry(
                hole_width_m=self.hole_width,
                pitch_m=self.pitch,
                bar_width_m=self.bar_width,
            ),
            lamella_width_m=self.lamella_width,
            lamella_height_m=self.lamella_height,
            clearance_m=self.clearance,
            min_cell_diameter_m=self.min_cell_diameter,
            max_cell_diameter_m=self.max_cell_diameter,
            max_per_square=self.max_per_square,
            max_pattern_on_bar=self.max_pattern_on_bar,
        )

    @property
    def estimated_duration(self) -> float:
        """Segmenting and fitting a 3 x 3 overview's tiles on a CPU."""
        return 60.0


@dataclass
class Site:
    tile: str
    pixel: Tuple[float, float]
    point_m: Tuple[float, float]
    stage_position: FibsemStagePosition
    score: float
    sub_scores: Dict[str, float]
    square: Optional[int]
    rejection: Optional[str] = None
    lamella: Optional[str] = None
    alignment_area: Optional[FibsemRectangle] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tile": self.tile,
            "pixel": [round(v, 1) for v in self.pixel],
            "point_m": list(self.point_m),
            "stage_position": self.stage_position.to_dict(),
            "score": round(self.score, 4),
            "sub_scores": {k: round(v, 4) for k, v in self.sub_scores.items()},
            "square": self.square,
            "rejection": self.rejection,
            "lamella": self.lamella,
            "alignment_area": None
            if self.alignment_area is None
            else self.alignment_area.to_dict(),
        }


def site_reference(
    tile: FibsemImage, pixel: Tuple[float, float], side_fraction: float
) -> FibsemImage:
    """A crop of the tile centred on ``pixel``, saved with the tile's image
    settings and a reduced area of the same size centred in the frame: acquired
    again with the stage moved to centre the site, the reduced area shows the
    same patch."""
    h, w = tile.data.shape[:2]
    x, y = pixel
    half = int(side_fraction * w / 2)
    half_x = min(half, int(x), int(w - 1 - x))
    half_y = min(half, int(y), int(h - 1 - y))
    cx, cy = int(round(x)), int(round(y))
    data = np.ascontiguousarray(
        tile.data[cy - half_y : cy + half_y, cx - half_x : cx + half_x]
    )
    crop = FibsemImage(data=data, metadata=None)
    if tile.metadata is not None:
        meta = deepcopy(tile.metadata)
        meta.image_settings.reduced_area = FibsemRectangle(
            left=0.5 - half_x / w,
            top=0.5 - half_y / h,
            width=2 * half_x / w,
            height=2 * half_y / h,
        )
        crop.metadata = meta
    return crop


def _overlay(
    tile: np.ndarray, grid: np.ndarray, kept: List[Site], box_px: Tuple[float, float]
) -> np.ndarray:
    grey = tile.astype(np.float32)
    lo, hi = np.percentile(grey, (1, 99))
    grey = np.clip((grey - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    bars = grid > 0
    rgb[bars] = (0.6 * rgb[bars] + 0.4 * np.array(BAR_TINT)).astype(np.uint8)
    bw, bh = box_px
    for s in kept:
        x, y = s.pixel
        p0, p1 = (int(x - bw / 2), int(y - bh / 2)), (int(x + bw / 2), int(y + bh / 2))
        cv2.rectangle(rgb, p0, p1, KEPT, 2)
        label = s.lamella or f"{s.score:.2f}"
        cv2.putText(
            rgb,
            label,
            (p1[0] + 4, p0[1] + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            KEPT,
            1,
            cv2.LINE_AA,
        )
    return rgb


class FindLamellaSitesGridTask(GridTask):
    config_cls: ClassVar[Type[GridTaskConfig]] = FindLamellaSitesGridTaskConfig
    config: FindLamellaSitesGridTaskConfig

    def tile_paths(self) -> List[str]:
        """The FIB tiles of the overview run this task reads: the named task's
        latest run, or the latest run that recorded tiles."""
        name = self.config.overview_task
        for run in reversed(self.grid.task_history):
            if name and run.name != name:
                continue
            if run.outputs.get(TILES_ROLE):
                return recorded_outputs(self.path, [run], TILES_ROLE)
        source = f"'{name}'" if name else "a FIB overview"
        raise RuntimeError(
            f"{self.grid.name} has no FIB overview tiles from {source}. Run a FIB "
            "overview at the milling angle on this grid first."
        )

    def _run(self) -> None:
        if not self.config.model:
            raise RuntimeError("No segmentation model is set for Find lamella sites.")
        tiles = self.tile_paths()
        targeting = self.config.targeting()
        sites: List[Site] = []
        self._tiles: Dict[str, FibsemImage] = {}
        self._grids: Dict[str, np.ndarray] = {}
        self._offsets: Dict[str, Optional[np.ndarray]] = {}
        self.log_status_message("SEGMENT", f"Finding sites in {len(tiles)} tiles")
        with default_runtime().lease(self.config.model) as model:
            classes = ClassIds.from_card(model.card)
            for path in tiles:
                self._check_for_abort()
                sites += self._sites_in(path, model, classes, targeting)
        kept = self._select(sites)
        added = self._add(kept) if self.config.add_lamellae else 0
        self._write(sites)
        what = f", {added} lamellae added" if self.config.add_lamellae else ""
        self.completion_note = f"{len(kept)} sites in {len(tiles)} tiles{what}"

    def _sites_in(
        self, path: str, model: Any, classes: ClassIds, targeting: TargetingConfig
    ) -> List[Site]:
        tile = FibsemImage.load(path)
        meta = tile.metadata
        if meta is None or meta.pixel_size is None or meta.microscope_state is None:
            raise RuntimeError(
                f"{os.path.basename(path)} has no pixel size or stage position"
            )
        if meta.image_settings.beam_type is not BeamType.ION:
            raise RuntimeError(f"{os.path.basename(path)} is not a FIB image")
        px = float(meta.pixel_size.x)
        base = meta.microscope_state.stage_position
        angle = self.microscope.get_current_milling_angle(base)
        seg = model.segment(tile)
        offsets = self._pattern_offsets(tile.data.shape, px)
        self._offsets[os.path.basename(path)] = offsets
        if self.config.check_milling_patterns:
            targeting = replace(targeting, pattern_offsets_m=offsets)
        result = find_targets(seg.mask, px, angle, classes, targeting)
        found = []
        for c in result.candidates:
            position = self.microscope.project_stable_move(
                dx=c.point.x, dy=c.point.y, beam_type=BeamType.ION, base_position=base
            )
            found.append(
                Site(
                    tile=os.path.basename(path),
                    pixel=(c.pixel.x, c.pixel.y),
                    point_m=(c.point.x, c.point.y),
                    stage_position=position,
                    score=c.score,
                    sub_scores=dict(c.sub_scores),
                    square=c.square,
                    rejection=c.rejection,
                )
            )
        box = (targeting.lamella_width_m / px, targeting.lamella_height_m / px)
        stem = os.path.splitext(os.path.basename(path))[0]
        overlay = os.path.join(str(self.output_dir), f"{stem}_sites.png")
        cv2.imwrite(
            overlay,
            _overlay(
                tile.data,
                result.grid_mask,
                [s for s in found if s.rejection is None],
                box,
            ),
        )
        self.record_output(OVERLAY_ROLE, overlay)
        self._tiles[os.path.basename(path)] = tile
        self._grids[os.path.basename(path)] = result.grid_mask
        return found

    def _select(self, sites: List[Site]) -> List[Site]:
        """Best first: drop a site seen again in an overlapping tile, then keep
        up to ``max_total``."""
        kept: List[Site] = []
        for s in sorted(
            (s for s in sites if s.rejection is None), key=lambda s: -s.score
        ):
            if any(
                _distance(s.stage_position, k.stage_position) < SAME_SITE_M
                for k in kept
            ):
                s.rejection = "seen_in_another_tile"
            elif self.config.max_total and len(kept) >= self.config.max_total:
                s.rejection = OVER_TOTAL
            else:
                kept.append(s)
        return kept

    def _add(self, kept: List[Site]) -> int:
        experiment = self.experiment
        if not hasattr(experiment, "get_lamellae_for_grid"):
            raise RuntimeError("This experiment cannot hold lamellae.")
        existing = [
            lam.stage_position for lam in experiment.get_lamellae_for_grid(self.grid)
        ]
        added = 0
        for s in kept:
            if any(_distance(s.stage_position, p) < SAME_SITE_M for p in existing):
                s.rejection = "already_a_lamella"
                continue
            lamella = self._edit(
                lambda s=s: add_lamella(
                    experiment,
                    self.microscope,
                    stage_position=s.stage_position,
                    grid_id=self.grid.id,
                )
            )
            s.lamella = lamella.name
            existing.append(s.stage_position)
            added += 1
            reference = site_reference(
                self._tiles[s.tile], s.pixel, self.config.reference_crop
            )
            os.makedirs(lamella.path, exist_ok=True)
            reference.save(os.path.join(str(lamella.path), SITE_REFERENCE_FILENAME))
            if self.config.set_alignment_area:
                area = self._alignment_area(s, lamella.alignment_area)
                if area is not None:
                    self._edit(
                        lambda lamella=lamella, area=area: setattr(
                            lamella, "alignment_area", area
                        )
                    )
                    s.alignment_area = area
        return added

    def _protocol_configs(self, task_type: str) -> List[Any]:
        protocol = getattr(self.experiment, "task_protocol", None)
        configs = getattr(protocol, "task_config", None) or {}
        return [c for c in configs.values() if c.task_type == task_type]

    def _pattern_offsets(
        self, shape: Tuple[int, ...], pixel_size: float
    ) -> Optional[np.ndarray]:
        """The protocol's Rough Milling patterns as offsets from the site, drawn
        on a tile of ``shape``; None when the protocol has none."""
        stages = [
            stage
            for config in self._protocol_configs(ROUGH_MILLING)
            for milling in (getattr(config, "milling", None) or {}).values()
            for stage in milling.enabled_stages
        ]
        mask = milling_footprint_mask(stages, shape[:2], pixel_size)
        if not mask.any():
            return None
        return pattern_offsets(mask, pixel_size)

    def _alignment_area(
        self, site: Site, default: FibsemRectangle
    ) -> Optional[FibsemRectangle]:
        """An alignment area the size of ``default`` on a grid bar near the
        site, as a reduced area of the view Setup acquires (its first field of
        view, centred on the site); None when Setup has no view to place it in
        or no bar fits in it."""
        setups = self._protocol_configs(SETUP)
        if not setups:
            return None
        setup = setups[0]
        fov = float(setup.reference_imaging.field_of_view1)
        res_w, res_h = setup.imaging.resolution
        vfw = fov * res_h / res_w
        tile = self._tiles[site.tile]
        px = float(tile.metadata.pixel_size.x)
        box = (default.width * fov / px, default.height * vfw / px)
        cfg = self.config
        grid = self._grids[site.tile]
        at = Point(x=site.pixel[0], y=site.pixel[1])
        # The lamella, and the protocol's whole milling footprint around it,
        # each grown by the clearance.
        avoid = box_avoid_mask(
            grid.shape, at, (cfg.lamella_width / px, cfg.lamella_height / px)
        )
        offsets = self._offsets.get(site.tile)
        if offsets is not None:
            h, w = grid.shape
            xs = np.rint(at.x + offsets[:, 0] / px).astype(int)
            ys = np.rint(at.y + offsets[:, 1] / px).astype(int)
            inside = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            avoid[ys[inside], xs[inside]] = True
        point = suggest_area(
            grid,
            at,
            box,
            window_px=(fov / px, vfw / px),
            avoid=grown(avoid, cfg.clearance / px),
        )
        if point is None:
            return None
        dx, dy = (point.x - site.pixel[0]) * px, (point.y - site.pixel[1]) * px
        area = FibsemRectangle(
            left=0.5 + dx / fov - default.width / 2,
            top=0.5 + dy / vfw - default.height / 2,
            width=default.width,
            height=default.height,
        )
        return area if area.is_valid_reduced_area else None

    def _edit(self, call: Any) -> Any:
        """``call()`` where the experiment is edited, waiting for it."""
        executor = getattr(self.experiment, "edit_executor", None)
        return call() if executor is None else executor(call).result()

    def _write(self, sites: List[Site]) -> None:
        path = os.path.join(str(self.output_dir), "lamella_sites.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {"model": self.config.model, "sites": [s.to_dict() for s in sites]},
                f,
                indent=1,
            )
            f.write("\n")
        self.record_output(SITES_ROLE, path)


def _distance(a: FibsemStagePosition, b: FibsemStagePosition) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)
