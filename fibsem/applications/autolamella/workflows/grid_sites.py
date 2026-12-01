"""Find lamella sites on a grid from its FIB overview tiles, and add them.

A grid task. It reads the tiles an earlier FIB overview at the milling angle
recorded on this grid, segments each with the model at ``model`` (a folder
holding ``model.json``), finds sites with `fibsem.analysis.sites.lamella`, and
records them on the grid's shared site list (``sites.yaml``, with an overlay
per tile). With ``add_lamellae`` on, each kept site becomes a lamella on this
grid, placed so the cell is in the centre of the view, with a reference crop
of the tile around the cell (``ref_site_ib.tif`` in the lamella's folder) that
the lamella's first task can align to.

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

import logging
import math
import os
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Dict, List, Optional, Tuple, Type

import cv2
import numpy as np

from fibsem.alignment.area import box_avoid_mask, grown, suggest_area
from fibsem.alignment.references import crop_reference
from fibsem.analysis.sites.lamella import (
    OVER_TOTAL,
    ClassIds,
    GridGeometry,
    TargetingConfig,
    TargetingResult,
    find_targets,
    pattern_offsets,
    sites_overlay,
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
from fibsem.workflows.grid.sites import get_sites, set_sites
from fibsem.workflows.outputs import recorded_outputs

logger = logging.getLogger(__name__)

TILES_ROLE = "overview_fib_tiles"
SITES_ROLE = "lamella_sites"
OVERLAY_ROLE = "lamella_sites_overlay"
# Each tile's fitted grid bars, 255 on a bar: what analysis_find_grid_squares
# reads squares off with ``bars``.
BARS_ROLE = "grid_bars"
SITE_REFERENCE_FILENAME = "ref_site_ib.tif"
# Two sites closer than this are one cell seen in two overlapping tiles, and a
# site this close to a lamella already on the grid is that lamella.
SAME_SITE_M = 10e-6
# Who the grid's site list says found these sites, and the scores that grade them.
SITES_SOURCE = "auto-targeting"
# A new site's name: site-01, site-02, ...
SITE_NAME = "site-{:02d}"
HIGH_SCORE = 0.7
MEDIUM_SCORE = 0.4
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
    min_grid_fit: float = param(
        0.6,
        limits=RangeLimit(0.0, 1.0),
        doc="The least overlap (Dice) between the fitted grid and the model's "
        "bars for a tile's sites to count. A tile under it (no bars, or another "
        "mesh) has its sites dropped as poor_grid_fit.",
        display=Display("Least grid fit", advanced=True),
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
            min_fit_dice=self.min_grid_fit,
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
        self._tile_paths = {os.path.basename(p): p for p in tiles}
        self._results: Dict[str, TargetingResult] = {}
        self._px: Dict[str, float] = {}
        self._offsets: Dict[str, Optional[np.ndarray]] = {}
        self._warnings: List[str] = []
        self.log_status_message("SEGMENT", f"Finding sites in {len(tiles)} tiles")
        with default_runtime().lease(self.config.model) as model:
            classes = ClassIds.from_card(model.card)
            self._model = f"{model.card.label} (sha256 {model.sha256[:12]})"
            for path in tiles:
                self._check_for_abort()
                sites += self._sites_in(path, model, classes, targeting)
        kept = self._select(sites)
        # The record first: every site goes on the list before any lamella is
        # made, and the kept ones are marked with their lamella after.
        self._write(sites)
        warned = "; ".join(sorted(set(self._warnings)))
        if warned:
            logger.warning("Find lamella sites: %s", warned)
        if warned and self.config.add_lamellae:
            self._draw(sites, targeting)
            raise RuntimeError(
                f"The model was run outside what it was trained on ({warned}). "
                "The sites are recorded on the grid's site list; no lamellae were "
                "added."
            )
        added = self._add(kept) if self.config.add_lamellae else 0
        if self.config.add_lamellae:
            self._write(sites)
        self._draw(sites, targeting)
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
        angle = self.microscope.stage_movement.current_milling_angle(base)
        seg = model.segment(tile)
        self._warnings += seg.warnings
        offsets = self._pattern_offsets(tile.data.shape, px)
        self._offsets[os.path.basename(path)] = offsets
        if self.config.check_milling_patterns:
            targeting = replace(targeting, pattern_offsets_m=offsets)
        result = find_targets(seg.mask, px, angle, classes, targeting)
        found = []
        for c in result.candidates:
            position = self.microscope.stage_movement.project_stable_move(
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
        if result.fit_dice < targeting.min_fit_dice:
            logger.warning(
                "%s: the grid fits the model's bars poorly (Dice %.2f); its sites "
                "are dropped",
                os.path.basename(path),
                result.fit_dice,
            )
        stem = os.path.splitext(os.path.basename(path))[0]
        bars = os.path.join(str(self.output_dir), f"{stem}_bars.png")
        _save_png(bars, (result.grid_mask > 0).astype(np.uint8) * 255)
        self.record_output(BARS_ROLE, bars)
        self._results[os.path.basename(path)] = result
        self._px[os.path.basename(path)] = px
        return found

    def _draw(self, sites: List[Site], targeting: TargetingConfig) -> None:
        """Each tile's picture: its sites over it, a kept one labelled with its
        lamella once it has one. Tiles are read again from disk."""
        for name, result in self._results.items():
            labels = [s.lamella for s in sites if s.tile == name]
            tile = FibsemImage.load(self._tile_paths[name])
            picture = sites_overlay(
                tile.data, result, targeting, self._px[name], labels=labels
            )
            stem = os.path.splitext(name)[0]
            overlay = os.path.join(str(self.output_dir), f"{stem}_sites.png")
            _save_png(overlay, picture)
            self.record_output(OVERLAY_ROLE, overlay)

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
            (lam.name, lam.stage_position)
            for lam in experiment.get_lamellae_for_grid(self.grid)
        ]
        added = 0
        for s in kept:
            same = [
                n for n, p in existing if _distance(s.stage_position, p) < SAME_SITE_M
            ]
            if same:
                # Found again (a rerun): the site stays that lamella's.
                s.lamella = same[0]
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
            existing.append((lamella.name, s.stage_position))
            added += 1
            reference = crop_reference(
                FibsemImage.load(self._tile_paths[s.tile]),
                s.pixel,
                self.config.reference_crop,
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
        px = self._px[site.tile]
        box = (default.width * fov / px, default.height * vfw / px)
        cfg = self.config
        grid = self._results[site.tile].grid_mask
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
        """Every candidate onto the grid's shared site list (``sites.yaml``,
        `fibsem.workflows.grid.sites`), rejected ones too. A site within
        SAME_SITE_M of one this task wrote before keeps that one's name, so a
        rerun updates its sites instead of adding them again."""
        root = str(self.experiment.path)
        before = get_sites(self.experiment, self.grid)["sites"]
        mine = [
            (b["name"], b.get("stage_position") or {})
            for b in before
            if b.get("source") == SITES_SOURCE
        ]
        made = {
            b["name"]
            for b in before
            if b.get("source") == SITES_SOURCE and b.get("item_name")
        }
        others = {b["name"] for b in before if b.get("source") != SITES_SOURCE}
        next_number = 1
        entries = []
        taken = set()
        for site in sorted(sites, key=lambda x: -x.score):
            name = next(
                (
                    n
                    for n, p in mine
                    if n not in taken
                    and "x" in p
                    and math.hypot(
                        p["x"] - site.stage_position.x, p["y"] - site.stage_position.y
                    )
                    < SAME_SITE_M
                ),
                None,
            )
            while name is None:
                candidate = SITE_NAME.format(next_number)
                next_number += 1
                used = taken | others | {n for n, _ in mine}
                if candidate not in used:
                    name = candidate
            taken.add(name)
            entry = self._site_entry(name, site, root)
            if name in made and not site.lamella:
                # A site that already has its lamella keeps it, and its status,
                # whatever this run makes of it.
                for key in ("status", "grade", "rejection", "reference", "item_name"):
                    entry.pop(key)
            entries.append(entry)
        answer = set_sites(self.experiment, self.grid, entries, source=SITES_SOURCE)
        self.record_output(SITES_ROLE, answer["path"])

    def _site_entry(self, name: str, site: Site, root: str) -> Dict[str, Any]:
        position = site.stage_position
        if site.rejection is not None:
            status, grade = "dropped", "none"
        else:
            status = "kept" if site.lamella else "waiting"
            grade = (
                "high"
                if site.score >= HIGH_SCORE
                else "medium"
                if site.score >= MEDIUM_SCORE
                else "low"
            )
        reference = None
        if site.lamella:
            lamella = self.experiment.get_lamella_by_name(site.lamella)
            path = os.path.join(str(lamella.path), SITE_REFERENCE_FILENAME)
            if os.path.isfile(path):
                reference = os.path.relpath(path, root)
        return {
            "name": name,
            "source": SITES_SOURCE,
            "grade": grade,
            "score": min(1.0, max(0.0, float(site.score))),
            "sub_scores": {k: float(v) for k, v in site.sub_scores.items()},
            "overview": os.path.relpath(self._tile_paths[site.tile], root),
            "pixel": [float(v) for v in site.pixel],
            "stage_position": {
                k: getattr(position, k)
                for k in ("x", "y", "z", "r", "t")
                if getattr(position, k) is not None
            },
            "square": None if site.square is None else str(site.square),
            "status": status,
            "rejection": site.rejection,
            "reference": reference,
            "item_name": site.lamella,
            "note": f"found with {self._model}",
        }


def _save_png(path: str, picture: np.ndarray) -> None:
    if not cv2.imwrite(path, picture):
        raise RuntimeError(f"Could not save {path}")


def _distance(a: FibsemStagePosition, b: FibsemStagePosition) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)
