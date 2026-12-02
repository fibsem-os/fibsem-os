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
from fibsem.analysis.grid.fit import grid_rotation
from fibsem.analysis.sites.lamella import (
    OVER_TOTAL,
    POOR_GRID_FIT,
    SUPERSEDED,
    ClassIds,
    GridGeometry,
    TargetingConfig,
    TargetingResult,
    bar_fit,
    find_targets,
    number_squares,
    pattern_offsets,
    sites_overlay,
)
from fibsem.applications.autolamella.poses import add_lamella
from fibsem.conversions import image_to_microscope_image_coordinates2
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
from fibsem.structures.sites import SiteCandidate
from fibsem.workflows.grid.base import GridTask, GridTaskConfig
from fibsem.workflows.grid.sites import read_sites, set_sites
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
# A tile whose grid fits its bars this much worse than the grid's median tile
# has its sites dropped as poor_grid_fit, however well it fits on its own.
FIT_BELOW_MEDIAN = 0.15
# Who the grid's site list says found these sites.
SITES_SOURCE = "auto-targeting"
# A new site's name: site-01, site-02, ...
SITE_NAME = "site-{:02d}"
# the metadata key that marks a site as this task's, whoever set its status since
FINDER_KEY = "finder"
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
        doc="The segmentation model: its folder's name in the models folder "
        "(such as grid-cells), or a path to a folder holding model.json. Its "
        "classes include the roles target and grid_bar.",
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
        doc="The least grid fit for a tile's sites to count: the share of the "
        "model's bars on the grid fitted at the grid's rotation (or, when no "
        "tile gives the rotation, the Dice overlap of a tile's own fit). A tile "
        "under it (another mesh, or too few bars) has its sites dropped as "
        "poor_grid_fit.",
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
class _Found:
    """A site while this task works on it: the tile and pixel it was found
    at, read back to crop its reference and place its alignment area. It goes
    onto the grid's list as a `SiteCandidate` (``_site_entry``)."""

    tile: str
    pixel: Tuple[float, float]
    stage_position: FibsemStagePosition
    score: float
    sub_scores: Dict[str, float]
    square: Optional[int]
    rejection: Optional[str] = None
    lamella: Optional[str] = None
    # Where the centre of the site's grid square is: one number per square
    # across the grid's tiles comes from these.
    square_position: Optional[FibsemStagePosition] = None


@dataclass
class _Tile:
    """One FIB tile, segmented: what fitting the grid and finding its sites
    needs."""

    name: str
    mask: np.ndarray
    pixel_size: float
    base: FibsemStagePosition
    milling_angle: float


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
        sites: List[_Found] = []
        self._tile_paths = {os.path.basename(p): p for p in tiles}
        self._results: Dict[str, TargetingResult] = {}
        self._px: Dict[str, float] = {}
        self._offsets: Dict[str, Optional[np.ndarray]] = {}
        self._warnings: List[str] = []
        self.log_status_message("SEGMENT", f"Finding sites in {len(tiles)} tiles")
        with default_runtime().lease(self.config.model) as model:
            classes = ClassIds.from_card(model.card)
            self._model = f"{model.card.label} (sha256 {model.sha256[:12]})"
            segmented = []
            for path in tiles:
                self._check_for_abort()
                segmented.append(self._segment(path, model))
        # One grid: its rotation from every tile, then each tile fitted at it.
        rotation = self._grid_rotation(segmented, classes, targeting)
        for tile in segmented:
            self._check_for_abort()
            sites += self._sites_in(tile, classes, targeting, rotation)
        self._drop_poor_tiles(sites)
        for site, number in zip(
            sites,
            number_squares(
                [_xy(s.square_position) for s in sites], targeting.geometry.pitch_m
            ),
        ):
            site.square = number
        kept = self._select(sites)
        # The record first: every site goes on the list before any lamella is
        # made, and the kept ones are marked with their lamella after.
        self._write(sites)
        warned = "; ".join(sorted(set(self._warnings)))
        if warned:
            # Outside what the model was trained on: the sites still count, and
            # the run says so.
            logger.warning("Find lamella sites: %s", warned)
            self.log_status_message(
                "MODEL_WARNING", f"Model run outside its trained range: {warned}"
            )
        added = self._add(kept) if self.config.add_lamellae else 0
        if self.config.add_lamellae:
            self._write(sites)
        self._draw(sites, targeting)
        what = f", {added} lamellae added" if self.config.add_lamellae else ""
        note = f"{len(kept)} sites in {len(tiles)} tiles{what}"
        if warned:
            note += f" (model outside its trained range: {warned})"
        self.completion_note = note

    def _segment(self, path: str, model: Any) -> _Tile:
        tile = FibsemImage.load(path)
        name = os.path.basename(path)
        meta = tile.metadata
        if meta is None or meta.pixel_size is None or meta.microscope_state is None:
            raise RuntimeError(f"{name} has no pixel size or stage position")
        if meta.image_settings.beam_type is not BeamType.ION:
            raise RuntimeError(f"{name} is not a FIB image")
        base = meta.microscope_state.stage_position
        seg = model.segment(tile)
        self._warnings += seg.warnings
        return _Tile(
            name=name,
            mask=seg.mask,
            pixel_size=float(meta.pixel_size.x),
            base=base,
            milling_angle=self.microscope.stage_movement.current_milling_angle(base),
        )

    def _grid_rotation(
        self, tiles: List[_Tile], classes: ClassIds, targeting: TargetingConfig
    ) -> Optional[float]:
        """The grid's rotation, from the tiles whose own fit is good enough to
        trust; None when none is, and each tile is fitted on its own."""
        fits = [
            bar_fit(t.mask, t.pixel_size, t.milling_angle, classes, targeting)
            for t in tiles
        ]
        good = [(r, d) for r, d in fits if d >= targeting.min_fit_dice]
        rotation = grid_rotation([r for r, _ in good], [d for _, d in good])
        if rotation is None:
            logger.warning("No tile fits the grid well; each is fitted on its own")
        else:
            self.log_status_message(
                "FIT",
                f"Grid at {rotation:.1f} deg from {len(good)} of {len(tiles)} tiles",
            )
        return rotation

    def _sites_in(
        self,
        tile: _Tile,
        classes: ClassIds,
        targeting: TargetingConfig,
        rotation: Optional[float],
    ) -> List[_Found]:
        px, base = tile.pixel_size, tile.base
        offsets = self._pattern_offsets(tile.mask.shape, px)
        self._offsets[tile.name] = offsets
        # Squares are capped across the whole grid (`_select`), not per tile.
        targeting = replace(targeting, max_per_square=0)
        if self.config.check_milling_patterns:
            targeting = replace(targeting, pattern_offsets_m=offsets)
        result = find_targets(
            tile.mask, px, tile.milling_angle, classes, targeting, rotation_deg=rotation
        )
        h, w = tile.mask.shape

        def stage(dx: float, dy: float) -> FibsemStagePosition:
            return self.microscope.stage_movement.project_stable_move(
                dx=dx, dy=dy, beam_type=BeamType.ION, base_position=base
            )

        found = []
        for c in result.candidates:
            square = None
            if c.square_pixel is not None:
                p = image_to_microscope_image_coordinates2(c.square_pixel, (h, w), px)
                square = stage(p.x, p.y)
            found.append(
                _Found(
                    tile=tile.name,
                    pixel=(c.pixel.x, c.pixel.y),
                    stage_position=stage(c.point.x, c.point.y),
                    score=c.score,
                    sub_scores=dict(c.sub_scores),
                    square=c.square,
                    rejection=c.rejection,
                    square_position=square,
                )
            )
        if result.fit_quality < targeting.min_fit_dice:
            logger.warning(
                "%s: the grid fits the model's bars poorly (fit %.2f); its sites "
                "are dropped",
                tile.name,
                result.fit_quality,
            )
        stem = os.path.splitext(tile.name)[0]
        bars = os.path.join(str(self.output_dir), f"{stem}_bars.png")
        _save_png(bars, (result.grid_mask > 0).astype(np.uint8) * 255)
        self.record_output(BARS_ROLE, bars)
        self._results[tile.name] = result
        self._px[tile.name] = px
        return found

    def _drop_poor_tiles(self, sites: List[_Found]) -> None:
        """Drop the sites of a tile whose grid fits far worse than the grid's
        other tiles: the grid is one, so a tile that disagrees is suspect."""
        if len(self._results) < 3:
            return
        median = float(np.median([r.fit_quality for r in self._results.values()]))
        for name, result in self._results.items():
            if result.fit_quality >= median - FIT_BELOW_MEDIAN:
                continue
            logger.warning(
                "%s: the grid fits it much worse than the other tiles (fit %.2f, "
                "median %.2f); its sites are dropped",
                name,
                result.fit_quality,
                median,
            )
            for c in result.candidates:
                if c.rejection is None:
                    c.rejection = POOR_GRID_FIT
            for s in sites:
                if s.tile == name and s.rejection is None:
                    s.rejection = POOR_GRID_FIT

    def _draw(self, sites: List[_Found], targeting: TargetingConfig) -> None:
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

    def _select(self, sites: List[_Found]) -> List[_Found]:
        """Best first: drop a site seen again in an overlapping tile, keep up
        to ``max_per_square`` in each grid square, then up to ``max_total``."""
        kept: List[_Found] = []
        per_square: Dict[Optional[int], int] = {}
        cap = self.config.max_per_square
        for s in sorted(
            (s for s in sites if s.rejection is None), key=lambda s: -s.score
        ):
            if any(
                _distance(s.stage_position, k.stage_position) < SAME_SITE_M
                for k in kept
            ):
                s.rejection = "seen_in_another_tile"
            elif cap and s.square is not None and per_square.get(s.square, 0) >= cap:
                s.rejection = SUPERSEDED
            elif self.config.max_total and len(kept) >= self.config.max_total:
                s.rejection = OVER_TOTAL
            else:
                kept.append(s)
                per_square[s.square] = per_square.get(s.square, 0) + 1
        return kept

    def _add(self, kept: List[_Found]) -> int:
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
        self, site: _Found, default: FibsemRectangle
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

    def _write(self, sites: List[_Found]) -> None:
        """Every candidate onto the grid's shared site list (``sites.yaml``,
        `fibsem.workflows.grid.sites`), rejected ones too. A site within
        SAME_SITE_M of one this task wrote before keeps that one's name, so a
        rerun updates its sites instead of adding them again."""
        root = str(self.experiment.path)
        before = read_sites(self.experiment, self.grid)
        mine = [b for b in before if _is_mine(b) and b.stage_position is not None]
        made = {b.name for b in before if _is_mine(b) and b.item_name}
        used = {b.name for b in before}
        next_number = 1
        entries = []
        taken = set()
        for site in sorted(sites, key=lambda x: -x.score):
            name = next(
                (
                    b.name
                    for b in mine
                    if b.name not in taken
                    and _distance(b.stage_position, site.stage_position) < SAME_SITE_M
                ),
                None,
            )
            while name is None:
                candidate = SITE_NAME.format(next_number)
                next_number += 1
                if candidate not in used | taken:
                    name = candidate
            taken.add(name)
            entry = self._site_entry(name, site, root)
            if name in made and not site.lamella:
                # A site that already has its lamella keeps it, and its status,
                # whatever this run makes of it.
                for key in ("status", "item_name"):
                    entry.pop(key)
                entry["metadata"].pop("reference")
            entries.append(entry)
        answer = set_sites(self.experiment, self.grid, entries, source=SITES_SOURCE)
        self.record_output(SITES_ROLE, answer["path"])

    def _site_entry(self, name: str, site: _Found, root: str) -> Dict[str, Any]:
        """*site* as a `SiteCandidate`'s fields, for `set_sites`."""
        if site.rejection is not None:
            state = "dropped"
        else:
            state = "kept" if site.lamella else "waiting"
        reference = None
        if site.lamella:
            lamella = self.experiment.get_lamella_by_name(site.lamella)
            path = os.path.join(str(lamella.path), SITE_REFERENCE_FILENAME)
            if os.path.isfile(path):
                reference = os.path.relpath(path, root)
        return {
            "name": name,
            "stage_position": {
                k: getattr(site.stage_position, k)
                for k in ("x", "y", "z", "r", "t", "coordinate_system")
            },
            "status": {
                "state": state,
                "actor": SITES_SOURCE,
                "score": min(1.0, max(0.0, float(site.score))),
                "reason": site.rejection,
            },
            "item_name": site.lamella,
            "metadata": {
                FINDER_KEY: SITES_SOURCE,
                "sub_scores": {k: float(v) for k, v in site.sub_scores.items()},
                "overview": os.path.relpath(self._tile_paths[site.tile], root),
                "pixel": [float(v) for v in site.pixel],
                "square": site.square,
                "reference": reference,
                "note": f"found with {self._model}",
            },
        }


def _is_mine(site: SiteCandidate) -> bool:
    """Whether this task found *site*: its mark, or, on a list written before
    the mark, its actor."""
    finder = site.metadata.get(FINDER_KEY)
    return finder == SITES_SOURCE or (
        finder is None and site.status.actor == SITES_SOURCE
    )


def _save_png(path: str, picture: np.ndarray) -> None:
    if not cv2.imwrite(path, picture):
        raise RuntimeError(f"Could not save {path}")


def _xy(p: Optional[FibsemStagePosition]) -> Optional[Tuple[float, float]]:
    return None if p is None else (float(p.x), float(p.y))


def _distance(a: FibsemStagePosition, b: FibsemStagePosition) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)
