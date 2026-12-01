# ruff: noqa: E402  (the repo import comes before the fibsem imports on purpose)
"""Render the figures for docs/finding-lamella-sites.md from a simulator run.

The Arctis simulator acquires a FIB overview at the milling angle, and Find
Lamella Sites runs on its tiles as it would on the microscope. The model is a
fake one: the simulator's own labels for each tile, read at the tile's stage
position, so the figures show the task and not a network. Run from the repo
root:

    python docs/developers/render_lamella_sites_examples.py
"""

import contextlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Tuple

# render the code this file lives with, not an installed copy elsewhere
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import cv2
import numpy as np
import yaml
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import fibsem.config as cfg
from fibsem import utils
from fibsem.analysis.sites.lamella import TOO_SMALL
from fibsem.applications.autolamella.structures import (
    AutoLamellaTaskProtocol,
    Experiment,
)
from fibsem.applications.autolamella.workflows import grid_sites
from fibsem.applications.autolamella.workflows.grid_sites import (
    BARS_ROLE,
    SITE_REFERENCE_FILENAME,
    FindLamellaSitesGridTaskConfig,
)
from fibsem.drivers.demo.sim import labels as sim_labels
from fibsem.imaging.drawing import draw_scalebar
from fibsem.inference.drawing import PALETTE
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import (
    BeamType,
    ImageSettings,
    OverviewAcquisitionSettings,
)
from fibsem.theme.plots import DARK, plot_theme
from fibsem.workflows.grid import BeamOverviewGridTaskConfig
from fibsem.workflows.grid.manager import GridTaskManager
from fibsem.workflows.grid.sites import read_sites
from fibsem.workflows.outputs import item_outputs

OUT = ROOT / "docs" / "img" / "lamella-sites"
HFW = 100e-6
RES = 1024
TILES = 3
OVERVIEW = "FIB overview"
FIND = "Find sites"
# The simulator's class ids, by the role a model's card would give them.
SIM_CLASSES = {"target": 3, "grid_bar": 2, "contamination": 7, "crack": 6}
CLASS_LABELS = {
    "target": "cell (target)",
    "grid_bar": "grid bar",
    "contamination": "contamination",
    "crack": "crack",
}
DPI = 110


class _Card:
    label = "sim-labels@1"

    def class_id(self, key):
        return SIM_CLASSES[key]


class _Segmentation:
    def __init__(self, mask):
        self.mask = mask
        self.warnings = []


class FakeModel:
    """The simulator's labels for a tile, standing in for a model."""

    card = _Card()
    sha256 = "0" * 64

    def __init__(self, microscope):
        self.microscope = microscope

    def segment(self, tile):
        self.microscope.stage_movement.safe_absolute_stage_movement(
            tile.metadata.microscope_state.stage_position
        )
        found = sim_labels.of(self.microscope, BeamType.ION, HFW, (RES, RES))
        return _Segmentation(found.classes)


def _microscope(folder: Path):
    """The Arctis simulator with its grid turned, more cells, and its stage
    error off, so the figures are the same every run."""
    with open(
        os.path.join(cfg.SHIPPED_CONFIG_PATH, "sim-arctis-configuration.yaml")
    ) as f:
        config = yaml.safe_load(f)
    config["sim"]["sample"]["grid_rotation"] = 12
    config["sim"]["stage_error"]["enabled"] = False
    # more cells than the shipped scene, so each tile has sites to show
    config["sim"]["sample"]["rpe_density"] = 8.0
    path = folder / "sim.yaml"
    path.write_text(yaml.safe_dump(config))
    microscope, _ = utils.setup_session(
        manufacturer="Demo",
        ip_address="localhost",
        config_path=str(path),
        setup_logging=False,
    )
    return microscope


def _experiment(folder: Path, microscope) -> Experiment:
    exp = Experiment(path=folder, name="exp")
    (folder / "exp").mkdir()
    exp.task_protocol = AutoLamellaTaskProtocol()
    overview = OverviewAcquisitionSettings(
        image_settings=ImageSettings(
            resolution=(RES, RES), hfw=HFW, beam_type=BeamType.ION, dwell_time=1e-6
        ),
        nrows=1,
        ncols=TILES,
    )
    exp.grid_protocol.add(
        BeamOverviewGridTaskConfig(
            task_name=OVERVIEW, orientation="MILLING", settings=overview
        )
    )
    exp.grid_protocol.add(FindLamellaSitesGridTaskConfig(task_name=FIND, model="fake"))
    exp.sync_grids_from_inventory(microscope.sample_handling)
    return exp


def _save(fig, name: str) -> None:
    # The docs site copies every page's pictures into one folder, so the names
    # carry the page's.
    fig.savefig(OUT / f"lamella-sites-{name}.png", dpi=DPI)
    print("wrote", name)


def _grey(data: np.ndarray) -> np.ndarray:
    """The tile as float RGB 0-255, stretched between its 1st and 99th
    percentiles."""
    lo, hi = np.percentile(data, (1, 99))
    grey = np.clip((data - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
    return np.repeat(grey[..., None], 3, axis=2).astype(np.float32)


def _scaled(rgb: np.ndarray, px: float) -> np.ndarray:
    """*rgb* as 8-bit, with a scale bar drawn last so nothing tints it, sized
    to the image (a 1024 pixel tile, or a crop of one)."""
    k = rgb.shape[1] / 1024
    return draw_scalebar(
        rgb.astype(np.uint8),
        px,
        font_scale=max(0.4, 1.0 * k),
        bar_height=max(3, int(10 * k)),
        margin=max(6, int(24 * k)),
    )


def _colour(class_id: int) -> Tuple[float, float, float]:
    """A class's colour, as the model tools draw it."""
    ids = sorted(SIM_CLASSES.values())
    return tuple(v / 255 for v in PALETTE[ids.index(class_id) % len(PALETTE)])


def _segmentation(microscope, tile: FibsemImage) -> None:
    """One tile, and the fake model's classes over it."""
    px = float(tile.metadata.pixel_size.x)
    mask = FakeModel(microscope).segment(tile).mask
    painted = _grey(tile.data)
    for class_id in SIM_CLASSES.values():
        on = mask == class_id
        painted[on] = 0.55 * painted[on] + 0.45 * np.array(_colour(class_id)) * 255
    with plot_theme(DARK) as theme:
        fig = Figure(figsize=(12, 6.6), layout="constrained")
        axs = fig.subplots(1, 2)
        axs[0].imshow(_scaled(_grey(tile.data), px))
        axs[0].set_title(
            "A FIB tile at the milling angle", color=theme.text_strong, fontsize=15
        )
        axs[1].imshow(_scaled(painted, px))
        axs[1].set_title("The model's classes", color=theme.text_strong, fontsize=15)
        for ax in axs:
            ax.axis("off")
        fig.legend(
            handles=[
                Patch(color=_colour(SIM_CLASSES[role]), label=label)
                for role, label in CLASS_LABELS.items()
            ],
            loc="outside lower center",
            ncols=len(CLASS_LABELS),
            fontsize=14,
            frameon=False,
        )
        _save(fig, "segmentation")


def _tile_sites(ax, theme, tile: str, sites, exp: Experiment, grid) -> None:
    """One tile with the task's fitted bars, kept sites boxed and named, and
    dropped ones crossed (fragments too small to be cells left out)."""
    image = FibsemImage.load(tile)
    px = float(image.metadata.pixel_size.x)
    rgb = _grey(image.data)
    stem = os.path.splitext(os.path.basename(tile))[0]
    bars_path = next(
        p for p in item_outputs(exp, grid, BARS_ROLE) if f"{stem}_bars" in p
    )
    bars = cv2.imread(bars_path, cv2.IMREAD_GRAYSCALE) > 0
    bar = np.array(_colour(SIM_CLASSES["grid_bar"])) * 255
    rgb[bars] = 0.65 * rgb[bars] + 0.35 * bar
    ax.imshow(_scaled(rgb, px))
    config = FindLamellaSitesGridTaskConfig()
    w, h = config.lamella_width / px, config.lamella_height / px
    kept = dropped = 0
    for site in sites:
        x, y = site.metadata["pixel"]
        if site.item_name:
            kept += 1
            ax.add_patch(
                Rectangle(
                    (x - w / 2, y - h / 2),
                    w,
                    h,
                    fill=False,
                    edgecolor=theme.good,
                    linewidth=2.5,
                )
            )
            right = x < image.data.shape[1] * 0.7
            ax.text(
                x + w / 2 + 12 if right else x - w / 2 - 12,
                y - h / 2,
                f"{site.item_name}\n{site.name}",
                color=theme.good,
                fontsize=13,
                va="top",
                ha="left" if right else "right",
                bbox=theme.label_box(),
            )
        elif site.status.reason != TOO_SMALL:
            dropped += 1
            ax.plot(x, y, "x", color=theme.bad, markersize=13, markeredgewidth=3)
    ax.set_title(
        f"{kept} kept, {dropped} dropped", color=theme.text_strong, fontsize=15
    )
    ax.axis("off")


def _sites(exp: Experiment, grid, tiles) -> None:
    """The two tiles with the most kept sites, as the task found them."""
    sites = read_sites(exp, grid)

    def on(tile):
        name = os.path.basename(tile)
        return [s for s in sites if os.path.basename(s.metadata["overview"]) == name]

    best = sorted(tiles, key=lambda t: -sum(1 for s in on(t) if s.item_name))[:2]
    with plot_theme(DARK) as theme:
        fig = Figure(figsize=(12, 6.8), layout="constrained")
        for ax, tile in zip(fig.subplots(1, len(best)), sorted(best)):
            _tile_sites(ax, theme, tile, on(tile), exp, grid)
        fig.legend(
            handles=[
                Patch(color=_colour(SIM_CLASSES["grid_bar"]), label="fitted grid bars"),
                Line2D(
                    [],
                    [],
                    color=theme.good,
                    linewidth=2.5,
                    label="kept: the lamella box, and the lamella made from it",
                ),
                Line2D(
                    [],
                    [],
                    color=theme.bad,
                    marker="x",
                    linestyle="none",
                    markersize=10,
                    markeredgewidth=2.5,
                    label="dropped: on a bar, near the edge, too large",
                ),
            ],
            loc="outside lower center",
            ncols=3,
            fontsize=13,
            frameon=False,
        )
        _save(fig, "sites")


def _references(exp: Experiment, grid) -> None:
    """The crop saved with each new lamella, that Setup aligns back to."""
    lamellae = exp.get_lamellae_for_grid(grid)[:4]
    with plot_theme(DARK) as theme:
        fig = Figure(figsize=(3.2 * len(lamellae), 3.6), layout="constrained")
        for ax, lamella in zip(np.atleast_1d(fig.subplots(1, len(lamellae))), lamellae):
            crop = FibsemImage.load(
                os.path.join(str(lamella.path), SITE_REFERENCE_FILENAME)
            )
            ax.imshow(_scaled(_grey(crop.data), float(crop.metadata.pixel_size.x)))
            ax.set_title(lamella.name, color=theme.text_strong, fontsize=15)
            ax.axis("off")
        _save(fig, "references")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        microscope = _microscope(folder)

        class Runtime:
            @contextlib.contextmanager
            def lease(self, path):
                yield FakeModel(microscope)

        grid_sites.default_runtime = lambda: Runtime()
        exp = _experiment(folder, microscope)
        grid = exp.grids[0]
        GridTaskManager(microscope, exp).run([OVERVIEW, FIND], [grid.name])
        run = grid.task_history[-1]
        print(f"{run.name}: {run.status.name} {run.status_message}")

        tiles = sorted(
            p
            for p in item_outputs(exp, grid, "overview_fib_tiles")
            if p.endswith((".tif", ".tiff"))
        )
        _segmentation(microscope, FibsemImage.load(tiles[len(tiles) // 2]))
        _sites(exp, grid, tiles)
        _references(exp, grid)
        kept = [s for s in read_sites(exp, grid) if s.item_name]
        print(f"{len(kept)} lamellae from {len(tiles)} tiles")
        print(sorted((s.status.reason or "kept") for s in read_sites(exp, grid)))
        microscope.disconnect()


if __name__ == "__main__":
    main()
