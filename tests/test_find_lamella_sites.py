import json

import numpy as np
import pytest
from skimage.measure import label, regionprops

from fibsem.analysis.sites.lamella import GridGeometry, template_library
from fibsem.structures.image import FibsemImage
from fibsem.structures.settings import FibsemStagePosition, MicroscopeState, Point
from fibsem.tools.find_lamella_sites import main

PX = 0.5e-6


def _save_tile(folder, name, with_metadata=True):
    """A tile of a rendered grid with one cell in a whole square, and its mask."""
    grid = template_library(PX, GridGeometry(), 15).render(10)
    y, x = (grid.shape[0] - 200) // 2, (grid.shape[1] - 400) // 2
    grid = grid[y : y + 200, x : x + 400]
    mask = np.where(grid > 0, 2, 0).astype(np.uint8)
    square = min(
        regionprops(label(grid == 0, connectivity=1)),
        key=lambda r: abs(r.centroid[0] - 100) + abs(r.centroid[1] - 200),
    )
    cy, cx = (int(v) for v in square.centroid)
    yy, xx = np.ogrid[:200, :400]
    mask[(yy - cy) ** 2 + (xx - cx) ** 2 <= 64] = 1
    image = FibsemImage.generate_blank_image(
        resolution=(400, 200), pixel_size=Point(PX, PX)
    )
    image.data = (mask * 60).astype(np.uint8)
    if with_metadata:
        image.metadata.microscope_state = MicroscopeState(
            stage_position=FibsemStagePosition(x=1e-3, y=0, z=0, r=0, t=0.5)
        )
    else:
        image.metadata = None
    image.save(str(folder / "tiles" / name))
    np.save(folder / "masks" / name.replace(".tif", ".npy"), mask)
    return cy, cx


def test_sites_are_written_for_each_tile(tmp_path):
    (tmp_path / "tiles").mkdir()
    (tmp_path / "masks").mkdir()
    cy, cx = _save_tile(tmp_path, "a.tif")
    out = tmp_path / "out"
    code = main(
        [
            str(out),
            str(tmp_path / "tiles"),
            "--milling-angle",
            "15",
            "--masks",
            str(tmp_path / "masks"),
            "--classes",
            "target=1,grid_bar=2",
        ]
    )
    assert code == 0
    tile = json.loads((out / "sites.json").read_text())["tiles"][0]
    assert tile["stage_position"]["x"] == pytest.approx(1e-3)
    kept = [s for s in tile["sites"] if s["rejection"] is None]
    assert len(kept) == 1
    assert kept[0]["pixel"] == pytest.approx([cx, cy], abs=1)
    assert (out / "a_sites.png").is_file()


def test_bad_arguments_say_what_is_missing(tmp_path):
    (tmp_path / "tiles").mkdir()
    (tmp_path / "masks").mkdir()
    _save_tile(tmp_path, "a.tif", with_metadata=False)
    args = [str(tmp_path / "out"), str(tmp_path / "tiles"), "--milling-angle", "15"]
    with pytest.raises(SystemExit, match="either --model or --masks"):
        main(args)
    with pytest.raises(SystemExit, match="needs target= and grid_bar="):
        main(args + ["--masks", str(tmp_path / "masks"), "--classes", "target=1"])
    with pytest.raises(SystemExit, match="no pixel size"):
        main(
            args
            + ["--masks", str(tmp_path / "masks"), "--classes", "target=1,grid_bar=2"]
        )
