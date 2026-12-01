import json

import cv2
import numpy as np
import pytest
import tifffile
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from fibsem.analysis.tools import ImageRefused, ImageTools  # noqa: E402
from fibsem.inference import (  # noqa: E402
    CARD_FILENAME,
    CardError,
    Runtime,
    library,  # noqa: E402
)
from fibsem.inference.tools import ModelTools  # noqa: E402
from fibsem.server.app_routes import build_models_router  # noqa: E402
from tests.test_inference import _square, _write_model  # noqa: E402


def _version(folder, version):
    card = json.loads((folder / CARD_FILENAME).read_text())
    card["version"] = version
    (folder / CARD_FILENAME).write_text(json.dumps(card))
    return folder


@pytest.fixture
def setup(tmp_path):
    models = tmp_path / "models"
    _write_model(models / "bright")
    (models / "broken").mkdir()
    (models / "broken" / CARD_FILENAME).write_text("{}")
    (models / "notes").mkdir()  # no card: not a model, not refused
    experiment = tmp_path / "experiment"
    (experiment / "grid").mkdir(parents=True)
    tifffile.imwrite(experiment / "grid" / "tile.tif", _square())
    tools = ModelTools(
        ImageTools(lambda: str(experiment)), lambda: str(models), Runtime(idle_s=5)
    )
    return tools, models, experiment


def test_the_folder_lists_its_models_and_the_cards_it_cant_read(setup):
    tools, models, _ = setup
    answer = tools.list_models()
    assert [m["label"] for m in answer.models] == ["bright@1"]
    model = answer.models[0]
    assert model["loaded"] is False
    assert {c["role"] for c in model["classes"]} == {None, "target"}
    assert [r["path"] for r in answer.refused] == [str(models / "broken")]
    assert library.scan(str(models / "missing"))["models"] == []


def test_a_model_is_named_by_its_card_or_its_path(setup, tmp_path):
    _, models, _ = setup
    folder = str(models)
    assert library.resolve("bright", folder) == str(models / "bright")
    assert library.resolve("bright@1", folder) == str(models / "bright")
    assert library.resolve(str(models / "bright"), folder) == str(models / "bright")
    _version(_write_model(models / "bright-2"), "2")
    # Its folder's name says which one; the card's name alone can't.
    assert library.resolve("bright", folder) == str(models / "bright")
    (models / "bright").rename(models / "bright-1")
    assert library.resolve("bright", folder) == str(models / "bright-2")  # newest
    _version(_write_model(models / "bright-10"), "10")
    assert library.resolve("bright", folder) == str(models / "bright-10")
    assert library.resolve("bright@2", folder) == str(models / "bright-2")
    with pytest.raises(CardError, match=r"no model 'dim'.*installed: bright@1"):
        library.resolve("dim", folder)


def test_a_model_is_named_by_its_folder(setup):
    _, models, _ = setup
    _version(_write_model(models / "grid-cells"), "2026.12.01")
    folder = str(models)
    assert library.resolve("grid-cells", folder) == str(models / "grid-cells")
    with pytest.raises(CardError, match="no model 'notes'"):
        library.resolve("notes", folder)  # a subfolder with no card


def test_the_runtime_takes_a_name_from_the_preferences_models_folder(
    setup, monkeypatch
):
    from types import SimpleNamespace

    _, models, _ = setup
    prefs = SimpleNamespace(shared=SimpleNamespace(models_folder=str(models)))
    monkeypatch.setattr(library, "load_user_preferences", lambda: prefs)
    assert library.locate("bright") == str(models / "bright")
    runtime = Runtime(idle_s=5)
    with runtime.lease("bright") as model:
        assert model.card.folder == str(models / "bright")
    assert runtime.unload("bright") == ["bright@1"]


def test_the_default_folder_is_under_the_state_folder():
    assert library.models_folder("") == library.default_folder()
    assert library.default_folder().endswith("models")
    assert library.models_folder("~/elsewhere").endswith("elsewhere")


def test_a_saved_image_is_segmented_and_its_mask_saved_beside_it(setup):
    tools, _, experiment = setup
    answer = tools.segment_image("grid/tile.tif", "bright")
    assert answer.model["model"] == "bright" and len(answer.model["sha256"]) == 64
    cell = next(c for c in answer.classes if c["name"] == "cell")
    assert cell["pixels"] == 24 * 30 and cell["role"] == "target"
    assert sum(c["pixels"] for c in answer.classes) == 64 * 80
    mask = cv2.imread(answer.mask, cv2.IMREAD_UNCHANGED)
    assert mask.shape == (64, 80) and set(np.unique(mask)) == {0, 5}
    assert answer.path.startswith(str(experiment / "grid" / "drawn"))
    assert answer.plot["image_b64_jpeg"]
    assert tools.list_models().loaded == ["bright@1"]


def test_an_unknown_model_or_image_is_refused_with_the_reason(setup):
    tools, _, _ = setup
    with pytest.raises(ImageRefused, match="installed: bright@1"):
        tools.segment_image("grid/tile.tif", "dim")
    with pytest.raises(ImageRefused):
        tools.segment_image("grid/none.tif", "bright")


def test_a_model_outside_the_models_folder_is_refused(setup, tmp_path):
    tools, _, _ = setup
    _write_model(tmp_path / "elsewhere")
    with pytest.raises(ImageRefused, match="outside the models folder"):
        tools.segment_image("grid/tile.tif", str(tmp_path / "elsewhere"))


def test_a_card_whose_class_count_is_not_the_model_s_is_refused(setup):
    tools, models, _ = setup
    folder = models / "bright"
    card = json.loads((folder / CARD_FILENAME).read_text())
    card["classes"].append({"id": 9, "name": "extra"})
    (folder / CARD_FILENAME).write_text(json.dumps(card))
    with pytest.raises(ImageRefused, match="2 output channels.*3 classes"):
        tools.segment_image("grid/tile.tif", "bright")


def test_unloading_frees_one_model_or_every_idle_one(setup):
    tools, _, _ = setup
    tools.segment_image("grid/tile.tif", "bright")
    with pytest.raises(ImageRefused, match="not loaded"):
        tools.unload("dim")
    answer = tools.unload("bright")
    assert answer.unloaded == ["bright@1"] and answer.loaded == []
    tools.segment_image("grid/tile.tif", "bright")
    assert tools.unload().unloaded == ["bright@1"]


def test_the_routes_answer(setup):
    tools, _, _ = setup
    app = FastAPI()
    app.include_router(build_models_router(tools))
    client = TestClient(app)
    listed = client.get("/models")
    assert listed.status_code == 200, listed.text
    assert listed.json()["models"][0]["label"] == "bright@1"
    segmented = client.post(
        "/experiment/models/segment", json={"path": "grid/tile.tif", "model": "bright"}
    )
    assert segmented.status_code == 200, segmented.text
    assert segmented.json()["mask"].endswith("-mask.png")
    refused = client.post(
        "/experiment/models/segment", json={"path": "grid/tile.tif", "model": "dim"}
    )
    assert refused.status_code == 422 and "installed" in refused.text
    unloaded = client.post("/models/unload", json={})
    assert unloaded.json()["unloaded"] == ["bright@1"]


def _sites_model(folder):
    """Three classes off the intensity of `_save_tile`'s tiles (0, 60, 120):
    background, cell (target) and bar (grid_bar)."""
    from onnx import TensorProto, helper, save

    folder.mkdir(parents=True)
    w = helper.make_tensor("w", TensorProto.FLOAT, [3, 1, 1, 1], [-1.0, 0.0, 1.0])
    b = helper.make_tensor("b", TensorProto.FLOAT, [3], [30.0, 0.0, -90.0])
    node = helper.make_node("Conv", ["image", "w", "b"], ["logits"])
    graph = helper.make_graph(
        [node],
        "intensity",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["n", 1, "h", "w"])],
        [
            helper.make_tensor_value_info(
                "logits", TensorProto.FLOAT, ["n", 3, "h", "w"]
            )
        ],
        initializer=[w, b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    save(model, str(folder / "model.onnx"))
    card = {
        "format": 1,
        "name": "sites",
        "version": "1",
        "task": "semantic_segmentation",
        "backend": "onnx",
        "file": "model.onnx",
        "classes": [
            {"id": 0, "name": "background"},
            {"id": 1, "name": "cell", "role": "target"},
            {"id": 2, "name": "bar", "role": "grid_bar"},
        ],
        "input": {"channels": 1, "normalise": "none", "beams": ["ION"]},
        "plan": {"kind": "whole"},
    }
    (folder / CARD_FILENAME).write_text(json.dumps(card))


def test_sites_are_found_on_one_saved_fib_image(setup):
    from fibsem.structures.settings import BeamType
    from tests.test_find_lamella_sites import _save_tile

    tools, models, experiment = setup
    _sites_model(models / "sites")
    for sub in ("tiles", "masks"):
        (experiment / sub).mkdir()
    cy, cx = _save_tile(experiment, "a.tif")
    path = experiment / "tiles" / "a.tif"
    from fibsem.structures.image import FibsemImage

    image = FibsemImage.load(str(path))
    image.metadata.image_settings.beam_type = BeamType.ION
    image.save(str(path))

    with pytest.raises(ImageRefused, match="milling_angle_deg"):
        tools.find_lamella_sites("tiles/a.tif", "sites")
    answer = tools.find_lamella_sites("tiles/a.tif", "sites", milling_angle_deg=15)
    assert answer.accepted == 1 and answer.fit["dice"] > 0.9
    best = answer.sites[0]
    assert best["rejection"] is None
    assert best["pixel"] == pytest.approx([cx, cy], abs=1)
    assert "stage_position" in best  # this blank image has no stage geometry
    bars = cv2.imread(answer.bars, cv2.IMREAD_GRAYSCALE)
    assert bars.shape == (200, 400) and bars.max() == 255
    assert answer.path.endswith(".png") and answer.plot["image_b64_jpeg"]
    # A model without a grid_bar class can't find sites.
    with pytest.raises(ImageRefused, match="grid_bar"):
        tools.find_lamella_sites("tiles/a.tif", "bright", milling_angle_deg=15)
