import json
import time

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto, helper  # noqa: E402

from fibsem.inference import (  # noqa: E402
    CARD_FILENAME,
    BackendUnavailable,
    CardError,
    Runtime,
    backend_classes,
    load_card,
)
from fibsem.inference.backends import normalise  # noqa: E402
from fibsem.inference.card import card_from_dict  # noqa: E402


def _write_model(folder, plan=None, classes=None, beams=("ION",), pixel_range=None):
    """A 1x1 convolution: channel 0 = -x, channel 1 = +x, so after z-scoring
    pixels brighter than the image's mean are class 1."""
    folder.mkdir(parents=True, exist_ok=True)
    w = helper.make_tensor("w", TensorProto.FLOAT, [2, 1, 1, 1], [-1.0, 1.0])
    b = helper.make_tensor("b", TensorProto.FLOAT, [2], [0.0, 0.0])
    node = helper.make_node("Conv", ["image", "w", "b"], ["logits"])
    graph = helper.make_graph(
        [node],
        "pointwise",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, ["n", 1, "h", "w"])],
        [
            helper.make_tensor_value_info(
                "logits", TensorProto.FLOAT, ["n", 2, "h", "w"]
            )
        ],
        initializer=[w, b],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(folder / "model.onnx"))
    card = {
        "format": 1,
        "name": "bright",
        "version": "1",
        "task": "semantic_segmentation",
        "backend": "onnx",
        "file": "model.onnx",
        "classes": classes
        or [
            {"id": 0, "name": "background"},
            {"id": 5, "name": "cell", "role": "target"},
        ],
        "input": {"channels": 1, "normalise": "zscore", "beams": list(beams)},
        "plan": plan or {"kind": "whole"},
    }
    if pixel_range:
        card["input"]["pixel_size_m"] = pixel_range
    (folder / CARD_FILENAME).write_text(json.dumps(card))
    return folder


def _square(h=64, w=80):
    img = np.full((h, w), 10, dtype=np.uint8)
    img[16:40, 20:50] = 200
    return img


def test_classes_come_from_the_card_by_role_or_name(tmp_path):
    folder = _write_model(tmp_path)
    img = _square()
    result = Runtime().segment(str(folder), img)
    assert set(np.unique(result.mask)) == {0, 5}
    assert result.mask_for("target").sum() == 24 * 30
    assert (result.mask_for("cell") == result.mask_for("target")).all()
    with pytest.raises(KeyError, match="no class 'crack'"):
        result.mask_for("crack")


def test_windows_blend_to_the_whole_image_answer(tmp_path):
    whole = _write_model(tmp_path / "whole")
    windows = _write_model(
        tmp_path / "windows", plan={"kind": "window", "window": [32, 32]}
    )
    a = Runtime().segment(str(whole), _square(70, 90))
    b = Runtime().segment(str(windows), _square(70, 90))
    assert (a.mask == b.mask).all()


def test_an_image_smaller_than_the_window_is_padded(tmp_path):
    folder = _write_model(tmp_path, plan={"kind": "window", "window": [128, 128]})
    result = Runtime().segment(str(folder), _square(64, 80), probabilities=True)
    assert result.mask.shape == (64, 80)
    assert result.probabilities.shape == (2, 64, 80)
    np.testing.assert_allclose(result.probabilities.sum(axis=0), 1.0, rtol=1e-5)


def test_the_result_names_the_model_and_its_file(tmp_path):
    folder = _write_model(tmp_path)
    p = Runtime().segment(str(folder), _square()).provenance()
    assert p["model"] == "bright" and p["version"] == "1" and len(p["sha256"]) == 64


def test_a_wrong_beam_or_pixel_size_is_a_warning(tmp_path):
    folder = _write_model(tmp_path, pixel_range=[1e-8, 1e-7])
    result = Runtime().segment(
        str(folder), _square(), pixel_size_m=5e-7, beam="ELECTRON"
    )
    assert len(result.warnings) == 2


def test_file_folder_and_card_paths_are_one_model(tmp_path):
    folder = _write_model(tmp_path)
    rt = Runtime()
    with rt.lease(str(folder)) as a, rt.lease(str(folder / "model.onnx")) as b:
        with rt.lease(str(folder / CARD_FILENAME)) as c:
            assert a is b is c
    assert rt.loaded() == ["bright@1"]


def _wait_until(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_an_idle_model_is_unloaded_but_never_while_leased(tmp_path):
    folder = _write_model(tmp_path)
    rt = Runtime(idle_s=0.05)
    with rt.lease(str(folder)):
        rt.segment(
            str(folder), _square()
        )  # a nested short lease ends inside the long one
        time.sleep(0.2)
        assert rt.loaded() == ["bright@1"]
    assert _wait_until(lambda: rt.loaded() == [])


def test_loading_past_the_cap_unloads_the_least_recent_idle_model(tmp_path):
    a = _write_model(tmp_path / "a")
    b = _write_model(tmp_path / "b")
    rt = Runtime(max_models=1)
    rt.segment(str(a), _square())
    rt.segment(str(b), _square())
    assert len(rt.loaded()) == 1
    assert rt.unload() == ["bright@1"]
    assert rt.loaded() == []


def test_card_problems_are_refused_with_the_reason(tmp_path):
    with pytest.raises(CardError, match="no model.json"):
        load_card(str(tmp_path))
    folder = _write_model(
        tmp_path, classes=[{"id": 1, "name": "a"}, {"id": 1, "name": "b"}]
    )
    with pytest.raises(CardError, match="class ids repeat"):
        load_card(str(folder))
    (folder / "model.onnx").unlink()
    (folder / CARD_FILENAME).write_text(json.dumps({"task": "detection"}))
    with pytest.raises(CardError, match="task 'detection' is not supported"):
        load_card(str(folder))


def test_onnx_is_built_in_and_an_unknown_backend_says_what_exists(tmp_path):
    assert "onnx" in backend_classes()
    folder = _write_model(tmp_path)
    card = json.loads((folder / CARD_FILENAME).read_text())
    card["backend"] = "nope"
    (folder / CARD_FILENAME).write_text(json.dumps(card))
    with pytest.raises(BackendUnavailable, match="available: onnx"):
        Runtime().segment(str(folder), _square())


def test_clip_zscore_clips_outliers_before_scaling():
    image = np.zeros((10, 10), dtype=np.float32)
    image[0, 0] = 1000.0  # one hot pixel
    plain = normalise(image, "zscore")
    clipped = normalise(image, "clip_zscore", clip_std=3.0)
    assert clipped[0, 0] < plain[0, 0]
    assert clipped[0, 0] == pytest.approx(3.0, abs=1e-4)
    assert clipped[5, 5] == pytest.approx(plain[5, 5])


def test_a_resized_plan_answers_at_the_image_s_own_size(tmp_path):
    folder = _write_model(
        tmp_path / "m", plan={"kind": "whole", "resize_long_side": 40}
    )
    card = load_card(str(folder))
    assert card.plan.resize_long_side == 40
    assert card_from_dict(card.to_dict(), str(folder)).plan.resize_long_side == 40
    image = _square()
    result = Runtime(idle_s=1).segment(str(folder), image)
    assert result.mask.shape == image.shape
    # The bright square survives the round trip, away from its edges.
    assert (result.mask[20:36, 24:46] == 5).all()
    assert (result.mask[50:, :] == 0).all()


def test_a_clip_card_keeps_its_clip_and_refuses_a_bad_one(tmp_path):
    folder = _write_model(tmp_path / "m")
    data = json.loads((folder / CARD_FILENAME).read_text())
    data["input"].update(normalise="clip_zscore", clip_std=2.5)
    card = card_from_dict(data, str(folder))
    assert card.input.clip_std == 2.5
    assert card.to_dict()["input"]["clip_std"] == 2.5
    data["input"]["clip_std"] = 0
    with pytest.raises(CardError):
        card_from_dict(data, str(folder))


def test_a_result_plots_its_mask_with_the_class_names(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    _write_model(tmp_path / "m")
    result = Runtime().segment(str(tmp_path / "m"), _square())
    fig = result.plot()
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert labels == ["cell (target)"]


def test_a_class_s_colour_comes_from_its_card(tmp_path):
    from fibsem.inference.drawing import colours

    card = card_from_dict(
        {
            "name": "m",
            "version": "1",
            "task": "semantic_segmentation",
            "file": "model.onnx",
            "classes": [
                {"id": 0, "name": "background"},
                {"id": 1, "name": "cell", "color": "#FF0080"},
                {"id": 2, "name": "bar"},
            ],
        }
    )
    assert colours(card) == {1: (255, 0, 128), 2: (80, 160, 255)}
    assert card.to_dict()["classes"][1]["color"] == "#ff0080"
    with pytest.raises(CardError, match="not #rrggbb"):
        card_from_dict(
            {**card.to_dict(), "classes": [{"id": 0, "name": "x", "color": "red"}]}
        )
