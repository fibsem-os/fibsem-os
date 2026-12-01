"""Exporting a segmentation_models_pytorch model to ONNX with its card."""

import json

import numpy as np
import pytest

from fibsem.inference.export_smp import (
    card_for,
    load_preprocess,
    main,
    parse_classes,
    state_dict,
)


def test_a_class_may_carry_its_colour():
    classes = parse_classes(["background", "bar=grid_bar:#E6A028", "cell:#03ff76"])
    assert [(c.name, c.role, c.color) for c in classes] == [
        ("background", None, None),
        ("bar", "grid_bar", "#e6a028"),
        ("cell", None, "#03ff76"),
    ]
    with pytest.raises(SystemExit, match="#rrggbb"):
        parse_classes(["cell=target:green"])


def test_classes_are_named_per_channel_with_optional_roles():
    classes = parse_classes(["background", "bar=grid_bar", "cell=target"])
    assert [(c.id, c.name, c.role) for c in classes] == [
        (0, "background", None),
        (1, "bar", "grid_bar"),
        (2, "cell", "target"),
    ]
    with pytest.raises(SystemExit):
        parse_classes([])
    with pytest.raises(SystemExit):
        parse_classes(["a", "a"])


def test_weights_are_found_in_a_checkpoint_without_the_parallel_prefix():
    weights = {"module.encoder.w": 1, "decoder.b": 2}
    for checkpoint in (weights, {"state_dict": weights}, {"model": weights}):
        assert state_dict(checkpoint) == {"encoder.w": 1, "decoder.b": 2}
    with pytest.raises(SystemExit):
        state_dict([1, 2])


def test_the_card_runs_in_windows_and_refuses_a_side_smp_cannot_take():
    classes = parse_classes(["bg", "cell=target"])
    card = card_for("m", "1", classes, 1, "zscore", 512, 0.5, {})
    assert card.plan.kind == "window" and card.plan.window == (512, 512)
    assert card.backend == "onnx" and card.input.normalise == "zscore"
    with pytest.raises(SystemExit):
        card_for("m", "1", classes, 1, "zscore", 500, 0.5, {})
    with pytest.raises(SystemExit):
        card_for("m", "1", classes, 1, "minmax", 512, 0.5, {})


# torch warns that the TorchScript exporter is the legacy one (both exports use
# it, dynamo=False), and the tracer warns about shape checks it fixes at the
# window's size, which is the size the export always runs at.
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.filterwarnings("ignore::Warning:torch")
def test_an_exported_model_matches_its_torch_network(tmp_path):
    torch = pytest.importorskip("torch")
    smp = pytest.importorskip("segmentation_models_pytorch")
    pytest.importorskip("onnx")
    from PIL import Image

    torch.manual_seed(0)
    net = smp.create_model(
        "Unet", encoder_name="resnet18", encoder_weights=None, in_channels=1, classes=3
    )
    torch.save({"state_dict": net.state_dict()}, tmp_path / "w.pth")
    rng = np.random.default_rng(0)
    image = tmp_path / "a.png"
    Image.fromarray(rng.integers(0, 255, (300, 350), dtype=np.uint8)).save(image)
    code = main(
        [
            str(tmp_path / "w.pth"),
            str(tmp_path / "out"),
            "--arch=Unet",
            "--encoder=resnet18",
            "--class=bg",
            "--class=bar=grid_bar",
            "--class=cell=target",
            "--name=t",
            "--version=1",
            "--window=256",
            "--check",
            str(image),
        ]
    )
    assert code == 0  # every class's Dice against torch at least 0.99
    assert (tmp_path / "out" / "model.onnx").is_file()
    assert (tmp_path / "out" / "model.json").is_file()


def test_clip_and_resize_go_on_the_card():
    classes = parse_classes(["bg", "cell=target"])
    card = card_for(
        "m", "1", classes, 1, "clip_zscore", 512, 0.5, {}, 2.5, resize_long_side=1536
    )
    assert card.input.normalise == "clip_zscore" and card.input.clip_std == 2.5
    assert card.plan.resize_long_side == 1536
    with pytest.raises(SystemExit):
        card_for("m", "1", classes, 1, "clip_zscore", 512, 0.5, {}, 0.0)


def test_a_preprocess_function_is_named_by_file_and_function(tmp_path):
    source = tmp_path / "prep.py"
    source.write_text("def scale(x):\n    return x / 255.0\n")
    assert load_preprocess(f"{source}:scale")(510.0) == 2.0
    for bad in (f"{source}", f"{source}:missing", f"{tmp_path}/nope.py:scale"):
        with pytest.raises(SystemExit):
            load_preprocess(bad)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.filterwarnings("ignore::Warning:torch")
def test_baked_preprocessing_and_a_resize_match_the_torch_network(tmp_path):
    torch = pytest.importorskip("torch")
    smp = pytest.importorskip("segmentation_models_pytorch")
    pytest.importorskip("onnx")
    from PIL import Image

    torch.manual_seed(1)
    net = smp.create_model(
        "FPN", encoder_name="resnet18", encoder_weights=None, in_channels=1, classes=2
    )
    torch.save(net.state_dict(), tmp_path / "w.pth")
    (tmp_path / "prep.py").write_text(
        "import torch\n\n"
        "def clamp(x):\n"
        "    m, s = x.mean(), x.std()\n"
        "    return (torch.clamp(x, m - 3 * s, m + 3 * s) - m) / s\n"
    )
    rng = np.random.default_rng(1)
    image = tmp_path / "a.png"
    Image.fromarray(rng.integers(0, 255, (300, 420), dtype=np.uint8)).save(image)
    code = main(
        [
            str(tmp_path / "w.pth"),
            str(tmp_path / "out"),
            "--arch=FPN",
            "--encoder=resnet18",
            "--class=bg",
            "--class=lamella=target",
            "--name=t",
            "--version=1",
            "--window=256",
            "--resize-long-side=320",
            f"--preprocess={tmp_path / 'prep.py'}:clamp",
            "--check",
            str(image),
        ]
    )
    assert code == 0
    card = json.loads((tmp_path / "out" / "model.json").read_text())
    assert card["input"]["normalise"] == "none"
    assert card["plan"]["resize_long_side"] == 320
