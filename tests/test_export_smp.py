"""Exporting a segmentation_models_pytorch model to ONNX with its card."""

import numpy as np
import pytest

from fibsem.inference.export_smp import card_for, main, parse_classes, state_dict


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


# torch warns that the TorchScript exporter is the legacy one; it is the one
# both exports use (dynamo=False), as the nnU-Net export does.
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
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
