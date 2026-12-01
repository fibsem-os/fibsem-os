"""Export a trained segmentation_models_pytorch (smp) model to ONNX with its
card, and check the export.

Run once, on a machine with torch and segmentation_models_pytorch installed;
the exported folder then runs with onnxruntime alone::

    python -m fibsem.inference.export_smp WEIGHTS OUT_FOLDER \\
        --arch Unet --encoder resnet34 \\
        --class background --class grid_bar=grid_bar --class cell=target \\
        --name grid-cells --version 2026.11.30 \\
        --check tile1.png tile2.png

``WEIGHTS`` is a ``.pth`` file: a bare state dict, or a checkpoint holding one
under ``state_dict`` or ``model``. The architecture is not in a state dict, so
it is named here: ``--arch`` and ``--encoder`` as `smp.create_model` takes them,
and any other constructor argument as ``--model-arg key=value`` (such as
``decoder_attention_type=scse``). Each ``--class name[=role][:#rrggbb]`` is one
output channel, in order, with the colour it is drawn in if you give one.

Preprocessing must match training, in one of two ways:

- **In the card**, applied to the whole image at run time: ``--normalise``
  ``zscore``, ``clip_zscore`` (clipped to the mean +/- ``--clip-std`` standard
  deviations first), ``unit`` (divide by the dtype's full scale) or ``none``;
  and ``--resize-long-side N`` to resize the image so its longer side is N
  pixels before the model runs (bicubic; the answer is resized back).
- **Baked into the ONNX file** with ``--preprocess FILE.py:FUNCTION``: a
  function from a ``(N, C, H, W)`` float tensor to one of the same shape, run
  inside the exported graph before the network, so any preprocessing torch can
  write runs with no change to fibsem. It sees one window at a time, so
  statistics over the whole image belong in the card instead; the card's own
  normalisation is then ``none`` unless ``--normalise`` says otherwise.

The model runs in Gaussian-blended windows (``--window``, 512 by default, a
multiple of 32 as smp networks need; a smaller image is padded to it), so any
image size works. ``--check`` runs the torch model and the export on the same images, with
the same normalisation and plan, and compares their classes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from fibsem.inference.backends import predict_logits
from fibsem.inference.card import (
    NORMALISATIONS,
    SEMANTIC_SEGMENTATION,
    CardError,
    InputSpec,
    ModelCard,
    ModelClass,
    Plan,
    parse_class_spec,
    save_card,
)
from fibsem.inference.export_nnunet import _read_image
from fibsem.inference.runtime import Runtime


def _value(text: str) -> Any:
    """A ``--model-arg`` value: JSON where it parses (numbers, true, null,
    lists), else the text itself."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def parse_classes(specs: Sequence[str]) -> Tuple[ModelClass, ...]:
    """``name[=role][:#rrggbb]`` per output channel, in order."""
    if not specs:
        raise SystemExit("name each output channel with --class name[=role]")
    classes = []
    for i, spec in enumerate(specs):
        try:
            name, role, color = parse_class_spec(spec)
        except CardError as e:
            raise SystemExit(f"--class {e}") from None
        classes.append(ModelClass(id=i, name=name, role=role, color=color))
    names = [c.name for c in classes]
    if len(set(names)) != len(names):
        raise SystemExit(f"class names repeat: {names}")
    return tuple(classes)


def state_dict(checkpoint: Any) -> Dict[str, Any]:
    """The weights in *checkpoint*: a bare state dict, or one under
    ``state_dict`` or ``model``, with a ``module.`` prefix (DataParallel)
    dropped."""
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model"):
            inner = checkpoint.get(key)
            if isinstance(inner, dict):
                checkpoint = inner
                break
    if not isinstance(checkpoint, dict):
        raise SystemExit("the weights file holds no state dict")
    return {
        k[len("module.") :] if k.startswith("module.") else k: v
        for k, v in checkpoint.items()
    }


def build_model(
    weights: str,
    arch: str,
    encoder: str,
    channels: int,
    classes: int,
    model_args: Dict[str, Any],
) -> Any:
    import segmentation_models_pytorch as smp
    import torch

    net = smp.create_model(
        arch,
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=channels,
        classes=classes,
        **model_args,
    )
    loaded = torch.load(weights, map_location="cpu", weights_only=False)
    net.load_state_dict(state_dict(loaded))
    net.eval()
    return net


def load_preprocess(spec: str) -> Callable[[Any], Any]:
    """The function ``FILE.py:FUNCTION`` names, to run inside the export."""
    path, sep, name = spec.rpartition(":")
    if not sep or not path or not name:
        raise SystemExit(f"--preprocess {spec!r} is not FILE.py:FUNCTION")
    if not os.path.isfile(path):
        raise SystemExit(f"--preprocess: {path} is not a file")
    module_spec = importlib.util.spec_from_file_location("_fibsem_preprocess", path)
    assert module_spec is not None and module_spec.loader is not None
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    function = getattr(module, name, None)
    if not callable(function):
        raise SystemExit(f"--preprocess: {path} has no function {name}")
    return function


def with_preprocess(net: Any, preprocess: Callable[[Any], Any]) -> Any:
    """*net* with *preprocess* run before it, as one module to export."""
    import torch

    class _Preprocessed(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = net

        def forward(self, x: Any) -> Any:
            return self.net(preprocess(x))

    return _Preprocessed().eval()


def card_for(
    name: str,
    version: str,
    classes: Tuple[ModelClass, ...],
    channels: int,
    normalise: str,
    window: int,
    step: float,
    source: Dict[str, Any],
    clip_std: float = 3.0,
    resize_long_side: Optional[int] = None,
) -> ModelCard:
    if normalise not in NORMALISATIONS:
        raise SystemExit(f"--normalise is one of {NORMALISATIONS}")
    if window <= 0 or window % 32:
        raise SystemExit("--window must be a multiple of 32 for an smp network")
    if clip_std <= 0:
        raise SystemExit("--clip-std must be above 0")
    if resize_long_side is not None and resize_long_side < 1:
        raise SystemExit("--resize-long-side is a size in pixels")
    plan = Plan(
        kind="window",
        window=(window, window),
        step=step,
        resize_long_side=resize_long_side,
    )
    return ModelCard(
        name=name,
        version=version,
        task=SEMANTIC_SEGMENTATION,
        backend="onnx",
        file="model.onnx",
        classes=classes,
        input=InputSpec(channels=channels, normalise=normalise, clip_std=clip_std),
        plan=plan,
        source=source,
    )


def export(net: Any, card: ModelCard, out: str) -> str:
    import torch

    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, card.file)
    assert card.plan.window is not None
    x = torch.zeros(1, card.input.channels, *card.plan.window)
    axes = {0: "batch"}
    torch.onnx.export(
        net,
        x,
        path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": axes, "logits": axes},
        opset_version=17,
        dynamo=False,
    )
    save_card(card, out)
    return path


class _Torch:
    """The torch network as a backend, so `--check` runs it through the same
    normalisation and windows as the export."""

    def run(self, net: Any, batch: np.ndarray) -> np.ndarray:
        import torch

        with torch.no_grad():
            return net(torch.from_numpy(batch)).numpy()


def check(net: Any, out: str, images: Sequence[str]) -> List[Dict[str, Any]]:
    """Compare the export with the torch model, image by image."""
    runtime = Runtime(idle_s=0.1)
    rows = []
    with runtime.lease(out) as model:
        card = model.card
        for p in images:
            img = _read_image(p)
            if img.ndim != 2:
                raise SystemExit(
                    f"{p}: expected a 2D greyscale image, got shape {img.shape}"
                )
            got = model.segment(img).mask
            logits = predict_logits(_Torch(), net, card, img)
            ref = np.argmax(logits, axis=0)
            dice = {}
            for c in card.classes:
                a, b = ref == c.id, got == c.id
                denom = a.sum() + b.sum()
                dice[c.name] = 1.0 if denom == 0 else float(2 * (a & b).sum() / denom)
            rows.append(
                {
                    "image": os.path.basename(p),
                    "agree": float((ref == got).mean()),
                    "dice": dice,
                }
            )
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("weights", help="the trained weights (.pth)")
    ap.add_argument("out", help="folder to write model.onnx and model.json to")
    ap.add_argument("--arch", required=True, help="smp architecture, e.g. Unet, FPN")
    ap.add_argument("--encoder", required=True, help="smp encoder, e.g. resnet34")
    ap.add_argument(
        "--class",
        dest="classes",
        action="append",
        default=[],
        metavar="NAME[=ROLE][:#RRGGBB]",
        help="one per output channel, in order; the colour it is drawn in is optional",
    )
    ap.add_argument("--model-arg", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument(
        "--normalise",
        default=None,
        choices=NORMALISATIONS,
        help="the card's normalisation (default zscore; none with --preprocess)",
    )
    ap.add_argument("--clip-std", type=float, default=3.0)
    ap.add_argument("--resize-long-side", type=int, default=None)
    ap.add_argument("--preprocess", default=None, metavar="FILE.py:FUNCTION")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--step", type=float, default=0.5)
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--check", nargs="*", default=[], metavar="IMAGE")
    args = ap.parse_args(argv)

    classes = parse_classes(args.classes)
    model_args = {}
    for spec in args.model_arg:
        key, sep, value = spec.partition("=")
        if not sep or not key:
            raise SystemExit(f"--model-arg {spec!r} is not KEY=VALUE")
        model_args[key] = _value(value)
    net = build_model(
        args.weights, args.arch, args.encoder, args.channels, len(classes), model_args
    )
    normalise = args.normalise or ("none" if args.preprocess else "zscore")
    if args.preprocess:
        net = with_preprocess(net, load_preprocess(args.preprocess))
    card = card_for(
        args.name,
        args.version,
        classes,
        args.channels,
        normalise,
        args.window,
        args.step,
        {
            "framework": "segmentation_models_pytorch",
            "arch": args.arch,
            "encoder": args.encoder,
            "model_args": model_args,
            "weights": os.path.basename(args.weights),
            **(
                {"preprocess": os.path.basename(args.preprocess)}
                if args.preprocess
                else {}
            ),
        },
        clip_std=args.clip_std,
        resize_long_side=args.resize_long_side,
    )
    path = export(net, card, args.out)
    print(f"wrote {path}")
    if args.check:
        rows = check(net, args.out, args.check)
        print(json.dumps(rows, indent=1))
        worst = min(min(r["dice"].values()) for r in rows)
        print(f"lowest per-class Dice: {worst:.4f}")
        return 0 if worst >= 0.99 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
