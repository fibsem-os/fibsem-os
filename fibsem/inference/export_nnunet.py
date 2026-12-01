"""Export a trained 2D nnU-Net model to ONNX with its card, and check the export.

Run once, on a machine with nnunetv2 and torch installed; the exported folder
then runs with onnxruntime alone::

    python -m fibsem.inference.export_nnunet RESULTS_FOLDER OUT_FOLDER \\
        --name grid-cells --version 2026.11.30 --role cell=target \\
        --check tile1.png tile2.png

``RESULTS_FOLDER`` is the one holding ``plans.json``, ``dataset.json`` and
``fold_*``. The export keeps nnU-Net's z-score normalisation, its patch size
and its Gaussian-blended windows at half-patch steps. It leaves out the
mirroring nnU-Net averages over by default, so ``--check`` compares against
nnU-Net with mirroring off. nnU-Net's predictor sums its logits in float16, so
the two can differ on a few pixels where two classes nearly tie.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from fibsem.inference.card import (
    SEMANTIC_SEGMENTATION,
    CardError,
    InputSpec,
    ModelCard,
    ModelClass,
    Plan,
    parse_class_spec,
    save_card,
)
from fibsem.inference.runtime import Runtime

NORMALISATIONS = {"ZScoreNormalization": "zscore", "NoNormalization": "none"}


def _folds(results: str) -> tuple:
    names = [d[len("fold_") :] for d in os.listdir(results) if d.startswith("fold_")]
    return tuple(int(n) if n.isdigit() else n for n in sorted(names)) or (0,)


def load_predictor(
    results: str, fold: Optional[str], checkpoint: str, mirroring: bool = False
) -> Any:
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=mirroring,
        perform_everything_on_device=False,
        device=torch.device("cpu"),
        allow_tqdm=False,
    )
    folds = (
        (int(fold) if fold and fold.isdigit() else fold,) if fold else _folds(results)
    )
    predictor.initialize_from_trained_model_folder(
        results, use_folds=folds, checkpoint_name=checkpoint
    )
    return predictor


def card_for(
    predictor: Any,
    name: str,
    version: str,
    roles: Dict[str, str],
    results: str,
    colors: Optional[Dict[str, str]] = None,
) -> ModelCard:
    cm = predictor.configuration_manager
    if len(cm.patch_size) != 2:
        raise SystemExit(
            f"only 2D models export; this configuration has patch size {cm.patch_size}"
        )
    schemes = list(cm.normalization_schemes)
    if len(schemes) != 1 or schemes[0] not in NORMALISATIONS:
        raise SystemExit(
            f"unsupported normalisation {schemes}; supported: {sorted(NORMALISATIONS)}"
        )
    labels = predictor.dataset_json["labels"]
    if any(not isinstance(v, int) for v in labels.values()):
        raise SystemExit(
            "region-based labels do not export; each label must be one class id"
        )
    colors = colors or {}
    unknown = (set(roles) | set(colors)) - set(labels)
    if unknown:
        raise SystemExit(
            f"--role names classes the model does not have: {sorted(unknown)}"
        )
    classes = tuple(
        ModelClass(id=int(i), name=n, role=roles.get(n), color=colors.get(n))
        for n, i in sorted(labels.items(), key=lambda kv: kv[1])
    )
    return ModelCard(
        name=name,
        version=version,
        task=SEMANTIC_SEGMENTATION,
        backend="onnx",
        file="model.onnx",
        classes=classes,
        input=InputSpec(channels=len(schemes), normalise=NORMALISATIONS[schemes[0]]),
        plan=Plan(kind="window", window=tuple(int(v) for v in cm.patch_size), step=0.5),
        source={
            "framework": "nnunetv2",
            "results_folder": os.path.basename(os.path.normpath(results)),
            "configuration": predictor.plans_manager.plans_name,
            "mirroring": False,
        },
    )


def export(predictor: Any, card: ModelCard, out: str) -> str:
    import torch

    net = predictor.network
    net.load_state_dict(predictor.list_of_parameters[0])
    if hasattr(net, "decoder") and hasattr(net.decoder, "deep_supervision"):
        net.decoder.deep_supervision = False
    net.eval()
    if len(predictor.list_of_parameters) > 1:
        print(
            f"note: {len(predictor.list_of_parameters)} folds found; exporting the first only"
        )
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, card.file)
    assert card.plan.window is not None
    x = torch.zeros(1, card.input.channels, *card.plan.window)
    torch.onnx.export(
        net,
        x,
        path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    save_card(card, out)
    return path


def _read_image(path: str) -> np.ndarray:
    if path.lower().endswith((".tif", ".tiff")):
        import tifffile

        return np.asarray(tifffile.imread(path))
    from PIL import Image

    return np.asarray(Image.open(path))


def check(predictor: Any, out: str, images: Sequence[str]) -> List[Dict[str, Any]]:
    """Compare the export with nnU-Net's own prediction, image by image."""
    runtime = Runtime(idle_s=0.1)
    rows = []
    with runtime.lease(out) as model:
        for p in images:
            img = _read_image(p)
            if img.ndim != 2:
                raise SystemExit(
                    f"{p}: expected a 2D greyscale image, got shape {img.shape}"
                )
            ref = predictor.predict_single_npy_array(
                img[None, None].astype(np.float32), {"spacing": [999.0, 1.0, 1.0]}
            )
            ref = np.asarray(ref).reshape(img.shape)
            got = model.segment(img).mask
            dice = {}
            for c in model.card.classes:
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
    ap.add_argument(
        "results", help="nnU-Net results folder (plans.json, dataset.json, fold_*)"
    )
    ap.add_argument("out", help="folder to write model.onnx and model.json to")
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument(
        "--fold", default=None, help="fold to export (default: the first found)"
    )
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument(
        "--role",
        action="append",
        default=[],
        metavar="CLASS[=ROLE][:#RRGGBB]",
        help="a class's role, and the colour it is drawn in (optional)",
    )
    ap.add_argument("--check", nargs="*", default=[], metavar="IMAGE")
    args = ap.parse_args(argv)

    roles, colors = {}, {}
    for spec in args.role:
        try:
            cls, role, color = parse_class_spec(spec)
        except CardError as e:
            raise SystemExit(f"--role {e}") from None
        if role:
            roles[cls] = role
        if color:
            colors[cls] = color
    predictor = load_predictor(args.results, args.fold, args.checkpoint)
    card = card_for(predictor, args.name, args.version, roles, args.results, colors)
    path = export(predictor, card, args.out)
    print(f"wrote {path}")
    if args.check:
        rows = check(predictor, args.out, args.check)
        print(json.dumps(rows, indent=1))
        worst = min(min(r["dice"].values()) for r in rows)
        print(f"lowest per-class Dice: {worst:.4f}")
        return 0 if worst >= 0.99 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
