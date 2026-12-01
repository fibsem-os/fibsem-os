# Model inference

fibsem-os runs trained segmentation models on beam images. It does not train them: you
train with your own tools, export the model once to ONNX, and copy its folder in. Each
model carries a card that says how to feed it and what its classes mean, so code asks
for a class by what it is, not by its number.

Semantic segmentation is the one task today. [Finding lamella sites](finding-lamella-sites.md)
is the first caller.

## Install

```sh
pip install "fibsem[inference]"
```

This adds `onnxruntime` for the ONNX backend, and no torch. Models run on the CPU.

## A model is a folder

```
~/.fibsem/models/
    grid-cells/
        model.json      the card
        model.onnx      the weights
```

Each model has its own subfolder of the models folder, `~/.fibsem/models/` by default.
To use another folder, set `models_folder` in the shared preferences. Installing a model
means copying its folder in, and removing it means deleting the folder. There is no
registry.

A caller names a model by its folder's name in the models folder (`grid-cells`), by the
card's name and version (`grid-cells@2026.12.01`), or by a path to its folder, card or
weights. The card's name alone means its newest installed version. Install each version
in its own folder.

## The card

`model.json` sits beside the weights. The exporters below write it, and you can write
one by hand for a model you export yourself.

```json
{
  "format": 1,
  "name": "grid-cells",
  "version": "2026.12.01",
  "description": "Cells and grid bars on FIB overviews at the milling angle",
  "task": "semantic_segmentation",
  "backend": "onnx",
  "file": "model.onnx",
  "classes": [
    {"id": 0, "name": "background", "role": "background"},
    {"id": 1, "name": "grid_bar", "role": "grid_bar"},
    {"id": 2, "name": "cell", "role": "target", "color": "#03ff76"}
  ],
  "input": {
    "channels": 1,
    "normalise": "zscore",
    "beams": ["ION"],
    "pixel_size_m": [80e-9, 200e-9]
  },
  "plan": {"kind": "window", "window": [512, 512], "step": 0.5}
}
```

| Key | What it says |
|---|---|
| `name`, `version` | how callers name the model, and which version of it they used |
| `task` | `semantic_segmentation` |
| `backend` | what runs `file`: `onnx`, or a plugin's backend |
| `classes` | one per output channel, in id order. `role` is the word callers ask for, such as `target` or `grid_bar`. A class without a role is still segmented. `color` (`#rrggbb`, optional) is how the class is drawn; without one it takes a colour from the palette. |
| `input.channels` | the image is repeated to fill this many channels |
| `input.normalise` | `zscore` (default), `clip_zscore` (clipped to the mean ± `clip_std` standard deviations first), `unit` (divided by the dtype's full scale) or `none` |
| `input.beams`, `input.pixel_size_m` | optional; what the model was trained on |
| `plan` | `whole` runs the image in one go. `window` runs overlapping windows of `window` (height, width), `step` apart as a fraction of the window, blended with Gaussian weights. `resize_long_side` resizes the image first and the answer back. |
| `description`, `source` | optional; for people, and where the model came from |

`beams` and `pixel_size_m` are optional, and we recommend them. With them set, an image
from another beam, or with a pixel size outside the range, still runs, and the answer
carries a warning. Left out, nothing is checked.

Callers ask by role, so a retrained model with its classes in another order needs a new
card, not new code. Each caller documents the roles it needs, such as
[Find Lamella Sites](finding-lamella-sites.md#roles).

## Export to ONNX

Exporting needs the training framework, so run it once on the training machine. The
folder it writes needs only `onnxruntime`.

### From nnU-Net

On a machine with `nnunetv2` and `torch`:

```sh
python -m fibsem.inference.export_nnunet RESULTS_FOLDER ~/.fibsem/models/grid-cells \
    --name grid-cells --version 2026.12.01 \
    --role cell=target:#03ff76 --role grid_bar=grid_bar --role contamination=contamination \
    --check tile1.png tile2.png
```

- `RESULTS_FOLDER` holds `plans.json`, `dataset.json` and `fold_*`. `--fold` picks a
  fold (the first one found by default), and `--checkpoint` a checkpoint
  (`checkpoint_final.pth` by default).
- Each `--role CLASS=ROLE` gives one class from `dataset.json` a role. Add `:#rrggbb`
  to give it a colour too, as in `cell=target:#03ff76` or `grid_bar:#e6a028`.
- `--check` runs nnU-Net and the export on the images you give, prints each class's
  Dice and exits non-zero if any falls under 0.99. A few pixels can differ where two
  classes nearly tie, because nnU-Net sums in float16.

The export keeps nnU-Net's z-score normalisation, its patch size and its blended sliding
windows. It leaves out mirroring, so `--check` compares against nnU-Net with mirroring
off. Only 2D configurations with one label per class export.

### From segmentation_models_pytorch

```sh
python -m fibsem.inference.export_smp WEIGHTS.pth ~/.fibsem/models/grid-cells \
    --arch Unet --encoder resnet34 \
    --class background --class grid_bar=grid_bar --class cell=target \
    --name grid-cells --version 2026.12.01 --check tile1.png
```

Each `--class name[=role][:#rrggbb]` is one output channel, in order, with an optional
colour. Preprocessing must match
training, either in the card (`--normalise`, `--resize-long-side`, `--window`) or baked
into the ONNX file with `--preprocess FILE.py:FUNCTION`, a torch function run before the
network. `--help` lists every option.

### From anything else

Export to ONNX with your framework, with one input `(N, C, H, W)` float32 and one output
`(N, classes, H, W)` logits, and write the card by hand.

## Run a model from Python

```python
from fibsem import inference

result = inference.segment("grid-cells", image)
cells = result.mask_for("target")      # boolean mask of the target class
result.plot()                          # the mask over the image, with the class names
print(result.warnings)                 # beam or pixel size outside the card's range
print(result.provenance())             # name, version, sha256, seconds, warnings
```

`image` is a 2D array or a `FibsemImage`. From a `FibsemImage` the beam and pixel size
are read for the card's checks; with an array, pass `pixel_size_m=` and `beam=`.
`probabilities=True` adds per-class probabilities.

A model loads the first time it is used and stays in memory, shared by every caller in
the process. One used for many images, such as a grid task over its tiles, is held for
the whole run:

```python
runtime = inference.default_runtime()
with runtime.lease("grid-cells") as model:
    for tile in tiles:
        result = model.segment(tile)
```

A model nobody holds unloads after 10 minutes idle. At most two models stay loaded; a
third unloads the least recently used idle one.

## In the app

The App Server serves the same runtime, so a model a grid task loaded is the one these
use:

| Route | What it does |
|---|---|
| `GET /app/models` | the installed models, what is loaded, and cards that can't be read with the reason |
| `POST /app/experiment/models/segment` | segment a saved image; saves the mask and a picture of it beside the image |
| `POST /app/experiment/models/sites` | find lamella sites on a saved FIB image |
| `POST /app/models/unload` | unload one model, or every idle one |

Names given to these routes must be models inside the models folder.

## Another backend

A backend loads the weights and turns a float32 `(N, C, H, W)` batch into
`(N, classes, H, W)` logits. Normalisation, windows and the argmax are done once around
it, from the card, so every backend gets the same pre- and post-processing.

To run another format, subclass `fibsem.inference.Backend` in your own package and
declare it in the `fibsem.inference.backends` entry-point group. A card then names it
in `backend`. A plugin never replaces a built-in backend of the same name.

```python
from fibsem.inference import Backend

class TorchScriptBackend(Backend):
    name = "torchscript"

    def load(self, card, device="cpu"):
        import torch
        return torch.jit.load(card.model_path, map_location=device).eval()

    def run(self, handle, batch):
        import torch
        with torch.no_grad():
            return handle(torch.from_numpy(batch)).numpy()
```

```toml
[project.entry-points."fibsem.inference.backends"]
torchscript = "my_package.backends:TorchScriptBackend"
```
