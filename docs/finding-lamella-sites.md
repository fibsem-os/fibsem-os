# Finding lamella sites with a model

A segmentation model reads a grid's FIB overview tiles. Find Lamella Sites turns its
mask into lamella sites, and can add each one as a lamella. fibsem-os runs models and
does not train them: you train with your own tools, export once to ONNX, and drop the
folder in place.

## 1. Export the model to ONNX

A model is a folder that holds the weights (`model.onnx`) and a card (`model.json`)
saying how to feed the model and what its classes mean. Exporting needs the training
framework, so run it once on the training machine. The exported folder then needs only
`onnxruntime`, which fibsem-os already installs.

### From nnU-Net

On a machine with `nnunetv2` and `torch`:

```sh
python -m fibsem.inference.export_nnunet RESULTS_FOLDER ~/.fibsem/models/grid-cells \
    --name grid-cells --version 2026.12.01 \
    --role cell=target --role grid_bar=grid_bar --role contamination=contamination \
    --check tile1.png tile2.png
```

- `RESULTS_FOLDER` is the folder that holds `plans.json`, `dataset.json` and `fold_*`.
  `--fold` picks a fold (the first one found by default). `--checkpoint` picks a
  checkpoint (`checkpoint_final.pth` by default).
- Each `--role CLASS=ROLE` names one class from `dataset.json` by what it is (see
  [Roles](#roles)). Classes without a role are still segmented.
- `--check` runs nnU-Net and the export on the images you give. It prints the Dice of
  each class and exits non-zero if any falls under 0.99. Expect a few pixels to differ
  where two classes nearly tie, because nnU-Net sums in float16.

The export keeps nnU-Net's z-score normalisation, its patch size and its blended
sliding windows. It leaves out mirroring, so it compares against nnU-Net with mirroring
off. Only 2D configurations with one label per class export.

### From segmentation_models_pytorch

```sh
python -m fibsem.inference.export_smp WEIGHTS.pth ~/.fibsem/models/grid-cells \
    --arch Unet --encoder resnet34 \
    --class background --class grid_bar=grid_bar --class cell=target \
    --name grid-cells --version 2026.12.01 --check tile1.png
```

Each `--class name[=role]` is one output channel, in order. Run
`python -m fibsem.inference.export_smp --help` for the preprocessing options. They must
match how the model was trained.

### Fill in the card (optional)

The export can't know which images the model was trained on. You can add that to
`model.json`: a `description`, and under `input` the beams and the pixel-size range
(metres) it was trained on. Both are optional; we recommend them.

```json
"description": "Cells and grid bars on FIB overviews at the milling angle",
"input": {
    "channels": 1,
    "normalise": "zscore",
    "beams": ["ION"],
    "pixel_size_m": [80e-9, 200e-9]
}
```

With them set, a tile from another beam, or with a pixel size outside the range, gives
a warning: Find Lamella Sites logs it and shows it with the task's result, and still adds
the sites. Left out, nothing is checked.

### Roles

Callers ask for classes by role, not by id, so a retrained model with its classes in
another order needs a new card, not new code.

| Role | Used for | Needed by Find Lamella Sites |
|---|---|---|
| `target` | the cells to put lamellae through | yes |
| `grid_bar` | fitting the grid | yes |
| `contamination` | lowering the score of a site with contamination over it | no |
| `crack` | lowering the score of a site with a crack across it | no |
| `background` | not drawn in pictures | no |

## 2. Install it

Put each model in its own subfolder of the models folder, `~/.fibsem/models/` by
default. To use another folder, set `models_folder` in the shared preferences.

```
~/.fibsem/models/
    grid-cells/
        model.json
        model.onnx
```

A model loads the first time it is used and stays in memory until it has been idle
for 10 minutes. At most two models are held at once.

## 3. Find sites on a grid

1. **FIB overview at the milling angle.** Add a **Beam overview** grid task with the ion
   beam and orientation `MILLING`. Its tiles are what the model reads.
2. **Find Lamella Sites.** Add the grid task after it, and set **Model** to the model's
   folder, for example `~/.fibsem/models/grid-cells`.

For each tile, the task:

1. segments the tile with the model;
2. fits the grid to the model's bars;
3. checks each cell: its size, the lamella box clear of bars and the tile's edge, and
   the protocol's Rough Milling patterns not landing on a bar;
4. scores the cells that pass, and keeps the best one per square.

The pictures below are from a run on the simulator, with the simulator's own labels
standing in for the model ([render_lamella_sites_examples.py](developers/render_lamella_sites_examples.py)
makes them).

![A FIB tile and the model's classes](img/lamella-sites/lamella-sites-segmentation.png)

All sites go on the grid's site list (`sites.yaml`) as `site-01`, `site-02` and so on,
dropped ones too with the reason. Each tile also gets a picture with kept sites boxed in
green and refused ones crossed in red. The fitted grid bars are tinted.

Two of the run's tiles. Each kept site is boxed at the lamella's size and named with the
lamella made from it and its site name. Most cells are dropped because they sit on a bar
or are cut off by the tile's edge:

![Two tiles' sites, kept ones boxed and named](img/lamella-sites/lamella-sites-sites.png)

With **Add lamellae** on, each kept site becomes a lamella on the grid, centred on the
cell. It also gets a crop of the tile around the site, so the lamella's first Setup can
align back to it (**Align To Site**, on by default). Running the task again adds no
lamella twice, and sites that already have a lamella keep it.

The crop saved with each new lamella, which its Setup aligns back to:

![The crop saved with each new lamella](img/lamella-sites/lamella-sites-references.png)

The settings you are most likely to change:

| Setting | Default | What it does |
|---|---|---|
| Sites per square | 1 | best sites kept in each grid square (0 keeps all) |
| Sites per grid | 0 (all) | best sites kept on the grid |
| Lamella width, height | 11, 8 um | the box that must be clear of bars |
| Smallest, largest cell | 5, 30 um | cells outside this range are refused |
| Least grid fit | 0.6 | a tile whose fitted grid overlaps the model's bars less than this has its sites dropped (`poor_grid_fit`) |
| Hole width, pitch, bar width | 90, 125, 35 um | the grid's mesh |

To go straight on to milling, start the grid run with the `lamellae_at_end` option. The
lamella workflow then starts on the new lamellae when the grid run ends, unless a grid
task failed.

## Without the microscope

To check a model on saved tiles:

```sh
python -m fibsem.tools.find_lamella_sites OUT ~/tiles/ \
    --model ~/.fibsem/models/grid-cells --milling-angle 15
```

It writes `OUT/sites.json` and a picture per tile.
