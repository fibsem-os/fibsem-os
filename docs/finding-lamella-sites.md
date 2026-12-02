# Finding lamella sites with a model

A segmentation model reads a grid's FIB overview tiles. Find Lamella Sites turns its
mask into lamella sites, and can add each one as a lamella.

## 1. Get a model

Export your model to ONNX with its card, and copy its folder into the models folder,
`~/.fibsem/models/` by default. [Model inference](model-inference.md) covers both, for
nnU-Net, segmentation_models_pytorch and anything else. Give the model's classes the
roles below.

### Roles

| Role | Used for | Needed by Find Lamella Sites |
|---|---|---|
| `target` | the cells to put lamellae through | yes |
| `grid_bar` | fitting the grid | yes |
| `contamination` | lowering the score of a site with contamination over it | no |
| `crack` | lowering the score of a site with a crack across it | no |
| `background` | not drawn in pictures | no |

If the card names the beams and pixel sizes the model was trained on and a tile falls
outside them, the task logs a warning, shows it with its result, and still adds the
sites.

## 2. Find sites on a grid

1. **FIB overview at the milling angle.** Add a **Beam overview** grid task with the ion
   beam and orientation `MILLING`. Its tiles are what the model reads.
2. **Find Lamella Sites.** Add the grid task after it, and set **Model** to the model's
   folder name in the models folder, for example `grid-cells`, or a full path.

For each tile, the task:

1. segments the tile with the model;
2. fits the grid to the model's bars, at one rotation for the whole grid;
3. checks each cell: its size, the lamella box clear of bars and the tile's edge, and
   the protocol's Rough Milling patterns not landing on a bar;
4. scores the cells that pass, and keeps the best one per square.

The grid's rotation comes from all its tiles together, so a tile where the model found
few bars is still fitted at the right angle, and a square seen in two tiles is one
square. A tile whose fit is much worse than the others has its sites dropped.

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
| Least grid fit | 0.6 | a tile with less than this share of the model's bars on its fitted grid has its sites dropped (`poor_grid_fit`) |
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
