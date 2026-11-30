(galerkin)=
# Fixed-step walkers: `--galerkin`

`mpat --galerkin` (`mpat.galerkin`) segments bundles with the walkers of probabilistic tracking
itself: a fixed step (0.5 mm by default, as pyAFQ's `step_size`), then a new direction drawn from
the fODF within the turning angle, over and over, on a sphere of directions (`symmetric362` by
default). DIPY's and pyAFQ's trackers sample these walkers one streamline at a time. Galerkin
follows all of them at once, deterministically: it steps their densities, so there is no
sampling noise and no streamline count to choose. It runs on an NVIDIA GPU with
[Warp](https://github.com/NVIDIA/warp).

The chain of {doc}`algorithm` hops from voxel to voxel among 26 direction classes. Galerkin's
walkers move in the steps and directions a tracker takes. The ROIs, the forward and backward
passes, and the outputs are the chain's.

## The walkers' density: quadratics in bins

The white matter is cut into bins: voxels, or `--galerkin-bins` per voxel side. In each bin and
for each direction of the sphere, the walkers heading that way are a quadratic density in space,
10 coefficients. A solve holds these coefficients for every bin and direction that has fODF,
and updates them one step at a time.

```{generated-figure} galerkin_step
:name: fig-galerkin-step

One step, drawn in 2-D with the step enlarged (0.5 mm in a 2 mm voxel is a quarter of the
voxel). **a** A bin's walkers heading *m*. **b** The shift. Every walker moves one step along
*m*, so the bin moves as a whole and lands across up to 8 bins (4 in 2-D). It is cut into pieces
by the cells its walkers' paths cross. Each piece's density is projected onto the quadratics of
the bin it lands in, exactly: one fixed 10 x 10 matrix per piece and direction, computed once.
A piece whose path crosses a cell outside the white matter leaves there, ending in an ROI or
lost. **c** The turn. In the bin they land in, the walkers that arrived heading *m* take a new
direction *m'* within the turning angle, with the probability a tracker gives it: the fODF
times the direction's solid angle, normalised over the cone.
```

Walkers are launched where an end ROI meets the white matter, or seeded inside it as pyAFQ's
tracker seeds them (`--galerkin-seed-mask`). As in the chain, a forward solve follows the
walkers from one end. A backward solve, its exact transpose, spreads from the other end the
chance that a walker ends there. The bundle density is the product of the two, step by step.
Include ROIs are handled by inclusion-exclusion, as in {doc}`algorithm`.

## The point cloud: the fODF where the walkers are

DIPY's tracker reads the fODF at each walker's exact position, interpolated trilinearly from
the 8 voxel centres around it. With one fODF per bin (`--galerkin-points` off), all of a bin's
walkers turn by the same fODF: the voxel's own, with one bin per voxel. So the fibre direction
a walker follows jumps at every voxel boundary.

`--galerkin-points 3` turns each bin's walkers at its 27 Gauss points (3 per side) instead. At
each point the fODF is interpolated as DIPY's tracker interpolates it. The part of the density
there turns by it, and the turned walkers are projected back onto the bin's quadratics. Three
points per side integrate products of quadratics exactly. So where the fODF is the same at every
point, the turn is exactly the one without points. The fODF at the points is computed inside the
turn, so points cost about the memory of no points. They are needed for pyAFQ's interpolated
stopping (`--galerkin-stop interp`, the default).

```{generated-figure} galerkin_points
:name: fig-galerkin-points

**a** The 27 Gauss points of a voxel, and the 8 voxel centres one point's fODF is interpolated
from. **b** On a noisy bend (below), the fODF each voxel's walkers turn by without points: one
per voxel, each voxel's fibre tilted at random. **c** The fODFs at the points of the same
voxels: they change from point to point, across voxel boundaries too.
```

## Points on and off

Two bends show where points matter. Each is a band of white matter 3 voxels (6 mm) across and
thick, in 2 mm voxels, with a grey-matter cap at each end and no fODF outside it. Walkers are
launched from both caps, and the bundle is those reaching the other one.

- **A tight hairpin** turns through 180 degrees with a radius of 4 mm (2 voxels). From voxel to
  voxel, the fibre direction jumps by more than a step can turn. Without points, walkers keep
  going straight within each voxel and spill out of the turn. With points, the fODF turns
  smoothly inside the voxel, and more of them stay in the bend.
- **A noisy quarter arc** has a radius of 10 mm, and each voxel's fibre is tilted by about 15
  degrees at random, as a measured fODF is noisy from voxel to voxel. Without points, walkers
  are knocked off course at every voxel boundary and scatter out of the bundle. With points,
  each walker turns by an average of the 8 voxels around it, so its path is smoother.

```{generated-figure} galerkin_examples
:name: fig-galerkin-examples

Bundle density with points off (left) and on (middle), and their difference (right), for the
hairpin (top) and the noisy arc (bottom). Titles: of the walkers launched from the caps, those
reaching the other cap. The dashed line is each bend's centre line.
```

More points per voxel side sample the fODF more finely inside each voxel: 5 (125 points) and 7
(343 points), below. Each costs more per step than 3, roughly in proportion to the points.

```{generated-figure} galerkin_examples_more
:name: fig-galerkin-examples-more

As the figure above, with 5 points per voxel side (left) and 7 (middle), and their difference
(right).
```

```{animation} galerkin_walkers
:name: fig-galerkin-walkers

The walkers launched from one cap, step by step, points off (left) and on (right). Each column
of voxels (the band's 3 layers) is drawn as a cloud of points spread as the walkers are there,
seen from above: the shape its voxels' 10 quadratics give, lopsided where the walkers pile
against a face. It is coloured by how many walkers the column holds. In the hairpin they leak
out of the turn without points. In the noisy arc they scatter at every voxel boundary.
```

```{animation} galerkin_walkers_more
:name: fig-galerkin-walkers-more

As the animation above, with 5 points per voxel side (left) and 7 (right).
```

## How large is the effect

The figure below counts streamlines seeded in the first quarter of each bend (both
halves, as a bidirectional streamline) that join its two caps. Galerkin's solves, with points
off, 3, 5 and 7 (lines), are compared with DIPY-style walkers sampled one by one (markers): each
walker turns by the fODF interpolated at its own position, as DIPY's tracker does.

```{generated-figure} galerkin_sweep
:name: fig-galerkin-sweep

Streamlines joining the two ends of a bend, per seed, as the hairpin's radius grows (**a**) and
as the noise in the fODFs grows (**b**). Lines: Galerkin, one bin per voxel, points off, 3, 5 and 7.
Markers: DIPY-style walkers sampled one by one (2,000 per seed; bars: two standard errors,
mostly smaller than the markers).
```

The gap between the points-off line and the markers is what one fODF per voxel costs. It is
small for gentle bends with clean fODFs. It grows as the turn tightens: about a quarter fewer
streamlines around the 4 mm hairpin. It grows most as the fODFs get noisier: about half as many
streamlines at 15 degrees of noise, and close to a quarter at 30 degrees. Real fODFs are noisy,
and tight bends such as Meyer's loop or U-fibres are common, so `--galerkin-points 3` is the
setting to use.

Galerkin's own accuracy with points on, with one bin per voxel on these 3-voxel bands: it
falls below the walkers as the noise grows, by about a fifth at 15 degrees and by close to half
at 30 degrees. There, the fODF changes direction from point to point inside a voxel, and one
quadratic per direction and voxel cannot follow the walkers exactly.

More points move Galerkin only as far as the fODF varies inside a voxel. Where the lines for 3,
5 and 7 points lie together, the gap left to the walkers is the one quadratic per voxel, not the
point count. On the 4 mm hairpin, for one: 0.346 streamlines per seed with 3 points, 0.348 with
5, against 0.365 for the sampled walkers.

Finer bins (`--galerkin-bins`) close the gap, at 8 times the states per halving of the bin. On
the arc with 15 degrees of noise and points on, 2 bins per voxel side give 0.42 streamlines per
seed, against 0.40 for the sampled walkers (and 0.33 with one bin).

The bends' settings: 2 mm voxels, a 0.5 mm step, a 30 degree turning angle, a 100-direction
sphere (`repulsion100`, to keep the documentation's build quick), Watson lobes of concentration
30, and solves run until fewer than 1e-4 of the launched walkers are left (`--tol`).

## Many solves at once

Every solve on one model steps its walkers by the same rules. What differs is where they start,
what their ends are worth, which voxels they avoid and when they stop. `mpat.channels` steps
several solves together, one channel each. The pieces and cells are read once for all of them,
and in the turns at points each point's fODF is computed once for several channels. The results
are those of the solves one at a time, up to the order of floating-point sums.

A bundle's rounds are its launches from each end (two end kinds), times its avoid sets: two
rounds for most bundles. Each round is a channel, its forwards stepped together and then its
backwards. Each round on its own uses most of the GPU's time waiting on memory, so two channels
cost much less than twice one.

By default (`--galerkin-batch auto`), as many bundles are solved at once as fit in the GPU's free
memory. A batch holds each bundle's density on the GPU until it is done, and its rounds as
channels. Bundles share a model when each one's own voxels (the white matter its exclusions leave
it) are more than 85% of the model's: those kept to one side share that hemisphere's white
matter, and those that exclude little share all of it. Each bundle's exclusions are its channels',
so the results are the same as one at a time. The pyAFQ ROIs of every bundle are made first, then
the batches are solved; the maps, lines and table are in pyAFQ's order. `--galerkin-batch N` puts
at most N bundles in a batch, and `--galerkin-batch 1` solves one bundle at a time on its own
model, its rounds still together. Batches need one bin per voxel (`--galerkin-bins 1`) and
launched bundles, and are not made with `--live` or `--movie`. A bundle with a soft
maximum length is still solved on its own.

With `--galerkin-rounds-separately` (for a GPU with little memory), each bundle is solved on its
own and its rounds one after the other, a round's memory at a time. One bundle at a time, its
rounds are solved together whenever two fit on the GPU.

`mpat.channels.connectome` gives every pair of labels as a bundle (start: one label, end: the
other, nothing excluded) from one forward and one backward per label, instead of two of each per
pair. The forward from a label does not depend on the other end, nor the backward to a label on
where the walkers start. One backward to each label, read at each forward's step count, serves
every pair.

```python
from mpat import channels

con = channels.connectome(model, labels, densities=True)   # model: a mpat.galerkin.Galerkin
con["expected"]           # (R, R): each pair's expected streamlines
con["density"][(1, 2)]    # the bundle between labels 1 and 2, path length per voxel
```

## Colorflow maps

Every bundle's current (`_desc-current_dwimap`) is written with a colorflow map beside it
(`_desc-colorflow_dwimap`).  These
follow the convention of pyAFQ's color FA (`_model-tensor_param-cfa_dwimap`):

- Each voxel's colour is the flow's absolute direction: red along the array's first axis, green
  its second, blue its third.
- Its brightness is the flow's magnitude over the magnitude's 99.5th percentile, clipped at 1.

Each map is thus a picture of one bundle, loaded and viewed as color FA is.
`python -m mpat.flowlines <stem> --colorflow-only` writes the map from an existing current.
