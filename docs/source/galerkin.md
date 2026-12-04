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

## The walkers' density: a quadratic per voxel

In each white-matter voxel and for each direction of the sphere, the walkers heading that way
are a quadratic density in space, 10 coefficients. A solve holds these coefficients for every
voxel and direction that has fODF, and updates them one step at a time.

```{generated-figure} galerkin_step
:name: fig-galerkin-step

**a** The 10 quadratics a voxel's density is held in, per direction: products of Legendre
polynomials across the voxel of total degree up to 2, orthonormal, so each coefficient is the
density times its quadratic, integrated over the voxel. The first is how many walkers there are; the
others tilt, bulge or skew them inside the voxel. **b** The walkers in **c**'s voxel as the sum of
these, each times its coefficient. **c**–**e** One step, drawn in 2-D with the step enlarged
(0.5 mm in a 2 mm voxel is a quarter of the voxel). **c** A voxel's walkers heading *m*. **d** The
shift. Every walker moves one step along
*m*, so the voxel's density moves as a whole and lands across up to 8 voxels (4 in 2-D). It is cut
into pieces by the cells its walkers' paths cross. Each piece's density is projected onto the
quadratics of the voxel it lands in, exactly: one fixed 10 x 10 matrix per piece and direction, computed once.
A piece whose path crosses a cell outside the white matter leaves there, ending in an ROI or
lost. **e** The turn. In the voxel they land in, the walkers that arrived heading *m* take a new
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
the 8 voxel centres around it. With one fODF per voxel (`--galerkin-points` off), all of a
voxel's walkers turn by the same fODF: the voxel's own. So the fibre direction
a walker follows jumps at every voxel boundary.

`--galerkin-points 3` turns each voxel's walkers at its 27 Gauss points (3 per side) instead. At
each point the fODF is interpolated as DIPY's tracker interpolates it. The part of the density
there turns by it, and the turned walkers are projected back onto the voxel's quadratics. Three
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

```{animation} galerkin_walkers
:name: fig-galerkin-walkers

The walkers launched from one cap, step by step, points off (left) and on (right). A solve
does not move points: each step shifts the shapes its quadratics give, 10 numbers per voxel and
direction. Each column of voxels (the band's 3 layers) is drawn as that shape, seen from above
and summed over the directions: opaque where the walkers are densest and see-through where they
thin, lopsided where they pile against a face. It is coloured by how many walkers the column
holds. In the hairpin they leak
out of the turn without points. In the noisy arc they scatter at every voxel boundary.
```

More points per voxel side sample the fODF more finely inside each voxel: 5 (125 points) and 7
(343 points), below. Each costs more per step than 3, roughly in proportion to the points.

```{animation} galerkin_walkers_more
:name: fig-galerkin-walkers-more

As the animation above, with 5 points per voxel side (left) and 7 (right).
```

## How large is the effect

The figure below counts streamlines seeded in the first quarter of each bend (both
halves, as a bidirectional streamline) that join its two caps. Galerkin's solves, with 3 to 6
points per voxel side (lines), are compared with DIPY-style walkers sampled one by one
(markers): each walker turns by the fODF interpolated at its own position, as DIPY's tracker
does.

```{generated-figure} galerkin_sweep
:name: fig-galerkin-sweep

Streamlines joining the two ends of a bend, per seed, as the hairpin's radius grows (**a**) and
as the noise in the fODFs grows (**b**). Lines: Galerkin with 3 (orange) and 5 (blue) points per
voxel side (solid), and with 4 (orange) and 6 (blue) (dashed). Markers: DIPY-style walkers
sampled one by one (2,000 per seed; bars: two standard errors, mostly smaller than the markers).
```

Without points (one fODF per voxel; not drawn), Galerkin falls well short of the walkers. The
gap is small for gentle bends with clean fODFs. It grows as the turn tightens: about a quarter
fewer streamlines around the 4 mm hairpin. It grows most as the fODFs get noisier: about half as
many streamlines at 15 degrees of noise, and close to a quarter at 30 degrees. Real fODFs are
noisy, and tight bends such as Meyer's loop or U-fibres are common, so points are needed.

With points, how many matters, and an even count does better than the odd one above or below
it. As the noise grows, 3 points per side fall well below the walkers (about a fifth fewer
streamlines at 15 degrees of noise, two fifths at 30) and 5 points less so (a tenth, three
tenths), while 4 and 6 stay within a few percent of them (under 2% at 15 degrees, 7 to 9% at
30). A possible reason: an odd count puts a point at the voxel's centre, where the interpolated
fODF is the voxel's own noisy one, while an even count reads the fODF only between voxel
centres. On the clean hairpins every count is within about 5% of the walkers. More points cost
time in the turns in proportion to their number (4 per side: 64 against 27), and no memory.

This may depend on the fODFs: these bends have one smooth Watson lobe per voxel and 2 mm voxels.

The bends' settings: 2 mm voxels, a 0.5 mm step, a 30 degree turning angle, a 100-direction
sphere (`repulsion100`, to keep the documentation's build quick), Watson lobes of concentration
30, and solves run until fewer than 1e-4 of the launched walkers are left (`--tol`).

## Current lines

A solve gives a bundle as densities, not as streamlines. To draw it as lines
(`--flowlines`), MPAT follows the bundle's current: in each voxel, its walkers in each heading
times that heading, summed over the headings. This is the net flow of the walkers that join the two
ends, pointed from one end to the other. Between the ends no walkers are made or lost, so the
current has no sources or sinks there (up to discretisation): lines that follow it run from one
end to the other and do not cross. They are traced with midpoint steps along the current,
interpolated trilinearly between voxel centres.

A line is not one walker. Each walker turns at random, step by step. The current is their average
flow, so a line follows where the bundle's walkers go on the whole.

```{animation} galerkin_current
:name: fig-galerkin-current

Ten current lines on each bend, from solves with points 3, seeded evenly across the white
matter next to one cap in the band's middle layer and traced along the current to the other cap.
In a run, `--flowlines` seeds lines evenly over the whole bundle instead, and drops those that do
not join its two ends.
```

```{figure} ../static/examples/cst_currentlines.png
:name: fig-cst-currentlines
:width: 360px

Current lines of a corticospinal tract (CST) from a whole-brain run on an IXI subject, scanned
at Guy's Hospital on a 1.5T Philips scanner with only 15 diffusion directions and 1.75 x 1.75 x
2.35 mm voxels. The lines are coloured by their direction (red: left-right, green: front-back,
blue: up-down).
```
