# MPAT: Markov probabilistic absorbing tractography

[![docs](https://github.com/rokemlab/MPAT/actions/workflows/docs.yml/badge.svg)](https://rokemlab.github.io/MPAT/)

**Documentation:** <https://rokemlab.github.io/MPAT/>, including [how the method works](https://rokemlab.github.io/MPAT/algorithm.html), with animations.

MPAT computes white-matter bundles as exact expectations over infinitely many streamlines, with no sampling.

- **The chain.** Probabilistic tracking is treated as an absorbing Markov chain on (white-matter voxel, direction) states. The transitions are the analytic hop geometry of [MITTENS](https://github.com/mattcieslak/MITTENS), with the walker's incoming direction remembered between voxels.
- **Bundle selection.** Include, exclude and endpoint ROIs are applied with forward and backward passes over that chain. This is transition path theory's reactive density, with inclusion–exclusion for the include ROIs.
- **pyAFQ.** It supplies everything else: the fODF it would track on, the tissue PVE, the seeds (WM/GM interface), the bundle definitions, and their ROIs warped to the subject.

```python
from AFQ.api.participant import ParticipantAFQ      # or GroupAFQ: every participant in turn
import mpat

afq = ParticipantAFQ(dwi, bval, bvec, t1, output_dir)
mpat.run(afq, n_proc=8, max_mem="16GB")              # -> <output_dir>/mpat/
mpat.view(f"{output_dir}/mpat", t1=t1_masked, bundles=["LeftArcuate", "LeftCorticospinal"], glyphs=True)
```

The command line runs pyAFQ and MPAT on one participant:

```bash
mpat sub-01_dwi.nii.gz sub-01_dwi.bval sub-01_dwi.bvec sub-01_T1w.nii.gz out/ --n-proc 8 --max-mem 16GB
```

## Install

```bash
pip install maturin                                   # MITTENS v2 builds with Rust (https://rustup.rs)
pip install "mpat-tractography[viewer] @ git+<this repository>"
```

MITTENS v2 (`mittens-dmri`) is not on PyPI yet, so pip builds it from GitHub with your Rust toolchain.

## Options

| `mpat.run(...)` | CLI | default | |
|---|---|---|---|
| `n_proc` | `--n-proc` | required | threads |
| `max_mem` | `--max-mem` | required | memory budget. Bundles are packed into groups that share every pass over the transition matrix; the budget sets how many fit. |
| `moments` | `--moments` | off | spatial first moments: about 5× slower |
| `tol` | `--tol` | 1e-10 | remaining walker mass at which the solves stop |
| `angle` | `--angle` | 35 | maximum turn per one-voxel hop (degrees). |
| `double_odf` | `--single-odf` | doubleODF | `--single-odf` gives first-order hops (see [MITTENS](https://github.com/mattcieslak/MITTENS))|
| `flux` | `--flux` | off | also write each bundle's edge flux and through-flux maps (`docs/fields.md`); not with moments |
| `quantify` | `--quantify` | off | also quantify each bundle (`mpat.quantify`): `afd`, `tdimm`, `qharmonic`, `coherence`, `keff` maps, and mean length, AFD volume / area and cut flux in the table; needs the fODF's fixels and one extra whole-brain solve; not with moments |
| `current` | `--no-current` | on | write each bundle's current, the net flow of its walkers from one end to the other (`_desc-current_dwimap`, 3 volumes in mm, and `_desc-colorflow_dwimap`) |
| `flowlines` | `--flowlines N` | 0 (`--galerkin`: 100000) | also trace up to N streamlines along each bundle's current (`_desc-currentlines_tractography.trk`, `mpat.flowlines`); tens of seconds a bundle |
| `fixels` | `--fixels` | off | also write an MRtrix fixel directory: each bundle's expected streamlines through every fixel of the fODF, and its share of all traffic (`docs/fields.md` section 9); one extra whole-brain solve |
| `bundles` | `--bundles` | all in pyAFQ's bundle dictionary | pyAFQ names, e.g. "Left Arcuate"; output files drop the spaces (`bundle-LeftArcuate`) |
| `viz` | `--no-viz` | on | the collage and viewer pages below |
| `viz_colormap` | `--colormap` | actc | NiiVue colour map of the density on every viewer page, e.g. `turbo`, `hot`, `cubehelix`; `bundle` gives one hue per bundle |
| `mpat.afq.write_viz` | `--viz-only` | | solve nothing: rewrite a finished run's collage and viewer pages (e.g. after updating mpat); same arguments as the run, `--n-proc` not needed |
| `live` | `--live` | off | draw each bundle in 3-D in a browser while it is solved; the page's address is logged (`mpat.live`). With `--galerkin`: bundles from their ROIs only, each forward and its backward a step of each in turn, no pruning |
| `mpat.galerkin.run` | `--galerkin` | off | the bundles from fixed-step walkers, probabilistic tracking's (a step, then a new direction from the fODF within `--angle`), all at once and deterministically: a quadratic density per voxel and direction, stepped exactly (Lagrange-Galerkin), on an NVIDIA GPU with [Warp](https://github.com/NVIDIA/warp) (`pip install warp-lang`; `mpat.galerkin`; `--gpu DEVICE` picks the device, default the first); `--galerkin-step` (default 0.5 mm, as pyAFQ's `step_size`; `0.5vox` for a fraction of the smallest voxel side, the unit before 0.5 mm became the default; the log gives both), `--galerkin-sphere` (default `symmetric362`), `--galerkin-points N` (each voxel's walkers turn by the fODF interpolated at N³ Gauss points of the voxel, as DIPY's tracker does where each walker is; N ≥ 3, default 3; more points: finer fODF detail within a voxel), `--galerkin-interp` (the fODF at a point, trilinear between voxel centers: `all`, the default, from every voxel as DIPY's trackers, `wm` from the white matter's), `--galerkin-seed-mask NIFTI` (to match pyAFQ's maps: the bundles from streamlines seeded in the mask as pyAFQ's GPU tracker seeds them, `--galerkin-seed-count` random seeds with one streamline per fODF peak at each, instead of launches at the white matter's edge), `--galerkin-stop interp` (the default; needs `--galerkin-points`: walkers stop as pyAFQ's GPU tracker does, where the WM PVE trilinear at their point is ≤ `--galerkin-stop-threshold`, default 0.4, ending in that voxel whatever its tissue; `voxel` for the tissue labels' white-matter voxels); `--tol` is the walkers left of those launched (1e-4 is plenty); outputs in `<output_dir>/mpat-galerkin/` |
| `mni` | `--mni` | off | pyAFQ's template (MNI) ends throughout. By default the ends are the subject's own, from SynthSeg: the corticospinal tracts run from the precentral, paracentral and postcentral cortex to the brainstem, the optic radiations from the LGN to the pericalcarine, cuneus and lingual cortex, the temporal callosal bundle between the temporal lobes, and SynthSeg's thalami stand in for the template's thalamic ROIs. pyAFQ's waypoints and exclusions are kept, but for the optic radiations, which are their ends alone (`mpat.bundles.SYNTHSEG_RULES`); the log warns where an exclusion covers part of such an end. The hippocampal cingulum's and the fornix's SynthSeg ends stay either way (pyAFQ has none). SynthSeg's cortical parcellation and hypothalamus models run once per subject. With `--pyafq`, pyAFQ's recognition gets the same corticospinal and optic radiation ends |
| `lgn` | `--lgn PATH [PATH]` | SynthSeg's guess | the optic radiations' LGN: a [HIPS-THOMAS](https://github.com/thalamicseg/hipsthomasdocker) output folder (label 9 of `left/thomasfull_L.nii.gz`, `right/thomasfull_R.nii.gz`) or two masks, left and right, in the T1's world space. By default it is guessed from SynthSeg's labels with no registration (`mpat.afq.lgn_guess`): in a frame of the subject's own thalami, the lateral-inferior thalamus and adjoining ventral diencephalon in the middle of the thalamus's A-P length (behind it, the pulvinar), the point nearest both the hippocampus and the ventral diencephalon, and a ball of 0.14 × the thalamus's A-P length around it (about 4 mm in an adult), in the thalamus and ventral diencephalon. The log gives its place in thalamus coordinates |
| `lgn_grow_mm` | `--lgn-grow MM` | 2 (`--galerkin`: 0) | MPAT's chain grows the optic radiations' LGN ends by MM: its one-voxel hops reach fewer of the guessed LGN's voxels than Galerkin's walkers |
| `ends_only` | `--ends-only` | off | drop the bundles' include ROIs (waypoints): start / end ROIs, exclusions and the hemisphere still define them, the hemisphere cut at a midline plane fitted to SynthSeg; the anterior thalamic, inferior fronto-occipital, inferior and middle longitudinal, arcuate, uncinate and cingulum bundles end in the subject's own SynthSeg parcels (WMQL's definitions, no template ROI: `ENDS_ONLY_RULES`); with `--mni`, the optic radiations' template thalamic end is then cut to its lateral-posterior-inferior eighth (the LGN's). Every solver (chain, `--galerkin`) and `--rois-only`; with `--galerkin`, far fewer solves |
| `movie` | `--movie [FRAMES]` | off | also write each bundle's solves as a video, `<bundle>_desc-solves.mp4`: the walkers spreading from the ends (forward), their chance of reaching an end spreading back (backward), then the bundle; maximum-intensity projections, at most FRAMES frames per solve (default 40). The chain (not with `--live`) and `--galerkin` (`--galerkin-movie` is the same flag; bundles from their ROIs: the two solves together, three rows a frame -- the walkers, the importance and the bundle so far) |

Any pyAFQ setting goes on the `ParticipantAFQ`; with the CLI, pass it as `--afq-kwargs`. That covers the fODF model (`tracking_params={"odf_model": ...}`), the PVE, custom bundle dictionaries including subject-space ROIs, and `segmentation_params={"dist_to_atlas": ...}`. `--afq-kwargs` takes JSON, or a Python expression that gives a dict, for settings that are Python objects. The expression sees `afd` (`AFQ.data.fetch`), `abd` (`AFQ.api.bundle_dict`), the `AFQ.definitions` image and mapping classes, `np` and `nib`. For example, an infant run:

```bash
mpat dwi.nii.gz dwi.bval dwi.bvec T2w.nii.gz out/ --n-proc 12 --max-mem 16GB \
    --afq-kwargs 'dict(reg_template_spec=afd.read_pediatric_templates()["UNCNeo-withCerebellum-for-babyAFQ"],
                       bundle_info=abd.baby_bd(), pve="babyseg", brain_mask_definition=BabyBrainMask())'
```

## Outputs (`<output_dir>/mpat/`, or `mpat-moments/`)

| file | |
|---|---|
| `<sub>_bundle-<Name>_desc-density_map.nii.gz` | expected steps of bundle streamlines in each voxel, summed over all seeds |
| `..._desc-afd_map.nii.gz` | with `quantify`: analytical SIFT2 density: the bundle's share of each fixel's Apparent Fibre Density (AFD, in steradians), summed over the voxel's fixels (`mpat.quantify`) |
| `..._desc-tdimm_map.nii.gz` | with `quantify`: chord-weighted track-density image (expected physical streamline length in mm traversed per voxel) |
| `..._desc-qharmonic_map.nii.gz` | with `quantify`: Laplace–Beltrami harmonic committor coordinate $q \in [0, 1]$ from start ($0$) to end ($1$) on the bundle's reactive flux graph |
| `..._desc-coherence_map.nii.gz` | with `quantify`: directional coherence $\in [0, 1]$ of the bundle's 26-neighbour reactive edge flux in each voxel |
| `..._desc-keff_map.nii.gz` | with `quantify`: effective branching number $K_{\text{eff}} = \exp(H) \in [1, 26]$ of the bundle's outgoing reactive flux |
| `..._desc-endpoints_map.nii.gz` | expected bundle endpoints per grey-matter or edge voxel (two per streamline) |
| `..._desc-visitodf_dwimap.nii.gz` | visitation ODF: the directions the bundle's streamlines travel in each voxel, as SH in the fODF's basis (DIPY descoteaux07, lmax 8), in expected visits per steradian; it integrates to the density. Written where the density is at least 1e-3 of its peak |
| `..._desc-seedprob_probmap.nii.gz` | probability that the streamline seeded in each interface voxel belongs to the bundle |
| `..._desc-start_mask`, `_desc-end_mask` | the endpoint ROIs used (pyAFQ's `dist_to_atlas` applied) |
| `..._desc-core_path.tsv`, `_desc-core.trx` | the bundle's core: the cross-section ridge path, 100 nodes |
| `..._desc-throughflux_map.nii.gz`, `_desc-edgeflux_map.nii.gz` | with `quantify`: expected bundle-streamline steps leaving each voxel, and the same per neighbour (26 volumes) |
| `<sub>_desc-mpat_fixels/` | with `fixels`: MRtrix fixel directory (`index`, `directions`, `<bundle>_streamlines`, `all_streamlines`, `<bundle>_share`, `<bundle>_share_of_bundles`) |
| `..._desc-summary.json` | settings, solve diagnostics, mass check, and per-bundle quantifications |
| `<sub>_desc-mpat_table.tsv` | per bundle: expected streamlines, mean length (mm), AFD tract volume ($\text{mm}^3$), AFD cross-sectional area ($\text{mm}^2$), median cut-flux, columns, steps, time |
| `<sub>_desc-mpat_dseg.nii.gz` | the tissue labels used: 1 WM, 2 GM, 3 CSF, 4 brain edge |
| `<sub>_desc-mpat_collage.png` | every bundle's density as sagittal, coronal and axial maximum-intensity projections, log scale (`viz`) |
| `<sub>_desc-mpat_view.html` | viewer page with every bundle: densities and cores (`viz`) |
| `..._bundle-<Name>_desc-view.html` | viewer page for one bundle, with its visitation-ODF glyphs and the fODF (`viz`) |

`mpat.view` returns an [ipyniivue](https://github.com/niivue/ipyniivue) widget. It shows the three slices and a 3-D render as an equal 2 × 2 grid, each bundle's density on a log scale from 1e-3 of its peak (in `actc`, or `colormap=`; its opacity falls off with the density, `falloff=`), and its core as a tube in the bundle's own colour. Every volume is cropped to the head and the bundles, so the views fill their space. The density is opaque over the background in the slices, and the 3-D view ray-marches each bundle's density volume (NiiVue's volume renderer) inside a lit head cut open towards the camera; on the web page from `save_html`, the threshold slider moves the 3-D render's floor too. Double-click a view to enlarge it to the whole widget, and double-click again for all four (on the web page, Esc works too).

With `glyphs=True` (or a list of bundle names) it also draws the visitation ODFs as glyphs, like fODF glyphs. Where the fODF has a crossing, the glyph shows only the lobe the bundle uses. Glyphs follow the slices: every voxel at or above `glyph_floor` (1e-2 of the peak) gets one, drawn on the three slices through the crosshair, and redrawn as you click or scroll. The slices start at the core's midpoint. Options:

- `fodf=` takes an SH image on the same grid (pyAFQ's `*_model-csd_param-wm_dwimap.nii.gz`) and draws it as translucent grey glyphs at the same voxels, for comparison.
- `glyph_planes=(x, y, z)` starts the slices elsewhere (mm); `"all"` draws every glyph at once, which is heavy.
- `glyph_norm=False` sizes glyphs by visits instead of normalising each one.
- `glyph_color` is `"direction"` or `"bundle"`.

`mpat.viewer.save_html("bundles.html", folder, glyphs=True, ...)` writes the same scene as a standalone web page to open in any browser or share. It has controls for the layout, each bundle's density, core and glyphs, the opacities, and whether scrolling moves slices or zooms. Two log-scale sliders set the faintest density shown (down to 1e-6 of each bundle's peak) and the faintest voxel that gets a glyph (down to 1e-3). A checkbox (on by default) draws each bundle as an opaque surface at the density slider's level, redrawn as the slider moves; the notebook widget draws it at `floor`. The data are embedded and the page meshes the glyphs itself. NiiVue loads from a CDN; pass `niivue_js=` a local `niivue.umd.js` (npm `@niivue/niivue`, `dist/`) to embed it and work offline.


## Method

- **Tissue.** As pyAFQ's tracker: walkers move where the WM PVE exceeds 0.4 inside the fODF mask. Other voxels in the mask are grey matter (GM PVE at least the CSF PVE), which absorbs walkers, or CSF, which walkers never enter: every hop into CSF has zero probability, and the walker's other hops share its probability. A walker whose only ways on lead into CSF dies in white matter (invalid).
- **Geometry (MITTENS v2).**
  - A hop is one voxel long (of the smallest voxel side) and turns less than `angle`.
  - MITTENS enumerates every hop sequence inside a voxel, with the exact volume of start points, on DSI Studio's 642-direction sphere. Anisotropic voxels are exact.
  - MPAT adds each path's last direction class (the walker's memory), its box of start points (for moments), and a preorder prefix tree (`geometry._build_prefix_tree`) that skips zero-fODF subtrees in $O(1)$ time during matrix assembly.
- **Transitions.**
  - A state is (voxel, one of 26 direction classes). Its transitions are sums over MITTENS paths of the fODF's turning probabilities times the doubleODF look-ahead, conditioned on the incoming direction.
  - Each transition is stored as a 1-byte slot into its class's template of (neighbour, class) pairs, plus a float64 weight. One copy serves forward (scatter) and backward (gather) steps.
- **Bundles.**
  - One backward solve per (avoid set × end kind) gives every state's probability of completing the bundle's requirements, shared by all seeds.
  - One forward solve from every seed's launch, weighted by its partner half's completion, gives the occupancy. Occupancy × completion is the bundle density.
- **Spatial moments.** States also carry their mean sub-voxel position, with a linear (Prather) closure that is exact per MITTENS path (`ChainConfig(moments=True)`, with optional slope-limited `"positivity"` or $3 \times 3$ `"transverse"` closures). Without them, every voxel restarts its paths from a uniform position, which makes bundles several times too wide.
- **Visitation ODFs.** The bundle density is kept per direction class (state), then spread over the sphere within each class as the chain itself assumes (q ∝ X·Y, the fODF times its cone sum). It is symmetrised and fitted with SH.
- **Fixels.** The walkers' headings are known per voxel, so a bundle's density splits exactly among the fODF's lobes: `mpat.fixels` segments the fixels in parallel L1-cache Numba and pre-aggregates class-to-fixel weights (`_w_fix`), giving each bundle's expected streamlines through every fixel in ~40 ms (`mpat.DirectedFixelChain` also builds a chain directly on the segmented lobes). See `docs/fields.md` section 9.
- **Bundle fields.** The occupancy and completion solutions behind the maps can be kept (`segment_bundles(keep_fields=True)`, `mpat.fields`): they give the bundle's edge flux (expected streamline steps along every transition, conserved, counting the streamlines across any cut), committors (where the walks through a voxel end) and an exact endpoint filter. `docs/fields.md` explains them and reports a test-retest evaluation.

## Extensions: doing streamline-era analyses without streamlines

Dropping individual streamlines does not mean losing quantitative tractometry, SIFT/SIFT2 filtering, or structural connectomes. Because the chain's transition-path fields give the exact directional density, 26-neighbour reactive edge flux, and fixel traffic at every white-matter voxel, standard streamline-era analyses have closed-form Markov counterparts (`docs/fields.md` section 10; full benchmarks and visual atlases in `docs/benchmarks/exploration_results.md`):

- **Cores and harmonic along-tract coordinates (`mpat.core`, `mpat.quantify`).**
  - *1-D cross-section ridge core (`bundle_core`):* A first Dijkstra shortest path (`cost = -log(density / peak)`) finds the bundle corridor between the endpoint anchors (`split_ends`). Multi-source Dijkstra from that path partitions the bundle into orthogonal cross-sections, and a second Dijkstra pass with cost $-\log(\text{density} / \max_{\text{cs}} \text{density})$ follows the cross-sectional peak with **zero length penalty**, so the core never cuts corners around bends (`_desc-core.trx`, `_desc-core_path.tsv`).
  - *3-D harmonic committor field (`harmonic_tractometry`):* Solving the Laplace–Beltrami Dirichlet equation $(L_W + \operatorname{diag}(g_S + g_E))\,q = g_E$ on the bundle's symmetrized reactive flux graph gives an intrinsic coordinate $q_{\text{harmonic}} \in [0, 1]$ (`_desc-qharmonic_map.nii.gz`) whose level sets are everywhere orthogonal to the flow and carry a conserved net reactive current $\mathcal{I}_{\text{cut}}(q)$ equal to the bundle's expected streamline count.
- **Branching, fanning, and fiber coherence (`mpat.quantify.routing_entropy_and_coherence`).**
  - The bundle's 26-neighbour outgoing reactive flux $F_b(v, n)$ isolates *this* bundle's transitions even inside crossing-fiber voxels. Its normalized routing distribution $p_b(n \mid v)$ yields the **effective branching number** $K_{\text{eff}}(v) = \exp(H_b(v)) \in [1, 26]$ (`_desc-keff_map.nii.gz`) and **directional flux coherence** $\text{coh}_b(v) \in [0, 1]$ (`_desc-coherence_map.nii.gz`), separating tight deep-white-matter trunks ($K_{\text{eff}} \approx 5\text{–}7$, $\text{coh} \approx 0.7\text{–}0.8$) from cortical fans ($K_{\text{eff}} \approx 8.5\text{–}10$, $\text{coh} \approx 0.5$).
- **Analytical SIFT and SIFT2 on bundles (`mpat.quantify.afd_tract_metrics`).**
  - Raw visitation density (`density_t`) scales with seed count and is inflated by path length $L$. Dividing a bundle's fixel traffic $n_b(f)$ by the unconditioned whole-brain fixel traffic $n_{\text{all}}(f)$ and multiplying by the lobe's Apparent Fibre Density $\text{AFD}(f)$ gives the bundle's seed-invariant intra-axonal density (`_desc-afd_map.nii.gz`) and **AFD-calibrated tract volume** $\mathcal{V}_{\text{AFD}}$ ($\text{mm}^3$) without iterative SIFT optimization. Dividing $\mathcal{V}_{\text{AFD}}$ by the exact Markov mean streamline length $\bar{L}_b$ (from the chord-weighted TDI map `_desc-tdimm_map.nii.gz`) removes length bias to give the **effective axonal cross-sectional area** $\mathcal{A}_{\text{AFD}} = \mathcal{V}_{\text{AFD}} / \bar{L}_b$ ($\text{mm}^2$).
- **Whole-brain SIFT2 structural connectivity matrices (`mpat.connectome.build_connectome`).**
  - Given any cortical/subcortical parcellation with $R$ parcels in dMRI space, `build_connectome` solves two batched $R$-column backward systems — hitting probabilities $(I - Q) B = R_{\text{abs}} E_{\text{GM}}$ and expected path lengths $(I - Q) M_{\text{len}} = d_{\text{chord}} \odot B$ — and projects them onto the forward and antipodal backward weights of every white-matter fixel. That partitions the brain's total intra-axonal AFD volume across all $\binom{R}{2}$ parcel pairs in closed form (`~135 s` for 100 Schaefer parcels), yielding seed-free $R \times R$ matrices of SIFT2 volume $V_{\text{AFD}}(i, j)$ ($\text{mm}^3$), mean streamline length $\bar{L}_{ij}$ ($\text{mm}$), and length-debiased cross-sectional area $\mathcal{A}_{\text{AFD}}(i, j) = V_{\text{AFD}}(i, j) / \bar{L}_{ij}$ ($\text{mm}^2$).


