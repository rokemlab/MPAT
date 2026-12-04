"""MPAT's bundles: pyAFQ bundle dictionaries plus MPAT's own rules.

A bundle is defined by a pyAFQ ``BundleDict`` entry (include / exclude / start / end ROIs,
``cross_midline``, ``space``), which pyAFQ warps into the subject for MPAT.  What MPAT does
beyond that is a rule, kept as data in one place:

* ``MPAT_RULES`` -- rules for pyAFQ's own bundles, by name, applied to whichever bundle
  dictionary a run uses (so a plain pyAFQ dictionary gets them too);
* ``SYNTHSEG_RULES`` -- the same, the subject's own endpoints from SynthSeg in place of pyAFQ's
  template ones (the corticospinal tracts, the optic radiations, the temporal callosal bundle);
  applied unless a run asks for the templates (``mni``, ``--mni``);
* an entry's ``"mpat"`` sub-dictionary -- rules carried by the bundle itself, which override
  ``MPAT_RULES``.  Newer pyAFQ rejects unknown criteria, so pyafq_bd(bd) strips this key
  before pyAFQ's own recognition.

Rules (``RULE_DEFAULTS`` hold for every bundle that does not set them):

    exclude_mni_boxes  extra exclusion ROIs, MNI boxes {x: (lo, hi), y: ..., z: ...} in mm,
                       warped with pyAFQ's mapping
    include_mni_boxes  the same, as inclusion ROIs
    drop_include  leave pyAFQ's include ROIs out (the bundle by its ends and exclusions alone)
    drop_exclude  leave pyAFQ's exclude ROIs out (the hemisphere, cross_midline, still applies)
    behind_others  include ROIs (their places in pyAFQ's list, from 0) cut to what lies behind
                   (posterior to: world y less than) all of the bundle's other include ROIs
    keep_include  only these of pyAFQ's include ROIs (their places in its list, from 0)
    subtract  bundles whose density is subtracted from this one's once all are solved, floored
              at 0 (mpat.afq.subtract_densities)
    start_synthseg     start / end ROIs as SynthSeg labels of the subject (AFQ.nn.synthseg
    end_synthseg       SynthSegLabels names or values); they replace any template start / end
    start_mask         start / end ROIs as masks of the subject (paths or images, any grid: nearest
    end_mask           neighbour onto the DWI's); they replace any template or SynthSeg start / end
    synthseg_tol_mm    how far start / end ROIs given as SynthSeg labels or masks are grown, mm (None:
                       pyAFQ's dist_to_atlas, 4 mm by default, as for template ROIs; 0: as they are)
    thalamus           "synthseg": a start / end ROI that is the template's thalamus becomes the
                       subject's SynthSeg thalamus (when pyAFQ's tissue comes from SynthSeg);
                       "template": keep it
    lgn                "start" / "end": that ROI is the subject's lateral geniculate nucleus on the
                       bundle's side (mpat.afq.lgn_rois: SynthSeg's thalamus and its neighbours, or
                       masks given, e.g. HIPS-THOMAS's)
    start_front        (labels, anchors): start / end ROIs get these SynthSeg labels' voxels that lie in
    end_front          front of the anchor labels' frontmost voxel (WMQL's "temporal and
                       anterior_of(amygdala)"; the axis from SynthSeg: mpat.ends)
    exclude_synthseg   extra exclusions: these SynthSeg labels and, for cortical parcels, the white
                       matter within 5 mm under them (mpat.ends; WMQL's "not in")
    exclude_posterior_of  exclude what lies behind these SynthSeg labels' backmost voxel
    exclude_lateral_of    exclude what lies farther from the midline than these SynthSeg labels
    exclude_medial_of     exclude what lies nearer the midline than these SynthSeg labels' lateral edge
    exclude_between    [(a, b), ...]: exclude what lies between SynthSeg labels a and b (mpat.ends;
                       capsule(side): the extreme / external capsule, putamen to insula)
    include_coronal    (a, b, at): an include ROI (a gate): what lies between SynthSeg labels a and
                       b, on a coronal sheet through the ``at`` labels' centroid (mpat.ends)
    hemisphere         True: kept to its hemisphere even if its entry says nothing of cross_midline

``ENDS_ONLY_RULES`` -- with ``--ends-only``, the bundles that have them are defined by the subject's
SynthSeg labels alone, from the White Matter Query Language's FreeSurfer definitions (Wassermann
et al. 2016, Brain Struct Funct; tract_querier's freesurfer_queries_bsf2016.qry and
freesurfer_queries.qry): their endpoint regions, pyAFQ's waypoints, exclusions and MNI boxes
left out, the midline a plane fitted to SynthSeg (mpat.ends), nothing registered.  The other
bundles keep their ends and lose their waypoints, as before.

A cross_midline=False bundle is kept to its hemisphere strictly: the other side of world x = 0
is excluded (images must be oriented so that the midline is x = 0).

``mpat_bd()`` is MPAT's default dictionary: pyAFQ's defaults (default + SLF + callosal) and
the hippocampal cingulum and the fornix (MPAT only: its ends are SynthSeg labels, which
pyAFQ's segmentation does not read; ``fornix=False`` leaves it out; pyafq_bd(bd) gives the
dictionary pyAFQ's own recognition accepts).  Its corticospinal tracts, optic radiations and
temporal callosal bundle end in SynthSeg's labels (SYNTHSEG_RULES), keeping pyAFQ's waypoints and
exclusions but for the optic radiations' (their ends alone); with ``mni`` they are pyAFQ's, template ends and all.  The hippocampal cingulum's
and the fornix's SynthSeg ends stay either way: pyAFQ has no template ends for them.
"""
from __future__ import annotations

# The fornix and septum pellucidum on the midline, under the corpus callosum and over the
# thalami, from the fornix's columns (in front of the thalami) back along its body (MNI mm).
FORNIX_BOX_MNI = dict(x=(-3.0, 3.0), y=(-28.0, 15.0), z=(-5.0, 22.0))
# The fornix's waypoint: a coronal plane through its body, on the midline over the thalami,
# behind the columns.  FORNIX_BOX_MNI reaches down to the roof of the hypothalamus, so a walker
# going straight across from the hippocampal head to the hypothalamus (the short way, under the
# thalamus) touched it; the body is only reached the long way, up the crus behind the thalamus
# and forward over it, as the fornix runs.  A plane across the body (y = -15 mm), not a box
# around it: the fornix runs through the body from back to front, so as a gate (mpat.gates) the
# plane is the wall it crosses and the body's cross-section the hole.  (A box, thinnest across
# the midline, made a sagittal wall the fornix never crosses.)
FORNIX_BODY_MNI = dict(x=(-4.0, 4.0), y=(-16.0, -14.0), z=(8.0, 22.0))

RULE_DEFAULTS = dict(exclude_mni_boxes=(), include_mni_boxes=(), start_synthseg=None,
                     end_synthseg=None, start_mask=None, end_mask=None, synthseg_tol_mm=None,
                     thalamus="synthseg", lgn=None, drop_include=False,
                     drop_exclude=False, subtract=(), behind_others=(), keep_include=None,
                     start_front=None, end_front=None, exclude_synthseg=(),
                     exclude_posterior_of=None, exclude_lateral_of=None, exclude_medial_of=None,
                     exclude_between=(), include_coronal=None, hemisphere=False)

# SynthSeg's (Desikan-Killiany) temporal lobe, as FreeSurfer's lobes group it
SYNTHSEG_TEMPORAL = ("SUPERIORTEMPORAL", "MIDDLETEMPORAL", "INFERIORTEMPORAL", "TRANSVERSETEMPORAL", "BANKSSTS",
                     "TEMPORALPOLE", "FUSIFORM", "ENTORHINAL", "PARAHIPPOCAMPAL")

MPAT_RULES = {
    # walkers otherwise reach the thalamus along the fornix on the midline; the real ATR runs
    # lateral to the ventricles
    "Left Anterior Thalamic": dict(exclude_mni_boxes=[FORNIX_BOX_MNI]),
    "Right Anterior Thalamic": dict(exclude_mni_boxes=[FORNIX_BOX_MNI]),
    # the vertical occipital fasciculus by its ends alone, less the posterior arcuate's and the
    # temporo-parietal tract's densities (floored at 0) -- roughly what pyAFQ's rule against the
    # posterior arcuate does
    "Left Vertical Occipital": dict(drop_include=True, subtract=["Left Posterior Arcuate", "Left Temporo-parietal"]),
    "Right Vertical Occipital": dict(drop_include=True,
                                     subtract=["Right Posterior Arcuate", "Right Temporo-parietal"]),
}


SYNTHSEG_CST_CORTEX = ("PRECENTRAL", "PARACENTRAL", "POSTCENTRAL")   # the central (sensorimotor) cortex
SYNTHSEG_V1 = ("CUNEUS", "PERICALCARINE", "LINGUAL")   # the optic radiations' cortex: V1's banks, above and below


def synthseg_cst_labels(side):
    """(start, end) SynthSeg labels of the corticospinal tract on ``side``: the precentral,
    paracentral and postcentral cortex (SYNTHSEG_CST_CORTEX, SynthSeg's cortical parcellation),
    and the brainstem."""
    h = {"Left": "LH", "Right": "RH"}[side]
    return [f"CTX_{h}_{p}" for p in SYNTHSEG_CST_CORTEX], ["BRAIN_STEM"]


def _side_rules():
    out = {}
    for side in ("Left", "Right"):
        start, end = synthseg_cst_labels(side)
        # the central cortex to the brainstem, not grown: the subject's own labels, with no
        # registration error to allow for (pyAFQ's waypoints and exclusions kept, as gates)
        out[f"{side} Corticospinal"] = dict(start_synthseg=start, end_synthseg=end, synthseg_tol_mm=0.0)
        # the LGN (lgn_rois) to the calcarine, cuneus and lingual cortex, not grown: by its ends alone
        # (pyAFQ's waypoints and exclusions left out; kept to its hemisphere)
        h = {"Left": "LH", "Right": "RH"}[side]
        out[f"{side} Optic Radiation"] = dict(lgn="start", end_synthseg=[f"CTX_{h}_{p}" for p in SYNTHSEG_V1],
                                              synthseg_tol_mm=0.0, drop_include=True, drop_exclude=True)
    return out


SYNTHSEG_RULES = {
    **_side_rules(),
    # the temporal callosal fibres from temporal lobe to temporal lobe: SynthSeg's temporal cortex
    # as the ends (pyAFQ's order runs right -> midline -> left: the right is the start), not grown,
    # and of the waypoints only the midsagittal one (the 2nd) -- the temporal waypoints, as gates,
    # bent the walls oddly
    "Callosum Temporal": dict(start_synthseg=[f"CTX_RH_{p}" for p in SYNTHSEG_TEMPORAL],
                              end_synthseg=[f"CTX_LH_{p}" for p in SYNTHSEG_TEMPORAL], synthseg_tol_mm=0.0,
                              keep_include=[1]),
}
# the bundles whose SynthSeg ends pyAFQ's own recognition gets too (mpat.afq.synthseg_ends_for_pyafq)
PYAFQ_SYNTHSEG_ENDS = tuple(n for n in SYNTHSEG_RULES if "Corticospinal" in n or "Optic Radiation" in n)

# Desikan-Killiany groups as WMQL's FreeSurfer queries have them
DK_OCCIPITAL = ("LINGUAL", "PERICALCARINE", "CUNEUS", "LATERALOCCIPITAL")
DK_PARIETAL = ("POSTCENTRAL", "PRECUNEUS", "SUPRAMARGINAL", "SUPERIORPARIETAL", "INFERIORPARIETAL")
DK_CINGULATE = ("CAUDALANTERIORCINGULATE", "ISTHMUSCINGULATE", "POSTERIORCINGULATE", "ROSTRALANTERIORCINGULATE")
DK_IFG = ("PARSOPERCULARIS", "PARSTRIANGULARIS", "PARSORBITALIS")
DK_MFG = ("ROSTRALMIDDLEFRONTAL", "CAUDALMIDDLEFRONTAL")
DK_OFC = ("LATERALORBITOFRONTAL", "MEDIALORBITOFRONTAL")
# WMQL's prefrontal (thalamo_prefrontal), with the medial orbitofrontal cortex added
DK_PREFRONTAL = ("PARSTRIANGULARIS", "PARSORBITALIS", "SUPERIORFRONTAL", "ROSTRALMIDDLEFRONTAL", "FRONTALPOLE",
                 "LATERALORBITOFRONTAL", "MEDIALORBITOFRONTAL")


def capsule(side):
    """The extreme / external capsule on ``side`` ("Left" / "Right"): what lies between the
    putamen and the insular cortex (an exclude_between pair)."""
    s, h = {"Left": ("LEFT", "LH"), "Right": ("RIGHT", "RH")}[side]
    return [f"{s}_PUTAMEN"], [f"CTX_{h}_INSULA"]


def _ends_only_rules():
    """ENDS_ONLY_RULES: each bundle's two ends as SynthSeg labels, nothing else of pyAFQ's (the
    corticospinal tracts and optic radiations keep their SYNTHSEG_RULES)."""
    off = dict(start_mask=None, end_mask=None, lgn=None, synthseg_tol_mm=0.0, drop_include=True, drop_exclude=True,
               exclude_mni_boxes=(), include_mni_boxes=(), keep_include=None, behind_others=(), subtract=(),
               start_front=None, end_front=None, exclude_synthseg=(), exclude_posterior_of=None,
               exclude_lateral_of=None, exclude_medial_of=None, exclude_between=(), include_coronal=None,
               hemisphere=True)
    out = {}
    for side, h, s in (("Left", "LH", "LEFT"), ("Right", "RH", "RIGHT")):
        dk = lambda *groups: [f"CTX_{h}_{p}" for g in groups for p in g]   # noqa: E731
        rule = lambda **kw: {**off, **kw}                                  # noqa: E731
        # nothing below or behind the thalamus: the brainstem, ventral diencephalon and cerebellum, and
        # what lies behind the thalamus's back; nor the extreme / external capsule
        out[f"{side} Anterior Thalamic"] = rule(start_synthseg=[f"{s}_THALAMUS"], end_synthseg=dk(DK_PREFRONTAL),
                                                exclude_synthseg=["BRAIN_STEM", f"{s}_VENTRAL_DC",
                                                                  f"{s}_CEREBELLUM_CORTEX",
                                                                  f"{s}_CEREBELLUM_WHITE_MATTER"],
                                                exclude_posterior_of=[f"{s}_THALAMUS"],
                                                exclude_between=[capsule(side)])   # off the uncinate / IFOF
        # frontal to occipital or parietal, through the extreme / external capsule: a gate on a coronal
        # sheet through the putamen whose hole is what lies between the putamen and the insula
        # (Martino 2011, Sarubbo 2013); without it, frontal-parietal ends would take the SLF
        out[f"{side} Inferior Fronto-occipital"] = rule(
            start_synthseg=dk(DK_OFC, DK_IFG),
            end_synthseg=dk(DK_OCCIPITAL, ("SUPERIORPARIETAL", "INFERIORPARIETAL", "SUPRAMARGINAL", "PRECUNEUS")),
            include_coronal=(*capsule(side), [f"{s}_PUTAMEN"]))
        out[f"{side} Inferior Longitudinal"] = rule(start_front=(dk(SYNTHSEG_TEMPORAL), [f"{s}_HIPPOCAMPUS"]),
                                                    end_synthseg=dk(DK_OCCIPITAL))
        # WMQL's dLF ("middle longitudinal fascicle")
        out[f"{side} Middle Longitudinal"] = rule(start_synthseg=dk(("SUPERIORTEMPORAL",)),
                                                  start_front=(dk(SYNTHSEG_TEMPORAL), [f"{s}_AMYGDALA"]),
                                                  end_synthseg=dk(("SUPRAMARGINAL", "INFERIORPARIETAL",
                                                                   "SUPERIORPARIETAL", "PRECUNEUS")))
        # WMQL's AF "not in insula", as the extreme / external capsule (the uncinate's way) excluded;
        # and kept lateral of the caudate's lateral edge, off the cingulum
        out[f"{side} Arcuate"] = rule(start_synthseg=dk(DK_IFG, DK_MFG, ("PRECENTRAL",)),
                                      end_synthseg=dk(SYNTHSEG_TEMPORAL), exclude_between=[capsule(side)],
                                      exclude_medial_of=[f"{s}_CAUDATE"])
        # WMQL's UF, but its insula waypoint: MPAT's include ROIs are gates, walls across the bundle,
        # and the uncinate runs along the extreme capsule, not across it
        out[f"{side} Uncinate"] = rule(start_synthseg=dk(DK_IFG, DK_MFG, DK_OFC),
                                       end_front=(dk(SYNTHSEG_TEMPORAL), [f"{s}_AMYGDALA"]),
                                       exclude_synthseg=dk(DK_OCCIPITAL, DK_PARIETAL, DK_CINGULATE),
                                       exclude_posterior_of=[f"{s}_PUTAMEN"])
        # WMQL's cingulum (CB) split as pyAFQ splits it.  The cingulate one kept medial of the caudate
        # (WMQL's lateral_of; not the lateral ventricle, whose temporal horn reaches far out), off the
        # lateral longitudinal tracts; the hippocampal one never behind the isthmus (no occipital loops)
        out[f"{side} Cingulum Cingulate"] = rule(
            start_synthseg=dk(("ROSTRALANTERIORCINGULATE", "CAUDALANTERIORCINGULATE", "SUPERIORFRONTAL",
                               "MEDIALORBITOFRONTAL")),
            end_synthseg=dk(("POSTERIORCINGULATE", "ISTHMUSCINGULATE", "PRECUNEUS")),
            exclude_lateral_of=[f"{s}_CAUDATE"])
        out[f"{side} Cingulum Hippocampus"] = rule(start_synthseg=dk(("ISTHMUSCINGULATE", "POSTERIORCINGULATE")),
                                                   end_synthseg=dk(("PARAHIPPOCAMPAL", "ENTORHINAL")),
                                                   exclude_posterior_of=dk(("ISTHMUSCINGULATE",)))
    return out


ENDS_ONLY_RULES = _ends_only_rules()


def rules(bd, name, mni=False, ends_only=False):
    """The MPAT rules of bundle ``name`` in ``bd``: RULE_DEFAULTS, then MPAT_RULES, then (unless
    ``mni``: pyAFQ's template ends) SYNTHSEG_RULES, then the entry's own "mpat" sub-dictionary,
    then (``ends_only``) ENDS_ONLY_RULES."""
    out = dict(RULE_DEFAULTS)
    out.update(MPAT_RULES.get(name, {}))
    if not mni:
        out.update(SYNTHSEG_RULES.get(name, {}))
    try:
        own = bd[name].get("mpat") or bd[name].get("mcat") or {}   # "mcat": the old name, still read
    except (KeyError, AttributeError):
        own = {}
    out.update(own)
    if ends_only:
        out.update(ENDS_ONLY_RULES.get(name, {}))
    return out


def synthseg_values(labels):
    """SynthSeg label values from names ("LEFT_HIPPOCAMPUS") or numbers."""
    from AFQ.nn.synthseg import SynthSegLabels

    return [int(SynthSegLabels[v]) if isinstance(v, str) else int(v) for v in labels]


def hcc_bd():
    """The hippocampal cingulum (Cingulum Hippocampus): MATLAB AFQ's two waypoints from pyAFQ's
    templates (which have no endpoint ROIs), and for MPAT one end in SynthSeg's hippocampus
    (the other anywhere valid).  Not among pyAFQ's defaults (hard to delineate at low SNR /
    resolution)."""
    import AFQ.api.bundle_dict as abd
    import AFQ.data.fetch as afd

    t = afd.read_templates()
    return abd.BundleDict({
        f"{side} Cingulum Hippocampus": dict(
            include=[t[f"HCC_roi1_{s}"], t[f"HCC_roi2_{s}"]], prob_map=t[f"HCC_{s}_prob_map"],
            cross_midline=False, mpat=dict(end_synthseg=[f"{side.upper()}_HIPPOCAMPUS"]))
        for side, s in (("Left", "L"), ("Right", "R"))})


def fornix_bd(resample_to=None):
    """The fornix, from the hippocampus (fimbria) along the body on the midline to the
    hypothalamus (columns, mammillary bodies): SynthSeg's hippocampus and hypothalamus as its
    ends, its body (FORNIX_BODY_MNI) as a waypoint, each side kept to its own hemisphere.
    MPAT only.  pyAFQ's SynthSeg run has no hypothalamus, so MPAT reruns SynthSeg with its
    hypothalamus model for these ROIs when it is missing (<stem>_model-synthseg2hypo_dseg.nii.gz,
    reused afterwards; mpat.afq._synthseg_on_grid).  pyAFQ's tissue is not changed: there the
    hypothalamus is ventral diencephalon (mixed), whose rim is gray matter, and the end ROI,
    grown by dist_to_atlas as every end ROI is, reaches it."""
    import AFQ.api.bundle_dict as abd

    out = {}
    for side, s in (("Left", "LEFT"), ("Right", "RIGHT")):
        out[f"{side} Fornix"] = dict(
            cross_midline=False,
            mpat=dict(start_synthseg=[f"{s}_HIPPOCAMPUS"], end_synthseg=[f"{s}_HYPOTHALAMUS"],
                      include_mni_boxes=[FORNIX_BODY_MNI]))
    kw = {} if resample_to is None else dict(resample_to=resample_to)
    return abd.BundleDict(out, **kw)


PYAFQ_ROI_KEYS = ("include", "start", "end", "prob_map", "recobundles")


def pyafq_bd(bd):
    """``bd`` as pyAFQ's recognition accepts it: each bundle's "mpat" rules removed (newer
    pyAFQ rejects unknown criteria), and bundles left with no ROI pyAFQ uses (the fornix,
    defined only by MPAT's SynthSeg ends) dropped."""
    out = bd.copy()
    for name in list(out._dict):
        entry = {k: v for k, v in out._dict[name].items() if k not in ("mpat", "mcat")}
        if not any(k in entry for k in PYAFQ_ROI_KEYS):
            del out[name]
            continue
        out._dict[name] = entry
    return out


def mpat_bd(fornix=True):
    """MPAT's default bundle dictionary (see the module docstring)."""
    import AFQ.api.bundle_dict as abd

    bd = abd.default_bd() + abd.slf_bd() + abd.callosal_bd() + hcc_bd()
    return bd + fornix_bd() if fornix else bd
