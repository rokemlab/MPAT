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
                     drop_exclude=False, subtract=(), behind_others=(), keep_include=None)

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


def rules(bd, name, mni=False):
    """The MPAT rules of bundle ``name`` in ``bd``: RULE_DEFAULTS, then MPAT_RULES, then (unless
    ``mni``: pyAFQ's template ends) SYNTHSEG_RULES, then the entry's own "mpat" sub-dictionary."""
    out = dict(RULE_DEFAULTS)
    out.update(MPAT_RULES.get(name, {}))
    if not mni:
        out.update(SYNTHSEG_RULES.get(name, {}))
    try:
        own = bd[name].get("mpat") or bd[name].get("mcat") or {}   # "mcat": the old name, still read
    except (KeyError, AttributeError):
        own = {}
    out.update(own)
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
