"""MPAT on top of pyAFQ.  Everything except the Markov chain comes from a pyAFQ
``ParticipantAFQ`` (or each participant of a ``GroupAFQ``): the fODF pyAFQ tracks on, the
tissue PVE and brain mask, the white/grey-matter interface (seeds), the bundle
definitions, and their ROIs warped to the subject.  Outputs go to ``<output_dir>/mpat``
(``mpat-moments`` with spatial moments), next to pyAFQ's own, or to ``out_dir`` (pyAFQ's
derivatives are then only read).
"""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import time
from pathlib import Path

import nibabel as nib
import numpy as np

from .chain import ABSORB_CLASSES, VALID_ENDS, Chain, ChainConfig
from .geometry import visitation_odf
from .solve import Clock, overlength_states, prepare_launches, segment_bundles

log = logging.getLogger("mpat")
WM_THRESHOLD = 0.4   # pyAFQ's tracker stops where WM PVE <= gm_threshold (0.4)
ODF_FLOOR = 1e-3     # visitation ODFs are written where the density reaches this x its peak


def _on_grid(img, ref, order=1):
    """img on ref's grid: linear as pyAFQ's tracker does (dipy.align.resample), or nearest
    neighbour (order=0) for masks."""
    from dipy.align import resample
    from nibabel.processing import resample_from_to

    data = np.asarray(img.dataobj, np.float32)
    if img.shape[:3] == ref.shape[:3] and np.allclose(img.affine, ref.affine, atol=1e-3):
        return data
    if order == 0:
        return np.asarray(resample_from_to(nib.Nifti1Image(data, img.affine), (ref.shape[:3], ref.affine),
                                           order=0).dataobj, np.float32)
    vols = [data] if data.ndim == 3 else [data[..., i] for i in range(data.shape[-1])]
    out = [np.asarray(resample(v, np.zeros(ref.shape[:3], np.float32), moving_affine=img.affine,
                               static_affine=ref.affine).get_fdata(), np.float32) for v in vols]
    return out[0] if data.ndim == 3 else np.stack(out, -1)


HOLE_WARN = 0.01   # warn when this fraction of the fODF region is all-zero holes inside it


def tissue_labels(sh_img, pve_img, brain_mask_img=None):
    """As pyAFQ's tracker: walkers move where WM PVE > 0.4 inside the fODF mask; the mask's
    inner boundary counts as grey matter ("edge", so fibres leaving the field end validly);
    other in-mask voxels are GM (GM PVE >= CSF PVE), which absorbs walkers, or CSF, which
    walkers never enter (zero transition probability).  White matter that cannot reach any
    ending -- a pocket walled in by CSF and the edge of the fODF field (in a tumour, say) --
    would trap walkers seeded in it forever and stall the solves: it is taken out of the walk
    (treated as CSF, never entered), labelled 5 in dseg, and logged.
    Returns transient, absorbing class (0 outside, 1 GM, 2 CSF, 3 edge), dseg (1 WM, 2 GM,
    3 CSF, 4 edge, 5 isolated WM)."""
    from scipy import ndimage as ndi

    mask = np.any(np.asarray(sh_img.dataobj) != 0, axis=-1)
    if brain_mask_img is not None:
        mask &= _on_grid(brain_mask_img, sh_img) > 0.5
    csf, gm, wm = np.moveaxis(_on_grid(pve_img, sh_img), -1, 0)
    # holes inside the fODF region (voxels whose fit is all zero) each get a rim of "edge",
    # where walkers end validly: a few are harmless, many cut every bundle short
    holes = int((ndi.binary_fill_holes(mask) & ~mask).sum())
    if holes > HOLE_WARN * mask.sum():
        log.warning("%d voxels (%.1f%% of the fODF region) inside it have an all-zero fODF; each hole is "
                    "ringed by edge voxels where walkers end, so bundles may come out near zero.  Check "
                    "the fODF fit (a stale or partial model file, a failed fit, NaN / zero signal)",
                    holes, 100 * holes / mask.sum())
    elif holes:
        log.info("%d voxels inside the fODF region have an all-zero fODF", holes)
    try:
        from skimage.segmentation import find_boundaries

        edge = find_boundaries(mask, mode="inner") & mask
    except ImportError:
        edge = mask & ~ndi.binary_erosion(mask, border_value=1)
    transient = mask & ~edge & (wm > WM_THRESHOLD)
    absorb = np.zeros(mask.shape, np.int8)
    absorb[mask & ~transient & (gm >= csf)] = 1
    absorb[mask & ~transient & (gm < csf)] = 2
    absorb[edge] = 3
    # white matter with no way to an ending (walkers step to any of the 26 neighbours)
    cube = np.ones((3, 3, 3), bool)
    lab, n = ndi.label(transient, cube)
    trapped = np.zeros(mask.shape, bool)
    if n:
        ends = ndi.binary_dilation((absorb == 1) | (absorb == 3), cube)
        reach = np.zeros(n + 1, bool)
        reach[np.unique(lab[ends & transient])] = True
        trapped = transient & ~reach[lab]
        if trapped.any():
            sizes = np.bincount(lab[trapped])
            sizes = np.sort(sizes[sizes > 0])[::-1]
            log.info("isolated white matter: %d voxels in %d pockets with no way to grey matter or the "
                     "edge (largest %d voxels) are left out of the walk (dseg 5)", trapped.sum(),
                     len(sizes), sizes[0])
            transient = transient & ~trapped
            absorb[trapped] = 2
    dseg = np.where(transient, 1, np.where(absorb > 0, absorb + 1, 0)).astype(np.uint8)
    dseg[trapped] = 5
    return transient, absorb, dseg


def seal_26(mask):
    """Make a thin ROI impassable for 26-connected walks.  Streamlines cannot slip through a
    one-voxel sheet; walkers stepping diagonally can.  Adding the sheet's 6-neighbours closes
    those gaps."""
    from scipy import ndimage

    return ndimage.binary_dilation(mask, ndimage.generate_binary_structure(3, 1))


def _subject_thalamus(name, k, roi, thalamus, x, tol):
    """``roi``, or the subject's thalamus on its side if ``roi`` is the template's thalamus."""
    from scipy.ndimage import distance_transform_edt

    either = thalamus["left"] | thalamus["right"]
    if not either.any():
        log.warning("%s %s: SynthSeg found no thalamus on this grid; keeping the template's ROI", name, k)
        return roi
    near = distance_transform_edt(~either) <= max(tol, 1)
    centre = tuple(np.round(np.argwhere(roi).mean(0)).astype(int))
    frac = float(near[roi].mean())
    if frac < 0.5 and not either[centre]:
        if frac >= 0.1:   # thalamus-ish but not taken: say so, so it can be checked
            log.info("%s %s: %.0f%% on the subject's thalamus, centre outside it: kept the template's ROI",
                     name, k, 100 * frac)
        return roi
    side = "left" if x[roi].mean() < 0 else "right"
    log.info("%s %s: the template thalamus (%.0f%% on the subject's) -> SynthSeg's %s thalamus "
             "(%d voxels, was %d)", name, k, 100 * frac, side, thalamus[side].sum(), roi.sum())
    return thalamus[side].copy()


def bundle_specs(afq, ref_img, transient, names=None, thalamus=None, no_midline=(), fornix=True):
    """bundle_specs_iter as a list (every bundle's ROIs at once)."""
    return list(bundle_specs_iter(afq, ref_img, transient, names, thalamus, no_midline, fornix=fornix))


def mni_box(box, bd, mapping, ref_img):
    """An MNI box {x: (lo, hi), y: ..., z: ...} (mm) on ``ref_img``'s grid, warped as pyAFQ warps
    its template ROIs."""
    import AFQ.utils.volume as auv

    tpl = bd.resample_to
    tpl = nib.load(tpl) if isinstance(tpl, (str, Path)) else tpl
    xyz = nib.affines.apply_affine(tpl.affine, np.indices(tpl.shape[:3]).reshape(3, -1).T)
    m = np.ones(len(xyz), bool)
    for i, k in enumerate("xyz"):
        lo, hi = box[k]
        m &= (xyz[:, i] >= lo) & (xyz[:, i] <= hi)
    warped = auv.transform_roi(m.reshape(tpl.shape[:3]).astype(np.float64), mapping, True)
    return _on_grid(nib.Nifti1Image(np.asarray(warped, np.float32), ref_img.affine), ref_img, order=0) > 0


WARP_THREADS = 8      # bundles whose template ROIs are warped at once (DIPY's warps release the GIL)


def _warps_ahead(bd, names, mapping, ref_img, threads=None):
    """``get(name)``: pyAFQ's ROIs of bundle ``name`` warped to the subject (bd.transform_rois),
    the next bundles' warped meanwhile in a thread pool (up to ``threads``, default WARP_THREADS or
    the CPUs, bundles ahead, in ``names``' order).  Falls back to one at a time if a warp in a
    thread fails."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    n = max(1, min(threads or WARP_THREADS, os.cpu_count() or 1))
    if n == 1 or len(names) < 2:
        return lambda name: bd.transform_rois(name, mapping, ref_img)
    pool = ThreadPoolExecutor(n, thread_name_prefix="roi-warp")
    futs, pos = {}, {nm: i for i, nm in enumerate(names)}

    def get(name):
        i = pos[name]
        for j in range(i, min(i + n, len(names))):
            if names[j] not in futs:
                futs[names[j]] = pool.submit(bd.transform_rois, names[j], mapping, ref_img)
        try:
            return futs.pop(name).result()
        except Exception as e:      # noqa: BLE001
            log.warning("%s: warping its ROIs in a thread failed (%s): warping them here", name, e)
            return bd.transform_rois(name, mapping, ref_img)
        finally:
            if i == len(names) - 1:
                pool.shutdown(wait=False, cancel_futures=True)
    return get


def behind_others(include, i, affine):
    """Include ROI ``i`` cut to what lies behind (world y less than) every voxel of the other
    include ROIs, and that y (mm)."""
    m = np.asarray(include[i], bool)
    wy = (np.indices(m.shape).reshape(3, -1).T @ np.asarray(affine)[1, :3] + np.asarray(affine)[1, 3]).reshape(m.shape)
    back = min(float(wy[np.asarray(o, bool)].min()) for j, o in enumerate(include) if j != i and np.any(o))
    return m & (wy < back), back


def bundle_specs_iter(afq, ref_img, transient, names=None, thalamus=None, no_midline=(), fornix=True,
                      hypo_file=None, parc_file=None, ends_only=False, mni=False, lgn=None,
                      lgn_grow_mm=0.0):
    """MPAT bundle specs from pyAFQ's bundle dictionary and MPAT's rules (mpat.bundles): include /
    exclude ROIs (sealed), start / end ROIs grown by pyAFQ's ``dist_to_atlas``, and the other
    hemisphere excluded for bundles that may not cross the midline.  Other pyAFQ criteria
    (curvature, length, cleaning) are streamline-based and do not apply.  The midline is world
    x = 0, cut strictly (images must be oriented so that it is: e.g. ACPC-aligned).  Yields one bundle at
    a time, each warped only when it is asked for, so a run holds the ROIs of the bundles it is
    solving and no others.

    no_midline  bundle names whose cross_midline=False is ignored (no other-hemisphere exclusion)
    fornix      False: drop the fornix box (mpat.bundles.FORNIX_BOX_MNI) from the exclusions
                (the anterior thalamic radiations as pyAFQ defines them)
    parc_file   where SynthSeg with its cortical parcels and hypothalamus is kept (written on
                first need), when a bundle's SynthSeg ROIs use cortical parcels (or the
                hypothalamus and no hypo_file has it)
    hypo_file   where SynthSeg with the hypothalamus is kept, when a bundle's SynthSeg ROIs use
                the hypothalamus (the fornix) and pyAFQ's SynthSeg lacks it (_synthseg_on_grid)
    ends_only   drop the include ROIs (waypoints): start / end ROIs, exclusions and the hemisphere
                define the bundle; bundles with ENDS_ONLY_RULES (mpat.bundles) take their ends and
                exclusions from the subject's SynthSeg alone (WMQL's), with no template ROI warped;
                the hemisphere is cut at SynthSeg's midline plane (mpat.ends), not world x = 0.
                An optic radiation's thalamic end (the template's, with mni) is
                then cut to its lateral-posterior-inferior eighth, the LGN's (lgn_end), since no
                waypoints keep out the pulvinar's occipital fibres
    mni         pyAFQ's template ends where MPAT would use SynthSeg's (mpat.bundles.SYNTHSEG_RULES)
    lgn         the LGN ends (rule lgn): a HIPS-THOMAS folder or (left, right) masks; default
                SynthSeg's guess (lgn_rois)
    lgn_grow_mm the LGN ends grown by this much (mm): MPAT's chain, LGN_GROW_MM; Galerkin, 0
    thalamus    {"left": mask, "right": mask} on ``ref_img``'s grid (SynthSeg's): a start / end
                ROI that is the template's thalamus -- at least half of it within ``dist_to_atlas``
                of a thalamus, or its centre inside one -- is replaced by the subject's thalamus
                on its side (unless the bundle's rule says thalamus="template").  The thalamus
                is grey matter, where walkers end, so a template thalamus warped a few mm off
                would make most real endings invalid."""
    from scipy.ndimage import distance_transform_edt

    from .bundles import ENDS_ONLY_RULES, FORNIX_BOX_MNI, rules, synthseg_values

    bd, mapping = afq.export("bundle_dict"), afq.export("mapping")
    dist = afq.export("segmentation_params").get("dist_to_atlas", 4)
    R = ref_img.affine[:3, :3]
    tol = int(dist / np.mean(np.diag(np.linalg.cholesky(R.T @ R))))   # pyAFQ's tolerance_mm_to_vox
    x = nib.affines.apply_affine(ref_img.affine, np.indices(transient.shape).reshape(3, -1).T)[:, 0]
    x = x.reshape(transient.shape)
    boxes, seg, seg_has = {}, None, set()

    def box(b):
        key = tuple(sorted((k, tuple(v)) for k, v in b.items()))
        if key not in boxes:
            boxes[key] = seal_26(mni_box(b, bd, mapping, ref_img))
            log.info("MNI box %s: %d voxels on this grid", dict(b), int(boxes[key].sum()))
        return boxes[key]

    order = list(names or list(bd))
    own_ends = {n for n in order if ends_only and n in ENDS_ONLY_RULES}     # nothing of the template's
    rois_of = _warps_ahead(bd, [n for n in order if n not in own_ends], mapping, ref_img)
    lgns = None
    frames = []

    def frame():          # the subject's midline, A-P axis and white-matter parcels (ends_only)
        if not frames:
            from .ends import SynthSegFrame

            frames.append(SynthSegFrame(_synthseg_on_grid(afq, ref_img, list(CORTEX_PARCELS), hypo_file=hypo_file,
                                                          parc_file=parc_file), ref_img.affine))
        return frames[0]

    for name in order:
        r = rules(bd, name, mni=mni, ends_only=ends_only)
        rois = {} if name in own_ends else rois_of(name)
        arr = lambda img: _on_grid(img, ref_img, order=0) > 0  # noqa: E731
        spec = dict(name=name, include=[seal_26(arr(m)) for m in rois.get("include", [])])
        spec["include"] += [box(b) for b in r["include_mni_boxes"]]
        if r["keep_include"] is not None and spec["include"]:
            keep = [i for i in r["keep_include"] if i < len(spec["include"])]
            log.info("%s: of its %d include ROIs, only %s kept (its MPAT rule)", name, len(spec["include"]),
                     ("number " if len(keep) == 1 else "numbers ") + ", ".join(str(i + 1) for i in keep))
            spec["include"] = [spec["include"][i] for i in keep]
        if r["drop_include"] and spec["include"]:
            log.info("%s: its %d include ROI(s) left out (its MPAT rule)", name, len(spec["include"]))
            spec["include"] = []
        for i in r["behind_others"]:            # an include ROI cut to behind the others (world y)
            inc = spec["include"]
            if i >= len(inc) or len(inc) < 2:
                continue
            cut, back = behind_others(inc, i, ref_img.affine)
            if cut.any():
                log.info("%s: include ROI %d cut to behind the others (y < %.0f mm): %d of %d voxels", name, i + 1,
                         back, int(cut.sum()), int(inc[i].sum()))
                inc[i] = cut
            else:
                log.warning("%s: nothing of include ROI %d lies behind the others: kept as it is", name, i + 1)
        exc = [] if r["drop_exclude"] else [seal_26(arr(m)) for m in rois.get("exclude", [])]
        if r["drop_exclude"] and rois.get("exclude"):
            log.info("%s: its %d exclude ROI(s) dropped (drop_exclude)", name, len(rois["exclude"]))
        exc += [box(b) for b in r["exclude_mni_boxes"] if fornix or dict(b) != FORNIX_BOX_MNI]
        for k in ("start", "end"):
            labels = r[f"{k}_synthseg"]
            if r["lgn"] == k:                                       # the subject's LGN on its side
                if lgns is None:
                    lgns = lgn_rois(afq, ref_img, lgn)
                side = "left" if _is_left(name, spec, x) else "right"
                roi = lgns[side]
                labels = ["LGN"]                                        # (grown as SynthSeg ends are)
                log.info("%s %s: the %s LGN (%d voxels)", name, k, side, int(roi.sum()))
            elif r[f"{k}_mask"] is not None:                         # a mask of the subject's
                m = r[f"{k}_mask"]
                roi = _on_grid(nib.load(m) if isinstance(m, (str, os.PathLike)) else m, ref_img, order=0) > 0
                roi = roi[..., 0] if roi.ndim == 4 else roi
                labels = [f"mask {Path(m).name if isinstance(m, (str, os.PathLike)) else '(image)'}"]
                if not roi.any():
                    log.warning("%s %s: its mask is empty on this grid", name, k)
                log.info("%s %s: %s (%d voxels)", name, k, labels[0], int(roi.sum()))
            elif labels or r[f"{k}_front"]:
                front = r[f"{k}_front"]
                values = synthseg_values(list(labels or []) + (list(front[0]) if front else []))
                if seg is None or not _extras(values) <= seg_has:
                    seg = _synthseg_on_grid(afq, ref_img, values, hypo_file=hypo_file, parc_file=parc_file)
                    seg_has = _extras(np.unique(seg))
                roi = np.isin(seg, synthseg_values(labels)) if labels else np.zeros(seg.shape, bool)
                if front:                  # WMQL's "these and anterior_of(those)"
                    roi |= np.isin(seg, synthseg_values(front[0])) & frame().anterior_of(front[1])
                    labels = list(labels or []) + [f"[{', '.join(map(str, front[0]))} in front of "
                                                   f"{', '.join(map(str, front[1]))}]"]
                if not roi.any():
                    log.warning("%s %s: SynthSeg labels %s are empty on this grid", name, k, labels)
                log.info("%s %s: SynthSeg %s (%d voxels)", name, k, ", ".join(map(str, labels)), int(roi.sum()))
            elif k in rois:
                roi = arr(rois[k])
                if thalamus is not None and r["thalamus"] == "synthseg" and roi.any():
                    roi = _subject_thalamus(name, k, roi, thalamus, x, tol)
            else:
                continue
            if r["lgn"] == k and lgn_grow_mm > 0:              # the LGN grown (MPAT's chain)
                zooms = np.sqrt((np.asarray(ref_img.affine)[:3, :3] ** 2).sum(0))
                grown = distance_transform_edt(~roi, sampling=zooms) <= lgn_grow_mm
                log.info("%s %s: the LGN grown by %.1f mm: %d voxels (was %d)", name, k, lgn_grow_mm,
                         int(grown.sum()), int(roi.sum()))
                spec[k] = grown
                continue
            k_tol = tol
            if labels and r["synthseg_tol_mm"] is not None:            # SynthSeg ends: their own growth
                k_tol = int(r["synthseg_tol_mm"] / np.mean(np.diag(np.linalg.cholesky(R.T @ R))))
            spec[k] = roi if k_tol <= 0 else distance_transform_edt(~roi) - 0.5 <= k_tol   # pyAFQ's endpoint test
        if r["exclude_synthseg"]:           # WMQL's "not in": the labels and the white matter under them
            m = frame().region(r["exclude_synthseg"])
            exc.append(m)
            log.info("%s: %s and the white matter within 5 mm under them excluded (%d voxels)", name,
                     ", ".join(r["exclude_synthseg"]), int(m.sum()))
        if r["exclude_posterior_of"]:
            m = frame().posterior_of(r["exclude_posterior_of"])
            exc.append(m)
            log.info("%s: behind %s excluded (%d voxels)", name, ", ".join(r["exclude_posterior_of"]), int(m.sum()))
        for pa, pb in r["exclude_between"]:
            m = frame().between(pa, pb)
            exc.append(m)
            log.info("%s: between %s and %s excluded (%d voxels)", name, ", ".join(pa), ", ".join(pb), int(m.sum()))
        if r["exclude_medial_of"]:
            m = frame().medial_of(r["exclude_medial_of"])
            exc.append(m)
            log.info("%s: medial of %s's lateral edge excluded (%d voxels)", name, ", ".join(r["exclude_medial_of"]),
                     int(m.sum()))
        if r["exclude_lateral_of"]:
            m = frame().lateral_of(r["exclude_lateral_of"])
            exc.append(m)
            log.info("%s: lateral of %s excluded (%d voxels)", name, ", ".join(r["exclude_lateral_of"]), int(m.sum()))
        spec["exclude_rois"] = np.any(exc, axis=0) if exc else None      # without the hemisphere (for display)
        one_side = bd[name].get("cross_midline") is False or r["hemisphere"]
        if one_side and name in no_midline:
            log.info("%s: no midline exclusion (no_midline)", name)
        elif one_side and ends_only:     # the midline from SynthSeg: no ACPC alignment needed
            left = _is_left(name, spec, x)
            exc.append(frame().other_hemisphere(left))
            log.info("%s: kept to the %s hemisphere (SynthSeg's midline plane)", name, "left" if left else "right")
        elif one_side:
            left = _is_left(name, spec, x)
            exc.append(x > 0 if left else x < 0)
            log.info("%s: kept to the %s hemisphere (world x %s 0)", name, "left" if left else "right",
                     "<=" if left else ">=")
        spec["exclude"] = np.any(exc, axis=0) if exc else None
        if ends_only:
            if spec["include"]:
                log.info("%s: its %d include ROI(s) dropped (ends only)", name, len(spec["include"]))
                spec["include"] = []
            if not r["lgn"]:
                spec = lgn_end(spec, thalamus, ref_img.affine)
        if r["include_coronal"]:                 # a gate from SynthSeg labels (mpat.ends)
            pa, pb, at = r["include_coronal"]
            f = frame()
            hole = f.coronal_plane(at) & f.between(pa, pb)
            if spec["exclude"] is not None:
                hole &= ~spec["exclude"]
            if hole.any():
                spec["include"] = spec["include"] + [hole]
                log.info("%s: include ROI from SynthSeg: between %s and %s, on the coronal sheet through %s "
                         "(%d voxels)", name, ", ".join(pa), ", ".join(pb), ", ".join(at), int(hole.sum()))
            else:
                log.warning("%s: its SynthSeg include ROI is empty on this grid; left out", name)
        for k in ("start", "end"):              # the subject's ends under template exclusions: say so
            own = r["lgn"] == k or r[f"{k}_synthseg"] or r[f"{k}_front"] or r[f"{k}_mask"] is not None
            if own and spec.get(k) is not None and spec["exclude_rois"] is not None:
                lost = int((spec[k] & spec["exclude_rois"]).sum())
                if lost:
                    log.warning("%s: its exclusion ROIs cover %d of the %d voxels of its %s ROI (%s): those are "
                                "not ends", name, lost, int(spec[k].sum()), k,
                                "the LGN" if r["lgn"] == k else "its mask" if r[f"{k}_mask"] is not None
                                else ", ".join(map(str, (r[f"{k}_synthseg"] or []) +
                                                    list((r[f"{k}_front"] or [[]])[0]))))
        yield spec


OPTIC_RADIATION = re.compile(r"optic\s*radiation", re.IGNORECASE)


def lgn_eighth(roi, affine):
    """The lateral-posterior-inferior eighth of a thalamic end ROI, where the lateral geniculate
    nucleus lies: its voxels lateral of, behind and below its centre (world RAS mm; lateral:
    away from the midline, x = 0).  None if that leaves nothing."""
    ijk = np.argwhere(roi)
    if not len(ijk):
        return None
    xyz = nib.affines.apply_affine(affine, ijk)
    c = xyz.mean(0)
    lateral = xyz[:, 0] < c[0] if c[0] < 0 else xyz[:, 0] > c[0]
    keep = lateral & (xyz[:, 1] < c[1]) & (xyz[:, 2] < c[2])
    if not keep.any():
        return None
    out = np.zeros(roi.shape, bool)
    out[tuple(ijk[keep].T)] = True
    return out


def lgn_end(spec, thalamus, affine):
    """An optic radiation's spec with its thalamic end (the end ROI on the subject's thalamus,
    else its start) cut to its lateral-posterior-inferior eighth (lgn_eighth).  Other bundles:
    as they are."""
    if not OPTIC_RADIATION.search(spec["name"]):
        return spec
    ends = [k for k in ("start", "end") if spec.get(k) is not None and np.asarray(spec[k]).any()]
    if not ends:
        return spec
    k = "start" if "start" in ends else ends[0]
    if thalamus is not None:
        both = thalamus["left"] | thalamus["right"]
        k = max(ends, key=lambda e: int((np.asarray(spec[e], bool) & both).sum()))
    roi = np.asarray(spec[k], bool)
    cut = lgn_eighth(roi, affine)
    if cut is None:
        log.warning("%s: no lateral-posterior-inferior eighth of its %s ROI; kept whole", spec["name"], k)
        return spec
    log.info("%s: its %s ROI cut to its lateral-posterior-inferior eighth (the LGN's): %d of %d voxels",
             spec["name"], k, int(cut.sum()), int(roi.sum()))
    return {**spec, k: cut}


HYPOTHALAMUS = (102, 103)     # SynthSegLabels.LEFT_ / RIGHT_HYPOTHALAMUS
LGN_GROW_MM = 2.0             # MPAT's chain grows the optic radiations' LGN ends by this much (Galerkin: not)

# The lateral geniculate nucleus from SynthSeg's labels (lgn_guess): in a frame of the subject's
# own thalami (no registration; the same from birth to old age), the lateral-inferior pocket of
# the thalamus, in its middle A-P band (behind it: the pulvinar), where the thalamus meets the
# ventral diencephalon (the optic tract's entry) just above the hippocampus.
LGN_ML, LGN_SI, LGN_AP = 0.55, 0.40, (0.12, 0.55)   # candidates: thalamus coordinates (0..1 over its
                                                    # extent) lateral of, below, within
LGN_ALPHA = 0.2         # the lateral tie-breaker: on the lateral (LGN), not the medial geniculate
LGN_RADIUS = 0.14       # the LGN ball's radius, of the thalamus's A-P length (about 4 mm in an adult)
LGN_REACH = 0.07        # ventral diencephalon this near the thalamus (of its A-P length; 2 mm in an
                        # adult) are candidates too
THOMAS_LGN = 9          # HIPS-THOMAS's label of the LGN (9-LGN)


def _unit(v):
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("lgn_guess: degenerate frame (two label centroids coincide)")
    return np.asarray(v, float) / n


def lgn_guess(lab, affine, side):
    """Where ``side``'s ("left" / "right") LGN is, from SynthSeg labels ``lab`` (on their own
    grid, ``affine``): {"point": world mm, "radius": mm, ...} (what was found, for the log).

    The frame: medial-lateral from the other thalamus's centroid to this one's; superior from the
    brainstem's centroid to both thalami's, orthogonal to it; anterior their cross product, the
    sign putting the striatum ahead of the cerebellum.  Thalamus coordinates u: each axis over the
    thalamus's own extent, 0..1.  Candidates: the thalamus, and the ventral diencephalon within
    LGN_REACH L of it (L: the thalamus's A-P length), with u_ML > LGN_ML (lateral), u_SI < LGN_SI (inferior) and u_AP in LGN_AP
    (the pulvinar's bulge behind left out).  The LGN's centre: the candidate nearest both the
    hippocampus and the ventral diencephalon, (d_hippocampus + d_ventralDC) / L - LGN_ALPHA u_ML
    least (tied ones: their centre), and its radius LGN_RADIUS L: all in proportion to the
    subject's thalamus, whatever the head's size and pose.  A ValueError if a label is
    missing or nothing is a candidate."""
    from AFQ.nn.synthseg import SynthSegLabels as SL
    from scipy.ndimage import distance_transform_edt

    s = side.upper()
    o = "RIGHT" if s == "LEFT" else "LEFT"
    lab = np.asarray(lab)
    want = dict(thal=[f"{s}_THALAMUS"], other=[f"{o}_THALAMUS"], vdc=[f"{s}_VENTRAL_DC"], hip=[f"{s}_HIPPOCAMPUS"],
                stem=["BRAIN_STEM"], striatum=[f"{h}_{k}" for h in (s, o) for k in ("CAUDATE", "PUTAMEN")],
                cerebellum=[f"{h}_CEREBELLUM_{k}" for h in (s, o) for k in ("CORTEX", "WHITE_MATTER")])
    m = {k: np.isin(lab, [int(SL[n]) for n in v]) for k, v in want.items()}
    for k, v in m.items():
        if not v.any():
            raise ValueError(f"lgn_guess ({side}): SynthSeg found no {' / '.join(want[k])}; give LGN masks "
                             f"(--lgn, e.g. HIPS-THOMAS's) or pyAFQ's template optic radiations (--mni)")
    world = lambda mask: nib.affines.apply_affine(affine, np.argwhere(mask))   # noqa: E731
    cen = {k: world(v).mean(0) for k, v in m.items()}
    e_ml = _unit(cen["thal"] - cen["other"])
    up = world(m["thal"] | m["other"]).mean(0) - cen["stem"]
    e_si = _unit(up - (up @ e_ml) * e_ml)
    e_ap = np.cross(e_si, e_ml)
    if (cen["striatum"] - cen["cerebellum"]) @ e_ap < 0:
        e_ap = -e_ap
    frame = np.stack([e_ml, e_ap, e_si])                       # rows: ML (lateral), AP (anterior), SI (up)
    tw = world(m["thal"]) @ frame.T
    lo, hi = tw.min(0), tw.max(0)
    ext = np.maximum(hi - lo, 1e-6)
    L = float(ext[1])
    # candidates, in a box around this side's thalamus (the distances need nothing farther)
    zooms = np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(0))
    near = m["thal"] | m["vdc"] | m["hip"]
    ijk = np.argwhere(near)
    pad = np.ceil(10.0 / zooms).astype(int)
    a, b = np.maximum(ijk.min(0) - pad, 0), np.minimum(ijk.max(0) + pad + 1, lab.shape)
    box = tuple(slice(x, y) for x, y in zip(a, b))
    d = {k: distance_transform_edt(~m[k][box], sampling=zooms) for k in ("thal", "vdc", "hip")}
    cand = m["thal"][box] | (m["vdc"][box] & (d["thal"] <= LGN_REACH * L))
    cijk = np.argwhere(cand)
    u = (nib.affines.apply_affine(affine, cijk + a) @ frame.T - lo) / ext
    ok = (u[:, 0] > LGN_ML) & (u[:, 2] < LGN_SI) & (u[:, 1] >= LGN_AP[0]) & (u[:, 1] <= LGN_AP[1])
    if not ok.any():
        raise ValueError(f"lgn_guess ({side}): no thalamus / ventral diencephalon voxel lateral, inferior and in "
                         f"the middle A-P band of the thalamus; give LGN masks (--lgn) or use --mni")
    cijk, u = cijk[ok], u[ok]
    dh, dv = d["hip"][tuple(cijk.T)], d["vdc"][tuple(cijk.T)]
    score = (dh + dv) / L - LGN_ALPHA * u[:, 0]
    best = score <= score.min() + 1e-9                  # ties (a grid's): their centre, whatever the pose
    point = nib.affines.apply_affine(affine, cijk[best] + a).mean(0)
    tilt = float(np.degrees(np.arccos(np.clip(abs(e_si[2]), 0.0, 1.0))))
    return dict(point=point, radius=LGN_RADIUS * L, ap_length=L, u=tuple(float(x) for x in u[best].mean(0)),
                d_hippocampus=float(dh[best].mean()), d_ventral_dc=float(dv[best].mean()), candidates=int(ok.sum()),
                tilt=tilt)


def lgn_mask(guess, lab, affine, side):
    """lgn_guess's ball on a grid (``lab``: SynthSeg's labels on it, ``affine``): its voxels whose
    centres are within the radius of the centre and that are ``side``'s thalamus or ventral
    diencephalon; at least the nearest of those to the centre."""
    from AFQ.nn.synthseg import SynthSegLabels as SL

    s = side.upper()
    tissue = np.isin(lab, [int(SL[f"{s}_THALAMUS"]), int(SL[f"{s}_VENTRAL_DC"])])
    if not tissue.any():
        raise ValueError(f"lgn_mask ({side}): no {s} thalamus or ventral diencephalon on this grid")
    ijk = np.argwhere(tissue)
    dist = np.linalg.norm(nib.affines.apply_affine(affine, ijk) - guess["point"], axis=1)
    keep = dist <= guess["radius"]
    if not keep.any():
        keep = dist == dist.min()
    out = np.zeros(lab.shape, bool)
    out[tuple(ijk[keep].T)] = True
    return out


def _lgn_given(lgn, ref_img):
    """{"left", "right"} LGN masks on ``ref_img``'s grid from ``lgn``: a HIPS-THOMAS output folder
    (left/thomasfull_L.nii.gz, right/thomasfull_R.nii.gz: label THOMAS_LGN), or (left, right)
    masks or label images (label THOMAS_LGN if they hold it, else every nonzero voxel); each in
    world space as pyAFQ's T1 (THOMAS's are on the image it was run on)."""
    if isinstance(lgn, (str, Path)) and Path(lgn).is_dir():
        d = Path(lgn)
        files = [d / "left" / "thomasfull_L.nii.gz", d / "right" / "thomasfull_R.nii.gz"]
    else:
        files = [Path(f) for f in lgn]
        if len(files) != 2:
            raise ValueError(f"--lgn: a HIPS-THOMAS folder or two masks (left, right), not {lgn!r}")
    out = {}
    for side, f in zip(("left", "right"), files):
        if not f.exists():
            raise FileNotFoundError(f"--lgn: no {f}")
        img = nib.load(str(f))
        v = np.rint(np.asarray(img.dataobj)).astype(np.int32)
        v = v[..., 0] if v.ndim == 4 else v
        mask = (v == THOMAS_LGN) if (v == THOMAS_LGN).any() else (v != 0)
        if not mask.any():
            raise ValueError(f"--lgn: {f} holds no LGN voxel")
        frac = _on_grid(nib.Nifti1Image(mask.astype(np.float32), img.affine), ref_img, order=1)
        m = frac >= 0.5
        if not m.any():                     # smaller than a voxel here: its likeliest voxel
            m = frac == frac.max()
        out[side] = m
        log.info("%s LGN: %s (%d voxels there, %d on this grid)", side, f, int(mask.sum()), int(m.sum()))
    return out


def lgn_rois(afq, ref_img, lgn=None):
    """{"left", "right"} LGN masks on ``ref_img``'s grid: ``lgn``'s (_lgn_given), or else
    lgn_guess's on pyAFQ's SynthSeg (on its own grid, the T1's), as lgn_mask's balls."""
    if lgn:
        return _lgn_given(lgn, ref_img)
    seg = afq.export("synthseg_model")
    seg = nib.load(seg) if isinstance(seg, str) else seg
    hi = np.rint(np.asarray(seg.dataobj)).astype(np.int32)
    hi = hi[..., 0] if hi.ndim == 4 else hi
    lab = _synthseg_on_grid(afq, ref_img)
    out = {}
    for side in ("left", "right"):
        g = lgn_guess(hi, seg.affine, side)
        out[side] = lgn_mask(g, lab, ref_img.affine, side)
        log.info("%s LGN (SynthSeg, lgn_guess): centre (%.1f, %.1f, %.1f) mm, thalamus coordinates ML %.2f AP %.2f "
                 "SI %.2f (of %d candidates), %.1f mm from the hippocampus, %.1f from the ventral diencephalon; "
                 "radius %.1f mm (thalamus A-P %.1f mm; frame tilted %.0f deg from the image's z): %d voxels here",
                 side, *g["point"], *g["u"], g["candidates"], g["d_hippocampus"], g["d_ventral_dc"], g["radius"],
                 g["ap_length"], g["tilt"], int(out[side].sum()))
    return out


def _is_left(name, spec, x):
    """Which hemisphere a one-sided bundle belongs to: its name ("Left ..." / "Right ..."), else
    its include ROIs, else its start / end ROIs, each ROI counted once (its centre).  Not
    pooled voxels: a big midline end ROI shared by both sides (the corticospinal tracts'
    brainstem) would outvote the waypoints and put a bundle on the wrong side."""
    n = name.lower()
    if n.startswith("left") or n.endswith("_l") or n.endswith(" l"):
        return True
    if n.startswith("right") or n.endswith("_r") or n.endswith(" r"):
        return False
    for rois in (spec["include"], [spec[k] for k in ("start", "end") if spec.get(k) is not None]):
        c = [x[m].mean() for m in rois if m.any()]
        if c:
            return float(np.mean(c)) < 0
    return True


CORTEX_PARCELS = range(34, 102)  # SynthSegLabels.CTX_LH_BANKSSTS .. CTX_RH_INSULA (Desikan-Killiany)


def _extras(values):
    """SynthSeg's extra models that labels ``values`` need: subset of {"hypothalamus", "cortex"}."""
    v = {int(x) for x in values}
    return ({"hypothalamus"} if v & set(HYPOTHALAMUS) else set()) | \
        ({"cortex"} if v & set(CORTEX_PARCELS) else set())


def _has(img, extras):
    """Does the label image hold the labels of these extra models?"""
    return _extras(np.unique(np.asarray(img.dataobj))) >= set(extras)


def parc_file_of(stem):
    return f"{stem}_model-synthseg2parc_dseg.nii.gz"


def _synthseg_on_grid(afq, ref_img, values=(), hypo_file=None, parc_file=None):
    """pyAFQ's SynthSeg labels on ``ref_img``'s grid, holding the labels ``values`` need.

    pyAFQ's own SynthSeg run has neither the hypothalamus (102 / 103) nor the cortical parcels
    (34-101).  When ``values`` need one that pyAFQ's segmentation lacks, an earlier rerun is
    reused (``hypo_file``: hypothalamus only; ``parc_file``: both), or else SynthSeg is rerun
    on pyAFQ's T1 with both extra models and written to ``parc_file`` (synthseg_parcellated).
    pyAFQ's own segmentation and tissue are left as they are."""
    need = _extras(values)
    seg = afq.export("synthseg_model")
    seg = nib.load(seg) if isinstance(seg, str) else seg
    if need and not _has(seg, need):
        seg = None
        if need == {"hypothalamus"} and hypo_file and Path(hypo_file).exists() and _has(nib.load(hypo_file), need):
            seg = nib.load(hypo_file)
            log.info("SynthSeg with hypothalamus: %s", hypo_file)
        if seg is None:
            seg = synthseg_parcellated(afq, parc_file)
    lab = np.rint(_on_grid(seg, ref_img, order=0)).astype(np.int32)
    return lab[..., 0] if lab.ndim == 4 else lab


def synthseg_parcellated(afq, path=None):
    """SynthSeg 2 with its cortical parcellation and hypothalamus models on pyAFQ's T1
    (AFQ.nn.synthseg.run_synthseg, parc_cortex and parc_hypothalamus): read from ``path`` if
    it is there and complete, else run (once; several minutes on a CPU) and written there."""
    full = {"hypothalamus", "cortex"}
    if path is not None and not Path(path).exists():       # another MPAT run's (mpat, mpat-galerkin, ...)
        p = Path(path)
        for other in sorted(p.parent.parent.glob(f"mpat*/{p.name}")):
            if _has(nib.load(other), full):
                log.info("SynthSeg with cortical parcels and hypothalamus: %s (another MPAT run's)", other)
                return nib.load(other)
    if path is not None and Path(path).exists():
        img = nib.load(path)
        if _has(img, full):
            log.info("SynthSeg with cortical parcels and hypothalamus: %s", path)
            return img
        log.warning("%s lacks cortical parcels or the hypothalamus; rerunning SynthSeg", path)
    from AFQ.nn.synthseg import run_synthseg
    from AFQ.tasks.utils import check_onnxruntime

    ort = check_onnxruntime("SynthSeg 2.0 (parcellation / hypothalamus)",
                            "Or give these bundles template ROIs instead of SynthSeg labels.")
    try:
        onnx_kwargs = afq.export("onnx_kwargs")
    except Exception:  # noqa: BLE001  (older pyAFQ)
        onnx_kwargs = {}
    t1 = afq.kwargs["t1_file"]              # an input, not an export
    log.info("running SynthSeg with its cortical parcellation and hypothalamus models on %s "
             "(pyAFQ's SynthSeg has neither; once per subject)", t1)
    t0 = time.time()
    img = run_synthseg(ort, nib.load(t1), "synthseg2", onnx_kwargs, parc_cortex=True, parc_hypothalamus=True)
    img = nib.Nifti1Image(np.asarray(img.dataobj).astype(np.int16), img.affine)
    for e in sorted(full):
        if not _has(img, {e}):
            log.warning("SynthSeg's %s model found no %s labels", e, e)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        nib.save(img, path)
        log.info("SynthSeg with cortical parcels and hypothalamus written to %s (%.0fs)", path, time.time() - t0)
    return img


def synthseg_ends_for_pyafq(afq, bd, moments=False, out_dir=None, lgn=None):
    """``bd`` (already pyafq_bd'd) with pyAFQ's own versions of MPAT's SynthSeg-ended corticospinal
    tracts and optic radiations (mpat.bundles.PYAFQ_SYNTHSEG_ENDS, those of them in ``bd``): their
    start / end masks -- SynthSeg's parcellation (synthseg_parcellated: run if it is not there
    yet), the LGN (lgn_rois) -- written on the DWI grid in MPAT's folder, as subject-space ROIs
    pyAFQ's recognition reads (endpoints only, exact_endpoints: not grown by dist_to_atlas, as
    MPAT's synthseg_tol_mm 0)."""
    from .bundles import PYAFQ_SYNTHSEG_ENDS, SYNTHSEG_RULES, synthseg_values

    names = [n for n in PYAFQ_SYNTHSEG_ENDS if n in bd]
    if not names:
        return bd
    out = mpat_dir(afq, moments, out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = str(out / Path(afq.kwargs["base_fname"]).name)
    seg = synthseg_parcellated(afq, parc_file_of(stem))
    ref = nib.load(afq.export("b0"))
    ref = nib.Nifti1Image(np.zeros(ref.shape[:3], np.uint8), ref.affine)
    lab = np.rint(_on_grid(seg, ref, order=0)).astype(np.int32)
    lab = lab[..., 0] if lab.ndim == 4 else lab
    lgns = None
    bd.resample_subject_to = ref
    for name in names:
        r = SYNTHSEG_RULES[name]
        key = re.sub(r"[^A-Za-z0-9]", "", name)
        entry = dict(cross_midline=False, space="subject", exact_endpoints=True)   # no 4 mm growth, as in MPAT
        for k in ("start", "end"):
            if r.get("lgn") == k:
                if lgns is None:
                    lgns = lgn_rois(afq, ref, lgn)
                m = lgns["left" if name.startswith("Left") else "right"]
            elif r.get(f"{k}_synthseg"):
                m = np.isin(lab, synthseg_values(r[f"{k}_synthseg"]))
            else:
                continue
            f = f"{stem}_bundle-{key}_desc-synthseg{k}pyafq_mask.nii.gz"
            nib.save(nib.Nifti1Image(m.astype(np.uint8), ref.affine), f)
            log.info("%s %s for pyAFQ: %s (%d voxels)", name, k, f, int(m.sum()))
            entry[k] = f
        bd[name] = entry
    return bd


def _subject_thalami(afq, sh_img):
    """{"left", "right"} SynthSeg thalami on the fODF grid."""
    from AFQ.nn.synthseg import SynthSegLabels

    lab = _synthseg_on_grid(afq, sh_img)
    return {"left": lab == int(SynthSegLabels.LEFT_THALAMUS), "right": lab == int(SynthSegLabels.RIGHT_THALAMUS)}


def _thalami_if_synthseg(afq, sh_img, synthseg_thalamus):
    """SynthSeg's thalami when pyAFQ's tissue comes from SynthSeg (``pve`` unset, the default
    "synthseg", or a built-in method that includes it), else None; logged."""
    pve = afq.kwargs.get("pve")
    from_synthseg = pve is None or (isinstance(pve, str) and "synthseg" in pve.lower())
    use = synthseg_thalamus and from_synthseg
    why = "--mni" if not synthseg_thalamus else f"pve={pve if isinstance(pve, str) else type(pve).__name__}"
    log.info("thalamic start / end ROIs: %s", "SynthSeg's thalami wherever the template's thalamus is used"
             if use else f"the template's ({why})")
    return _subject_thalami(afq, sh_img) if use else None


def roi_specs(afq, sh_img, transient, stem, bundles=None, thalamus=None, no_midline=(), fornix=True,
              ends_only=False, mni=False, lgn=None, lgn_grow_mm=0.0):
    """bundle_specs_iter, writing each bundle's ROI masks as it goes: start / end, the include
    ROIs (labelled 1, 2, ... in pyAFQ's order) and the exclude ROIs (without the other
    hemisphere, which cross_midline=False bundles exclude too).  A mask a bundle no longer has
    (an earlier run's, under other rules) is removed, so that pages do not show it.  Bundles that
    a requested one's density is to be less of (MPAT rule ``subtract``) and that have no density
    map in this folder yet are added to ``bundles``."""
    if bundles:
        from .bundles import rules

        bd = afq.export("bundle_dict")
        bundles = list(bundles)
        for n in list(bundles):
            for m in rules(bd, n, mni=mni)["subtract"]:
                key = re.sub(r"[^A-Za-z0-9]", "", m)
                if m not in bundles and not Path(f"{stem}_bundle-{key}_desc-density_map.nii.gz").exists():
                    bundles.append(m)
                    log.info("%s: %s added (its density is subtracted from %s's; none here yet)", m, m, n)
    for spec in bundle_specs_iter(afq, sh_img, transient, bundles, thalamus=thalamus, no_midline=no_midline,
                                  fornix=fornix,
                                  hypo_file=f"{stem}_model-synthseg2hypo_dseg.nii.gz",
                                  parc_file=parc_file_of(stem), ends_only=ends_only, mni=mni, lgn=lgn,
                                  lgn_grow_mm=lgn_grow_mm):
        b = f"{stem}_bundle-{re.sub(r'[^A-Za-z0-9]', '', spec['name'])}"
        save = lambda m, desc: nib.save(nib.Nifti1Image(np.asarray(m, np.uint8), sh_img.affine),  # noqa: E731
                                        f"{b}_desc-{desc}_mask.nii.gz")
        stale = lambda desc: Path(f"{b}_desc-{desc}_mask.nii.gz").unlink(missing_ok=True)   # noqa: E731
        for k in ("start", "end"):
            if spec.get(k) is not None:
                save(spec[k], k)
            else:
                stale(k)
        if spec["include"]:
            lab = np.zeros(transient.shape, np.uint8)
            for i, m in enumerate(spec["include"], 1):
                lab[m & (lab == 0)] = i
            save(lab, "include")
        else:
            stale("include")
        exc = spec.pop("exclude_rois", None)
        if exc is not None:
            save(exc, "exclude")
        else:
            stale("exclude")
        stale("gates")                    # mpat.gates.apply_gates writes this bundle's, if it has any
        yield spec


def subtract_densities(afq, out, names):
    """For each of ``names`` whose MPAT rule says ``subtract``: its density map less those bundles'
    (as written in ``out``), floored at 0, written in its place.  Rough -- what pyAFQ does with
    rules against another bundle (the vertical occipital fasciculus against the posterior
    arcuate) -- and only the density map: its other maps and its row in the table are not."""
    from .bundles import rules
    from .core import bundle_files

    bd = afq.export("bundle_dict")
    files = bundle_files(out)
    key = lambda n: re.sub(r"[^A-Za-z0-9]", "", n)       # noqa: E731
    for name in names:
        try:
            minus = list(rules(bd, name)["subtract"])
        except Exception:      # noqa: BLE001
            continue
        if not minus or key(name) not in files or files[key(name)].get("density") is None:
            continue
        img = nib.load(files[key(name)]["density"])
        d = np.asarray(img.dataobj, np.float32)
        before = float(d.sum())
        for m in minus:
            f = files.get(key(m), {}).get("density")
            if f is None:
                log.warning("%s: no density map of %s to subtract (not run here)", name, m)
                continue
            d = d - np.asarray(nib.load(f).dataobj, np.float32)
        d = np.maximum(d, 0.0)
        nib.save(nib.Nifti1Image(d, img.affine, img.header), files[key(name)]["density"])
        log.info("%s: %s subtracted from its density, floored at 0: %.0f%% of it left", name, " and ".join(minus),
                 100 * float(d.sum()) / max(before, 1e-300))


def write_rois(afq, bundles=None, moments=False, mni=False, no_midline=(), page=True,
               out_dir=None, fornix=True, ends_only=False, lgn=None, lgn_grow_mm=0.0):
    """Write the bundles' ROI masks as the solves would use them -- start / end, include /
    exclude, and the gates the include ROIs become (mpat.gates), with the ends cut or made --
    without solving anything, and a viewer page showing them.  A bundle with no run outputs in
    the folder gets an empty density map so that the page lists it (a run there overwrites it).
    Returns the page's path (or None)."""
    from .core import bundle_files
    from .gates import apply_gates
    from .viewer import save_html

    sh_img = nib.load(afq.export(f"{afq.export('tracking_params')['odf_model'].lower()}_params"))
    transient, absorb, _ = tissue_labels(sh_img, nib.load(afq.export("pve_internal")),
                                         nib.load(afq.export("brain_mask")))
    out = mpat_dir(afq, moments, out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = str(out / Path(afq.kwargs["base_fname"]).name)
    done = bundle_files(out)
    names = list(bundles or afq.export("bundle_dict"))
    thal = _thalami_if_synthseg(afq, sh_img, not mni)
    zooms = sh_img.header.get_zooms()[:3]
    shown = []
    for spec in roi_specs(afq, sh_img, transient, stem, names, thal, no_midline, fornix, ends_only=ends_only,
                          mni=mni, lgn=lgn, lgn_grow_mm=lgn_grow_mm):
        spec = apply_gates(spec, transient, zooms, stem, sh_img.affine, end_tissue=np.isin(absorb, VALID_ENDS))
        key = re.sub(r"[^A-Za-z0-9]", "", spec["name"])
        if key not in done:
            nib.save(nib.Nifti1Image(np.zeros(transient.shape, np.float32), sh_img.affine),
                     f"{stem}_bundle-{key}_desc-density_map.nii.gz")
            log.info("%s: ROI masks and gates written (no run outputs here: an empty density map for the page)",
                     spec["name"])
        else:
            log.info("%s: ROI masks and gates written", spec["name"])
        shown.append(key)
    if not page or not shown:
        return None
    return save_html(f"{stem}_desc-mpat_rois.html", str(out), bundles=shown, rois=True)


def write_viz(afq, bundles=None, moments=False, out_dir=None, rois=True, colormap=None):
    """Rewrite a finished run's figures (the collage and the viewer pages, as ``run(viz=True)``
    writes them) from its outputs on disk, solving nothing -- e.g. after a viewer update.
    The collage and the all-bundles page always show every bundle with outputs; ``bundles``
    (pyAFQ names) limits which per-bundle pages are rewritten (default: all).  colormap: see
    visualize.  Returns the folder."""
    out = mpat_dir(afq, moments, out_dir)
    stem = str(out / Path(afq.kwargs["base_fname"]).name)
    every = bundles_on_disk(afq, out)
    if not every:
        raise ValueError(f"no MPAT outputs under {out}")
    names = every
    if bundles:
        want = [re.sub(r"[^A-Za-z0-9]", "", n) for n in bundles]
        names = [n for n in want if n in every]
        if len(names) < len(want):
            log.warning("no run outputs for %s", [n for n in want if n not in every])
    sh_path = afq.export(f"{afq.export('tracking_params')['odf_model'].lower()}_params")
    try:
        t1 = afq.export("t1_masked")
    except Exception:  # noqa: BLE001 -- the collage falls back to the tissue labels
        t1 = None
    visualize(out, stem, names, sh_path, t1=t1, rois=rois, colormap=colormap, all_bundles=every)
    return out


def bundles_on_disk(afq, out):
    """Every bundle with MPAT outputs under ``out`` (file names, e.g. LeftArcuate): in the
    bundle dictionary's order, then any others."""
    from .core import bundle_files

    done = bundle_files(out)
    try:
        order = [re.sub(r"[^A-Za-z0-9]", "", n) for n in afq.export("bundle_dict")]
    except Exception:  # noqa: BLE001
        order = []
    return [n for n in order if n in done] + sorted(set(done) - set(order))


def visualize(out, stem, bundles, fodf=None, t1=None, rois=False, colormap=None, all_bundles=None, collage=True):
    """The run's figures: a MIP collage of the bundles, a viewer page with all of them
    (densities and cores), and a page per bundle with its glyphs (and the fODF, if given);
    ``rois``: the pages also show each bundle's include / exclude ROIs.  ``colormap``: NiiVue
    colour map of the density on every page (default actc; e.g. "turbo", "hot"; "bundle": one
    hue per bundle).  ``all_bundles``: the
    bundles of the collage and the all-bundles page (default ``bundles``); per-bundle pages are
    written for ``bundles``.  ``collage``: False leaves out the MIP collage.
    Failures are logged, not raised: the bundles are already on disk."""
    from .collage import write_collage
    from .core import bundle_files
    from .viewer import save_html

    every = list(all_bundles or bundles)
    jobs = [("collage", lambda: write_collage(out, f"{stem}_desc-mpat_collage.png", every, t1=t1))] if collage else []
    jobs.append(("viewer", lambda: save_html(f"{stem}_desc-mpat_view.html", out, bundles=every, rois=rois,
                                             colormap=colormap)))
    files = bundle_files(out)
    for b in bundles:
        if b in files:   # glyphs from 1e-2 of the peak (the slider can raise it); keeps pages small
            jobs.append((f"{b} viewer", lambda b=b: save_html(
                f"{files[b]['prefix']}_desc-view.html", out, bundles=[b], glyphs=True, fodf=fodf,
                glyph_range=1e-2, rois=rois, colormap=colormap)))
    for what, job in jobs:
        try:
            log.info("%s: %s", what, job())
        except Exception as err:  # noqa: BLE001
            log.warning("%s not written: %s", what, err)


def write_table(stem, rows):
    """The run's table of bundles (one row each), rewritten after every bundle: a run stopped
    part-way still has one for the bundles it finished."""
    if not rows:
        return
    with open(f"{stem}_desc-mpat_table.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def stopped(n):
    """Log that a run was stopped (Ctrl-C) and what is still written."""
    log.warning("stopped: writing the table, cores and figures of the %d bundle(s) done so far (Ctrl-C again to "
                "skip them)", n)


def mpat_dir(afq, moments=False, out_dir=None):
    """Where MPAT's outputs go: ``out_dir`` if given, else <pyAFQ output_dir>/mpat (mpat-moments)."""
    if out_dir:
        return Path(out_dir)
    return Path(afq.kwargs["output_dir"]) / ("mpat-moments" if moments else "mpat")


GiB = 1024 ** 3
AUTO_FRACTION, AUTO_HEADROOM = 0.8, 10 * GiB    # max_mem="auto": min(80% of the limit, limit - 10 GB)


def memory_limit():
    """(bytes this process may use, where that came from): the smallest of its cgroup's
    memory limits (what SLURM and containers enforce), SLURM's request, and physical memory."""
    found = []
    try:
        for line in open("/proc/self/cgroup"):
            hid, ctrl, path = line.rstrip("\n").split(":", 2)
            if hid == "0" and ctrl == "":                       # cgroup v2
                files = ["memory.max"]
                root = "/sys/fs/cgroup"
            elif "memory" in ctrl.split(","):                   # cgroup v1
                files = ["memory.limit_in_bytes"]
                root = "/sys/fs/cgroup/memory"
            else:
                continue
            p = Path(path)
            for d in [p, *p.parents]:                          # the job's cgroup and its parents
                for f in files:
                    try:
                        v = (Path(root) / d.relative_to("/") / f).read_text().strip()
                    except OSError:
                        continue
                    if v.isdigit() and int(v) < 1 << 60:
                        found.append((int(v), f"cgroup {d}"))
    except OSError:
        pass
    env = os.environ
    if env.get("SLURM_MEM_PER_NODE", "").isdigit():
        found.append((int(env["SLURM_MEM_PER_NODE"]) * 1024 ** 2, "SLURM_MEM_PER_NODE"))
    elif env.get("SLURM_MEM_PER_CPU", "").isdigit():
        cpus = env.get("SLURM_CPUS_ON_NODE") or env.get("SLURM_CPUS_PER_TASK") or "1"
        if cpus.isdigit():
            found.append((int(env["SLURM_MEM_PER_CPU"]) * 1024 ** 2 * int(cpus), "SLURM_MEM_PER_CPU"))
    try:
        found.append((os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"), "physical memory"))
    except (ValueError, OSError, AttributeError):
        pass
    return min(found) if found else (None, "unknown")


def memory_in_use():
    """Resident memory of this process (bytes; 0 if unknown)."""
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def _budget(max_mem, chain, launches):
    """max_mem as segment_bundles takes it (bytes for the chain, the launches and the solve
    columns).  "auto": min(80% of the memory limit, limit - 10 GB), at least half the limit,
    less what the process already holds besides the chain and the launches (pyAFQ's data,
    the fODF, ...).  An explicit size is used as given, with a warning above the limit."""
    limit, src = memory_limit()
    held = memory_in_use()
    other = max(held - chain.nbytes - launches.nbytes, 0)
    if isinstance(max_mem, str) and max_mem.strip().lower() == "auto":
        if limit is None:
            raise ValueError("max_mem='auto': cannot tell this machine's memory limit; give a size")
        total = max(min(AUTO_FRACTION * limit, limit - AUTO_HEADROOM), 0.5 * limit)
        budget = total - other
        log.info("memory: limit %.1f GB (%s), MPAT may use %.1f GB; %.1f GB already held besides the chain "
                 "(%.1f GB) and launches (%.1f GB) -> %.1f GB budget", limit / GiB, src, total / GiB,
                 other / GiB, chain.nbytes / GiB, launches.nbytes / GiB, budget / GiB)
        return budget
    b = _bytes(max_mem)
    if limit is not None and b + other > limit:
        log.warning("max_mem %.1f GB plus the %.1f GB already held exceeds this job's memory limit "
                    "(%.1f GB, %s): it may be killed; try max_mem='auto'", b / GiB, other / GiB, limit / GiB, src)
    return b


def write_fixels(chain, sh, results, launches, path, affine, tol, max_mem, on_trapped=None,
                 lobes=None, whole=None):
    """The subject's fixels and each bundle's expected streamlines through them (mpat.fixels),
    as an MRtrix fixel directory at ``path``: ``<bundle>_streamlines``, ``all_streamlines``
    (the unconditioned chain: every walk from every seed, no ROIs), ``<bundle>_share`` (of
    all walks through the fixel) and ``<bundle>_share_of_bundles`` (of the solved bundles')."""
    from .fixels import fixel_streamlines, segment_lobes, write_fixel_directory

    t0 = time.time()
    ijk = np.stack(np.unravel_index(chain.t_lin, chain.pshape), 1) - 1
    rows = sh[tuple(ijk.T)]
    if lobes is None:
        lobes = segment_lobes(rows, chain.geo)
    if whole is None:
        whole = segment_bundles(chain, [dict(name="whole brain")], launches, tol=tol, max_mem=max_mem,
                                on_trapped=on_trapped)["whole brain"]
    n_all, _ = fixel_streamlines(whole.density_class, rows, chain.geo, lobes)
    data = {"all_streamlines": n_all}
    per = {re.sub(r"[^A-Za-z0-9]", "", name): fixel_streamlines(res.density_class, rows, chain.geo, lobes)[0]
           for name, res in results.items()}
    n_bundles = sum(per.values())
    frac = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)  # noqa: E731
    for key, n_b in per.items():
        data[f"{key}_streamlines"] = n_b
        data[f"{key}_share"] = frac(n_b, n_all)                    # of all walks through the fixel
        data[f"{key}_share_of_bundles"] = frac(n_b, n_bundles)     # of the solved bundles' walks
    write_fixel_directory(path, lobes, ijk, affine, chain.shape, data)
    log.info("fixels: %d in %d voxels, %d bundles -> %s (%.0fs)", lobes.n_fixels, len(ijk), len(results), path,
             time.time() - t0)
    return lobes, data


def _bytes(x):
    if isinstance(x, str):
        m = re.fullmatch(r"\s*([\d.]+)\s*([kmgt]?)b?\s*", x.lower())
        if not m:
            raise ValueError(f"cannot read memory size {x!r} (e.g. '16GB')")
        return float(m.group(1)) * 1024 ** "kmgt".find(m.group(2)) * (1024 if m.group(2) else 1)
    return float(x)


def run(afq, n_proc, max_mem="auto", bundles=None, moments=False, tol=1e-6, angle=35.0, double_odf=True,
        cores=True, viz=True, mni=False, max_length=250.0, viz_rois=True,
        no_midline=(), out_dir=None, verbose=False, fornix=True, flux=False, quantify=False,
        fixels=False, viz_colormap=None, ptt=False, step=1.0, stop_mass=None, fod_thresh=None,
        fod_power=None, curv_sigma=None, probe_radius=None, sift2=False, arbor=False,
        arbor_branches=5, save_transitions=False, live=None, ends_only=False, movie=None,
        current=True, flowlines=0, flowline_spacing=None,
        flowline_continue_floor=1e-4, flowline_formats=("trk",), flowline_seed="bundle", flowline_floor=1e-3,
        flowline_weights=False, lgn=None, lgn_grow_mm=None):
    """Segment pyAFQ's bundles with MPAT.

    afq         ``ParticipantAFQ`` or ``GroupAFQ`` (every participant in turn)
    n_proc      threads
    max_mem     memory budget, bytes, e.g. "16GB", or "auto" (default): sets how many bundles
                share each solve.  "auto" reads the job's limit (cgroup / SLURM / physical),
                keeps min(80%, limit - 10 GB) of it and subtracts what is already held
    bundles     pyAFQ bundle names (default: all in the bundle dictionary)
    moments     spatial first moments (narrower, more accurate bundles; ~5x slower)
    tol         remaining walker mass at which the solves stop (relative)
    angle       maximum turn per one-voxel hop (degrees)
    double_odf  weight each hop by the fODF where it lands (False: singleODF, like pyAFQ's
                first-order probabilistic tracker)
    cores       also write each bundle's ridge-path core (mpat.core)
    viz         also write a MIP collage of all bundles (PNG), a viewer page of all bundles
                (densities and cores; both of every bundle in the output folder, so a run of
                some bundles keeps the others), and one page per bundle with its visitation-ODF glyphs
                and the fODF (mpat.viewer.save_html).  Pages load NiiVue from a CDN.
    viz_rois    the viewer pages also show each bundle's include / exclude ROIs and gates (default)
    viz_colormap  NiiVue colour map of the density on the per-bundle viewer pages (default
                actc; e.g. "turbo", "hot"), the all-bundles page included ("bundle": one hue per bundle)
    no_midline  bundle names whose cross_midline=False is ignored (no other-hemisphere exclusion)
                (the other hemisphere: world x past 0, strictly; images must be oriented so that the
                midline is x = 0)
    max_length  soft maximum streamline length (mm; 0: none).  Before any bundle is solved,
                direction states from which most walkers would still be walking after this
                long -- traps where they circle, unable to turn out under the angle limit --
                become invalid ends for every bundle (mpat.solve.overlength_states); the
                survival per voxel is written to <stem>_desc-overlength_map.nii.gz
    out_dir     write MPAT's outputs here instead of <pyAFQ output_dir>/mpat (mpat-moments);
                pyAFQ's derivatives are only read.  For a GroupAFQ: <out_dir>/sub-<s>/ses-<t>
    fornix      the anterior thalamic radiations exclude the fornix / septum on the midline
                (FORNIX_BOX_MNI; False: as pyAFQ defines them)
    verbose     log timing inside the solves (ms per power step: matrix product / mask and
                sum); the time per stage is logged at the end anyway
    live        show the bundles in 3-D as they are solved, on a web page this process serves
                (mpat.live): True (port 8765, or the next free one), a port number, or a
                ``mpat.live.LiveView``.  The backward and forward solves of each group are then
                advanced together (mpat.solve.Interleaved), so a bundle is drawn from the first
                steps and fills in; the results are the same to the tolerance
    mni         pyAFQ's template ends throughout: its corticospinal tracts, optic radiations and
                temporal callosal bundle as pyAFQ defines them, not with SynthSeg's ends
                (mpat.bundles.SYNTHSEG_RULES), and its thalamic ROIs as they are, not SynthSeg's
                thalami (with pyAFQ's SynthSeg tissue: pve unset or "synthseg"; see bundle_specs)
    lgn         the optic radiations' LGN: a HIPS-THOMAS output folder or (left, right) masks on
                pyAFQ's T1 (default: SynthSeg's guess, mpat.afq.lgn_guess)
    lgn_grow_mm the LGN ends grown by this much (mm; None: LGN_GROW_MM): the chain's one-voxel hops
                end in fewer of the guessed ball's voxels than Galerkin's walkers do
    ends_only   drop the bundles' include ROIs (waypoints); with mni, the optic radiations then end
                in the LGN's eighth of the template thalamus (bundle_specs_iter)
    Every include ROI is a gate and the ends are cut to (or made on) the gates' outer sides
    (mpat.gates.gate_spec): one avoid set per bundle, two end kinds (voxels in both the start and
    the end ROI taken out of both), so 2 columns instead of 2^n x 2 or 3.
    movie       also write each bundle's solves as a video, <bundle>_desc-solves.mp4
                (mpat.solvemovie): at most this many frames per solve (e.g. 40); not with live
    current     write each bundle's current -- the net flow of its walkers from one end to the
                other (_desc-current_dwimap, 3 volumes, mm) -- and its colour image
                (_desc-colorflow_dwimap); one more flux pass per bundle in the solve
    flowlines   also trace up to this many streamlines along each bundle's current (mpat.flowlines;
                the slow part: tens of seconds a bundle); 0: none
    quantify    also quantify each bundle (mpat.quantify): its AFD share of every fixel (needing the
                fODF's fixels and one unconditioned whole-brain solve), chord-weighted TDI, harmonic
                coordinate, flux coherence and branching maps, and the table's mean length, AFD
                volume and area and cut flux.  Off: none of these, and none of their solves
    flux        also write each bundle's edge flux (mpat.fields): the expected streamline steps
                from every voxel into each of its 26 neighbours, and the flux through each
                voxel.  Not with moments.  The fields themselves are not kept here; use
                ``segment_bundles(keep_fields=True)`` to work with them.
    fixels      also write an MRtrix fixel directory, <stem>_desc-mpat_fixels/ (mpat.fixels):
                the subject's fixels from the fODF, and per fixel each bundle's expected
                streamlines through it (<bundle>_streamlines), the streamlines of the
                unconditioned chain (all_streamlines: every walk from every seed, no ROIs, one
                extra solve), the bundle's share of them (<bundle>_share) and its share of the
                solved bundles' streamlines (<bundle>_share_of_bundles).  For fixel-based
                analysis without tractography.
    ptt         use Parallel Transport Tractography (PTT) defaults (fod_thresh=0.08,
                fod_power=1.5, curv_sigma=18.0, probe_radius=0.5, stop_mass=1e-4) unless
                explicitly overridden.
    step        hop length in voxels (of the smallest voxel side; default 1.0).
    stop_mass   MITTENS stopping regularizer tau (default 1e-4 if ptt else 0.0).
    fod_thresh  relative fODF floor (default 0.08 if ptt else 0.05).
    fod_power   fODF sharpening exponent p (default 1.5 if ptt else 1.0).
    curv_sigma  PTT parallel-transport curvature & co-circularity sigma in degrees (default
                18.0 if ptt else 0.0; 0 = flat cone).
    probe_radius  PTT cylindrical probe radius in voxels (default 0.5 if ptt else 0.0).
    sift2       calibrate seed launch weights globally with path-consistent SIFT2
                (mpat.quantify.sift2_optimize_launches) before bundle segmentation.
    arbor       also extract and write 3-D multi-branch cross-section ridge arbors
                (<stem>_bundle-<Name>_desc-arbor.{trx,json,tsv}) for each bundle.
    arbor_branches  maximum cortical endpoint branches per side for arbor extraction (default 5).
    save_transitions  persist transition probabilities: False/None (default), "odx" (or True)
                for <stem>_desc-transitions_dwimap.odx, "nifti" for 4-D NIfTI + codi/coasy maps,
                or "both".
    Returns {bundle: BundleResult} (a dict per participant for a GroupAFQ)."""
    import numba

    if lgn_grow_mm is None:
        lgn_grow_mm = LGN_GROW_MM

    if hasattr(afq, "pAFQ_list"):
        kw = dict(cores=cores, viz=viz, mni=mni, lgn=lgn, lgn_grow_mm=lgn_grow_mm, max_length=max_length,
                  viz_rois=viz_rois, no_midline=no_midline,
                  verbose=verbose, fornix=fornix, flux=flux, quantify=quantify, fixels=fixels,
                  viz_colormap=viz_colormap,
                  ptt=ptt, step=step, stop_mass=stop_mass, fod_thresh=fod_thresh, fod_power=fod_power,
                  curv_sigma=curv_sigma, probe_radius=probe_radius, sift2=sift2, arbor=arbor,
                  arbor_branches=arbor_branches, save_transitions=save_transitions, live=live,
                  ends_only=ends_only, movie=movie, current=current, flowlines=flowlines,
                  flowline_spacing=flowline_spacing,
                  flowline_continue_floor=flowline_continue_floor, flowline_formats=flowline_formats,
                  flowline_seed=flowline_seed, flowline_floor=flowline_floor, flowline_weights=flowline_weights)
        return {f"sub-{s}_ses-{t}": run(p, n_proc, max_mem, bundles, moments, tol, angle, double_odf, **kw,
                                        out_dir=out_dir and str(Path(out_dir) / f"sub-{s}" / f"ses-{t}"))
                for s, t, p in zip(afq.valid_sub_list, afq.valid_ses_list, afq.pAFQ_list)}
    numba.set_num_threads(max(1, min(int(n_proc), numba.config.NUMBA_NUM_THREADS)))
    t0 = time.time()
    clock = Clock()
    with clock("pyAFQ inputs"):
        sh_path = afq.export(f"{afq.export('tracking_params')['odf_model'].lower()}_params")
        sh_img = nib.load(sh_path)
        pve_img, bm_img = nib.load(afq.export("pve_internal")), nib.load(afq.export("brain_mask"))
    with clock("tissue labels"):
        transient, absorb, dseg = tissue_labels(sh_img, pve_img, bm_img)
    out = mpat_dir(afq, moments, out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = str(out / Path(afq.kwargs["base_fname"]).name)
    nib.save(nib.Nifti1Image(dseg, sh_img.affine), f"{stem}_desc-mpat_dseg.nii.gz")
    # pyAFQ's tissue from SynthSeg: its thalami stand in for the template's thalamic ROIs
    with clock("pyAFQ inputs"):
        thal = _thalami_if_synthseg(afq, sh_img, not mni)

    def specs():
        # each bundle's ROIs warped just before its group is solved, its ROI masks written then
        # (the solve keeps what it needs, so the ROIs can go)
        for spec in roi_specs(afq, sh_img, transient, stem, bundles, thal, no_midline, fornix,
                              ends_only=ends_only, mni=mni, lgn=lgn, lgn_grow_mm=lgn_grow_mm):
            from .gates import apply_gates      # include ROIs as gates, ends on their outer sides: no avoid sets

            spec = apply_gates(spec, transient, sh_img.header.get_zooms()[:3], stem, sh_img.affine,
                               end_tissue=np.isin(absorb, VALID_ENDS))
            yield spec

    cfg = ChainConfig(
        angle=angle,
        step=step,
        double_odf=double_odf,
        moments=moments,
        stop_mass=(1e-4 if ptt else 0.0) if stop_mass is None else float(stop_mass),
        fod_thresh=(0.08 if ptt else 0.05) if fod_thresh is None else float(fod_thresh),
        fod_power=(1.5 if ptt else 1.0) if fod_power is None else float(fod_power),
        curv_sigma=(18.0 if ptt else 0.0) if curv_sigma is None else float(curv_sigma),
        probe_radius=(0.5 if ptt else 0.0) if probe_radius is None else float(probe_radius),
    )
    with clock("fODF load"):
        sh = np.asarray(sh_img.dataobj, np.float32)
    with clock("chain build / cache"):
        chain = Chain.build(sh, sh_img.header.get_zooms()[:3], transient, absorb, cfg,
                            cache=f"{stem}_desc-chain_cache.npz")
    chain.currents = bool(current or flowlines)  # each bundle's current (BundleResult.current): mpat.flowlines
    chain.edge_flux = bool(quantify)            # each bundle's 26-neighbour flux (BundleResult.flux26): quantify
    with clock("pyAFQ inputs"):
        seeds = np.argwhere((_on_grid(nib.load(afq.export("wm_gm_interface")), sh_img, 0) > 0) & transient)
    t_ol = time.perf_counter()
    surv_state = None
    if max_length and max_length > 0:
        t1_ = time.time()
        kill, surv, T = overlength_states(chain, max_length, sh_img.header.get_zooms()[:3])
        surv_state = surv
        vox = surv.reshape(-1, chain.nb)
        nib.save(nib.Nifti1Image(chain.to_volume(vox.max(1)), sh_img.affine), f"{stem}_desc-overlength_map.nii.gz")
        chain.kill = kill if kill.any() else None
        log.info("soft maximum streamline length %.0f mm (%d steps): %d of %d direction states, in %d voxels, "
                 "keep most walkers longer than that and end them invalidly (%.0fs)", max_length, T,
                 kill.sum(), kill.size, int(kill.reshape(-1, chain.nb).any(1).sum()), time.time() - t1_)
    clock.add("soft max length", time.perf_counter() - t_ol)
    with clock("seed launches (prepare)"):
        launches = prepare_launches(chain, seeds)
    chain.release_pmfs()
    rows = []

    n_trapped = [0]

    def trapped(what, names, vol):
        # where the mass a stalled solve could not finish sits: open it over the T1
        n_trapped[0] += 1
        f = f"{stem}_desc-trapped{what}{n_trapped[0]}_map.nii.gz"
        nib.save(nib.Nifti1Image(vol, sh_img.affine), f)
        peak = nib.affines.apply_affine(sh_img.affine, np.unravel_index(np.argmax(vol), vol.shape))
        log.warning("%s solve of %s did not finish: the mass left (%.1e of the start) is mapped in %s; "
                    "most of it at (%.0f, %.0f, %.0f) mm", what, ", ".join(names), vol.sum(), f, *peak)

    budget = _budget(max_mem, chain, launches)
    from .fixels import segment_lobes
    from .quantify import quantify_bundle, sift2_optimize_launches

    t_ijk = np.stack(np.unravel_index(chain.t_lin, chain.pshape), 1) - 1
    sh_rows = sh[tuple(t_ijk.T)]
    # the fODF's fixels and the unconditioned whole-brain solve are only for what needs them: SIFT2,
    # the bundles' quantification (each bundle's fixel share of the whole brain's), the transitions'
    # ODX file; --fixels makes its own
    odx = bool(save_transitions) and (save_transitions is True or
                                      str(save_transitions).strip().lower() in ("odx", "both"))
    need_lobes = (sift2 and not moments) or quantify or odx
    lobes = whole = None
    with clock("whole-brain reference & lobes"):
        if need_lobes:
            lobes = segment_lobes(sh_rows, chain.geo)
        if sift2 and not moments:
            vox_vol = float(np.abs(np.linalg.det(sh_img.affine[:3, :3])))
            launches, s2_info = sift2_optimize_launches(
                chain, launches, sh_rows, lobes=lobes, tol=max(tol, 1e-5), vox_vol_mm3=vox_vol
            )
            log.info(
                "SIFT2 launch optimization: fixel AFD R^2 %.3f -> %.3f (r=%.3f)",
                s2_info["initial_fit"]["r2"],
                s2_info["final_fit"]["r2"],
                s2_info["final_fit"]["pearson_r"],
            )
        if quantify or odx:
            whole = segment_bundles(chain, [dict(name="whole brain")], launches, tol=tol, max_mem=budget,
                                    on_trapped=trapped)["whole brain"]

    if save_transitions:
        st_mode = "odx" if save_transitions is True else str(save_transitions).strip().lower()
        with clock("save transitions"):
            if st_mode in ("odx", "both"):
                odx_out = f"{stem}_desc-transitions_dwimap.odx"
                chain.save_odx(
                    odx_out,
                    affine=sh_img.affine,
                    sh_rows=sh_rows,
                    lobes=lobes,
                    launches=launches,
                    whole_dc=whole.density_class,
                    surv=surv_state,
                    max_length_mm=max_length,
                )
                log.info("transitions ODX written to %s", odx_out)
            if st_mode in ("nifti", "both"):
                nii_paths = chain.save_nifti(stem, affine=sh_img.affine)
                log.info("transitions NIfTI written to %s", nii_paths["transitions"])

    movies = None
    if movie:
        if live:
            raise ValueError("movie: not with live (the live view advances the two solves together)")
        from .solvemovie import ChainMovies

        movies = ChainMovies(chain, sh_img.affine, transient, frames=int(movie))

    def on_result(res):
        write(res)

    def write(res, movie=True):
        name = re.sub(r"[^A-Za-z0-9]", "", res.name)
        b = f"{stem}_bundle-{name}"
        sp = np.zeros(chain.shape, np.float32)
        np.add.at(sp, tuple(res.seed_vox.T), res.seed_prob)
        maps = dict(seedprob=(sp, "probmap"), density=(chain.to_volume(res.density_t), "map"),
                    endpoints=(chain.to_volume(res.endpoints_a, "absorbing"), "map"))
        d = res.density_t
        keep = np.flatnonzero(d >= ODF_FLOOR * d.max()) if d.max() > 0 else np.zeros(0, np.int64)
        ijk = tuple((np.stack(np.unravel_index(chain.t_lin[keep], chain.pshape), 1) - 1).T)
        coef = visitation_odf(res.density_class[keep], sh[ijk], chain.geo)
        odf = np.zeros(chain.shape + coef.shape[1:], np.float32)
        odf[ijk] = coef
        maps["visitodf"] = (odf, "dwimap")
        qb = None
        if quantify and (getattr(res, "flux26", None) is not None or res.fields is not None):
            qb = quantify_bundle(chain, res, whole.density_class, sh_rows, sh_img.affine, lobes=lobes,
                                 compute_boundary_conductance=False)
            maps["afd"] = (chain.to_volume(qb.voxel_afd_t), "map")
            maps["tdimm"] = (chain.to_volume(qb.tdi_mm_t), "map")
            maps["qharmonic"] = (chain.to_volume(qb.q_harmonic_t), "map")
            maps["coherence"] = (chain.to_volume(qb.flux_coherence_t), "map")
            maps["keff"] = (chain.to_volume(qb.branching_k_eff_t), "map")
            res.info["quantification"] = qb.summary
        if res.current is not None:
            # the bundle's current (and its colour image); with flowlines, up to N streamlines along it,
            # spread evenly, weighted to its density (mpat.flowlines)
            from .flowlines import colorflow

            zooms = np.asarray(sh_img.header.get_zooms()[:3], np.float64)
            cur = np.zeros(chain.shape + (3,), np.float32)
            cur[tuple((np.stack(np.unravel_index(chain.t_lin, chain.pshape), 1) - 1).T)] = res.current * zooms
            maps["current"] = (cur, "dwimap")
            maps["colorflow"] = (colorflow(cur), "dwimap")
            res.current = None
        if "current" in maps and flowlines:
            from .flowlines import flowlines as _flowlines

            cur = maps["current"][0]
            sm, em = (np.asarray(m, bool) for m in (res.start_mask, res.end_mask))
            launch, target = (sm, em) if res.info.get("current_toward") == "end" else (em, sm)
            with clock("flowlines"):
                _flowlines(dict(density=maps["density"][0], current=cur, launch=launch, target=target,
                                toward=res.info.get("current_toward"), pve=afq.export("pve_internal")), zooms,
                           sh_img.affine, b, n=int(flowlines), save_fields=False,
                           spacing=flowline_spacing, continue_floor=flowline_continue_floor,
                           formats=tuple(flowline_formats), seed=flowline_seed, floor=flowline_floor,
                           weights=flowline_weights)
        res.start_mask = None
        res.end_mask = None
        if res.fields is not None:
            f26 = res.fields.edge_flux()
            maps["throughflux"] = (chain.to_volume(res.fields.through_flux(f26)), "map")
            f26vol = np.zeros(chain.shape + (26,), np.float32)
            f26vol[tuple((np.stack(np.unravel_index(chain.t_lin, chain.pshape), 1) - 1).T)] = f26
            maps["edgeflux"] = (f26vol, "map")
            res.info["flux_conservation"] = {k: v for k, v in res.fields.conservation(f26).items()
                                             if not isinstance(v, np.ndarray)}
            res.fields = None
        for desc, (vol, suffix) in maps.items():
            nib.save(nib.Nifti1Image(vol, sh_img.affine), f"{b}_desc-{desc}_{suffix}.nii.gz")
        if movies is not None and movie:
            with clock("videos"):
                movies.finish(res.name, maps["density"][0], f"{b}_desc-solves.mp4")
        with open(f"{b}_desc-summary.json", "w") as fh:
            json.dump(dict(bundle=res.name, config=cfg.key(), result=res.info,
                           valid_ends=[ABSORB_CLASSES[c] for c in (1, 3)],
                           density="expected steps of bundle streamlines in each voxel, all seeds",
                           **({"afd": "AFD-calibrated intra-axonal bundle density per voxel (steradians, "
                                      "analytical SIFT2)",
                               "tdimm": "expected physical chord length traversed per voxel (mm)",
                               "qharmonic": "harmonic committor coordinate in [0, 1] along the reactive flux graph",
                               "coherence": "reactive flux directional coherence in [0, 1] per voxel",
                               "keff": "effective outgoing neighbour branching exp(H) in [1, 26] per voxel"}
                              if qb is not None else {}),
                           endpoints="expected bundle endpoints per voxel (two per streamline)",
                           visitodf="the walkers' directions per voxel: SH (descoteaux07, legacy, "
                                    "lmax 8), expected visits per steradian",
                           seedprob="P(the streamline seeded here belongs to the bundle)",
                           **({"throughflux": "expected bundle-streamline steps leaving each voxel",
                               "edgeflux": "the same per neighbour: 26 volumes, mpat.geometry.OFFSETS order"}
                              if flux else {})), fh, indent=1)
        i = res.info
        row = dict(bundle=res.name, expected_streamlines=round(i["expected_bundle_streamlines"], 4))
        if qb is not None:
            row.update(
                mean_length_mm=qb.summary["mean_streamline_length_mm"],
                afd_volume_mm3=qb.summary["tract_afd_volume_mm3"],
                afd_area_mm2=qb.summary["effective_afd_area_mm2"],
                median_cut_flux=qb.summary["median_cut_flux"],
            )
        row.update(columns=i["n_columns"], backward_steps=i["backward"]["iterations"],
                   forward_steps=i["forward"]["iterations"], seconds=i["seconds"])
        rows.append(row)
        write_table(stem, rows)
        log.info("%s: %.2f expected streamlines", res.name, i["expected_bundle_streamlines"])

    view = None
    if live:
        from .live import LiveView

        view = live if isinstance(live, LiveView) else LiveView(
            chain.shape, sh_img.affine, port=8765 if live is True else int(live), title=Path(stem).name)
        log.info("live view: open %s in a browser (from another machine, first: "
                 "ssh -L %d:localhost:%d <this machine>)", view.url, view.port, view.port)
    interrupted = False
    try:
        results = segment_bundles(chain, specs(), launches, tol=tol, max_mem=budget, on_result=on_result,
                                  on_trapped=trapped, verbose=verbose, clock=clock, keep_fields=flux,
                                  on_progress=view.update if view is not None else None,
                                  on_step=movies)
    except KeyboardInterrupt:           # keep what is done: its maps are written; the rest below
        interrupted, results = True, {r["bundle"]: None for r in rows}
        stopped(len(results))
        if view is not None and view is not live:
            view.close(0)
            view = None
    except BaseException:
        if view is not None and view is not live:
            view.close(0)
        raise
    if view is not None:
        view.finish()
    if fixels and not interrupted:
        with clock("fixels"):
            write_fixels(chain, sh, results, launches, f"{stem}_desc-mpat_fixels", sh_img.affine, tol, budget,
                         on_trapped=trapped, lobes=lobes, whole=whole)
    write_table(stem, rows)
    if rows:
        with clock("subtractions"):
            subtract_densities(afq, out, list(results))
    if cores and rows:
        from .core import write_cores
        with clock("cores"):
            write_cores(out)
    if arbor:
        from .branches import write_arbors
        with clock("arbors"):
            write_arbors(out, max_end_branches=int(arbor_branches), max_lateral_offshoots=int(arbor_branches) + 1)
    t_viz = time.perf_counter()
    if viz and results:
        try:
            t1 = afq.export("t1_masked")
        except Exception:  # noqa: BLE001 -- the collage falls back to the tissue labels
            t1 = None
        visualize(out, stem, [re.sub(r"[^A-Za-z0-9]", "", n) for n in results], sh_path, t1=t1, rois=viz_rois,
                  colormap=viz_colormap, all_bundles=bundles_on_disk(afq, out))
        clock.add("viz", time.perf_counter() - t_viz)
    clock.report("MPAT time per stage", time.time() - t0)
    log.info("MPAT: %d bundles in %.0fs -> %s", len(results), time.time() - t0, out)
    if view is not None and view is not live:
        view.close()        # after a moment, so that open pages get the last frame
    if interrupted:
        raise KeyboardInterrupt
    return results
