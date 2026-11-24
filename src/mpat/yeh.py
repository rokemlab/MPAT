"""Yeh's HCP1065 tract atlas as a prior for one shared Galerkin solve (``mpat ... --galerkin
--yeh-atlas MAPS [TRK]``).

The atlas is moved to the subject through pyAFQ's own registration, one tract at a time:
  membership  w_t = smoothstep(clip(p_t / tau, 0, 1)): Yeh's population probability p_t,
              resampled onto pyAFQ's template grid, then pyAFQ's mapping (linear); 1 above tau
              (default 0.3), gliding to 0 below
  directions  (with the streamlines) each tract's streamlines moved with pyAFQ's
              move_streamlines, their segments' directions added per voxel as spherical harmonics
              (descoteaux07, legacy, symmetric, lmax 8: the fODF's basis), pooled over 6 mm,
              divided by the l = 0 term (shape only); kept where w_t > 0
  union       at the very end, OR over the tracts of w_t > 0, dilated by one voxel: binary

Then one Galerkin solve: walkers move in the white matter inside the union (the white matter
outside it is an exclusion), launched from and ending in any valid end (grey matter, the mask's
edge).  Its walkers are split among the tracts afterwards (``split``), by direction: in each voxel,
each direction's walkers (the union bundle's visitation ODF) go to the tracts in proportion to
w_t^alpha x D~_t, D~_t the tract's atlas direction there (from the atlas streamlines) blended toward
no preference where those streamlines are sparse (``_trust``, --yeh-trust).  Where there is no
visitation ODF or no directions, the shares are w_t^alpha alone.  Every direction's walkers are
shared out whole, so each voxel's total is kept.  Each tract is then written as an ordinary
Galerkin bundle (density, endpoints, seed probability, visitation ODF, summary, a row of the
bundles table), with a confidence map (the largest share per voxel: low where the split is the
atlas's guess) and <stem>_desc-yehtracts.tsv; the figure is mpat.yeh_montage's, in the layout of
Yeh's atlas figure.

Without folders, the atlas is downloaded the first time from Yeh's HCP1065 release into
~/AFQ_data (hcp1065_prob_coverage_nifti, hcp1065_avg_tracts_trk).  The atlas streamlines moved to
the subject are kept in <out>/yeh_atlas/atlas_streamlines_moved_to_subject/ (marked as the atlas,
not a result).

Outputs, beside Galerkin's: the atlas in <out>/yeh_atlas/ (cached; <stem>_desc-yehmembership_probseg:
4-D, one volume per tract; <stem>_desc-yehunion_mask; tracts.tsv; directions/), the union bundle
(bundle-Yehunion), each tract's bundle files, <stem>_desc-yehconfidence_map,
<stem>_desc-yehtracts.tsv and <stem>_desc-yehmontage_figure.png.

Yeh's atlas is in ICBM 2009a nonlinear asymmetric space; pyAFQ registers to its template (2009a,
symmetric by default).  World coordinates are shared, so the atlas is placed by them; the
asymmetric / symmetric difference is small but not zero.  Maps and streamlines are matched by
name (AF_L.nii.gz with AF_L.trk.gz).
"""
import json
import logging
import os
import os.path as op
import re
from glob import glob

import nibabel as nib
import numpy as np

log = logging.getLogger("mpat")

UNION = "Yeh union"
ATLAS_VERSION = 6              # the cached atlas is rebuilt when this or its inputs change
RELEASE = "https://github.com/data-others/atlas/releases/download/hcp1065/"
FOLDERS = ("hcp1065_prob_coverage_nifti", "hcp1065_avg_tracts_trk")     # maps, streamlines
MOVED = "atlas_streamlines_moved_to_subject"
MOVED_README = """These are Yeh's HCP1065 atlas streamlines (hcp1065_avg_tracts_trk), moved into this subject's
space by pyAFQ's registration (AFQ.utils.streamlines.move_streamlines). They are the ATLAS, not a
result: no tracking or solve made them. MPAT uses them only for each tract's directions
(directions/). Yeh, Nat Commun 13, 4933 (2022), https://doi.org/10.1038/s41467-022-32595-4
"""


def fetch(home="~/AFQ_data"):
    """Yeh's probability maps and streamlines under ``home`` (downloaded from his HCP1065 release the
    first time; each about a few hundred MB).  Returns (maps folder, streamlines folder)."""
    import shutil
    import tempfile
    import urllib.request
    import zipfile

    home = op.expanduser(home)
    out = []
    for name in FOLDERS:
        dest = op.join(home, name)
        if op.isdir(dest) and any(os.scandir(dest)):
            out.append(dest)
            continue
        os.makedirs(home, exist_ok=True)
        url = RELEASE + name + ".zip"
        log.info("yeh atlas: downloading %s to %s", url, dest)
        with tempfile.TemporaryDirectory(dir=home) as tmp:
            z = op.join(tmp, name + ".zip")
            urllib.request.urlretrieve(url, z)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(op.join(tmp, "x"))
            top = [e for e in os.scandir(op.join(tmp, "x")) if not e.name.startswith(("__MACOSX", "."))]
            src = top[0].path if len(top) == 1 and top[0].is_dir() else op.join(tmp, "x")   # one top folder: its contents
            shutil.move(src, dest)
        out.append(dest)
    return tuple(out)


# Yeh's probability maps are named in full, his streamlines by abbreviation: both become the
# abbreviation (the montage's names).  The corpus callosum's four maps share the one CC bundle of
# streamlines for their directions.
LONG = {
    "Arcuate_Fasciculus": "AF", "Cingulum_Frontal_Parahippocampal": "C_FPH", "Cingulum_Frontal_Parietal": "C_FP",
    "Cingulum_Parahippocampal": "C_PH", "Cingulum_Parahippocampal_Parietal": "C_PHP",
    "Cingulum_Parolfactory": "C_PO", "Cingulum_Rarolfactory": "C_PO",
    "Corpus_Callosum_Body": "CC_Body", "Corpus_Callosum_Forceps_Major": "CC_Major",
    "Corpus_Callosum_Forceps_Minor": "CC_Minor", "Corpus_Callosum_Tapetum": "CC_Tapetum",
    "Corticobulbar_Tract": "CBT", "Corticopontine_Tract_Frontal": "CPT_F", "Corticopontine_Tract_Occipital": "CPT_O",
    "Corticopontine_Tract_Parietal": "CPT_P", "Corticospinal_Tract": "CST",
    "Corticostriatal_Tract_Anterior": "CS_A", "Corticostriatal_Tract_Posterior": "CS_P",
    "Corticostriatal_Tract_Superior": "CS_S", "Fornix": "F", "Frontal_Aslant_Tract": "FAT",
    "Inferior_Fronto_Occipital_Fasciculus": "IFOF", "Inferior_Longitudinal_Fasciculus": "ILF",
    "Middle_Longitudinal_Fasciculus": "MdLF", "Optic_Radiation": "OR", "Parietal_Aslant_Tract": "PAT",
    "Reticulospinal_Tract": "RST", "Superior_Longitudinal_Fasciculus1": "SLF1",
    "Superior_Longitudinal_Fasciculus2": "SLF2", "Superior_Longitudinal_Fasciculus3": "SLF3",
    "Thalamic_Radiation_Anterior": "TR_A", "Thalamic_Radiation_Posterior": "TR_P",
    "Thalamic_Radiation_Superior": "TR_S", "Uncinate_Fasciculus": "UF", "Vertical_Occipital_Fasciculus": "VOF",
    "Anterior_Commissure": "AC", "Acoustic_Radiation": "AR", "Auditory_Radiation": "AR", "Cerebellum": "CB",
    "Dentatorubrothalamic_Tract": "DRTT", "Extreme_Capsule": "EMC", "Inferior_Cerebellar_Peduncle": "ICP",
    "Middle_Cerebellar_Peduncle": "MCP", "Medial_Lemniscus": "ML", "Superior_Cerebellar_Peduncle": "SCP",
    "Vermis": "V",
}
TRK_FLOOR = 0.05      # tracts without a map: their streamlines' pooled density below this x its core is out
DIRECTIONS_FROM = {"CC_Body": "CC", "CC_Major": "CC", "CC_Minor": "CC", "CC_Tapetum": "CC"}


def canon(name):
    """Yeh's abbreviation for a map or streamline name: Arcuate_Fasciculus_L -> AF_L (unknown: as is)."""
    side = ""
    m = re.match(r"^(.*?)(_[LR])$", name)
    if m:
        name, side = m.group(1), m.group(2)
    return LONG.get(name, name) + side


def stems(folder, exts):
    """{tract name: path} for the files under ``folder`` (recursive) with one of ``exts``; the
    group (sub-folder) is kept for the table."""
    out = {}
    for f in sorted(glob(op.join(folder, "**", "*"), recursive=True)):
        for e in exts:
            if f.endswith(e):
                out[canon(op.basename(f)[: -len(e)])] = (f, op.basename(op.dirname(f)))
    return out


def _plain_trk(path):
    """DIPY reads .trk, not .trk.gz: a decompressed copy (cached beside a temp dir) for .gz."""
    if not path.endswith(".gz"):
        return path
    import gzip
    import shutil
    import tempfile

    out = op.join(tempfile.gettempdir(), "yeh_trk", op.basename(path)[:-3])
    if not op.exists(out):
        os.makedirs(op.dirname(out), exist_ok=True)
        with gzip.open(path, "rb") as fi, open(out, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    return out


def membership(p, tau):
    """Capped probability: 1 above tau, a smoothstep glide to 0 below."""
    s = np.clip(np.asarray(p, np.float64) / tau, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def to_template_grid(img, template_img):
    from nibabel.processing import resample_from_to

    data = np.asarray(img.dataobj, np.float32)
    if data.ndim > 3:
        data = data[..., 0]
    return np.asarray(resample_from_to(nib.Nifti1Image(data, img.affine), template_img, order=1).dataobj)


def sh_matrix(dirs, order=8):
    """(n, ncoef): descoteaux07 (legacy, symmetric) at unit directions, as the fODF's basis."""
    from dipy.reconst.shm import real_sh_descoteaux

    r = np.linalg.norm(dirs, axis=1)
    theta = np.arccos(np.clip(dirs[:, 2] / np.maximum(r, 1e-12), -1, 1))
    phi = np.arctan2(dirs[:, 1], dirs[:, 0])
    return real_sh_descoteaux(order, theta, phi, full_basis=False, legacy=True)[0]


_VB = {}


def _dir_basis(u, order=8):
    """The SH of unit directions u, each snapped to the nearest of 1448 directions (repulsion724 and
    its reverses, about 4 degrees apart: far below the 6 mm pooling's blur), from a table: ~10x
    faster than evaluating the harmonics per segment."""
    from dipy.data import get_sphere
    from scipy.spatial import cKDTree

    if order not in _VB:
        v = get_sphere(name="repulsion724").vertices
        v = np.r_[v, -v]
        _VB[order] = (cKDTree(v), sh_matrix(v, order).astype(np.float32))
    tree, table = _VB[order]
    return table[tree.query(u)[1]]


def track_odf(streamlines_vox, shape, zooms, pool_mm, order=8):
    """((X, Y, Z, ncoef) track orientation map, (X, Y, Z) its support): each segment's direction
    (voxel axes, as the fODF) added at its midpoint's voxel, pooled by a Gaussian of FWHM pool_mm;
    the map divided by its l = 0 term (the shape only: how much of the tract passes is the
    membership's job), the support that l = 0 term (how much atlas streamline the pooled direction
    rests on: the split trusts the direction in proportion)."""
    from scipy.ndimage import gaussian_filter

    if hasattr(streamlines_vox, "get_data") and len(streamlines_vox):      # an ArraySequence: no Python loop
        pts = np.asarray(streamlines_vox.get_data(), np.float64)
        lengths = np.asarray(streamlines_vox._lengths)
    else:
        sl = [np.asarray(s, np.float64) for s in streamlines_vox]
        pts = np.concatenate(sl) if sl else np.zeros((0, 3))
        lengths = np.array([len(s) for s in sl], int)
    if len(pts) < 2:
        return None
    last = np.cumsum(lengths) - 1                          # a segment does not join two streamlines
    seg = np.ones(len(pts) - 1, bool)
    seg[last[last < len(pts) - 1]] = False
    dirs = np.diff(pts, axis=0)[seg] * zooms                 # mm, so anisotropic voxels weigh right
    mids = (0.5 * (pts[1:] + pts[:-1]))[seg]
    n = np.linalg.norm(dirs, axis=1)
    ijk = np.rint(mids).astype(np.int64)
    ok = (n > 0) & np.all((ijk >= 0) & (ijk < shape), axis=1)
    if not ok.any():
        return None
    ijk, dirs, n = ijk[ok], dirs[ok], n[ok]
    B = _dir_basis(dirs / n[:, None], order) * n[:, None].astype(np.float32)   # weighted by length (mm)
    # accumulate and pool in the streamlines' box (plus the Gaussian's reach), not the whole volume
    sig = pool_mm / 2.3548 / np.asarray(zooms, np.float64) if pool_mm > 0 else np.zeros(3)
    pad = np.ceil(4.0 * sig).astype(int) + 1
    lo = np.maximum(ijk.min(0) - pad, 0)
    hi = np.minimum(ijk.max(0) + pad + 1, shape)
    box = tuple(int(h - l) for l, h in zip(lo, hi))
    flat = np.ravel_multi_index(tuple((ijk - lo).T), box)
    nb = int(np.prod(box))
    sub = np.empty(box + (B.shape[1],), np.float32)
    for c in range(B.shape[1]):
        a = np.bincount(flat, weights=B[:, c], minlength=nb).reshape(box)
        sub[..., c] = gaussian_filter(a, sig) if pool_mm > 0 else a
    c0 = sub[..., 0].copy()
    sub /= np.where(np.abs(c0) > 1e-12 * max(np.abs(c0).max(), 1e-30), c0, np.inf)[..., None]
    odf = np.zeros(tuple(shape) + (B.shape[1],), np.float32)
    sup = np.zeros(tuple(shape), np.float32)
    region = tuple(slice(int(l), int(h)) for l, h in zip(lo, hi))
    odf[region] = sub
    sup[region] = np.clip(c0, 0, None)
    return odf, sup


def warped_points(mapping, subject_img, mask, template_img=None):
    """Where each voxel of ``mask`` (on subject_img's grid) samples the template, in world (mm)
    coordinates: computed once, shared by every map (``sample``).  The template's world coordinates
    are warped to the subject as three images by the mapping's own image transform (linear: exact
    for a linear function), so each map then sampled there is exactly what warping it whole would
    give -- pyAFQ's per-map path -- in one interpolation instead of two.  (Not DIPY's
    transform_points: it looks the displacement up at the prealigned point, which is not what the
    image transform does, and drops it outside the displacement grid: boxes of wrong membership.)
    Voxels that sample outside the template are left out (as pyAFQ's ``valid``).  None if the
    mapping has no image transform (then each map is warped whole)."""
    ijk = np.argwhere(mask)
    if _affine_of(mapping) is not None:          # an affine registration: subject world -> template world
        return ijk, nib.affines.apply_affine(_affine_of(mapping), nib.affines.apply_affine(subject_img.affine, ijk))
    if template_img is None or not hasattr(mapping, "transform"):
        return None
    try:
        tshape = template_img.shape[:3]
        g = np.indices(tshape, dtype=np.float32)
        A = template_img.affine
        world = []
        for a in range(3):                        # the template's world coordinates, one axis at a time
            coord = (A[a, 0] * g[0] + A[a, 1] * g[1] + A[a, 2] * g[2] + A[a, 3]).astype(np.float32)
            world.append(np.asarray(mapping.transform(coord, interpolation="linear"), np.float32))
        del g
        valid = np.asarray(mapping.transform(np.ones(tshape, np.float32), interpolation="linear")) > 0.999
        if tuple(world[0].shape) != tuple(subject_img.shape[:3]):
            log.info("yeh atlas: the mapping's output grid is not the fODF's: each map warped whole")
            return None
    except Exception as e:  # noqa: BLE001 -- any failure: the per-map path
        log.info("yeh atlas: the shared warp failed (%s): each map warped whole", e)
        return None
    ijk = ijk[valid[tuple(ijk.T)]]
    return ijk, np.stack([w[tuple(ijk.T)] for w in world], -1)


def _affine_of(mapping):
    """The 4x4 of an affine registration (DIPY's AffineMap: subject world -> template world), or None."""
    from dipy.align.imaffine import AffineMap

    return np.asarray(mapping.affine, np.float64) if isinstance(mapping, AffineMap) else None


def move_to_subject(sft, mapping, subject_img, move_streamlines):
    """Template streamlines (RASMM) into the subject (voxel space): pyAFQ's move_streamlines, or for an
    affine registration (which pyAFQ's cannot move points with) the inverse affine."""
    from dipy.io.stateful_tractogram import Space, StatefulTractogram

    A = _affine_of(mapping)
    if A is None:
        return move_streamlines(sft, "subject", mapping, subject_img, to_space=Space.VOX)
    inv = np.linalg.inv(A)
    moved = StatefulTractogram([nib.affines.apply_affine(inv, s) for s in sft.streamlines], subject_img, Space.RASMM)
    moved.to_vox()
    return moved


def sample(img, pts, shape):
    """A map (its own grid) at the warped points: one linear interpolation, on the subject's grid."""
    from scipy.ndimage import map_coordinates

    data = np.asarray(img.dataobj, np.float32)
    if data.ndim > 3:
        data = data[..., 0]
    ijk, world = pts
    vox = nib.affines.apply_affine(np.linalg.inv(img.affine), world)
    out = np.zeros(shape, np.float32)
    out[tuple(ijk.T)] = map_coordinates(data, vox.T, order=1, mode="constant", cval=0.0)
    return out


def build(maps, trks, mapping, template_img, subject_img, out_dir, stem, tau=0.3, dilate=1, pool=6.0,
          move_streamlines=None, points=None):
    """The atlas in subject space: see the module docstring.  ``mapping``: pyAFQ's (``transform``:
    template -> subject images); ``move_streamlines``: pyAFQ's AFQ.utils.streamlines.move_streamlines."""
    from scipy.ndimage import binary_dilation

    os.makedirs(out_dir, exist_ok=True)
    shape, aff = subject_img.shape[:3], subject_img.affine
    zooms = np.asarray(subject_img.header.get_zooms()[:3], np.float64)
    def trk_of(t):
        side = t[-2:] if t.endswith(("_L", "_R")) else ""
        base = t[: -2] if side else t
        k = DIRECTIONS_FROM.get(base, base) + side
        return k if k in trks else None

    shared = {DIRECTIONS_FROM.get(t, t) for t in maps}           # streamlines a map already stands for
    names = sorted(set(maps) | ((set(trks) - shared) if move_streamlines is not None else set()))
    for t in names:
        if t not in maps:
            log.info("%s: no probability map: membership from the atlas streamlines' density", t)
        elif trks and trk_of(t) is None:
            log.warning("%s: probability map but no streamlines: no directions", t)
    W = np.zeros(tuple(shape) + (len(names),), np.float32)
    rows = []
    moved_cache = {}

    def moved_of(k):
        if k not in moved_cache:
            from dipy.io.stateful_tractogram import Space, StatefulTractogram
            from dipy.io.streamline import load_tractogram, save_tractogram

            sft = load_tractogram(_plain_trk(trks[k][0]), "same", bbox_valid_check=False)
            sft.to_rasmm()
            sft = StatefulTractogram(sft.streamlines, template_img, Space.RASMM)   # placed by world coordinates
            moved = move_to_subject(sft, mapping, subject_img, move_streamlines)
            mdir = op.join(out_dir, MOVED)
            os.makedirs(mdir, exist_ok=True)
            with open(op.join(mdir, "README.txt"), "w") as fh:
                fh.write(MOVED_README)
            save_tractogram(moved, op.join(mdir, f"{k}_desc-yehatlasmoved_tractography.trk"), bbox_valid_check=False)
            moved_cache.clear()                                   # one at a time (the CC is shared by 4)
            moved_cache[k] = track_odf(moved.streamlines, shape, zooms, pool)
        return moved_cache[k]

    for i, t in enumerate(names):
        k = trk_of(t) if move_streamlines is not None else None
        got = moved_of(k) if k else None
        if t in maps:
            path, group = maps[t]
            quiet = logging.getLogger("nibabel")
            level, quiet.level = quiet.level, logging.ERROR
            try:
                with nib.imageglobals.LoggingOutputSuppressor():   # Yeh's headers: a harmless qfac note each
                    img = nib.load(path)
                    if points is not None:              # the shared warp: one interpolation, on Yeh's grid
                        p = sample(img, points, shape)
                    else:
                        p = to_template_grid(img, template_img)
            finally:
                quiet.setLevel(level)
            if points is None:
                p = np.asarray(mapping.transform(p, interpolation="linear"), np.float32)
            src = "probability map"
        elif got is not None:
            group = trks[k][1]
            sup = got[1]
            ref = float(np.percentile(sup[sup > 0], 95)) if (sup > 0).any() else 1.0
            p = sup / max(ref, 1e-30)                 # the streamlines' density, ~1 in the tract's core
            p[p < TRK_FLOOR] = 0                      # the pooling's Gaussian tails are not the tract
            src = "atlas streamlines"
        else:
            continue
        W[..., i] = membership(np.maximum(p, 0), tau)
        rows.append(f"{i}\t{t}\t{group}\t{src}")
        log.info("%-10s %7d voxels > 0, %7d at 1 (%s)", t, int((W[..., i] > 0).sum()), int((W[..., i] >= 1).sum()),
                 src)
        if got is None:
            if k:
                log.warning("%s: no streamline segments in the subject's grid", t)
            continue
        odf, sup = got[0].copy(), got[1].copy()
        odf[W[..., i] <= 0] = 0
        sup[W[..., i] <= 0] = 0
        os.makedirs(op.join(out_dir, "directions"), exist_ok=True)
        nib.save(nib.Nifti1Image(odf, aff), op.join(out_dir, "directions", f"{t}_desc-yehdirections_dwimap.nii.gz"))
        nib.save(nib.Nifti1Image(sup.astype(np.float32), aff),
                 op.join(out_dir, "directions", f"{t}_desc-yehsupport_map.nii.gz"))
    union = (W > 0).any(-1)
    if dilate:
        union = binary_dilation(union, iterations=int(dilate))
    nib.save(nib.Nifti1Image(W, aff), op.join(out_dir, f"{stem}_desc-yehmembership_probseg.nii.gz"))
    nib.save(nib.Nifti1Image(union.astype(np.uint8), aff), op.join(out_dir, f"{stem}_desc-yehunion_mask.nii.gz"))
    with open(op.join(out_dir, "tracts.tsv"), "w") as f:
        f.write("index\ttract\tgroup\tmembership_from\n" + "\n".join(rows) + "\n")
    log.info("union: %d voxels (%d tracts, dilated %d)", int(union.sum()), len(names), dilate)
    return W, union, names




def atlas_for(afq, maps_dir, trk_dir, subject_img, out_dir, tau=0.3, dilate=1, pool=6.0):
    """The atlas on ``subject_img``'s grid (the fODF's) through ``afq``'s registration: (W (X, Y, Z,
    T), union, names).  Cached in out_dir: built once per subject."""
    stem = op.basename(afq.kwargs["base_fname"])
    fm = op.join(out_dir, f"{stem}_desc-yehmembership_probseg.nii.gz")
    fu = op.join(out_dir, f"{stem}_desc-yehunion_mask.nii.gz")
    ft = op.join(out_dir, "tracts.tsv")
    fj = op.join(out_dir, "atlas.json")
    if not maps_dir:
        maps_dir, trk_dir = fetch()
    key = dict(version=ATLAS_VERSION, maps=op.abspath(maps_dir), trk=op.abspath(trk_dir) if trk_dir else None,
               tau=float(tau), dilate=int(dilate), pool=float(pool))
    cached = json.load(open(fj)) if op.exists(fj) else None
    if cached != key and op.isdir(out_dir):
        log.info("yeh atlas: %s, rebuilding", "made with other settings" if cached else "from an older version")
    if cached == key and all(op.exists(f) for f in (fm, fu, ft)):
        names = [r.split("\t")[1] for r in open(ft).read().splitlines()[1:] if r]
        log.info("yeh atlas: %d tracts from %s", len(names), out_dir)
        return np.asarray(nib.load(fm).dataobj, np.float32), np.asarray(nib.load(fu).dataobj) > 0, names
    from AFQ.utils.streamlines import move_streamlines

    maps = stems(maps_dir, (".nii.gz", ".nii"))
    if not maps:
        raise FileNotFoundError(f"--yeh-atlas: no NIfTI probability maps under {maps_dir}")
    trks = stems(trk_dir, (".trk.gz", ".trk")) if trk_dir else {}
    mapping = afq.export("mapping")
    template = afq.export("reg_template")
    template = template if isinstance(template, nib.spatialimages.SpatialImage) else nib.load(template)
    b0 = nib.load(afq.export("b0"))
    if tuple(b0.shape[:3]) != tuple(subject_img.shape[:3]) or not np.allclose(b0.affine, subject_img.affine,
                                                                              atol=1e-3):
        raise ValueError("--yeh-atlas: pyAFQ's b0 and the fODF are on different grids")
    if op.isdir(op.join(out_dir, "directions")):                 # nothing stale from an older atlas
        import shutil

        shutil.rmtree(op.join(out_dir, "directions"))
    from scipy.ndimage import binary_dilation

    region = binary_dilation(np.any(np.asarray(subject_img.dataobj) != 0, axis=-1), iterations=3)
    pts = warped_points(mapping, subject_img, region, template_img=template)
    got = build(maps, trks, mapping, template, subject_img, out_dir, stem, tau=tau, dilate=dilate, pool=pool,
                move_streamlines=move_streamlines if trks else None, points=pts)
    with open(fj, "w") as fh:
        json.dump(key, fh, indent=1)
    return got


def union_spec(transient, union):
    """The shared bundle: walkers in the union's white matter (the rest of the white matter an
    exclusion), both ends anywhere valid."""
    return dict(name=UNION, include=[], exclude=np.asarray(transient, bool) & ~union, start=None, end=None)


def _directions(atlas_dir, t, sel):
    """Tract t's direction SH (n, ncoef) and support (n,) at voxels ``sel`` (index tuple), or None."""
    fd = op.join(atlas_dir, "directions", f"{t}_desc-yehdirections_dwimap.nii.gz")
    fs = op.join(atlas_dir, "directions", f"{t}_desc-yehsupport_map.nii.gz")
    if not (op.exists(fd) and op.exists(fs)):
        return None
    D = np.asarray(nib.load(fd).dataobj, np.float32)[sel]
    S = np.asarray(nib.load(fs).dataobj, np.float32)[sel]
    return D, S


def _trust(S, ref, kappa):
    """How far a tract's direction is trusted where its atlas streamlines give support S: 0 with
    none, 1 from kappa x its typical dense support (ref) up, a smoothstep between."""
    c = np.clip(S / max(kappa * ref, 1e-30), 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def split(res, W, names, atlas_dir=None, alpha=1.0, kappa=0.1, chunk=4000):
    """The union bundle split among the tracts, direction-aware: in each voxel with a visitation ODF,
    each direction's walkers are shared by w_t^alpha x D~_t(direction) / sum over tracts, where
    D~_t = c D_t + (1 - c): D_t the tract's atlas direction (mean 1 over the sphere, from
    the atlas streamlines), c its trust (``_trust``: none where the streamlines are sparse, so the
    share is membership alone there).  Elsewhere (no ODF, or no directions), w_t^alpha / sum.
    Every direction's walkers are shared out whole, so each voxel's total is kept.
    Returns (density (X, Y, Z, T), endpoints, seed_prob, visit ODFs {t: (ijk, coef)}, confidence)."""
    from dipy.data import get_sphere
    from scipy.ndimage import distance_transform_edt

    shape, T = res.density.shape, len(names)
    on = (res.density > 0) | (res.endpoints > 0) | (res.seed_prob > 0)
    has = W.max(-1) > 0
    vox = np.argwhere(on)
    src = vox
    if (on & ~has).any() and has.any():            # the union's dilation: the nearest voxel with a tract
        idx = distance_transform_edt(~has, return_distances=False, return_indices=True)
        src = np.stack([idx[a][on] for a in range(3)], -1)
    Wa = np.power(np.clip(W[tuple(src.T)], 0, None), alpha, dtype=np.float32)        # (n, T)
    tot = Wa.sum(-1, keepdims=True)
    vshare = np.where(tot > 0, Wa / np.where(tot > 0, tot, 1.0), 0.0).astype(np.float32)   # by membership
    dshare = vshare.copy()                                                         # path length, by direction
    odfs = {}
    have_dirs = atlas_dir is not None and op.isdir(op.join(atlas_dir, "directions"))
    if res.odf_coef is not None and len(res.odf_coef) and have_dirs:
        sph = get_sphere(name="symmetric362")
        B = sh_matrix(sph.vertices).astype(np.float32)                # (M, ncoef)
        Binv = np.linalg.pinv(B).astype(np.float32)                   # sf -> sh
        pos = {tuple(v): k for k, v in enumerate(vox)}
        rows = np.array([pos.get(tuple(v), -1) for v in res.odf_ijk])
        ok = rows >= 0
        oi, rows = res.odf_ijk[ok], rows[ok]
        visit = np.clip(res.odf_coef[ok].astype(np.float32) @ B.T, 0, None)            # (n, M) path length / sr
        osel = tuple(oi.T)
        dirs = {}
        for k, t in enumerate(names):                                  # each tract's trusted direction there
            got = _directions(atlas_dir, t, osel)
            if got is None:
                continue
            D, S = got
            live = Wa[rows, k] > 0
            if not live.any():
                continue
            ref = float(np.percentile(S[live & (S > 0)], 95)) if (live & (S > 0)).any() else 0.0
            dirs[k] = (D, _trust(S, ref, kappa))
        num_t = {}
        for a0 in range(0, len(rows), chunk):
            r = rows[a0:a0 + chunk]
            den = np.zeros((len(r), B.shape[0]), np.float32)
            parts = []
            for k in range(T):
                w = Wa[r, k]
                if not (w > 0).any():
                    continue
                if k in dirs:
                    D, c = dirs[k][0][a0:a0 + chunk], dirs[k][1][a0:a0 + chunk]
                    f = np.clip(D @ B.T, 0, None)
                    f /= np.maximum(f.mean(-1, keepdims=True), 1e-30)          # mean 1 over the sphere
                    f = c[:, None] * f + (1.0 - c[:, None])
                else:
                    f = np.ones((len(r), B.shape[0]), np.float32)
                n = w[:, None] * f
                den += n
                parts.append((k, n))
            wsum = np.maximum(sum(Wa[r, k] for k, _ in parts), 1e-30) if parts else None
            for k, n in parts:
                # a direction no tract's (trusted) direction covers: shared by membership, so nothing is lost
                sh = np.where(den > 0, n / np.where(den > 0, den, 1.0), (Wa[r, k] / wsum)[:, None])
                v = visit[a0:a0 + chunk]
                vt = v * sh
                tot_v = v.sum(-1)
                dshare[r, k] = np.where(tot_v > 0, vt.sum(-1) / np.where(tot_v > 0, tot_v, 1.0), dshare[r, k])
                num_t.setdefault(k, []).append((a0, vt @ Binv.T))
        for k, lst in num_t.items():
            coef = np.zeros((len(rows), Binv.shape[0]), np.float32)
            for a0, c in lst:
                coef[a0:a0 + len(c)] = c
            keep = np.abs(coef).sum(-1) > 0
            odfs[names[k]] = (oi[keep], coef[keep])
        for k in range(T):                     # tracts with no directions: their visit ODF by membership
            if names[k] not in odfs and (Wa[rows, k] > 0).any():
                keep = Wa[rows, k] > 0
                odfs[names[k]] = (oi[keep], res.odf_coef[ok][keep] * vshare[rows[keep], k][:, None])
    elif res.odf_coef is not None and len(res.odf_coef):
        pos = {tuple(v): k for k, v in enumerate(vox)}
        rows = np.array([pos.get(tuple(v), -1) for v in res.odf_ijk])
        ok = rows >= 0
        for k, t in enumerate(names):
            keep = ok.copy()
            keep[ok] = vshare[rows[ok], k] > 0
            if keep.any():
                odfs[t] = (res.odf_ijk[keep], res.odf_coef[keep] * vshare[rows[keep], k][:, None])
    sel = tuple(vox.T)
    dens = np.zeros(shape + (T,), np.float32)
    ends = np.zeros_like(dens)
    seed = np.zeros_like(dens)
    dens[sel] = res.density[sel][:, None] * dshare
    ends[sel] = res.endpoints[sel][:, None] * vshare
    seed[sel] = res.seed_prob[sel][:, None] * vshare
    conf = np.zeros(shape, np.float32)
    conf[sel] = np.where(res.density[sel] > 0, dshare.max(-1), 0)
    return dens, ends, seed, odfs, conf


def write_split(res, W, names, stem, affine, cfg, rows, atlas_dir=None, alpha=1.0, kappa=0.1):
    """Each tract as an ordinary Galerkin bundle (galerkin._write: its density, endpoints, seed
    probability, visitation ODF, summary, a row of the bundles table), so the montage, viewers,
    cores and profiles read them as any bundle; plus the confidence map and the tracts' table."""
    from .galerkin import TransportResult, _write

    dens, ends, seed, odfs, conf = split(res, W, names, atlas_dir, alpha, kappa)
    nib.save(nib.Nifti1Image(conf, affine), f"{stem}_desc-yehconfidence_map.nii.gz")
    exp = float(res.info.get("expected_bundle_streamlines", 0.0))
    etot = max(float(res.endpoints.sum()), 1e-300)
    written = []
    with open(f"{stem}_desc-yehtracts.tsv", "w") as f:
        f.write("tract\texpected_streamlines\tshare_of_path_length\tmean_confidence\n")
        for k, t in enumerate(names):
            d = dens[..., k]
            if not d.any():
                continue
            fe = float(ends[..., k].sum()) / etot                      # two ends per streamline
            mc = float((conf * d).sum() / max(d.sum(), 1e-300))
            f.write(f"{t}\t{fe * exp:.5g}\t{d.sum() / max(res.density.sum(), 1e-300):.5g}\t{mc:.3f}\n")
            oi, oc = odfs.get(t, (np.zeros((0, 3), int), np.zeros((0, 45), np.float32)))
            info = dict(res.info, expected_bundle_streamlines=fe * exp, yeh_split=dict(
                union=UNION, alpha=alpha, direction_trust=kappa, mean_confidence=round(mc, 4)))
            _write(TransportResult(t, d, ends[..., k], seed[..., k], oi, oc, info), stem, affine, cfg, rows)
            written.append(t)
    log.info("yeh atlas: the union bundle split among %d tracts (alpha %g, %s); mean confidence %.2f",
             len(written), alpha, "by direction" if atlas_dir and op.isdir(op.join(atlas_dir, "directions"))
             else "by membership", float((conf * res.density).sum() / max(res.density.sum(), 1e-300)))
    return written


# ------------------------------------------------------------------ the chain solver (mpat.run)
def _nearest_rows(W, ijk):
    """Membership rows (n, T) at voxels ``ijk``; a voxel with none (the union's dilation, grey matter
    beside it) takes the nearest voxel's that has some."""
    from scipy.ndimage import distance_transform_edt

    has = W.max(-1) > 0
    rows = W[tuple(ijk.T)]
    none = rows.max(-1) <= 0
    if none.any() and has.any():
        idx = distance_transform_edt(~has, return_distances=False, return_indices=True)
        src = np.stack([idx[a][tuple(ijk[none].T)] for a in range(3)], -1)
        rows[none] = W[tuple(src.T)]
    return rows


def split_chain(res, chain, sh_rows, W, names, atlas_dir=None, alpha=1.0, kappa=0.1, chunk=4000):
    """The chain's union bundle (mpat.solve.BundleResult) split among the tracts, as ``split``:
    each voxel's visits, spread over the sphere's directions as the chain assumes
    (geometry.vertex_visits), go to the tracts by w_t^alpha x D~_t(direction), then back to the 26
    direction classes; endpoints and seeds by their voxel's membership; edge flux class by class
    in the density's proportions.  Returns {tract: BundleResult} (tracts with any density)."""
    from .geometry import vertex_visits
    from .solve import BundleResult

    geo = chain.geo
    T = len(names)
    t_ijk = np.stack(np.unravel_index(chain.t_lin, chain.pshape), 1) - 1
    a_ijk = np.stack(np.unravel_index(chain.a_lin, chain.pshape), 1) - 1
    Wt = np.power(np.clip(_nearest_rows(W, t_ijk), 0, None), alpha, dtype=np.float32)          # (Nt, T)
    Bv = sh_matrix(np.asarray(geo.vertices, np.float64)).astype(np.float32)                    # (V, ncoef)
    V = Bv.shape[0]
    dirs = {}                                       # tract: (rows into the transients, SH (n, ncoef), trust (n,))
    have_dirs = atlas_dir is not None and op.isdir(op.join(atlas_dir, "directions"))
    if have_dirs:
        for k, t in enumerate(names):
            rows = np.flatnonzero(Wt[:, k] > 0)
            if not len(rows):
                continue
            got = _directions(atlas_dir, t, tuple(t_ijk[rows].T))
            if got is None:
                continue
            D, S = got
            ref = float(np.percentile(S[S > 0], 95)) if (S > 0).any() else 0.0
            dirs[k] = (rows, D, _trust(S, ref, kappa))
    pos = {k: np.full(len(t_ijk), -1, np.int64) for k in dirs}
    for k, (rows, _, _) in dirs.items():
        pos[k][rows] = np.arange(len(rows))
    dcls = np.asarray(res.density_class, np.float32)                  # (Nt, 26)
    out_cls = {k: np.zeros((len(t_ijk), dcls.shape[1]), np.float32) for k in range(T) if (Wt[:, k] > 0).any()}
    live = np.flatnonzero(dcls.sum(1) > 0)
    onehot = _class_onehot(geo, dcls.shape[1])
    for a0 in range(0, len(live), chunk):
        r = live[a0:a0 + chunk]
        visits = vertex_visits(dcls[r], sh_rows[r], geo).astype(np.float32)       # (n, V)
        den = np.zeros((len(r), V), np.float32)
        parts = []
        for k in out_cls:
            w = Wt[r, k]
            if not (w > 0).any():
                continue
            f = np.ones((len(r), V), np.float32)
            if k in dirs:
                rows, D, c = dirs[k]
                j = pos[k][r]
                ok = j >= 0
                if ok.any():
                    g = np.clip(D[j[ok]] @ Bv.T, 0, None)
                    g /= np.maximum(g.mean(-1, keepdims=True), 1e-30)       # mean 1 over the sphere
                    cc = c[j[ok]][:, None]
                    f[ok] = cc * g + (1.0 - cc)
            n = w[:, None] * f
            den += n
            parts.append((k, n))
        wsum = np.maximum(sum(Wt[r, k] for k, _ in parts), 1e-30) if parts else None
        for k, n in parts:
            sh = np.where(den > 0, n / np.where(den > 0, den, 1.0), (Wt[r, k] / wsum)[:, None])
            vt = visits * sh                                                  # (n, V): this tract's visits
            out_cls[k][r] = vt @ onehot                                       # back to the 26 classes
    # endpoints and seeds: their voxel's membership (absorbing voxels: nearest tract voxel's)
    Wa_a = np.power(np.clip(_nearest_rows(W, a_ijk), 0, None), alpha, dtype=np.float32)
    Wa_a /= np.maximum(Wa_a.sum(-1, keepdims=True), 1e-30)
    s_ijk = np.asarray(res.seed_vox, np.int64)
    dens = dcls.sum(1)
    s_t = chain.tindex[np.ravel_multi_index(tuple((s_ijk + 1).T), chain.pshape)]
    etot = max(float(np.sum(res.endpoints_a)), 1e-300)
    exp = float(res.info.get("expected_bundle_streamlines", 0.0))
    out = {}
    for k, cls in out_cls.items():
        d = cls.sum(1)
        if not (d > 0).any():
            continue
        ends = np.asarray(res.endpoints_a, np.float32) * Wa_a[:, k]
        share_v = np.where(dens > 0, d / np.where(dens > 0, dens, 1.0), 0.0)
        sp = np.asarray(res.seed_prob, np.float32) * np.where(s_t >= 0, share_v[np.maximum(s_t, 0)], 0.0)
        flux = None
        if getattr(res, "flux26", None) is not None:
            ratio = np.where(dcls > 0, cls / np.where(dcls > 0, dcls, 1.0), share_v[:, None])
            flux = (res.flux26 * ratio).astype(np.float32)
        fe = float(ends.sum()) / etot
        info = dict(res.info, expected_bundle_streamlines=fe * exp, yeh_split=dict(
            union=UNION, alpha=alpha, direction_trust=kappa, by_direction=k in dirs))
        out[names[k]] = BundleResult(names[k], res.seed_vox, sp, d, ends, info, cls, flux26=flux)
    log.info("yeh atlas: the union bundle split among %d tracts (alpha %g, %s)", len(out), alpha,
             "by direction" if dirs else "by membership")
    return out


def _class_onehot(geo, nb):
    m = np.zeros((geo.n_dirs, nb), np.float32)
    m[np.arange(geo.n_dirs), geo.vbin] = 1.0
    return m
