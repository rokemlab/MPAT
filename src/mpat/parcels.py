"""SynthSeg's Desikan-Killiany parcels, the larger ones cut in thirds: regions for bundle ends.

A rule fixed once from the DK atlas itself (an aparc+aseg), not fitted to any subject or bundle:

* SPLIT -- the parcels at least 29 mm long in the atlas (their 5-95% extent along their long
  axis), in both hemispheres; the shorter ones stay whole.  29 mm sits in the gap between the
  shortest split parcel (pericalcarine, 30.2 mm) and the longest whole one (rostral anterior
  cingulate, 27.4 mm), so a thirds' length stays above ~10 mm, about twice an end's uncertainty
  (its snap to the cortex, the DWI voxel, T1 <-> DWI misregistration).  On one subject's pyAFQ
  bundles, thirds of these parcels separated as well as thirds of all 68 at three quarters of the
  regions (ends_by_parcel / uniform_rule).
* AXES -- each split parcel's long axis in the atlas (its voxels' first principal axis, the two
  hemispheres' averaged as mirror images, in world RAS), given for the left hemisphere; the right's
  is its mirror image (x negated).  Oriented so that its largest component is positive, which
  names the thirds: along y posterior / middle / anterior, along z inferior / middle / superior,
  along x lateral / middle / medial (left: +x is medial).

In a subject (region_codes), a split parcel's voxels are projected on the axis; its lowest and
highest 5% are the anchors, and each voxel's position is d_low / (d_low + d_high), d the geodesic
distance through the parcel's voxels (26-neighbour Dijkstra, on its largest connected piece;
voxels off it take their nearest voxel's).  Thirds: positions [0, 1/3), [1/3, 2/3), [2/3, 1].  The
axis is the atlas', so images must be roughly RAS-aligned (QSIPrep's ACPC space, MNI): the axis is
the same for every subject and the thirds' names mean the same anatomy.

Labels are pyAFQ's SynthSeg numbering (AFQ.nn.synthseg; cortical parcels 34-67 left, 68-101
right).  Region codes: 4 x the SynthSeg label, plus 1-3 for a split parcel's thirds (low to high
along its axis); code // 4 is the SynthSeg label.
"""
from __future__ import annotations

import numpy as np

# SynthSeg's cortical parcels in label order (34 + i left, 68 + i right)
DK = ("bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "cuneus", "entorhinal", "fusiform",
      "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal",
      "lingual", "medialorbitofrontal", "middletemporal", "parahippocampal", "paracentral", "parsopercularis",
      "parsorbitalis", "parstriangularis", "pericalcarine", "postcentral", "posteriorcingulate", "precentral",
      "precuneus", "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal", "superiorparietal",
      "superiortemporal", "supramarginal", "frontalpole", "temporalpole", "transversetemporal", "insula")
LH0, RH0 = 34, 68
MIN_LENGTH_MM = 29.0

# the split parcels' long axes (left hemisphere, world RAS) and atlas lengths (mm)
AXES = {
    "superiorfrontal": ((0.04, 0.77, -0.63), 88.4),
    "precentral": ((0.52, -0.36, 0.78), 81.9),
    "postcentral": ((0.52, -0.36, 0.78), 80.1),
    "middletemporal": ((0.09, 0.87, -0.49), 77.6),
    "fusiform": ((0.00, 0.93, -0.36), 77.1),
    "superiortemporal": ((0.21, 0.79, -0.58), 69.4),
    "inferiortemporal": ((0.15, 0.87, -0.47), 69.1),
    "rostralmiddlefrontal": ((-0.24, -0.54, 0.81), 58.2),
    "superiorparietal": ((-0.14, 0.72, 0.67), 57.9),
    "precuneus": ((0.11, 0.28, 0.95), 53.5),
    "insula": ((0.05, 0.88, -0.47), 46.0),
    "lingual": ((-0.35, 0.94, 0.05), 45.6),
    "lateraloccipital": ((0.75, -0.61, 0.26), 44.5),
    "medialorbitofrontal": ((-0.01, 0.96, 0.27), 42.7),
    "lateralorbitofrontal": ((0.40, 0.91, -0.08), 40.5),
    "posteriorcingulate": ((0.08, 1.00, -0.04), 38.5),
    "inferiorparietal": ((-0.08, 0.51, 0.86), 36.9),
    "isthmuscingulate": ((0.25, 0.29, 0.92), 36.7),
    "supramarginal": ((-0.12, -0.56, 0.82), 33.9),
    "paracentral": ((0.32, 0.19, 0.93), 32.5),
    "parahippocampal": ((-0.16, 0.73, -0.67), 31.7),
    "caudalanteriorcingulate": ((0.00, 0.82, -0.57), 30.8),
    "cuneus": ((-0.31, 0.95, 0.07), 30.3),
    "pericalcarine": ((-0.13, 0.95, 0.28), 30.2),
}
SPLIT = tuple(AXES)
WORDS = {0: ("lateral", "middle", "medial"), 1: ("posterior", "middle", "anterior"), 2: ("inferior", "middle", "superior")}
ANCHOR_PCT = 5.0


def parcel_label(name, hemi):
    """SynthSeg's label of DK parcel ``name`` in ``hemi`` ("lh" / "rh")."""
    return (LH0 if hemi == "lh" else RH0) + DK.index(name)


def parcel_of(label):
    """(hemi, name) of a SynthSeg cortical label, or None."""
    if LH0 <= label < LH0 + len(DK):
        return "lh", DK[label - LH0]
    if RH0 <= label < RH0 + len(DK):
        return "rh", DK[label - RH0]
    return None


def axis(name, hemi):
    """Parcel ``name``'s axis in ``hemi`` (unit, world RAS), or None if it is not split."""
    if name not in AXES:
        return None
    u = np.asarray(AXES[name][0], np.float64)
    u = u / np.linalg.norm(u)
    return u * np.array([-1.0, 1.0, 1.0]) if hemi == "rh" else u


def third_words(name):
    """The names of ``name``'s thirds, low to high along its axis."""
    u = np.asarray(AXES[name][0])
    return WORDS[int(np.argmax(np.abs(u)))]


def _other_names():
    try:
        from AFQ.nn.synthseg import SynthSegLabels

        out = {}
        for m in SynthSegLabels:
            n = m.name.lower()
            for a, b in (("left_", "L."), ("right_", "R.")):
                if n.startswith(a):
                    n = b + n[len(a):]
            out[int(m.value)] = n
        return out
    except Exception:  # noqa: BLE001  (pyAFQ absent: numbers)
        return {}


def region_name(code):
    """``code``'s name: "lh.precentral.inferior", "rh.bankssts", "L.thalamus", ..."""
    label, third = divmod(int(code), 4)
    p = parcel_of(label)
    if p is None:
        return _other_names().get(label, str(label))
    hemi, name = p
    return f"{hemi}.{name}" if third == 0 else f"{hemi}.{name}.{third_words(name)[third - 1]}"


def region_code(name):
    """The code of a region name (region_name's inverse)."""
    parts = name.split(".")
    if parts[0] in ("lh", "rh") and len(parts) in (2, 3):
        label = parcel_label(parts[1], parts[0])
        if len(parts) == 2:
            return 4 * label
        return 4 * label + 1 + third_words(parts[1]).index(parts[2])
    inv = {v: k for k, v in _other_names().items()}
    return 4 * (inv[name] if name in inv else int(name))


def all_region_names(hemi=None):
    """Every cortical region's name (thirds of the split parcels, the others whole)."""
    out = []
    for h in (("lh", "rh") if hemi is None else (hemi,)):
        for name in DK:
            out += ([f"{h}.{name}.{w}" for w in third_words(name)] if name in AXES else [f"{h}.{name}"])
    return out


def _voxel_graph(ijk, zooms):
    from scipy import sparse

    n = len(ijk)
    lo = ijk.min(0)
    grid = -np.ones(ijk.max(0) - lo + 3, np.int64)
    q0 = ijk - lo + 1
    grid[tuple(q0.T)] = np.arange(n)
    rows, cols, w = [], [], []
    for o in [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) > (0, 0, 0)]:
        j = grid[tuple((q0 + o).T)]
        m = j >= 0
        rows.append(np.flatnonzero(m))
        cols.append(j[m])
        w.append(np.full(int(m.sum()), float(np.linalg.norm(np.multiply(o, zooms)))))
    r, c, w = np.concatenate(rows), np.concatenate(cols), np.concatenate(w)
    return sparse.coo_matrix((w, (r, c)), shape=(n, n)).tocsr()


def positions(X, ijk, u, zooms):
    """Geodesic positions 0..1 of a parcel's voxels (world X, indices ijk) along axis ``u``
    (the module docstring's rule)."""
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree

    t = (X - X.mean(0)) @ u
    lo_t, hi_t = np.percentile(t, ANCHOR_PCT), np.percentile(t, 100 - ANCHOR_PCT)
    G = _voxel_graph(ijk, zooms)
    _, comp = connected_components(G, directed=False)
    big = comp == np.argmax(np.bincount(comp))
    lo, hi = (t <= lo_t) & big, (t >= hi_t) & big
    f = np.full(len(X), np.nan)
    if lo.any() and hi.any():
        d_lo = dijkstra(G, directed=False, indices=np.flatnonzero(lo), min_only=True)
        d_hi = dijkstra(G, directed=False, indices=np.flatnonzero(hi), min_only=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = d_lo / (d_lo + d_hi)                # nan: a voxel that is both anchors (tiny parcels)
        f[~big] = np.nan
    else:                                           # degenerate: the straight projection
        f = (t - t.min()) / max(t.max() - t.min(), 1e-9)
    ok = np.isfinite(f)
    if (~ok).any() and ok.any():
        f[~ok] = f[ok][cKDTree(X[ok]).query(X[~ok])[1]]
    return np.clip(np.nan_to_num(f, nan=0.5), 0.0, 1.0)


def region_codes(lab, affine):
    """Region codes (int32, the label grid) of a SynthSeg label image's array ``lab`` (pyAFQ's
    numbering, with cortical parcels) and its ``affine``: the module docstring's rule."""
    lab = np.rint(np.asarray(lab)).astype(np.int32)
    zooms = np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(0))
    codes = (4 * lab).astype(np.int32)
    for hemi in ("lh", "rh"):
        for name in SPLIT:
            v = parcel_label(name, hemi)
            ijk = np.argwhere(lab == v)
            if len(ijk) < 3:
                continue
            X = ijk @ np.asarray(affine)[:3, :3].T + np.asarray(affine)[:3, 3]
            f = positions(X, ijk, axis(name, hemi), zooms)
            codes[tuple(ijk.T)] = 4 * v + 1 + np.minimum((3 * f).astype(np.int32), 2)
    return codes


class Regions:
    """A subject's regions (region_codes) and where points end in them: an end takes the code of
    the nearest cortex voxel within ``near_mm`` (lines stop at the white matter's edge), else the
    code of the voxel it is in (white matter, thalamus, ...; 0 outside the image)."""

    def __init__(self, codes, affine, near_mm=4.0):
        from scipy.ndimage import distance_transform_edt

        self.codes = np.asarray(codes, np.int32)
        self.affine = np.asarray(affine, np.float64)
        self.inv = np.linalg.inv(self.affine)
        self.near_mm = near_mm
        lab = self.codes // 4
        ctx = (lab >= LH0) & (lab < RH0 + len(DK))
        zooms = np.sqrt((self.affine[:3, :3] ** 2).sum(0))
        self.dist, self.nearest = distance_transform_edt(~ctx, sampling=zooms, return_indices=True)

    def of_points(self, P):
        P = np.asarray(P, np.float64)
        q = np.rint(P @ self.inv[:3, :3].T + self.inv[:3, 3]).astype(np.int64)
        inside = np.all((q >= 0) & (q < np.array(self.codes.shape)), 1)
        qc = np.clip(q, 0, np.array(self.codes.shape) - 1)
        n = self.nearest[:, qc[:, 0], qc[:, 1], qc[:, 2]]
        near = self.dist[tuple(qc.T)] <= self.near_mm
        out = np.where(near, self.codes[tuple(n)], self.codes[tuple(qc.T)])
        return np.where(inside, out, 0)

    def mask(self, names):
        """The voxels of regions ``names`` (names or codes)."""
        cs = [c if isinstance(c, (int, np.integer)) else region_code(c) for c in names]
        return np.isin(self.codes, cs)
