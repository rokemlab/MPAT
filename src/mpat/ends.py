"""Registration-free bundle ends (``--ends-only``): WMQL-style, from the subject's SynthSeg labels
(with its Desikan-Killiany cortical parcels).

* the midline: a plane fitted to where left and right labels meet (no ACPC alignment needed);
* the anterior-posterior axis: from the occipital cortex's centroid to the frontal cortex's,
  orthogonal to the midline's normal (WMQL's anterior_of / posterior_of: beyond a label's
  frontmost / backmost extent along it);
* white matter labelled by its nearest cortical parcel within WM_REACH_MM (as FreeSurfer's
  wmparc, ``mri_aparc2aseg --labelwm``), so that "not in the occipital lobe" also means the white
  matter under it, as in WMQL;
* what lies between two structures (``between``): the extreme / external capsule as what lies
  between the putamen and the insular cortex.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger("mpat")

WM_REACH_MM = 5.0     # white matter takes its nearest cortical parcel's label within this distance
BETWEEN_COS = -0.5    # between two structures: their nearest voxels lie more than 120 degrees apart, seen from it
BETWEEN_MM = 15.0     # ... and the two distances add up to at most this (the extreme / external capsule's width
                      # between putamen and insula is about 5-10 mm)
PLANE_ROUNDS = 3      # midline fit: refits, each without the contacts farther than PLANE_CUT x their spread
PLANE_CUT = 3.0
PLANE_MIN_MM = 2.0    # ... but never cutting closer than this
FRONTAL = ("SUPERIORFRONTAL", "ROSTRALMIDDLEFRONTAL", "CAUDALMIDDLEFRONTAL", "PARSOPERCULARIS", "PARSTRIANGULARIS",
           "PARSORBITALIS", "LATERALORBITOFRONTAL", "MEDIALORBITOFRONTAL", "FRONTALPOLE", "PRECENTRAL", "PARACENTRAL")
OCCIPITAL = ("LINGUAL", "PERICALCARINE", "CUNEUS", "LATERALOCCIPITAL")


def _members():
    from AFQ.nn.synthseg import SynthSegLabels

    return {n: int(v) for n, v in SynthSegLabels.__members__.items()}


def _values(prefixes):
    return [v for n, v in _members().items() if n.startswith(prefixes)]


def _linear(shape, affine, v, c=0.0):
    """(world(voxel) - c) . v on the grid, without holding the world coordinates."""
    A = np.asarray(affine, np.float64)
    w = A[:3, :3].T @ v
    b = float((A[:3, 3] - c) @ v)
    i, j, k = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return (i * w[0] + j * w[1] + k * w[2] + b).astype(np.float32)


def _world(mask, affine):
    import nibabel as nib

    return nib.affines.apply_affine(affine, np.argwhere(mask))


def midsagittal_plane(seg, affine):
    """(point, unit normal pointing to the right hemisphere, rms mm, contacts): a plane fitted (SVD)
    to the voxels where a left label (LEFT_*, CTX_LH_*) and a right one (RIGHT_*, CTX_RH_*) touch,
    refitted without outlying contacts."""
    from scipy import ndimage

    seg = np.asarray(seg)
    left, right = np.isin(seg, _values(("LEFT_", "CTX_LH_"))), np.isin(seg, _values(("RIGHT_", "CTX_RH_")))
    face = ndimage.generate_binary_structure(3, 1)
    touch = (left & ndimage.binary_dilation(right, face)) | (right & ndimage.binary_dilation(left, face))
    P = _world(touch, affine)
    if len(P) < 100:
        raise ValueError(f"midline: only {len(P)} voxels where left and right SynthSeg labels touch")
    keep = np.ones(len(P), bool)
    for _ in range(PLANE_ROUNDS):
        c = P[keep].mean(0)
        n = np.linalg.svd(P[keep] - c, full_matrices=False)[2][2]
        d = (P - c) @ n
        keep = np.abs(d) <= max(PLANE_CUT * d[keep].std(), PLANE_MIN_MM)
    if (_world(right, affine).mean(0) - _world(left, affine).mean(0)) @ n < 0:
        n = -n
    return c, n, float(np.sqrt(np.mean(d[keep] ** 2))), int(keep.sum())


class SynthSegFrame:
    """The subject's midline, anterior-posterior axis and white-matter parcels from SynthSeg labels
    ``seg`` (with cortical parcels) on a grid with ``affine``; each made on first need."""

    def __init__(self, seg, affine):
        self.seg = np.asarray(seg)
        self.affine = np.asarray(affine, np.float64)
        self.zooms = np.sqrt((self.affine[:3, :3] ** 2).sum(0))
        self._side = self._ap = self._wm = None
        self._between = {}

    def _plane(self):
        c, n, rms, k = midsagittal_plane(self.seg, self.affine)
        tilt = float(np.degrees(np.arccos(min(1.0, abs(n[0])))))
        log.info("midline from SynthSeg: plane through %s mm, normal %s (%.1f deg from world x), rms %.2f mm "
                 "over %d contacts", np.round(c, 1), np.round(n, 3), tilt, rms, k)
        self.normal = n
        self._side = _linear(self.seg.shape, self.affine, n, c)

    def other_hemisphere(self, left):
        """The other side of the midline plane from the ``left`` (or right) hemisphere."""
        if self._side is None:
            self._plane()
        return self._side > 0 if left else self._side < 0

    def lateral_of(self, names):
        """Farther from the midline plane than the labels' farthest voxel (WMQL's lateral_of)."""
        if self._side is None:
            self._plane()
        a = np.abs(self._side)
        return a > a[self._label(names)].max()

    def between(self, a, b):
        """What lies between labels ``a`` and labels ``b`` (and is neither): their nearest voxels on
        opposite sides of it (more than 120 degrees apart, BETWEEN_COS) and its distances to the two
        adding up to at most BETWEEN_MM.  Between the putamen and the insular cortex: the external
        capsule, claustrum and extreme capsule, no higher or lower than the putamen reaches."""
        from scipy.ndimage import distance_transform_edt

        key = (tuple(a), tuple(b))
        if key not in self._between:
            ma, mb = self._label(a), self._label(b)
            ijk = np.indices(self.seg.shape, np.float32)
            ds, vs = [], []
            for m in (ma, mb):
                d, idx = distance_transform_edt(~m, sampling=self.zooms, return_indices=True)
                ds.append(d)
                vs.append((idx - ijk) * self.zooms[:, None, None, None].astype(np.float32))
            dot = (vs[0] * vs[1]).sum(0)
            cos = np.divide(dot, ds[0] * ds[1], out=np.ones_like(dot), where=(ds[0] * ds[1]) > 0)
            out = (cos < BETWEEN_COS) & (ds[0] + ds[1] <= BETWEEN_MM) & ~ma & ~mb
            log.info("between %s and %s: %d voxels", ", ".join(a), ", ".join(b), int(out.sum()))
            self._between[key] = out
        return self._between[key]

    def medial_of(self, names):
        """Nearer the midline plane than the labels' farthest voxel (their lateral edge: stricter
        than WMQL's medial_of, which takes their medial edge)."""
        if self._side is None:
            self._plane()
        a = np.abs(self._side)
        return a < a[self._label(names)].max()

    def coronal_plane(self, names):
        """A coronal sheet (normal to the anterior axis, half a voxel thick) through the labels'
        centroid."""
        ap = self.ap
        return np.abs(ap - ap[self._label(names)].mean()) <= 0.5 * float(self.zooms.min())

    @property
    def ap(self):
        """Each voxel's anterior coordinate (mm) along the occipital-to-frontal axis."""
        if self._ap is None:
            if self._side is None:
                self._plane()
            n = self.normal
            m = lambda parcels: np.isin(self.seg, [_members()[f"CTX_{h}_{p}"]   # noqa: E731
                                                   for h in ("LH", "RH") for p in parcels])
            a = _world(m(FRONTAL), self.affine).mean(0) - _world(m(OCCIPITAL), self.affine).mean(0)
            a = a - (a @ n) * n
            a = a / np.linalg.norm(a)
            log.info("anterior from SynthSeg (occipital to frontal centroids): %s (%.1f deg from world y)",
                     np.round(a, 3), float(np.degrees(np.arccos(np.clip(a[1], -1.0, 1.0)))))
            self._ap = _linear(self.seg.shape, self.affine, a)
        return self._ap

    def _label(self, names):
        from .bundles import synthseg_values

        m = np.isin(self.seg, synthseg_values(names))
        if not m.any():
            raise ValueError(f"SynthSeg labels {list(names)} are empty on this grid")
        return m

    def anterior_of(self, names):
        """In front of the labels' frontmost voxel (WMQL's anterior_of)."""
        return self.ap > self.ap[self._label(names)].max()

    def posterior_of(self, names):
        """Behind the labels' backmost voxel (WMQL's posterior_of)."""
        return self.ap < self.ap[self._label(names)].min()

    @property
    def wm(self):
        """Cerebral white matter within WM_REACH_MM of a cortical parcel, labelled with the parcel's
        value (on its own hemisphere: medial white matter never takes the other side's label); 0
        elsewhere."""
        if self._wm is None:
            from scipy.ndimage import distance_transform_edt

            mem = _members()
            out = np.zeros(self.seg.shape, self.seg.dtype)
            for ctx, wm in (("CTX_LH_", "LEFT_CEREBRAL_WHITE_MATTER"), ("CTX_RH_", "RIGHT_CEREBRAL_WHITE_MATTER")):
                d, idx = distance_transform_edt(~np.isin(self.seg, _values((ctx,))), sampling=self.zooms,
                                                return_indices=True)
                sel = (self.seg == mem[wm]) & (d <= WM_REACH_MM)
                out[sel] = self.seg[tuple(i[sel] for i in idx)]
            log.info("white matter within %.0f mm of the cortex labelled by its parcels: %d voxels", WM_REACH_MM,
                     int((out > 0).sum()))
            self._wm = out
        return self._wm

    def region(self, names):
        """The labels and, for cortical parcels, the white matter under them (wm)."""
        from .bundles import synthseg_values

        v = synthseg_values(names)
        return np.isin(self.seg, v) | np.isin(self.wm, v)
