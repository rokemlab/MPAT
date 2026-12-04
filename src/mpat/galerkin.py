"""Bundles from fixed-step walkers, solved as a Lagrange-Galerkin scheme (``mpat --galerkin``),
on a GPU with NVIDIA Warp.

    mpat dwi.nii.gz dwi.bval dwi.bvec t1.nii.gz out/ --galerkin --galerkin-points 4 [--angle 30]
    mpat.galerkin.run(afq, bundles=["Left Arcuate"], points=4)

The walkers are probabilistic tracking's: from grey matter into the white matter, each takes
steps of ``step`` mm (0.5 by default, as pyAFQ; or a fraction of the smallest voxel side:
``"0.5vox"``), and after each step draws its new direction from the fODF of the voxel it landed in, within ``angle``
degrees of the old one (directions: a DIPY sphere).  It ends where a step leaves the white
matter: validly into grey matter or the brain's edge; otherwise (CSF, outside, an excluded
voxel, a turn with no fODF within the angle) it is lost.  (run's default, stop "interp": it
stops instead as pyAFQ's GPU tracker, where the WM PVE trilinear at its point is <= 0.4.)  No turning rate, no mean free path:
the model is the tracker's, without its sampling.

The scheme follows every walker at once, deterministically, and keeps where in a voxel they
are.  In each white-matter voxel the walkers heading one direction are a density that is
quadratic in position: 10 coefficients (their number, mean and spread) on the orthonormal
Legendre basis of the voxel.  One step, per direction:

- shift: the density moves by the step, exactly.  The voxel is cut into pieces whose walkers
  visit the same voxels in the same order (by the planes where the landing voxel changes and
  those through the grid's edges along the step); each piece lands in one voxel, where its
  density is projected back onto the quadratics (Galerkin: the 10 moments kept exactly),
  unless one of the voxels it passes is dead -- then its walkers leave the white matter there.
  The geometry is the same in every voxel, so each piece's integrals (a 10 x 10 matrix) are
  computed once per direction, exactly (degree-5 quadrature on its tetrahedra);
- turn: in each voxel, the walkers heading m move to m' in m's cone with probability
  f(m') w(m') / sum over the cone of f w (the voxel's fODF; w the directions' solid angles).
  With ``points`` (run's default, 3): by the fODF where each part of the voxel's walkers is --
  interpolated at points^3 Gauss points of the voxel, as DIPY's trackers interpolate theirs --
  and projected back onto the quadratics; more points resolve finer detail within a voxel.

The scheme is linear, conserves walkers (up to those that leave), and its exact adjoint is its
transpose: the backward solve (the probability that a walker ends in a set of voxels) is the
same steps transposed, with the same pieces.  A bundle's density is then, per step, its
walkers' path length through each voxel times their probability of ending well after it --
summed over all steps once, from the forward walkers summed over the steps.  Densities may
dip a little below zero (a quadratic is not positive everywhere); maps are clipped at zero
and the negative mass is reported.

Walkers launch through each face between a valid end voxel and the white matter, in every
direction of the fODF there that enters, f w |Omega . n| per face, spread evenly over the
white-matter voxel next to the face.  A solve runs until the walkers still in the white matter
are below ``tol`` of those launched (absolute values, state by state).

Bundles follow MPAT's rules (mpat.solve): end kinds, include ROIs by
inclusion-exclusion over avoid sets, exclude ROIs taken out of the white matter.  Per avoid
set and end kind (a round): a forward solve from that kind's launches and a backward solve
toward the kinds it pairs with (as many steps as the forward took, so that both count the same
walkers: the transport identity).

The solves are mpat.channels': many at once on one model, a channel each -- a bundle's rounds,
several bundles' -- sharing every step; one solve is a batch of one.

Speed (identical results): states only where the fODF is non-zero (a walker leaves a turn only
into such a direction), and landings only where a walker can land (from a step upwind, in a
direction of the fODF there); every step a gather (no atomics); pieces with the same visits
merged; empty sources skipped; the shifts' threads direction by direction (their reads
coalesce); the turns a thread block per voxel, its directions gathered once into shared
memory and the cones summed from there; each bundle solved only on the white matter its
exclusions leave it (Bundles: a hemisphere for one-sided bundles); each step replayed as a CUDA
graph; the tallies (ends, densities) once per solve from the walkers summed over its steps.
Memory (identical results): with the turns at points a step goes slab by slab along the
domain's longest axis, in place (SLABS, MPAT_GALERKIN_SLABS; every slab as thick as a step
reaches), so the landings are held for 3 slabs at a time, not all of them: a third less per solve.

Outputs go to <output_dir>/mpat-galerkin (or ``out_dir``) under mpat.run's names, so the
collage, the viewer pages and the cores read them.
"""
from __future__ import annotations

import hashlib
import inspect
import itertools
import json
import logging
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

import nibabel as nib
import numpy as np

from .solve import Clock, _endpoint_kinds

log = logging.getLogger("mpat")
_wp = None


def warp():
    """The ``warp`` module (initialised), or an ImportError saying how to get it."""
    global _wp
    if _wp is None:
        try:
            import warp as wp
        except ImportError as err:
            raise ImportError("mpat.galerkin needs NVIDIA Warp: pip install warp-lang "
                              "(or pip install 'mpat-tractography[gpu]')") from err
        wp.init()
        _wp = wp
    return _wp


def get_device(name=None):
    """A Warp device: ``None``, "cuda" or "gpu" for the first CUDA device, "cuda:1" for the
    second, "cpu" for Warp's CPU device (for testing)."""
    wp = warp()
    name = "cuda" if name in (None, "", "gpu", True) else str(name)
    if name.startswith("cuda") and not wp.is_cuda_available():
        raise RuntimeError(
            "Warp sees no CUDA device (no NVIDIA GPU, or its driver is not loaded: "
            "`python -c 'import warp; warp.init()'` lists the devices Warp finds), or device='cpu' "
            "to try the GPU code on the CPU (slow; for tests).")
    return wp.get_device(name)

VALID_ENDS = (1, 3)     # grey matter, the brain's edge (mpat.chain's absorbing classes)
ODF_FLOOR = 1e-3        # visitation ODFs where the density reaches this x its peak (as mpat.afq)


class Directions:
    """The walkers' directions (a DIPY sphere that holds each direction's reverse), their solid
    angles (spherical Voronoi), the turning cone of each (cptr into cidx) and each cone entry's
    turning prior (cw: 1 everywhere until ``persist``)."""

    def __init__(self, sphere="symmetric362", angle=35.0):
        from dipy.core.sphere import Sphere
        from dipy.data import get_sphere
        from scipy.spatial import SphericalVoronoi

        sp = sphere if isinstance(sphere, Sphere) else get_sphere(name=sphere)
        v = np.asarray(sp.vertices, np.float64)
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        self.v, self.M = v, len(v)
        G = v @ v.T
        rev = np.argmin(G, axis=1)
        if np.abs(v[rev] + v).max() > 1e-6:
            raise ValueError(f"sphere {sphere!r} does not hold the reverse of each of its directions")
        self.rev = rev.astype(np.int32)
        area = SphericalVoronoi(v).calculate_areas()
        self.w = area * (4 * np.pi / area.sum())
        cone = G >= np.cos(np.deg2rad(angle)) - 1e-9
        self.cptr = np.concatenate([[0], np.cumsum(cone.sum(1))]).astype(np.int32)
        self.cidx = np.concatenate([np.flatnonzero(r) for r in cone]).astype(np.int32)
        self.cw = np.ones(len(self.cidx), np.float32)
        self.sigma = 0.0

    def persist(self, length, step):
        """A preference for going straight: each turn weighted by exp(-theta^2 / (2 sigma^2)),
        sigma = sqrt(2 step / length) (radians; a worm-like chain of persistence length ``length``
        over one step of ``step``, both mm), on top of the fODF, within the cone.  0: off (cw 1)."""
        if not length:
            self.cw[:] = 1.0
            self.sigma = 0.0
            return
        if not length > 0:
            raise ValueError(f"persistence: a length > 0 mm (0: off), not {length!r}")
        self.sigma = float(np.sqrt(2.0 * step / length))
        row = np.repeat(np.arange(self.M), np.diff(self.cptr))
        th = np.arccos(np.clip(np.sum(self.v[row] * self.v[self.cidx], 1), -1.0, 1.0))
        self.cw = np.exp(-0.5 * (th / self.sigma) ** 2).astype(np.float32)


def lobe_sigma(sh_rows, dirs, chunk=20000):
    """The fODF lobes' angular width (radians, per transverse axis): the median over the rows (voxels)
    with an fODF of sqrt(<theta^2> / 2), theta the angle from the row's largest direction, over that
    direction's cone, weighted f w -- the spread of a turn around its peak, as the walkers see it."""
    n = np.diff(dirs.cptr)
    idx = np.zeros((dirs.M, n.max()), np.int64)
    th2 = np.zeros(idx.shape)
    for m in range(dirs.M):
        c = dirs.cidx[dirs.cptr[m]:dirs.cptr[m + 1]]
        idx[m, :len(c)] = c
        th2[m, :len(c)] = np.arccos(np.clip(dirs.v[c] @ dirs.v[m], -1.0, 1.0)) ** 2
    mask = np.arange(idx.shape[1])[None, :] < n[:, None]
    out = []
    for s in range(0, len(sh_rows), chunk):
        F = fodf_on(sh_rows[s:s + chunk], dirs) * dirs.w
        pk = F.argmax(1)
        Fc = np.take_along_axis(F, idx[pk], 1) * mask[pk]
        den = Fc.sum(1)
        ok = den > 0
        out.append(0.5 * (Fc * th2[pk]).sum(1)[ok] / den[ok])
    out = np.concatenate(out)
    sig = float(np.sqrt(np.median(out))) if len(out) else 0.0
    if not sig > 0:
        raise ValueError("lobe_sigma: no fODF lobe wider than a direction")
    return sig


def fodf_on(sh_rows, dirs, chunk=20000):
    """The fODF of each row of SH coefficients on the walkers' directions: clipped at 0, values
    below PMF_THRESHOLD x its maximum zeroed (as the chain, and pyAFQ's tracker), normalised to
    integrate to 1 over the sphere (rows of zeros stay zero)."""
    from .geometry import PMF_THRESHOLD, _sh_basis

    B = _sh_basis(dirs.v, sh_rows.shape[1])
    out = np.empty((len(sh_rows), dirs.M), np.float32)
    for s in range(0, len(sh_rows), chunk):
        sf = np.maximum(np.asarray(sh_rows[s:s + chunk], np.float64) @ B, 0.0)
        sf[sf < PMF_THRESHOLD * sf.max(1, keepdims=True)] = 0.0
        tot = (sf @ dirs.w)[:, None]
        out[s:s + chunk] = np.divide(sf, tot, out=np.zeros_like(sf), where=tot > 0)
    return out


@dataclass
class TransportResult:
    name: str
    density: np.ndarray       # (X, Y, Z) path length (mm) of the bundle's walkers per voxel
    endpoints: np.ndarray     # (X, Y, Z) the bundle's walkers' ends per voxel (two per walker)
    seed_prob: np.ndarray     # (X, Y, Z) P(a walker launched from this voxel is in the bundle)
    odf_ijk: np.ndarray       # (n, 3) voxels with a visitation ODF
    odf_coef: np.ndarray      # (n, ncoef) its SH coefficients (descoteaux07, legacy, lmax 8)
    info: dict = field(default_factory=dict)


def _call(f, *args, **kw):
    """``f(*args, **kw)``, leaving out the keywords ``f`` does not take (mpat.afq's helpers
    differ a little between MPAT versions)."""
    params = inspect.signature(f).parameters
    if not any(p.kind is p.VAR_KEYWORD for p in params.values()):
        for k in [k for k in kw if k not in params]:
            if kw.pop(k) is not None:
                log.warning("%s takes no %s here; ignored", f.__name__, k)
    return f(*args, **kw)

SLABS = int(os.environ.get("MPAT_GALERKIN_SLABS", "16"))   # turns at points: the steps slab by slab, the
                          # landings held for 3 slabs at a time (1: all of them, as without points)
LOG_SECONDS = 30.0        # seconds between a solve's progress lines (5 with verbose)
GEOMETRY_VERSION = "1"    # bump when the pieces change: invalidates the disk cache
_GEOMETRY = {}            # in-memory cache of the pieces, by key


# ------------------------------------------------------------------ the pieces of a step
SQ3, SQ5 = math.sqrt(3.0), math.sqrt(5.0)
EXPONENTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0], [0, 0, 2],
                      [1, 1, 0], [1, 0, 1], [0, 1, 1]])


def basis(x):
    """The 10 orthonormal quadratics of the unit cube (products of Legendre polynomials of total
    degree <= 2; the first is 1) at points x (n, 3): (n, 10)."""
    t = np.asarray(x, np.float64)
    P = np.stack([np.ones_like(t), SQ3 * (2 * t - 1), SQ5 * (6 * t * t - 6 * t + 1)], -1)
    return P[:, 0, EXPONENTS[:, 0]] * P[:, 1, EXPONENTS[:, 1]] * P[:, 2, EXPONENTS[:, 2]]


def _gm_rule(s=2, n=3):
    """Grundmann-Moeller rule of degree 2s + 1 on the n-simplex: barycentric points and weights
    (summing to 1: times the simplex's volume)."""
    d = 2 * s + 1
    pts, wts = [], []
    for i in range(s + 1):
        w = (-1) ** i * 2.0 ** (-2 * s) * (d + n - 2 * i) ** d / (math.factorial(i) * math.factorial(d + n - i))
        for beta in itertools.product(range(s - i + 1), repeat=n + 1):
            if sum(beta) == s - i:
                pts.append([(2 * b + 1) / (d + n - 2 * i) for b in beta])
                wts.append(w)
    return np.array(pts), np.array(wts) * math.factorial(n)


GM_BARY, GM_W = _gm_rule(2, 3)     # degree 5: a quadratic x path length x a quadratic, exactly
_E = np.eye(3)
KUHN = np.array([[[0, 0, 0], _E[p[0]], _E[p[0]] + _E[p[1]], [1, 1, 1]] for p in itertools.permutations(range(3))])


def _tet_vol(T):
    return np.einsum("ij,ij->i", T[:, 1] - T[:, 0], np.cross(T[:, 2] - T[:, 0], T[:, 3] - T[:, 0])) / 6.0


def _prism(a0, a1, a2, b0, b1, b2):
    return [np.stack(t, 1) for t in ((a0, a1, a2, b0), (a1, a2, b0, b1), (a2, b0, b1, b2))]


def _split(T, nrm, c, eps=1e-12):
    """Tetrahedra T (t, 4, 3) cut by the plane nrm . x = c into tetrahedra on either side."""
    s = T @ nrm - c
    s[np.abs(s) < eps] = 0.0
    cut = ((s > 0).sum(1) > 0) & ((s < 0).sum(1) > 0)
    if not cut.any():
        return T
    S = T[cut]
    o = np.argsort(-s[cut], axis=1, kind="stable")     # positive, zero, negative
    P = np.take_along_axis(S, o[:, :, None], 1)
    sv = np.take_along_axis(s[cut], o, 1)
    npos, nneg = (sv > 0).sum(1), (sv < 0).sum(1)

    def X(m, a, b):                                    # where edge a-b meets the plane
        ta, tb = sv[m, a], sv[m, b]
        return P[m, a] + (ta / (ta - tb))[:, None] * (P[m, b] - P[m, a])

    out = []
    m = (npos == 1) & (nneg == 3)
    if m.any():
        i1, i2, i3 = X(m, 0, 1), X(m, 0, 2), X(m, 0, 3)
        out += [np.stack([P[m, 0], i1, i2, i3], 1)] + _prism(P[m, 1], P[m, 2], P[m, 3], i1, i2, i3)
    m = (npos == 3) & (nneg == 1)
    if m.any():
        i0, i1, i2 = X(m, 3, 0), X(m, 3, 1), X(m, 3, 2)
        out += [np.stack([P[m, 3], i0, i1, i2], 1)] + _prism(P[m, 0], P[m, 1], P[m, 2], i0, i1, i2)
    m = (npos == 2) & (nneg == 2)
    if m.any():
        i02, i03, i12, i13 = X(m, 0, 2), X(m, 0, 3), X(m, 1, 2), X(m, 1, 3)
        out += _prism(P[m, 0], i02, i03, P[m, 1], i12, i13) + _prism(P[m, 2], i02, i12, P[m, 3], i03, i13)
    m = (npos == 1) & (nneg == 2)                      # p, z, n1, n2
    if m.any():
        i2, i3, z = X(m, 0, 2), X(m, 0, 3), P[m, 1]
        out += [np.stack([P[m, 0], z, i2, i3], 1), np.stack([z, P[m, 2], P[m, 3], i3], 1),
                np.stack([z, P[m, 2], i3, i2], 1)]
    m = (npos == 2) & (nneg == 1)                      # p1, p2, z, n
    if m.any():
        i0, i1, z = X(m, 3, 0), X(m, 3, 1), P[m, 2]
        out += [np.stack([P[m, 3], z, i0, i1], 1), np.stack([z, P[m, 0], P[m, 1], i1], 1),
                np.stack([z, P[m, 0], i1, i0], 1)]
    m = (npos == 1) & (nneg == 1)                      # p, z1, z2, n
    if m.any():
        i = X(m, 0, 3)
        out += [np.stack([P[m, 0], P[m, 1], P[m, 2], i], 1), np.stack([P[m, 3], P[m, 1], P[m, 2], i], 1)]
    new = np.concatenate(out)
    v0, v1 = np.abs(_tet_vol(S)).sum(), np.abs(_tet_vol(new)).sum()
    if abs(v0 - v1) > 1e-11 * v0 + 1e-15:
        raise RuntimeError(f"mpat.galerkin: a cut lost volume ({v0:.15g} -> {v1:.15g})")
    return np.concatenate([T[~cut], new[np.abs(_tet_vol(new)) > 1e-15]])


def _crossable(d, a):
    """The grid planes (integers) along axis a that a step d (bins) can cross from the unit bin."""
    if d[a] > 1e-12:
        return list(range(1, math.ceil(1 + d[a] - 1e-12)))
    if d[a] < -1e-12:
        return list(range(math.floor(d[a] + 1e-12) + 1, 1))
    return []


def _planes(d):
    """The planes cutting the unit bin into pieces: where the landing bin changes (x_a = n - d_a)
    and where the order of two crossings does (through the grid's edges, along d)."""
    out = []
    for a in range(3):
        if abs(d[a]) > 1e-12:
            for n in range(math.floor(d[a]) - 1, math.floor(d[a]) + 3):
                if 1e-12 < n - d[a] < 1 - 1e-12:
                    out.append((_E[a], n - d[a]))
    corners = np.array(list(itertools.product((0, 1), repeat=3)), np.float64)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        for n in _crossable(d, a):
            for m in _crossable(d, b):
                nrm = d[b] * _E[a] - d[a] * _E[b]
                c = d[b] * n - d[a] * m
                s = corners @ nrm - c
                if s.max() > 1e-12 and s.min() < -1e-12:
                    z = np.linalg.norm(nrm)
                    out.append((nrm / z, c / z))
    return out


def pieces(d, smm):
    """A step of d (in bins; smm mm long) from the unit bin, in pieces whose points visit the same
    bins in the same order.  Per piece: its cells (bin offsets, the source first, the landing
    bin last); A (10, 10): its walkers' coefficients in the landing bin from the source's,
    A[l, k] = int phi_l(x + d - land) phi_k(x); a (10,): its walkers, int phi_k; per cell B
    (ncell, 10), int phi_k x path length (mm), and W (ncell, 10, 10), int phi_k x path length x
    phi_l(x + d - land)."""
    d = np.asarray(d, np.float64)
    T = KUHN.astype(np.float64)
    for nrm, c in _planes(d):
        T = _split(T, nrm, c)
    cand = [(a, n) for a in range(3) for n in _crossable(d, a)]
    cen = T.mean(1)
    if cand:
        ax = np.array([a for a, _ in cand])
        nn = np.array([n for _, n in cand], np.float64)
        t = (nn[None, :] - cen[:, ax]) / d[ax][None, :]
        hit = (t > 0) & (t < 1)
        o = np.argsort(np.where(hit, t, np.inf), axis=1, kind="stable")
        keys = np.where(np.take_along_axis(hit, o, 1), o, -1)
    else:
        keys = np.zeros((len(T), 1), np.int64) - 1
    uk, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    X = np.einsum("qv,tvx->tqx", GM_BARY, T)
    Wq = np.abs(_tet_vol(T))[:, None] * GM_W[None, :]
    out = []
    for r, key in enumerate(uk):
        sel = inv == r
        x, w = X[sel].reshape(-1, 3), Wq[sel].ravel()
        cells, tcol = [np.zeros(3, np.int64)], [np.zeros(len(x))]
        for i in key[key >= 0]:
            a, n = cand[i]
            c = cells[-1].copy()
            c[a] += 1 if d[a] > 0 else -1
            cells.append(c)
            tcol.append((n - x[:, a]) / d[a])
        tcol.append(np.ones(len(x)))
        ell = smm * np.diff(np.stack(tcol, 1), axis=1)
        land = cells[-1]
        px, py = basis(x), basis(x + d - land)
        out.append(dict(cells=np.array(cells), land=land, A=(py * w[:, None]).T @ px, a=w @ px,
                        B=np.einsum("n,nq,nk->qk", w, ell, px), W=np.einsum("n,nq,nk,nl->qkl", w, ell, px, py)))
    # every walker in exactly one piece; path lengths add up to the step
    tot = sum(p["a"] for p in out)
    bad = np.abs(tot - np.eye(10)[0]).max()
    for p in out:
        bad = max(bad, np.abs(p["B"].sum(0) - smm * p["a"]).max(), np.abs(p["W"].sum(0) - smm * p["A"].T).max())
    if bad > 1e-9 * max(1.0, smm):
        raise RuntimeError(f"mpat.galerkin: the pieces of step {d} do not add up ({bad:.1e})")
    return out


def _pieces_flat(args):
    d, smm = args
    ps = pieces(d, smm)
    return (np.array([p["land"] for p in ps], np.int32).reshape(-1, 3),
            np.array([p["A"] for p in ps]), np.array([p["a"] for p in ps]),
            np.array([len(p["cells"]) for p in ps], np.int64),
            np.concatenate([p["cells"] for p in ps]).astype(np.int32),
            np.concatenate([p["B"] for p in ps]), np.concatenate([p["W"] for p in ps]))


def geometry(dvec, smm, procs=None):
    """The pieces of a step for every direction (dvec: (M, 3), the steps in bins), flattened:
    gptr (M + 1) into land (R, 3), A (R, 10, 10), a (R, 10), cptr (R + 1) into cell (C, 3),
    B (C, 10), W (C, 10, 10).  Cached in memory and on disk (MPAT_CACHE or ~/.cache/mpat)."""
    dvec = np.asarray(dvec, np.float64)
    key = hashlib.sha1(np.round(dvec, 10).tobytes() + np.float64(smm).tobytes()
                       + GEOMETRY_VERSION.encode()).hexdigest()[:24]
    if key in _GEOMETRY:
        return _GEOMETRY[key]
    root = Path(os.environ.get("MPAT_CACHE", Path.home() / ".cache" / "mpat"))
    path = root / f"galerkin-pieces-{key}.npz"
    if path.exists():
        try:
            with np.load(path) as z:
                geo = {k: z[k] for k in z.files}
            _GEOMETRY[key] = geo
            return geo
        except Exception as err:  # noqa: BLE001 -- a broken cache file: recompute
            log.warning("galerkin: ignoring the cached pieces %s (%s)", path, err)
    t0 = time.time()
    jobs = [(d, smm) for d in dvec]
    n = max(1, min(int(procs or os.cpu_count() or 1), 32))
    log.info("galerkin: cutting a step into pieces for %d directions in %d process(es) (once per voxel size and step: "
             "cached in %s)", len(jobs), n if len(jobs) > 8 else 1, root)
    res = None
    if n > 1 and len(jobs) > 8:
        try:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            # spawned, not forked: the parent may hold a CUDA context
            with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn")) as ex:
                res = list(ex.map(_pieces_flat, jobs, chunksize=max(1, len(jobs) // (4 * n))))
        except (ValueError, OSError, RuntimeError, ImportError) as err:     # one process, then
            log.info("galerkin: the pieces in one process (%s)", err)
            res = None
    if res is None:
        res = [_pieces_flat(j) for j in jobs]
    npc = np.array([len(r[0]) for r in res])
    ncl = np.concatenate([r[3] for r in res])
    geo = dict(gptr=np.concatenate([[0], np.cumsum(npc)]).astype(np.int32),
               land=np.concatenate([r[0] for r in res]).astype(np.int32),
               A=np.concatenate([r[1] for r in res]).astype(np.float32),
               a=np.concatenate([r[2] for r in res]).astype(np.float32),
               cptr=np.concatenate([[0], np.cumsum(ncl)]).astype(np.int32),
               cell=np.concatenate([r[4] for r in res]).astype(np.int32),
               B=np.concatenate([r[5] for r in res]).astype(np.float32),
               W=np.concatenate([r[6] for r in res]).astype(np.float32))
    log.info("galerkin: the pieces of a step in %d directions (%.1f per direction, at most %d; %.1f cells each) "
             "in %.0fs", len(dvec), npc.mean(), npc.max(), ncl.mean(), time.time() - t0)
    try:
        root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, **geo)
        os.replace(tmp, path)
    except OSError:
        pass
    _GEOMETRY[key] = geo
    return geo


# ------------------------------------------------------------------ the solver
def _secs(t):
    return f"{t:.0f}s" if t >= 10 else f"{t:.1f}s"


class _Progress:
    """A solve's progress lines, every ``every`` seconds: the step, the time per step and, from
    how fast the walkers leave (forward) or the steps to go (backward), an estimate of the rest."""

    def __init__(self, what, every, tol=None, total=None, label="walkers left {:.1e} of those launched"):
        self.what, self.every, self.tol, self.total, self.label = what, float(every), tol, total, label
        self.t0 = self.last = time.perf_counter()
        self.hist = []

    def step(self, n, left=None, extra=None):
        """Logs a line if ``every`` seconds have passed (returns whether it did); ``extra``, a function
        of the step, adds to the line (called only then)."""
        now = time.perf_counter()
        if left is not None:
            self.hist = (self.hist + [(n, left)])[-32:]
        if now - self.last < self.every:
            return False
        self.last = now
        el = now - self.t0
        ms = 1e3 * el / max(n, 1)
        more_txt = extra(n) if extra is not None else ""
        if self.total:                                   # backward: a known number of steps
            log.info("  %s: step %d of %d (%.0f%%), %.1f ms/step, about %s to go%s", self.what, n, self.total,
                     100.0 * n / self.total, ms, _secs((self.total - n) * ms / 1e3), more_txt)
            return True
        msg = f"  {self.what}: step {n}" + (", " + self.label.format(left) if left is not None else "")
        (n0, l0), (n1, l1) = self.hist[0] if self.hist else (n, 0.0), self.hist[-1] if self.hist else (n, 0.0)
        if n1 > n0 and l0 > 0 and 0 < l1 < l0 and self.tol:
            q = (l1 / l0) ** (1.0 / (n1 - n0))           # per step, lately
            more = max(0.0, math.log(self.tol / l1) / math.log(q))
            msg += f" (-{100 * (1 - q):.2g}%/step: about {more:.0f} more steps, {_secs(more * ms / 1e3)})"
        log.info("%s, %.1f ms/step, %s so far%s", msg, ms, _secs(el), more_txt)
        return True


STEP_VOX_WARN = (0.15, 1.0)    # a step outside these voxels (of the smallest side) is logged as a warning


def parse_step(step):
    """A step length and its unit from ``step``: a number (mm), ``"0.5"`` or ``"0.5mm"`` (mm), or
    ``"0.4vox"`` (a fraction of the smallest voxel side).  Returns (value, "mm" | "vox")."""
    if isinstance(step, (int, float, np.floating, np.integer)) and not isinstance(step, bool):
        val, unit = float(step), "mm"
    else:
        m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)\s*(mm|vox|voxels?)?\s*", str(step))
        if m is None:
            raise ValueError(f"step: a length in mm (0.5, \"0.5mm\") or in voxels (\"0.5vox\"), not {step!r}")
        val, unit = float(m.group(1)), "vox" if (m.group(2) or "mm").startswith("vox") else "mm"
    if not val > 0:
        raise ValueError(f"step must be positive, not {step!r}")
    return val, unit


@dataclass
class GalerkinConfig:
    step: float = 0.5                # step length, in step_unit
    step_unit: str = "mm"            # "mm", or "vox": a fraction of the smallest voxel side
    angle: float = 35.0              # largest turn per step, degrees
    sphere: str = "symmetric362"     # the walkers' directions: a DIPY sphere holding each reverse
    tol: float = 1e-6                # a solve stops when the walkers left are below this x those launched
    max_steps: int = 5000            # steps per solve, at most
    interp: str = "all"              # points: the fODF at a point is interpolated between voxel centers from
                                     # every voxel ("all", as DIPY's trackers) or from the white-matter voxels
                                     # alone ("wm")
    points: int = 0                  # > 0: each voxel's walkers turn by the fODF interpolated at points^3 Gauss
                                     # points of the voxel (as DIPY's, where each walker is), not one per voxel;
                                     # 3 at least (a constant fODF then turns exactly as without); more points:
                                     # finer detail of the fODF within a voxel
    stop: str = ""                   # "": walkers leave the white matter's voxels (tissue labels); "interp": as
                                     # pyAFQ's GPU tracker, a walker stops where the stop map (WM PVE), trilinear
                                     # at its landing point, is <= stop_threshold, and ends in that voxel
                                     # (points only: decided at each Gauss point; run's default)
    stop_threshold: float = 0.4      # stop "interp": pyAFQ's (cuslines') threshold
    persistence_memory: float = 0.0  # > 0 (voxels of the smallest side): walkers prefer going straight -- each
                                     # turn's fODF weighted by exp(-theta^2 / (2 sigma^2)), sigma = sqrt(2 step /
                                     # Lp), a worm-like chain of persistence length Lp = 2 memory / sigma_f^2
                                     # (sigma_f: the fODF lobes' width, lobe_sigma over the walkers' voxels): a
                                     # walker's heading stays correlated over about this many voxels whatever the
                                     # lobes' sharpness, and lags a bend of radius R by about memory / R radians.
                                     # Keeps lanes through junctions (FiberCup, DiSCo: ~1 voxel) but narrows fans
                                     # (real data); 0: off (the default)
    steer: float = 0.0               # > 0 (points only): curvature steering -- each direction's fODF tilted
                                     # toward the bend of its peak, measured from the neighbouring voxels' peaks
                                     # (steering_field); 1: by half the bend over a step (the midpoint rule:
                                     # walkers follow arcs, not chords); 0: off
    until: str = "ends"              # seeded bundles' forwards weighted by the partner (their backward known
                                     # first): stop when their expected arrivals still to come are below tol x
                                     # those expected ("ends", the default), or when the walkers left are below
                                     # tol x those launched ("walkers", as every other solve)
    prune: float = 1e-9              # seeded bundles: those forwards drop a state's walkers when their expected
                                     # arrivals are below this x the solve's expected; the backwards drop a
                                     # state's importance when it times the all-halves forward's visits there is
                                     # below this x the arrivals in that end kind (0: never).  What is dropped
                                     # is tallied (a bound on the arrivals lost).  Other bundles: no effect

    def key(self):
        d = asdict(self)
        if d["until"] == "walkers":
            d.pop("until")               # the defaults: as the keys of runs made before the options
        if not d["prune"]:
            d.pop("prune")
        if not d["points"]:
            d.pop("points")
            d.pop("interp")              # (where the points' fODF is interpolated from)
        if not d["persistence_memory"]:
            d.pop("persistence_memory")  # off: as the keys of runs made before the option
        if not d["stop"]:
            d.pop("stop")
            d.pop("stop_threshold")
        return d


def _settled_free(dev):
    """Free bytes on a CUDA device once released arrays are back with the driver: unreferenced
    (collected, in case of reference cycles) and the device synchronized (when Warp's memory pool,
    release threshold 0, returns them).  Read before that, a model just released still counts."""
    import gc

    gc.collect()
    warp().synchronize_device(dev)
    return float(dev.free_memory)


def raw_sf(sh, ijk, shape, dirs, among=None, chunk=20000):
    """The fODF clipped at 0 (no floor, not normalised) on the walkers' directions, at the voxels
    ``ijk`` and their 26 neighbours (only those in ``among``, a mask, if given): (rows, M) float32
    and an (X, Y, Z) map of their rows (-1 elsewhere, read as no fODF).  What ``point_fodf``
    interpolates."""
    from scipy import ndimage as ndi

    from .geometry import _sh_basis

    near = np.zeros(shape, bool)
    near[tuple(ijk.T)] = True
    near = ndi.binary_dilation(near, np.ones((3, 3, 3), bool))
    if among is not None:
        near &= np.asarray(among, bool)
    idx = np.argwhere(near)
    rows = np.full(shape, -1, np.int64)
    rows[tuple(idx.T)] = np.arange(len(idx))
    B = _sh_basis(dirs.v, sh.shape[-1])
    sf = np.empty((len(idx), dirs.M), np.float32)
    for s in range(0, len(idx), chunk):
        sf[s:s + chunk] = np.maximum(np.asarray(sh[tuple(idx[s:s + chunk].T)], np.float64) @ B, 0.0)
    return sf, rows


def trilinear_or_nan(vol, pos):
    """``vol`` (X, Y, Z) interpolated trilinearly at points ``pos`` (n, 3; voxel centres at integers)
    from the 8 voxel centres around each; NaN where one it weighs is off the grid (pyAFQ's tracker
    stops there: outside the image).  (n,)."""
    pos = np.asarray(pos, np.float64)
    lo = np.floor(pos).astype(np.int64)
    fr = pos - lo
    shape = np.asarray(vol.shape)
    out = np.zeros(len(pos))
    bad = np.any((lo < 0) | (lo >= shape) | ((lo + 1 >= shape) & (fr > 0)), axis=1)   # a corner it weighs, off
    q0 = np.where(bad[:, None], 0, lo)
    for c in itertools.product((0, 1), repeat=3):
        w = np.prod(np.where(np.asarray(c, bool), fr, 1.0 - fr), axis=1)
        q = np.minimum(q0 + np.asarray(c), shape - 1)      # a corner of weight 0 at the far edge: any voxel
        out += w * vol[q[:, 0], q[:, 1], q[:, 2]]
    out[bad] = np.nan
    return out


def stop_value(stop_map, pos):
    """The stop map at points ``pos`` (n, 3; the fODF grid's voxel coordinates), trilinear: on the
    fODF's grid (an array), or on its own grid (``(volume, A)``, A the 4x4 from the fODF's voxel
    coordinates to the volume's; e.g. the WM PVE at the T1's resolution).  NaN off its grid."""
    if isinstance(stop_map, tuple):
        vol, A = stop_map
        pos = np.asarray(pos, np.float64) @ np.asarray(A, np.float64)[:3, :3].T + np.asarray(A, np.float64)[:3, 3]
        return trilinear_or_nan(vol, pos)
    return trilinear_or_nan(stop_map, pos)


def point_domain(stop_map, shape, threshold, points, chunk=20000):
    """The voxels (of the fODF's grid, ``shape``) with a Gauss point of the turns (``points``^3 a
    voxel) where the stop map exceeds ``threshold``: where walkers of stop "interp"
    can go on (elsewhere every point stops them).  For a stop map on its own grid (stop_value's
    (volume, A)); candidates first: the voxels a trilinear cell with a corner above the threshold
    reaches (only there can the map exceed it)."""
    vol, A = stop_map
    vol = np.asarray(vol)
    Ainv = np.linalg.inv(np.asarray(A, np.float64))
    node = np.argwhere(vol > threshold).astype(np.float64)
    cand = np.zeros(shape, bool)
    corners = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    for a0 in range(0, len(node), 200000):
        c = (node[a0:a0 + 200000, None, :] + corners[None]) @ Ainv[:3, :3].T + Ainv[:3, 3]
        lo = np.clip(np.floor(c.min(1) + 0.5).astype(np.int64), 0, np.asarray(shape) - 1)
        hi = np.clip(np.floor(c.max(1) + 0.5).astype(np.int64), 0, np.asarray(shape) - 1)
        span = (hi - lo).max(0) + 1
        for d in itertools.product(*[range(int(n)) for n in span]):
            q = lo + np.asarray(d)
            ok = np.all(q <= hi, axis=1)
            cand[tuple(q[ok].T)] = True
    rel = gauss_points(points)[0] - 0.5
    ijk = np.argwhere(cand)
    keep = np.zeros(len(ijk), bool)
    for a0 in range(0, len(ijk), chunk):
        val = stop_value(stop_map, (ijk[a0:a0 + chunk, None, :] + rel[None]).reshape(-1, 3)).reshape(-1, len(rel))
        keep[a0:a0 + chunk] = (np.nan_to_num(val, nan=-np.inf) > threshold).any(1)
    out = np.zeros(shape, bool)
    out[tuple(ijk[keep].T)] = True
    return out


def interp_domain(vol, threshold):
    """The voxels where ``vol``, trilinear between voxel centres, exceeds ``threshold`` somewhere:
    walkers of stop "interp" are only there.  Exact: in each of a voxel's 8 octants the trilinear
    function is multilinear, so its largest value is at one of the 27 points of the voxel's
    centre, face and edge midpoints and corners (each the mean of 1, 2, 4 or 8 voxel values; one
    off the grid counts as no value: -inf)."""
    v = np.pad(np.asarray(vol, np.float64), 1, constant_values=-np.inf)
    X, Y, Z = np.asarray(vol).shape
    best = np.full((X, Y, Z), -np.inf)
    for o in itertools.product((-1, 0, 1), repeat=3):
        acc = np.zeros((X, Y, Z))
        n = 0
        for c in itertools.product(*[(0, d) if d else (0,) for d in o]):
            acc = acc + v[1 + c[0]:1 + c[0] + X, 1 + c[1]:1 + c[1] + Y, 1 + c[2]:1 + c[2] + Z]
            n += 1
        best = np.maximum(best, acc / n)
    return best > threshold

def steering_field(sh, ijk, zooms, smm, scale=1.0, npk=3, match=30.0, lobe=25.0):
    """Curvature steering (GalerkinConfig.steer): for each white-matter voxel (ijk) its fODF's peaks
    (up to npk, unit, voxel axes) and each peak's tilt u: a peak d's bend kappa (1/mm, toward the
    centre of curvature, the same whichever way a walker runs along it) from the peaks best aligned
    with d (within ``match`` degrees) in the voxels one voxel along +-d, central (one-sided at an
    end); u = scale k smm kappa, k the lobe's concentration (Watson, from its angular spread within
    ``lobe`` degrees of d).  Tilting a lobe of concentration k by exp(omega . u) moves its mean by
    scale smm |kappa| / 2: scale 1 is the midpoint rule.  Returns (Nv, npk, 3) peaks, (Nv, npk, 3) u."""
    from dipy.data import get_sphere
    from dipy.direction.peaks import peak_directions

    from .geometry import _sh_basis

    sph = get_sphere(name="repulsion724")
    B = _sh_basis(sph.vertices, sh.shape[-1]).astype(np.float32)
    Nv, shape = len(ijk), sh.shape[:3]
    pk = np.zeros((Nv, npk, 3))
    kk = np.zeros((Nv, npk))
    cl = np.cos(np.radians(lobe))
    for a0 in range(0, Nv, 20000):
        sf = np.asarray(sh[tuple(ijk[a0:a0 + 20000].T)], np.float32) @ B
        for i, f in enumerate(sf):
            d = peak_directions(f.astype(np.float64), sph, relative_peak_threshold=0.5, min_separation_angle=25)[0]
            f = np.maximum(f, 0)
            for j, dj in enumerate(d[:npk]):
                c = np.abs(sph.vertices @ dj)
                w = f * (c > cl)
                th2 = np.arccos(np.clip(c, -1, 1)) ** 2
                s2 = (w @ th2) / max(w.sum(), 1e-30)
                pk[a0 + i, j], kk[a0 + i, j] = dj, np.clip(0.5 / max(s2, 1e-6), 2.0, 500.0)
    vid = np.full(shape, -1, np.int64)
    vid[tuple(ijk.T)] = np.arange(Nv)
    z = np.asarray(zooms, np.float64)
    cm = np.cos(np.radians(match))
    u = np.zeros_like(pk)
    for v in range(Nv):
        for j in range(npk):
            d = pk[v, j]
            if not d.any():
                continue
            nb = []
            for sgn in (1, -1):
                q = np.rint(ijk[v] + sgn * d).astype(int)
                if (q < 0).any() or (q >= shape).any() or vid[tuple(q)] < 0:
                    nb.append(None)
                    continue
                cand = pk[vid[tuple(q)]]
                c = cand @ d
                b = int(np.argmax(np.abs(c)))
                nb.append(np.sign(c[b]) * cand[b] if abs(c[b]) > cm else None)
            h = float(np.linalg.norm(d * z))                 # mm to a neighbour along d
            if nb[0] is not None and nb[1] is not None:
                kap = (nb[0] - nb[1]) / (2 * h)
            elif nb[0] is not None:
                kap = (nb[0] - d) / h
            elif nb[1] is not None:
                kap = (d - nb[1]) / h
            else:
                continue
            kap = kap - (kap @ d) * d                         # across d: toward the centre of curvature
            u[v, j] = np.clip(scale * kk[v, j] * smm, 0, None) * kap
    kn = np.linalg.norm(u, axis=-1) / np.maximum(scale * kk * smm, 1e-30)     # |kappa|, 1/mm
    n = np.linalg.norm(u, axis=-1, keepdims=True)
    u *= np.minimum(1.0, 8.0 / np.maximum(n, 1e-30))         # at most exp(8) between opposite sides
    log.info("galerkin: curvature steering: %d of %d peaks bend; median |kappa| %.3g / mm (radius %.3g mm)",
             int((kn > 0).sum()), int(pk.any(-1).sum()), float(np.median(kn[kn > 0])) if (kn > 0).any() else 0.0,
             1.0 / float(np.median(kn[kn > 0])) if (kn > 0).any() else float("inf"))
    return pk, u


def point_fodf(sf, rows, pos, dirs, normalise=True):
    """The clipped fODF (``raw_sf``'s rows) interpolated trilinearly at points ``pos`` (n, 3; voxel
    centres at integers) from the 8 voxel centres around each (as DIPY's trackers; a voxel with no
    row counts as zero), then as ``fodf_on``: values below PMF_THRESHOLD x its maximum zeroed,
    normalised to integrate to 1 over the sphere (``normalise``).  (n, M) float32."""
    from .geometry import PMF_THRESHOLD

    pos = np.asarray(pos, np.float64)
    lo = np.floor(pos).astype(np.int64)
    fr = (pos - lo).astype(np.float32)
    shape = np.asarray(rows.shape)
    out = np.zeros((len(pos), dirs.M), np.float32)
    for c in itertools.product((0, 1), repeat=3):
        w = np.prod(np.where(np.asarray(c, bool), fr, 1.0 - fr), axis=1)
        if not w.any():
            continue
        q = lo + np.asarray(c)
        ok = (w > 0) & np.all((q >= 0) & (q < shape), axis=1)
        r = np.full(len(pos), -1, np.int64)
        r[ok] = rows[tuple(q[ok].T)]
        ok &= r >= 0
        out[ok] += w[ok, None] * sf[r[ok]]
    out[out < PMF_THRESHOLD * out.max(1, keepdims=True)] = 0.0
    if not normalise:
        return out
    tot = (out @ dirs.w.astype(np.float32))[:, None]
    return np.divide(out, tot, out=np.zeros_like(out), where=tot > 0)


class _PointFODF:
    """The fODF at points of every voxel, on the device (galerkin.point_fodf there, one point at a
    time for all voxels at once): which directions have fODF at any of them (the states), and
    each state's weight from them."""

    def __init__(self, wp, K, dev, sf, rows, ijk, dirs, every=LOG_SECONDS):
        from .geometry import PMF_THRESHOLD

        self.wp, self.K, self.dev, self.every = wp, K, dev, every
        self.Nv, self.M = len(ijk), dirs.M
        self.thr = float(PMF_THRESHOLD)
        self.sf = wp.array(np.ascontiguousarray(sf, np.float32), dtype=wp.float32, device=dev)
        self.rows = wp.array(np.ascontiguousarray(rows, np.int32), dtype=wp.int32, device=dev)
        self.ijk = wp.array(np.ascontiguousarray(ijk, np.int32), dtype=wp.vec3i, device=dev)
        self.w = wp.array(np.asarray(dirs.w, np.float32), dtype=wp.float32, device=dev)
        self.fd = wp.zeros((self.Nv, self.M), dtype=wp.float32, device=dev)

    def _at(self, off):
        wp, K = self.wp, self.K
        wp.launch(K.pt_interp_k, dim=(self.Nv, self.M), inputs=[self.ijk, wp.vec3(*map(float, off)), self.rows, self.sf,
                                                               self.fd], device=self.dev)
        wp.launch(K.pt_norm_k, dim=self.Nv, inputs=[self.fd, self.w, self.thr, self.M], device=self.dev)

    def _progress(self, what, i, n, t0, last):
        now = time.perf_counter()
        if now - last >= self.every and i < n:
            self.wp.synchronize_device(self.dev)
            log.info("  %s: %d of %d points in %s", what, i, n, _secs(now - t0))
            return now
        return last

    def support(self, offs):
        """(Nv, M) bool: fODF at any of the points (offsets from the voxel centres)."""
        flags = self.wp.zeros((self.Nv, self.M), dtype=self.wp.uint8, device=self.dev)
        t0 = last = time.perf_counter()
        for i, off in enumerate(offs, 1):
            self._at(off)
            self.wp.launch(self.K.pt_flag_k, dim=(self.Nv, self.M), inputs=[self.fd, flags], device=self.dev)
            last = self._progress("fODF at the points (which directions)", i, len(offs), t0, last)
        return flags.numpy() > 0

    def tables(self, plist, evox, edir, efw):
        """For (offset, weight) in plist: the states' f w there, times the weight, into efw (their
        mean over the voxel's points)."""
        wp, K = self.wp, self.K
        P = int(evox.shape[0])
        t0 = last = time.perf_counter()
        for i, (off, qw) in enumerate(plist, 1):
            self._at(off)
            wp.launch(K.pt_state_k, dim=P, inputs=[evox, edir, self.fd, efw, qw], device=self.dev)
            last = self._progress("fODF at the points (weights)", i, len(plist), t0, last)
        wp.synchronize_device(self.dev)

    def release(self):
        self.sf = self.rows = self.ijk = self.w = self.fd = None     # (the turns may hold on to some)


def _write(res, stem, affine, cfg, rows):
    b = f"{stem}_bundle-{re.sub(r'[^A-Za-z0-9]', '', res.name)}"
    maps = dict(density=(res.density, "map"), endpoints=(res.endpoints, "map"), seedprob=(res.seed_prob, "probmap"))
    if res.odf_coef is not None and len(res.odf_coef):
        odf = np.zeros(res.density.shape + res.odf_coef.shape[1:], np.float32)
        odf[tuple(res.odf_ijk.T)] = res.odf_coef
        maps["visitodf"] = (odf, "dwimap")
    for desc, (vol, suffix) in maps.items():
        nib.save(nib.Nifti1Image(vol, affine), f"{b}_desc-{desc}_{suffix}.nii.gz")
    with open(f"{b}_desc-summary.json", "w") as fh:
        json.dump(dict(bundle=res.name, config=cfg.key(), result=res.info, valid_ends=["gm", "edge"],
                       density="path length (mm) of the bundle's walkers in each voxel",
                       endpoints="the bundle walkers' ends per voxel (grey matter / edge; two per walker)",
                       visitodf="the bundle walkers' directions per voxel: SH (descoteaux07, legacy, lmax 8), "
                                "path length per steradian",
                       seedprob="P(a walker launched from this grey-matter / edge voxel is in the bundle)"),
                  fh, indent=1)
    i = res.info
    rows.append(dict(bundle=res.name, expected_streamlines=round(i["expected_bundle_streamlines"], 4),
                     launched=round(i["launched_walkers"], 1), solves=i["n_solves"], columns=i["n_columns"],
                     sweeps=i["sweeps"], seconds=i["seconds"]))


def gauss_points(g):
    """g^3 Gauss-Legendre points of the unit cube and their weights (summing to 1): exact for
    polynomials of degree 2g - 1 per axis (g >= 3: products of two quadratics)."""
    x, w = np.polynomial.legendre.leggauss(int(g))
    u, w = (x + 1) / 2, w / 2
    U = np.stack(np.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3)
    W = np.einsum("i,j,k->ijk", w, w, w).ravel()
    return U, W


def _morton(ijk):
    """Morton (Z-order) codes of voxel indices (n, 3): neighbours in space stay close in the order."""
    code = np.zeros(len(ijk), np.int64)
    for bit in range(11):
        for a in range(3):
            code |= ((ijk[:, a].astype(np.int64) >> bit) & 1) << (3 * bit + a)
    return code


def _slabs(ijk, dvec, n):
    """The white-matter voxels in ``n`` slabs along their longest axis, for steps slab by slab:
    (slab per voxel (int64), axis); every slab at least as thick as a step reaches along the axis
    (in voxels), so that a slab's steps only read its neighbours' walkers.  Fewer than 4 slabs
    (a thin domain) or n <= 1: one, and None for the axis."""
    if n <= 1 or len(ijk) == 0:
        return np.zeros(len(ijk), np.int64), None
    ax = int(np.argmax(ijk.max(0) - ijk.min(0)))
    reach = max(1, math.ceil(float(np.abs(dvec[:, ax]).max()) - 1e-9))
    plane = ijk[:, ax] - ijk[:, ax].min()
    count = np.bincount(plane)
    want = len(ijk) / n
    of = np.zeros(len(count), np.int64)
    slab, acc, first = 0, 0, 0
    for i, c in enumerate(count):
        of[i] = slab
        acc += c
        if acc >= want and i - first + 1 >= reach and i + 1 < len(count):
            slab, acc, first = slab + 1, 0, i + 1
    if len(count) - first < reach:              # the last slab too thin: into the one before
        of[first:] = max(slab - 1, 0)
    _, of = np.unique(of, return_inverse=True)
    if of.max() + 1 < 4:
        return np.zeros(len(ijk), np.int64), None
    return of[plane].astype(np.int64), ax


def _order(v):
    """The directions in bands of polar angle, by azimuth (snaking): consecutive ones stay close,
    so the shift's threads in a row of directions share their pieces' cells."""
    th = np.arccos(np.clip(v[:, 2], -1, 1))
    ph = np.arctan2(v[:, 1], v[:, 0])
    nb = max(1, round(math.sqrt(len(v) / 4)))
    band = np.minimum((th / np.pi * nb).astype(int), nb - 1)
    return np.lexsort((np.where(band % 2 == 1, -ph, ph), band))


class _LiveSolve:
    """A bundle's solves as mpat.live.LiveView.update reads them (as mpat.solve.Interleaved's):
    ``names``, ``volume(i)`` and ``expected(i)`` (the bundle so far: computed when the view draws,
    once per step at most), ``steps`` (of the pair being solved), ``remaining`` (its walkers left),
    ``progress`` (the pairs solved, and how far this one's walkers left have fallen to tol, on a log
    scale; never back), ``done``."""

    back_done = False                   # the backward advances with the forward

    def __init__(self, name, pairs, tol):
        self.names, self.pairs, self.tol = [name], max(int(pairs), 1), float(tol)
        self.pair, self.steps, self.remaining, self.done = 0, 0, 1.0, False
        self._make, self._got, self._f = None, None, 0.0

    def at(self, pair, steps, remaining, make):
        if pair != self.pair:
            self._f = 0.0
        self.pair, self.steps, self.remaining = pair, int(steps), float(remaining)
        self._make, self._got = make, None
        r = self.remaining
        f = float(np.log(r) / np.log(self.tol)) if np.isfinite(r) and 0.0 < r < 1.0 else (1.0 if r <= 0 else 0.0)
        self._f = max(self._f, min(f, 1.0))

    def finish(self, density, expected):
        self.done, self.remaining, self._got = True, 0.0, (density, float(expected))

    def _now(self):
        if self._got is None:
            self._got = self._make() if self._make is not None else (None, 0.0)
        return self._got

    def volume(self, i):
        return self._now()[0]

    def expected(self, i):
        return self._now()[1]

    @property
    def progress(self):
        if self.done:
            return 1.0
        return float(min(1.0, (self.pair + self._f) / self.pairs))


class Galerkin:
    """The white matter (or ``region`` of it), the walkers' directions, the fODF and the pieces of
    a step, on a Warp device; and bundles from its solves (mpat.channels).

        model = Galerkin(sh, zooms, transient, absorb, GalerkinConfig(points=3), device="cuda")
        res = model.bundle(dict(name="IFOF", include=[...], exclude=..., start=..., end=...))
    """

    def __init__(self, sh, zooms, transient, absorb, cfg=None, device=None, graphs=None, region=None, procs=None,
                 verbose=False, log_every=None, stop_map=None):
        from . import _warp

        t0 = time.time()
        stages = []
        tick = [time.time()]

        def stage(name):
            now = time.time()
            stages.append(f"{name} {_secs(now - tick[0])}")
            tick[0] = now

        self.verbose = bool(verbose)
        self.log_every = float(log_every) if log_every is not None else (5.0 if verbose else LOG_SECONDS)
        self.cfg = cfg = cfg or GalerkinConfig()
        self.wp = wp = warp()
        self.K = K = _warp
        self.dev = dev = get_device(device)
        if dev.is_cpu and not wp.config.enable_cpu_blocks:
            wp.config.enable_cpu_blocks = True      # Warp's CPU device (tests): blocks with their threads and barriers
        if dev.is_cuda and wp.is_mempool_enabled(dev):
            wp.set_mempool_release_threshold(dev, 0)     # freed arrays go back: free memory tells the truth
        self.graphs = bool(dev.is_cuda) if graphs is None else bool(graphs)
        self.dirs = dirs = Directions(cfg.sphere, cfg.angle)
        M = dirs.M
        transient = np.asarray(transient, bool)
        self.shape = shape = transient.shape
        self.V = int(np.prod(shape))
        self.zooms = zooms = np.abs(np.asarray(zooms, np.float64))[:3]
        if cfg.step_unit not in ("mm", "vox"):
            raise ValueError(f"step_unit: 'mm' or 'vox', not {cfg.step_unit!r}")
        if not float(cfg.step) > 0:
            raise ValueError(f"step must be positive, not {cfg.step!r}")
        side = float(zooms.min())
        self.smm = smm = float(cfg.step) * (side if cfg.step_unit == "vox" else 1.0)
        self.step_vox = smm / side
        lo, hi = STEP_VOX_WARN
        (log.warning if not lo <= self.step_vox <= hi else log.info)(
            "galerkin: step %.4g mm = %.4g voxels (smallest voxel side %.4g mm)%s", smm, self.step_vox, side,
            "" if lo <= self.step_vox <= hi else f": outside {lo:g}-{hi:g} voxels (shorter: many more steps per "
            f"solve; longer: a step may skip a voxel's fODF)")
        self.persistence, self.lobe_sigma = 0.0, None        # Lp (mm), sigma_f (radians)
        if cfg.persistence_memory:
            if not cfg.persistence_memory > 0:
                raise ValueError(f"persistence_memory: > 0 voxels (0: off), not {cfg.persistence_memory!r}")
            self.lobe_sigma = lobe_sigma(np.asarray(sh)[transient], dirs)
            self.persistence = 2.0 * float(cfg.persistence_memory) * side / self.lobe_sigma ** 2
            log.info("galerkin: fODF lobes %.1f deg wide (median): memory %g voxels (%g mm) is a persistence length "
                     "of %.1f mm", np.degrees(self.lobe_sigma), cfg.persistence_memory,
                     cfg.persistence_memory * side, self.persistence)
        dirs.persist(self.persistence, smm)
        if dirs.sigma:
            log.info("galerkin: persistence length %g mm: turns weighted by a Gaussian of sigma %.1f deg per step",
                     self.persistence, np.degrees(dirs.sigma))
        dvec = smm * dirs.v / zooms[None, :]           # the steps, in voxels
        dom = transient if region is None else transient & np.asarray(region, bool)
        ijk = np.argwhere(dom).astype(np.int64)
        # the voxels slab by slab (steps in place, slab by slab: the turns at points), Morton within
        slab, self.slab_axis = _slabs(ijk, dvec, SLABS if int(cfg.points) else 1)
        o = np.lexsort((_morton(ijk), slab))
        self.ijk = ijk = ijk[o]
        slab = slab[o]
        self.Nv = Nv = len(ijk)
        self.NS = NS = int(slab.max()) + 1 if len(slab) else 1
        if Nv == 0:
            raise ValueError("no white matter to walk in")
        self.lin = np.ravel_multi_index(tuple(ijk.T), shape)
        vid = np.full(shape, -1, np.int32)
        vid[tuple(ijk.T)] = np.arange(Nv, dtype=np.int32)
        absorb = np.asarray(absorb)
        self.valid = np.isin(absorb, VALID_ENDS).ravel()
        if cfg.stop not in ("", "interp"):
            raise ValueError(f"stop: '' (the tissue labels' voxels) or 'interp', not {cfg.stop!r}")
        if cfg.until not in ("walkers", "ends"):
            raise ValueError(f"until: 'walkers' or 'ends', not {cfg.until!r}")
        if not cfg.prune >= 0:
            raise ValueError(f"prune: a share >= 0, not {cfg.prune!r}")
        self.stop = cfg.stop == "interp"
        if self.stop:                # every stop is an end, in whatever voxel (the ROIs decide)
            native = isinstance(stop_map, tuple)
            if stop_map is None or (not native and tuple(np.shape(stop_map)) != tuple(shape)):
                raise ValueError("stop 'interp' needs stop_map: the WM PVE on the fODF's grid, or (volume, 4x4 "
                                 "from the fODF's voxels to the volume's) on its own grid")
            self.valid[:] = True
        # the fODF on the directions, its support (the states) and its cones' mass
        stage("white matter")
        # points: the fODF at each Gauss point of a voxel; the states are where any of them has fODF
        if cfg.interp not in ("all", "wm"):
            raise ValueError(f"interp: 'all' or 'wm', not {cfg.interp!r}")
        self.points = npq = int(cfg.points)
        if npq and npq < 3:
            raise ValueError("points: 0 (off) or 3 or more per axis (fewer do not keep a constant fODF's turn exact)")
        self._raw = None
        if npq:         # the Gauss points of a voxel (unit-cube coordinates) and their weights
            self.qu, self.qw = gauss_points(npq)
            self.Q = len(self.qw)
        # the turns at points: a thread per direction (fused_point_kernels)
        if cfg.steer and not npq:
            raise ValueError("steer: curvature steering is in the turns at points: points >= 3")
        if npq and M > K.FUSED_MAX_DIRS:
            raise ValueError(f"points: the turns at points take at most {K.FUSED_MAX_DIRS} directions, a thread "
                             f"each (this sphere: {M})")
        if self.stop and not npq:
            raise ValueError("stop 'interp' is decided at the points of the turns: points >= 3")
        if npq:         # "wm": interpolated from the white matter's fODFs alone; else from every voxel's
            sf_raw, sf_rows = raw_sf(sh, ijk, shape, dirs, among=transient if cfg.interp == "wm" else None)
            plist = [(self.qu[q] - 0.5, float(self.qw[q])) for q in range(self.Q)]    # from the voxel's center
            pf = _PointFODF(wp, K, dev, sf_raw, sf_rows, ijk, dirs, self.log_every)
            F = pf.support([o for o, _ in plist]).astype(np.float32)      # the states: fODF at any point
        else:
            F = fodf_on(np.asarray(sh)[tuple(ijk.T)], dirs)
        stage("fODF" + (f" at {self.Q} points of each voxel" if npq else ""))
        self.order = _order(dirs.v)
        rank = np.empty(M, np.int64)
        rank[self.order] = np.arange(M)
        mm, vv = np.nonzero(F.T > 0)                       # direction by direction, voxels in order
        o = np.lexsort((vv, rank[mm], slab[vv]))           # slab by slab, directions in a sweep over the sphere
        mm, vv = mm[o], vv[o]
        self.P = P = len(vv)
        if P == 0:
            raise ValueError("no fODF in the white matter")
        eidx = np.full((M, Nv), -1, np.int32)
        eidx[mm, vv] = np.arange(P, dtype=np.int32)
        efw = (F[vv, mm] * dirs.w[mm]).astype(np.float32)
        cone = np.zeros((M, M), np.float32)              # the turning prior within each cone (1: none)
        for m in range(M):
            cone[m, dirs.cidx[dirs.cptr[m]:dirs.cptr[m + 1]]] = dirs.cw[dirs.cptr[m]:dirs.cptr[m + 1]]
        zi = np.empty((M, Nv), np.float32)
        fw = F * dirs.w[None, :].astype(np.float32)
        for s in range(0, Nv, 50000):
            Z = fw[s:s + 50000] @ cone.T
            zi[:, s:s + 50000] = np.divide(1.0, Z, out=np.zeros_like(Z), where=Z > 0).T
        del F, fw
        stage("support and cones")
        # the pieces of a step
        geo = geometry(dvec, smm, procs)
        self.npieces = np.diff(geo["gptr"])
        stage("pieces")
        # Walkers land in (voxel, m) only from a voxel within a step upwind where m is in the fODF's
        # support (states live nowhere else): zero zi elsewhere, and the per-(voxel, direction)
        # kernels (fwd_shift, bwd_turn) skip it.  Nothing there is ever read, so the results are
        # the same; with wide cones most directions with fODF in their cone are such.
        zpos = float((zi > 0).mean())
        sup = eidx >= 0
        need = np.zeros((M, Nv), bool)
        dims = np.asarray(shape)
        offs = {}
        for m in range(M):
            land = geo["land"][geo["gptr"][m]:geo["gptr"][m + 1]]
            for o in itertools.product(*[sorted(set(land[:, a].tolist())) for a in range(3)]):
                offs.setdefault(o, []).append(m)
        for o, ms in offs.items():
            src = ijk - np.asarray(o)
            ok = np.all((src >= 0) & (src < dims), axis=1)
            sv = np.full(Nv, -1, np.int64)
            sv[ok] = vid[tuple(src[ok].T)]
            ok = sv >= 0
            ms = np.asarray(ms)
            need[np.ix_(ms, np.flatnonzero(ok))] |= sup[np.ix_(ms, sv[ok])]
        # the launch faces: a valid end voxel (not white matter) next to the domain
        faces = []
        for a in range(3):
            for side in (-1, 1):
                q = ijk.copy()
                q[:, a] += side
                ok = np.all((q >= 0) & (q < np.asarray(shape)), axis=1)
                qq = np.where(ok[:, None], q, 0)
                lin = np.ravel_multi_index(tuple(qq.T), shape)
                ok &= self.valid[lin] & ~transient.ravel()[lin]
                n = int(ok.sum())
                if not n:
                    continue
                # (the face at the voxel's + side: walkers enter heading -)
                faces.append((np.flatnonzero(ok), q[ok], np.full(n, a), np.full(n, -side)))
        cat = [np.concatenate([f[i] for f in faces]) if faces else np.zeros((0, 3) if i == 1 else 0)
               for i in range(4)]
        fo = np.argsort(slab[cat[0]], kind="stable") if len(cat[0]) else np.zeros(0, np.int64)
        cat = [c[fo] for c in cat]                          # slab by slab
        self.nfaces = len(cat[0])
        # each face's entering directions land in its voxel: the walkers start in the white-matter voxel
        # next to the face, heading in (launch).  A step shorter than a voxel lands there from the voxel
        # itself; a longer one does not, and without this their landing would be missing and they lost
        for a in range(3):
            for sg in (-1, 1):
                fv = cat[0][(cat[2] == a) & (cat[3] == sg)]
                if len(fv):
                    ms = np.flatnonzero(dirs.v[:, a] * sg > 0)
                    need[np.ix_(ms, fv)] |= sup[np.ix_(ms, fv)]
        zi[~need] = 0.0
        del need, sup
        self.landing_share = (float((zi > 0).mean()), zpos)
        self.state_share = P / float(Nv * M)
        stage("landings")
        # the landings, voxel by voxel (the turns' buffer), and the threads' orders
        lv, lm = np.nonzero(zi.T > 0)
        self.Lt = Lt = len(lv)
        lzi = zi.T[lv, lm].astype(np.float32)
        lidx = np.full((Nv, M), -1, np.int32)
        lidx[lv, lm] = np.arange(Lt, dtype=np.int32)
        lperm = np.lexsort((lv, rank[lm], slab[lv])).astype(np.int32)   # the shift: slab by slab, direction by direction
        edir = mm.astype(np.int32)
        # the slabs: their voxels, states, landings and launch faces (contiguous ranges), and the
        # landings' ring -- a step goes slab by slab in place, its landings held for 3 slabs at a time
        def offs(of):
            return np.concatenate([[0], np.cumsum(np.bincount(of, minlength=NS))]).astype(np.int64)

        self.vslab, self.pslab, self.lslab = offs(slab), offs(slab[vv]), offs(slab[lv])
        self.fslab = offs(slab[cat[0]]) if len(cat[0]) else np.zeros(NS + 1, np.int64)
        self.W = int(Lt if NS == 1 else max(self.lslab[min(n + 3, NS)] - self.lslab[n] for n in range(NS)))
        sperm = np.lexsort((mm, vv)).astype(np.int32)            # the turn: voxel by voxel
        vptr = np.concatenate([[0], np.cumsum(np.bincount(vv, minlength=Nv))]).astype(np.int32)
        lptr = np.concatenate([[0], np.cumsum(np.bincount(lv, minlength=Nv))]).astype(np.int32)
        if npq:                         # filled on the device below, once the states are there
            efw = np.zeros(P, np.float32)                # the mean of f w over the voxel's points (launches, pictures)
            lzi = np.ones(Lt, np.float32)                # points: the turn divides, not the shift
            self._raw = (sf_raw, sf_rows)                # seeds read the fODF at their own point
            del sf_raw, sf_rows
        efw = efw.reshape(-1, 1)
        if dev.is_cuda:
            free = _settled_free(dev)
            need = self.need(Nv, M, P, Lt, geo)
            self.state_bytes = 40.0 * P
            if need - self.state_bytes > 0.9 * free:
                log.warning("galerkin: a bundle needs about %.1f GB on %s, seeded walkers %.1f GB, and %.1f GB is "
                            "free: expect out-of-memory errors; use a smaller sphere or a longer step",
                            need / 1e9, dev, (need - self.state_bytes) / 1e9, free / 1e9)
            elif need > 0.9 * free:
                log.warning("galerkin: a bundle needs about %.1f GB on %s and %.1f GB is free: expect out-of-memory "
                            "errors in bundles (seeded walkers need one state fewer, %.1f GB: they fit)",
                            need / 1e9, dev, free / 1e9, (need - self.state_bytes) / 1e9)
        stage("launch faces and landings")

        def put(a, dt):
            return wp.array(np.ascontiguousarray(a), dtype=dt, device=dev)

        v3i, v3 = wp.vec3i, wp.vec3
        self.d_vid = put(vid, wp.int32)
        self.d_vijk = put(ijk.astype(np.int32), v3i)
        self.d_eidx = put(eidx, wp.int32)
        self.d_eidxT = put(eidx.T, wp.int32)
        self.d_lidx = put(lidx, wp.int32)
        self.d_ldir, self.d_lvox = put(lm.astype(np.int32), wp.int32), put(lv.astype(np.int32), wp.int32)
        self.d_lzi = put(lzi, wp.float32)               # (Lt,)
        self.d_lperm, self.d_sperm = put(lperm, wp.int32), put(sperm, wp.int32)
        self.d_vptr, self.d_lptr = put(vptr, wp.int32), put(lptr, wp.int32)
        self.d_edir, self.d_evox = put(edir, wp.int32), put(vv.astype(np.int32), wp.int32)
        self.d_efw = put(efw, wp.float32)               # (P, 1)
        if npq:                                          # the turns at points: their buffers
            self.d_phi = put(basis(self.qu).astype(np.float32), K.vec10)
            self.d_qw = put(self.qw.astype(np.float32), wp.float32)
            # each point's corner block (offset from the voxel's centre) and place in it
            rel = self.qu - 0.5
            lo = np.floor(rel)
            off, frac = lo.astype(np.int32), (rel - lo).astype(np.float32)
            order = np.lexsort((off[:, 2], off[:, 1], off[:, 0])).astype(np.int32)   # points sharing corners together
            self.d_qoff = put(off, wp.vec3i)
            self.d_qfrac = put(frac, wp.vec3)
            self.d_qorder = put(order, wp.int32)
            # the turns: a thread per direction, the voxel's values in registers
            self.fused_block = K.fused_block(M)
            self.steer = int(cfg.steer > 0)
            if self.steer:
                pk, pu = steering_field(sh, ijk, zooms, smm, cfg.steer)
                self.d_kpk, self.d_kpu = put(pk.astype(np.float32), v3), put(pu.astype(np.float32), v3)
                stage("curvature steering")
            else:
                self.d_kpk = self.d_kpu = put(np.zeros((1, 1, 3), np.float32), v3)
            if self.stop:       # each point's stop flag: the stop map, trilinear there, <= the threshold
                flags = np.zeros((Nv, self.Q), np.uint8)
                for a0 in range(0, Nv, 20000):
                    pos = (ijk[a0:a0 + 20000, None, :] + rel[None]).reshape(-1, 3)
                    val = stop_value(stop_map, pos)
                    flags[a0:a0 + 20000] = (np.isnan(val) | (val <= cfg.stop_threshold)).reshape(-1, self.Q)
                self.d_stopq = put(flags, wp.uint8)
                log.info("galerkin: stopping as pyAFQ's (stop map <= %g, trilinear at each point): %.1f%% of the "
                         "%d points stop; %d voxels have points that do", cfg.stop_threshold, 100 * flags.mean(),
                         flags.size, int(flags.any(1).sum()))
                del flags
        del zi, eidx, lidx
        self.d_conep, self.d_conei = put(dirs.cptr, wp.int32), put(dirs.cidx, wp.int32)
        self.d_conew = put(dirs.cw, wp.float32)
        if npq:             # the turns at points: the cone indices as uint16 (directions < 2^16)
            self.d_conei_f = put(np.asarray(dirs.cidx).astype(np.uint16), wp.uint16)
        if npq:         # each state's f w, its mean over the points; the turns read the fODFs themselves
            pf.tables(plist, self.d_evox, self.d_edir, self.d_efw)
            self.d_sf, self.d_rows, self.d_w = pf.sf, pf.rows, pf.w
            pf.release()
            del pf
            stage("fODF weights")
        self.d_gptr, self.d_land = put(geo["gptr"], wp.int32), put(geo["land"], v3i)
        self.d_A = put(geo["A"], K.mat10)
        self.d_AT = put(np.transpose(geo["A"], (0, 2, 1)), K.mat10)
        self.d_amass = put(geo["a"], K.vec10)
        self.d_cptr, self.d_cell = put(geo["cptr"], wp.int32), put(geo["cell"], v3i)
        self.d_Wc, self.d_Bc = put(geo["W"], K.mat10), put(geo["B"], K.vec10)
        self.d_omega = put(dirs.v.astype(np.float32), v3)
        self.d_fvox = put(cat[0].astype(np.int32), wp.int32)
        self.d_fgv = put(cat[1].reshape(-1, 3).astype(np.int32), v3i)
        self.d_fax, self.d_fsg = put(cat[2].astype(np.int32), wp.int32), put(cat[3].astype(np.int32), wp.int32)
        if not self.stop:
            self.d_stopq = wp.zeros((1, 1), dtype=wp.uint8, device=dev)
        self.use_stop = int(self.stop)
        self.nblk = 65536 if dev.is_cuda else 64
        self.movie = None                # a SolveMovie recording the solves (mpat.solvemovie), or None
        self.live_view = None            # an mpat.live.LiveView drawing the bundles as they are solved, or None
        self.interleave = False          # bundle: each forward and its backward a step of each in turn
        self.flowlines = False           # bundle: keep its current (self.flow; channels.bundles: self.flows)
        self.flow = None
        self.flows = {}
        stage("upload")
        if not getattr(Galerkin, "_kernels_on", {}).get(str(dev)):
            log.info("galerkin: loading the kernels on %s (the first run compiles them, a minute or two; then cached)",
                     dev)
            for mod in K.MODULES:
                wp.load_module(mod, device=dev)
            Galerkin._kernels_on = {**getattr(Galerkin, "_kernels_on", {}), str(dev): True}
            stage("kernels")
        log.info("galerkin setup: %s", ", ".join(stages))
        log.info("galerkin on %s: %d white-matter voxels (%s mm), %d directions (sphere %s, %.1f per "
                 "turn within %g deg), step %.3g mm; fODF support %.0f%% (%d states); %.1f pieces per step "
                 "(at most %d); walkers land in %.0f%% of (voxel, direction) (%.0f%% with fODF in the cone); %d launch "
                 "faces; about %.1f GB per round of a bundle; "
                 "set up in %.1fs", dev, Nv, "x".join(f"{z:g}" for z in zooms), M, cfg.sphere,
                 (dirs.cptr[1:] - dirs.cptr[:-1]).mean(), cfg.angle, smm, 100.0 * P / (Nv * M), P,
                 self.npieces.mean(), self.npieces.max(), 100 * self.landing_share[0], 100 * self.landing_share[1],
                 self.nfaces, self.need(Nv, M, P, Lt, geo) / 1e9, time.time() - t0)

    def need(self, Nv, M, P, Lt, geo):
        """Device bytes a round of a bundle (one channel) needs at the peak: the lookups (states and
        landings by voxel and direction), the pieces, the density by direction, two state arrays
        (forward: the walkers, stepped in place, and their sum over the steps; backward: the
        importance and that sum) and the turns' buffer (the landings; with slabs, the ring of 3
        slabs' landings)."""
        return (12.0 * Nv * M + 16.0 * P + 12.0 * Lt + sum(v.nbytes for v in geo.values()) * 1.2 + 4.0 * Nv * M
                + 2 * 40.0 * P + 40.0 * getattr(self, "W", Lt) + 8.0 * self.V * 3
                + (4.0 * (P + Lt) + 6.0 * Nv * M if self.points else 0.0))

    def release(self):
        """Free the device arrays."""
        for k in [k for k in vars(self) if k.startswith("d_")]:
            setattr(self, k, None)

    # -------------------------------------------------------------- what the solves share
    # The solves themselves are mpat.channels.Batch's: many at once on this model, a channel each
    # (one solve: a batch of one).
    def _flow(self, J, density, tv, kl, what):
        """The bundle's current (mpat.flowlines), after its rounds: ``J`` (Nv, 3), every round's
        density per heading x the heading summed over headings, each pointed from the launch end
        ``kl`` (the smaller) to the other (its partner, ``tv``; the array's axes, mm), and the
        bundle's density (V): the same walkers, the same density map the lines are fitted to."""
        shape, V = self.shape, self.V
        Jv = np.zeros((V, 3), np.float32)
        Jv[self.lin] = J
        launch = np.zeros(V, bool)
        launch[np.asarray(kl, bool)] = True
        log.info("%s: its current kept (flowlines)", what)
        return dict(density=np.asarray(density, np.float32).reshape(shape), current=Jv.reshape(shape + (3,)),
                    launch=launch.reshape(shape), target=(np.asarray(tv) > 0).reshape(shape))

    # With the turns at points the voxels are in slabs along one axis (_slabs), and a step goes
    # slab by slab, in place: forward, slab n's landings are gathered (the shift) while slab n - 1
    # is turned; backward, slab n is turned while slab n - 1's states gather from the landings of
    # n - 2 .. n.  Every slab is as thick as a step reaches, so nothing is read after it is
    # overwritten, and the landings' buffer is a ring of W rows (3 slabs; landing l in row l % W)
    # instead of all Lt of them: the same arithmetic, a third less memory.
    def _vslab(self, n):
        return (0, self.Nv) if n is None else (int(self.vslab[n]), int(self.vslab[n + 1]))

    def _pslab(self, n):
        return (0, self.P) if n is None else (int(self.pslab[n]), int(self.pslab[n + 1]))

    def _replay(self, graphs, parity, fn, *args):
        """fn(*args), as a CUDA graph replayed after its first (compiling) call."""
        wp = self.wp
        if not self.graphs:
            fn(*args)
            return
        if graphs[parity] is None:
            if graphs.get("warm") is None:
                fn(*args)                     # compiles the kernels
                graphs["warm"] = True
                return
            with wp.ScopedCapture(device=self.dev) as cap:
                fn(*args)
            graphs[parity] = cap.graph
        wp.capture_launch(graphs[parity])

    # -------------------------------------------------------------- seeded walkers
    def seeded(self, seeds, targets, allowed=None, weights=None, both=True, what="seeds", density=False):
        """Walkers started at points inside the white matter, as a seeded tracker starts them.

        ``seeds``: (n, 3) voxel coordinates (voxel centers at integers).  Each seed heads m with
        probability f(m) w(m) / (the sum over its allowed directions), f its voxel's fODF (the turn's
        weights; with points, the fODF at the seed itself); ``allowed``: an (n, M) bool of the directions a seed may start in (default all
        with fODF).  ``weights``: per seed (default 1).  ``targets``: a list of (X, Y, Z) masks of
        voxels a walker may leave the white matter into.

        Returns a dict:
        ends:   (T,) the walkers expected to end in each target;
        pairs:  (T, T) if ``both``: walkers in pairs, a seed's second heading the opposite way (as a
                bidirectional streamline): [i, j] = the expected pairs whose first half ends in
                target i and second in j (a streamline joining i and j is [i, j] + [j, i]);
        ends_reverse: (T,) as ends, for walkers heading the reverse of the first ones (a bidirectional
                streamline's second half);
        seed_ends: (n, T) each seed's share of ends (rows of seeds outside the white matter: 0);
        check:  (T,) |ends from the backward solves - ends counted by the forward| / the latter;
        seeds_used, steps, info.
        One forward solve (from all the seeds: it sets how many steps the backward ones take) and
        one backward solve per target (mpat.channels.Batch, a channel each, one at a time); each
        holds one state on the device (the forward tallies where its walkers leave step by step),
        so seeds fit where a bundle (two) may not.
        ``density``: one more forward, from both halves of every seed at once (the first heading
        and its reverse), its walkers tallied per voxel step by step (still one state):
        visits: (X, Y, Z) its expected step starts per voxel (times the step: path length; the seed
                counts once per half);
        ends_both: (T,) its walkers ending in each target, counted forward (= ends + ends_reverse
                up to tol)."""
        from .channels import Batch

        dirs = self.dirs
        seeds = np.asarray(seeds, np.float64).reshape(-1, 3)
        n = len(seeds)
        weights = np.ones(n) if weights is None else np.asarray(weights, np.float64)
        g = seeds + 0.5                                 # the voxels' frame: voxel i spans [i, i + 1)
        vox = np.floor(g).astype(np.int64)
        ok = np.all((vox >= 0) & (vox < np.asarray(self.shape)), axis=1)
        vid = self.d_vid.numpy()
        dv = np.full(n, -1, np.int64)
        dv[ok] = vid[tuple(vox[ok].T)]
        use = dv >= 0
        phi = basis(g - vox)                            # (n, 10): a point seed's coefficients per unit weight
        eidx = self.d_eidx.numpy()                       # (M, Nv)
        efw = self.d_efw.numpy()[:, 0]                   # (P,)
        rev = dirs.rev
        fpt = None
        if self.points:                                  # points: the fODF at the seed itself (as DIPY)
            fpt = np.zeros((n, dirs.M), np.float32)
            fpt[use] = point_fodf(*self._raw, seeds[use], dirs) * dirs.w.astype(np.float32)[None, :]
        lost_mass = 0.0
        sid, pst, pre, prob = [], [], [], []           # per seed state: seed, its state, its reverse's, probability
        for k in np.flatnonzero(use):
            ps = eidx[:, dv[k]]
            m = np.flatnonzero(ps >= 0)
            if allowed is not None:
                m = m[np.asarray(allowed[k], bool)[m]]
            if fpt is not None:          # directions with fODF at the seed but no state (none at the voxel's points)
                al = np.ones(dirs.M, bool) if allowed is None else np.asarray(allowed[k], bool)
                tot = float(fpt[k][al].sum())
                if tot > 0:
                    lost_mass += weights[k] * (1.0 - float(fpt[k][m].sum()) / tot)
            if not len(m):
                use[k] = False
                continue
            fw = (fpt[k, m] if fpt is not None else efw[ps[m]]).astype(np.float64)
            if not fw.sum() > 0:
                use[k] = False
                continue
            sid.append(np.full(len(m), k))
            pst.append(ps[m])
            pre.append(eidx[rev[m], dv[k]])
            prob.append(weights[k] * fw / fw.sum())
        if not sid:
            raise ValueError(f"{what}: no seed in the white matter with a direction to start in")
        sid, pst, pre, prob = map(np.concatenate, (sid, pst, pre, prob))
        log.info("%s: %d of %d seeds in the white matter, %d starting states; %d target(s)", what, int(use.sum()), n,
                 len(sid), len(targets))
        x0 = np.zeros((self.P, 10), np.float32)
        np.add.at(x0, pst, (prob[:, None] * phi[sid]).astype(np.float32))
        bt = Batch(self, 1)
        try:
            _, exits, nsteps, inf_f = bt.forward(x0=bt.state(x0), what=what + " forward", keep_sum=False)
            del x0
            if inf_f[0] is None:
                raise ValueError(f"{what}: no walkers")
            exits, nsteps, inf_f = exits[0], int(nsteps[0]), inf_f[0]
            T = len(targets)
            vals = np.zeros((T, len(sid)))
            rvals = np.zeros((T, len(sid)))
            fwd_ends, info_b = np.zeros(T), []
            for t, tm in enumerate(targets):
                tm = np.asarray(tm, np.float32)
                fwd_ends[t] = float((exits * tm.ravel()).sum())
                gg, ib_ = bt.backward(bt.grids([tm]), [nsteps], f"{what} backward {t + 1}/{T}")
                gh = gg.numpy().reshape(self.P, 10)
                del gg
                vals[t] = np.einsum("ij,ij->i", gh[pst].astype(np.float64), phi[sid])
                have = pre >= 0
                rvals[t, have] = np.einsum("ij,ij->i", gh[pre[have]].astype(np.float64), phi[sid[have]])
                del gh
                info_b.append(ib_[0])
            visits = ends_both = None
            if density:
                xb = np.zeros((self.P, 10), np.float32)
                np.add.at(xb, pst, (prob[:, None] * phi[sid]).astype(np.float32))
                have = pre >= 0
                np.add.at(xb, pre[have], (prob[have, None] * phi[sid[have]]).astype(np.float32))
                _, exits2, _, inf_d = bt.forward(x0=bt.state(xb), what=what + " forward, both halves",
                                                 keep_sum=False, visits=True)
                del xb
                if inf_d[0] is not None:
                    visits = inf_d[0].pop("visits", None)
                    ends_both = np.array([float((exits2[0] * np.asarray(tm, np.float32).ravel()).sum())
                                          for tm in targets])
        finally:
            bt.release()
        ends = vals @ prob
        seed_ends = np.zeros((n, len(targets)))
        np.add.at(seed_ends, sid, (vals * prob).T)
        out = dict(ends=ends, ends_reverse=rvals @ prob, seed_ends=seed_ends, seeds_used=int(use.sum()),
                   steps=nsteps,
                   check=np.abs(ends - fwd_ends) / np.maximum(fwd_ends, 1e-300),
                   info=dict(forward=inf_f, backward=info_b, seed_mass_without_state=lost_mass))
        if both:
            out["pairs"] = (vals * prob) @ rvals.T
        if density:
            out["visits"], out["ends_both"] = visits, ends_both
        log.info("%s: expected ends %s; backward vs forward %.1e", what, np.array2string(ends, precision=4),
                 float(out["check"].max()))
        return out

    # -------------------------------------------------------------- bundles
    def bundle(self, spec, max_batch=None):
        """One bundle: ``spec`` as mpat.afq.bundle_specs gives it (name; include, a list of
        masks; exclude, start, end: masks or None).  Returns a TransportResult
        (mpat.channels.bundles: its rounds -- avoid set x end kind -- as channels of a batch, as
        many as fit on the device or ``max_batch``; 1: one round after the other).

        Optional, to launch walkers from one end only: ``launch``, a mask (walkers are launched only
        from the end voxels in it, e.g. ``end``; the bundle is then the walkers launched there that
        end in the other end, not both ways), and ``launch_dir``, a vector in voxel axes (walkers
        are launched only in the directions with a positive component along it)."""
        from . import channels

        res = channels.bundles(self, [spec], max_batch=max_batch)[0]
        self.flow = self.flows.pop(spec["name"], None) if self.flowlines else None
        return res

    # -------------------------------------------------------------- bundles from seeds (pyAFQ's seeding)
    def _starts(self, seeds, sidx, peak, chunk=200000):
        """The first headings of seeded streamlines, as pyAFQ's GPU tracker starts them: streamline i
        from seed ``sidx[i]`` along peak direction ``peak[i]`` (an index of the directions); its half
        2i heads within the cone of the peak, its half 2i + 1 within the cone of the reverse, each
        drawing its direction as a turn does there (f w over the cone's directions; with points, f at
        the seed itself).  The halves draw independently.  Returns a dict: per half h, ``hseed`` its
        seed and ``hlin`` its seed's voxel (flat index; -1 outside the grid); per (half, direction)
        entry ``eh`` its half, ``inv`` its state as an index of ``uniq`` and ``prob``; ``phi`` the
        seeds' coefficients (n, 10); ``lost`` the seeds' heading mass with fODF at the seed but no
        state."""
        dirs = self.dirs
        seeds = np.asarray(seeds, np.float64).reshape(-1, 3)
        n = len(seeds)
        g = seeds + 0.5                                 # the voxels' frame: voxel i spans [i, i + 1)
        vox = np.floor(g).astype(np.int64)
        inb = np.all((vox >= 0) & (vox < np.asarray(self.shape)), axis=1)
        vid = self.d_vid.numpy()
        dv = np.full(n, -1, np.int64)
        dv[inb] = vid[tuple(vox[inb].T)]
        slin = np.full(n, -1, np.int64)
        slin[inb] = np.ravel_multi_index(tuple(vox[inb].T), self.shape)
        phi = basis(g - vox)
        sidx, peak = np.asarray(sidx, np.int64), np.asarray(peak, np.int64)
        hseed = np.repeat(sidx, 2)
        hcen = np.stack([peak, dirs.rev[peak]], 1).ravel()
        nh = len(hseed)
        eidx = self.d_eidx.numpy()
        efw = None if self.points else self.d_efw.numpy()[:, 0]
        cptr, cidx = dirs.cptr.astype(np.int64), dirs.cidx.astype(np.int64)
        cnt = cptr[1:] - cptr[:-1]
        w = dirs.w.astype(np.float32)
        lost = 0.0
        EH, LIN, PR = [], [], []
        for a in range(0, nh, chunk):
            h = np.arange(a, min(a + chunk, nh))
            h = h[dv[hseed[h]] >= 0]
            if not len(h):
                continue
            k = cnt[hcen[h]]
            eh = np.repeat(h, k)
            pos = np.arange(int(k.sum())) - np.repeat(np.cumsum(k) - k, k)
            m = cidx[np.repeat(cptr[hcen[h]], k) + pos]
            s = hseed[eh]
            st = eidx[m, dv[s]].astype(np.int64)
            if self.points:                          # the fODF at the seed itself (as DIPY / cuslines)
                us, row = np.unique(s, return_inverse=True)
                F = point_fodf(*self._raw, np.asarray(seeds)[us], dirs)
                fall = (F[row, m] * w[m]).astype(np.float64)
                fw = np.where(st >= 0, fall, 0.0)
                hl = eh - a
                tall = np.bincount(hl, fall, minlength=chunk)
                tin = np.bincount(hl, fw, minlength=chunk)
                have = tall > 0
                lost += float((1.0 - tin[have] / tall[have]).sum())
            else:
                fw = np.zeros(len(st))
                ok = st >= 0
                fw[ok] = efw[st[ok]]
            keep = fw > 0
            eh, st, s, fw = eh[keep], st[keep], s[keep], fw[keep]
            tot = np.bincount(eh - a, fw, minlength=chunk)
            EH.append(eh.astype(np.int32))
            LIN.append(st)
            PR.append((fw / tot[eh - a]).astype(np.float32))
        eh = np.concatenate(EH) if EH else np.zeros(0, np.int32)
        lin = np.concatenate(LIN) if LIN else np.zeros(0, np.int64)
        prob = np.concatenate(PR) if PR else np.zeros(0, np.float32)
        del EH, LIN, PR
        uniq, inv = np.unique(lin, return_inverse=True)
        used = np.zeros(nh, bool)
        used[eh] = True
        return dict(n=n, nh=nh, hseed=hseed, hlin=slin[hseed], eh=eh, inv=inv.astype(np.int32), uniq=uniq,
                    prob=prob, phi=phi, lost=lost, used=used, in_wm=int((dv >= 0).sum()))

    @staticmethod
    def _chunks(n, size=1 << 22):
        return ((a, min(a + size, n)) for a in range(0, n, size))

    def _start_values(self, st, gh):
        """What each half of ``_starts`` is worth under the backward solve ``gh`` (host, (P, 10)):
        sum over its directions of prob x the state's importance at the seed.  (nh,)."""
        Gu = gh.reshape(-1, 10)[st["uniq"]].astype(np.float64)
        out = np.zeros(st["nh"])
        eh, inv, prob, phi, hseed = st["eh"], st["inv"], st["prob"], st["phi"], st["hseed"]
        for a, b in self._chunks(len(eh)):
            val = prob[a:b] * np.einsum("ij,ij->i", Gu[inv[a:b]], phi[hseed[eh[a:b]]])
            out += np.bincount(eh[a:b], val, minlength=st["nh"])
        return out

    def _start_state(self, st, weight):
        """The walkers of ``_starts``' halves, half h weighted by ``weight[h]``, as a state (P, 10) on the host."""
        nu = len(st["uniq"])
        acc = np.zeros((nu, 10))
        eh, inv, prob, phi, hseed = st["eh"], st["inv"], st["prob"], st["phi"], st["hseed"]
        for a, b in self._chunks(len(eh)):
            c = (np.asarray(weight, np.float64)[eh[a:b]] * prob[a:b])[:, None] * phi[hseed[eh[a:b]]]
            for j in range(10):
                acc[:, j] += np.bincount(inv[a:b], c[:, j], minlength=nu)
        x0 = np.zeros((self.P, 10), np.float32)
        x0[st["uniq"]] = acc
        return x0

    def seeded_bundle(self, spec, seeds, starts):
        """One bundle from streamlines seeded as pyAFQ seeds them (its GPU tracker, cuslines): from
        each seed (``seeds``, (n, 3) voxel coordinates, centers at integers) one streamline per peak
        of the fODF there (``starts``: (seed index, peak direction index) per streamline, as
        seed_peaks gives them), its two halves heading within the cone of the peak and of its
        reverse, drawn independently.  The bundle is the streamlines whose two ends meet ``spec``'s
        end rule (as bundle's: start / end ROIs; include ROIs by inclusion-exclusion over avoid sets;
        a streamline through an excluded voxel, its seed's included, is out).  Returns a
        TransportResult: density and ends as bundle's, of the expected streamlines in the bundle;
        seed_prob per seed voxel, the share of its streamlines in the bundle.

        Solves (mpat.channels.Batch, a channel each, one at a time: a state or two on the device):
        one forward from every half (it sets the backward solves' steps), then per avoid set
        a backward per end kind (each half's chance to end in it) and per end kind a forward from the
        halves weighted by their partner's chance to end in a matching kind, its density with the
        backward of what ending in each voxel is worth (the halves draw independently, so a pair's
        chance is the product)."""
        from .channels import Batch

        wp, dev, dirs, V = self.wp, self.dev, self.dirs, self.V
        t0 = time.time()
        name = spec["name"]

        def flat(m):
            return None if m is None else np.asarray(m, bool).ravel()

        exc = flat(spec.get("exclude"))
        exc = np.zeros(V, bool) if exc is None else exc
        inc = [flat(m) for m in spec.get("include", ())]
        a_valid = self.valid & ~exc
        kinds, coup, rule = _endpoint_kinds(a_valid, flat(spec.get("start")), flat(spec.get("end")))
        nK = len(kinds)
        subsets = [T for r in range(len(inc) + 1) for T in combinations(range(len(inc)), r)]
        sidx, peak = starts
        st = self._starts(seeds, sidx, peak)
        nh, ns = st["nh"], st["nh"] // 2
        hlin = st["hlin"]
        log.info("%s (seeded): %s; %d of %d seeds in this white matter, %d streamlines (%d halves with a heading, "
                 "%d entries); %d include ROI(s) -> %d avoid set(s) x %d end kind(s)", name, rule, st["in_wm"],
                 st["n"], ns, int(st["used"].sum()), len(st["eh"]), len(inc), len(subsets), nK)

        def out_of(avoid):            # halves whose seed is in ``avoid`` (or off the grid): none of theirs count
            o = hlin < 0
            o[hlin >= 0] = avoid[hlin[hlin >= 0]]
            return o

        by_imp = self.cfg.until != "walkers" or self.cfg.prune > 0     # the partner forwards steered by importance
        state_bytes = 40.0 * self.P
        ends, good_seed = np.zeros(V), np.zeros(V)
        count_seed = np.zeros(V)
        np.add.at(count_seed, hlin[0::2][hlin[0::2] >= 0], 1.0)
        expected, check, solves = 0.0, [], []
        rho = wp.zeros((1, dirs.M, self.Nv), dtype=wp.float32, device=dev)
        z0 = np.zeros(1, np.int32)                 # (the one pair: channel 0 with itself, into slot 0)
        bt = None
        try:
            keep0 = (~out_of(exc) & st["used"]).astype(np.float64)
            fw0 = None
            vn = None                    # prune: the all-halves walkers' visits per state (in norm), for the backwards
            if keep0.any():
                bt = Batch(self, 1, avoid=[exc])
                if self.cfg.prune > 0:
                    vn = wp.zeros((self.P, 1), dtype=wp.float32, device=dev)
                fw0 = bt.forward(x0=bt.state(self._start_state(st, keep0)), what=f"{name} seeds forward (all halves)",
                                 keep_sum=False, vn=vn,
                                 targets=[[(f"end kind {k + 1}", kinds[k] & ~exc) for k in range(nK)]])
                bt.release()
            if fw0 is not None and fw0[3][0] is not None:
                exits0, nsteps, inf0 = fw0[1][0], int(fw0[2][0]), fw0[3][0]
                arr0 = [float((exits0 * (kinds[k] & ~exc)).sum()) for k in range(nK)]      # each end kind's arrivals
                solves.append(dict(avoid=[], kind=0, forward=inf0, backward=None))
                plan = sum(int((k & ~self._avoid_of(exc, inc, T)).any()) for T in subsets for k in kinds)
                done = 0
                for T in subsets:
                    sign = (-1.0) ** len(T)
                    avoid = self._avoid_of(exc, inc, T)
                    bt = Batch(self, 1, avoid=[avoid])
                    keep = (~out_of(avoid)).astype(np.float64)
                    kb_ = np.stack([k & ~avoid for k in kinds])
                    tag = f" avoiding include {', '.join(str(i + 1) for i in T)}" if T else ""
                    Vk = np.zeros((nK, nh))
                    gh = [None] * nK
                    for k in range(nK):
                        if not kb_[k].any():
                            continue
                        done += 1
                        g, inf_b = bt.backward(bt.grids([kb_[k]]), [nsteps],
                                               f"[{done}/{plan}] {name}{tag}, end kind {k + 1}/{nK} backward",
                                               prune=(vn, self.cfg.prune, arr0[k])
                                               if vn is not None and arr0[k] > 0 else None)
                        gh[k] = g.numpy().reshape(self.P, 10)
                        del g
                        Vk[k] = self._start_values(st, gh[k]) * keep
                        solves.append(dict(avoid=[i + 1 for i in T], kind=k + 1, forward=None, backward=inf_b[0]))
                        if not T:                          # every half counted where it ends and at its start
                            a, b = Vk[k] @ keep0, float((exits0 * kb_[k]).sum())
                            check.append(abs(a - b) / max(abs(a), abs(b), 1e-300))
                    VA, VB = Vk[:, 0::2], Vk[:, 1::2]
                    pair = np.einsum("ki,kl,li->i", VA, coup, VB)        # each streamline's chance, both ends
                    expected += sign * float(pair.sum())
                    np.add.at(good_seed, hlin[0::2][hlin[0::2] >= 0], sign * pair[hlin[0::2] >= 0])
                    for col in range(nK):
                        tv = (coup[:, col][:, None] * kb_).sum(0)            # what a half's end is worth ...
                        if not tv.any():
                            continue
                        W = np.empty(nh)                                   # ... given its partner ends in col
                        W[0::2], W[1::2] = VB[col], VA[col]
                        W *= keep
                        if not np.any(W != 0):
                            continue
                        gl = None                                          # its backward: sum of the kinds'
                        for k in range(nK):
                            if coup[k, col] and gh[k] is not None:
                                part = gh[k] * np.float32(coup[k, col])
                                gl = part if gl is None else gl + part
                        g = None
                        steer = by_imp
                        if steer and dev.is_cuda and _settled_free(dev) < 1.1 * state_bytes + 2 * state_bytes:
                            steer = False                 # no room for the importance beside the walkers and their sum
                            log.warning("%s: too little GPU memory to steer this forward by its importance (until / "
                                        "prune): it runs as with until=walkers, prune=0", name)
                        if steer:                         # on the device before the forward: it steers it
                            g = bt.state(gl)
                        C, exits, _, inf_f = bt.forward(
                            x0=bt.state(self._start_state(st, W)),
                            what=f"{name}{tag}, halves whose partner ends in kind {col + 1}/{nK} forward",
                            targets=[[("their own ends", tv)]],
                            conn=(g, self.cfg.until, self.cfg.prune) if steer else None)
                        if inf_f[0] is None:
                            continue
                        if g is None:
                            g = bt.state(gl)
                        del gl
                        t1 = time.perf_counter()
                        bt.finish(g, bt.grids([tv]), C=C, pairs=(z0, z0, z0, [sign], z0, [1.0]), rho=rho,
                                  launches=False)
                        wp.synchronize_device(dev)
                        log.info("  bundle density in %s", _secs(time.perf_counter() - t1))
                        del g, C
                        into = tv * exits[0]
                        ends += sign * into
                        Gl = (coup[:, col][:, None] * Vk).sum(0)
                        a, b = float(W @ Gl), float(into.sum())
                        check.append(abs(a - b) / max(abs(a), abs(b), 1e-300))
                        solves.append(dict(avoid=[i + 1 for i in T], kind=col + 1, forward=inf_f[0], backward=None))
                    del gh
                    bt.release()
            del vn
            rho_h = rho.numpy()[0].T
        finally:
            if bt is not None:
                bt.release()
            del rho
        dens = rho_h.sum(1, dtype=np.float64)
        density = np.zeros(V, np.float32)
        density[self.lin] = np.clip(dens, 0, None)
        odf_ijk, odf_coef = visitation_odf(dirs, self.ijk, rho_h, dens)
        del rho_h
        seed = np.divide(good_seed, count_seed, out=np.zeros(V), where=count_seed > 0)
        info = dict(model="fixed-step walkers, Lagrange-Galerkin (mpat.galerkin): a quadratic density per voxel "
                          "and direction; streamlines seeded as pyAFQ's (one per fODF peak per seed, "
                          "halves within the cone of the peak and its reverse)",
                    config=self.cfg.key(), endpoint_rule=rule, step_mm=self.smm, step_voxels=self.step_vox,
                    white_matter_voxels=self.Nv, expected_bundle_streamlines=expected,
                    launched_walkers=float(ns),
                    seeding=dict(seeds=int(st["n"]), seeds_in_white_matter=int(st["in_wm"]), streamlines=int(ns),
                                 halves_with_a_heading=int(st["used"].sum()),
                                 seed_mass_without_state=float(st["lost"]),
                                 seedprob="P(a streamline seeded in this voxel is in the bundle)"),
                    endpoint_mass_check=float(ends.sum() / max(2 * expected, 1e-300)),
                    transport_identity=float(max(check) if check else 0.0),
                    n_solves=int(sum((s["forward"] is not None) + (s["backward"] is not None) for s in solves)),
                    n_columns=nK,
                    sweeps=int(sum((s["forward"] or {}).get("steps", 0) + (s["backward"] or {}).get("steps", 0)
                                   for s in solves)),
                    solves=solves, tolerance=self.cfg.tol,
                    negative_mass_before_clip=dict(density=float(-dens[dens < 0].sum()),
                                                   endpoints=float(-ends[ends < 0].sum())),
                    seconds=round(time.time() - t0, 1))
        log.info("%s (seeded): %.4g expected streamlines in the bundle (of %d); endpoint check %.4f, transport "
                 "identity %.1e; %d steps in %.0fs", name, expected, ns, info["endpoint_mass_check"],
                 info["transport_identity"], info["sweeps"], info["seconds"])
        shape = self.shape
        return TransportResult(name, density.reshape(shape), np.clip(ends, 0, None).astype(np.float32).reshape(shape),
                               np.clip(seed, 0, 1).astype(np.float32).reshape(shape), odf_ijk, odf_coef, info)

    @staticmethod
    def _avoid_of(exc, inc, T):
        avoid = exc.copy()
        for i in T:
            avoid |= inc[i]
        return avoid


def visitation_odf(dirs, ijk, rho_dir, dens, sh_order=8):
    """The bundle's walkers' directions where its density reaches ODF_FLOOR x its peak: SH
    coefficients (descoteaux07, legacy, symmetric), antipodally symmetrised, in path length per
    steradian, so that they integrate to the voxel's density."""
    from dipy.core.sphere import Sphere
    from dipy.reconst.shm import sh_to_sf_matrix

    top = dens.max() if dens.size else 0.0
    keep = np.flatnonzero(dens >= ODF_FLOOR * top) if top > 0 else np.zeros(0, np.int64)
    _, inv = sh_to_sf_matrix(Sphere(xyz=dirs.v), sh_order_max=sh_order, return_inv=True)
    g = np.clip(rho_dir[keep].astype(np.float64), 0, None) / dirs.w[None, :]
    g = 0.5 * (g + g[:, dirs.rev])
    c = g @ inv
    c00 = dens[keep] / (2 * np.sqrt(np.pi))
    c *= np.divide(c00, c[:, 0], out=np.zeros_like(c00), where=c[:, 0] > 0)[:, None]
    return ijk[keep], c.astype(np.float32)


def inward(seeds, inside, dirs, margin=0.0):
    """Which directions point into ``inside`` (a mask, e.g. the white matter) from each seed:
    those along which the distance to its edge grows (the distance transform's gradient,
    interpolated at the seed), by more than ``margin`` (a cosine).  For seeds in an end ROI that
    start toward the white matter: Galerkin.seeded(..., allowed=inward(...), both=False).
    (n, M) bool; a seed where the gradient vanishes allows every direction."""
    from scipy import ndimage as ndi

    inside = np.asarray(inside, bool)
    d = ndi.distance_transform_edt(inside) - ndi.distance_transform_edt(~inside)
    grad = np.stack(np.gradient(d), -1)
    pts = np.asarray(seeds, np.float64).reshape(-1, 3)
    gv = np.stack([ndi.map_coordinates(grad[..., k], pts.T, order=1, mode="nearest") for k in range(3)], -1)
    norm = np.linalg.norm(gv, axis=1, keepdims=True)
    gv = np.divide(gv, norm, out=np.zeros_like(gv), where=norm > 0)
    cos = gv @ np.asarray(dirs.v).T
    out = cos > margin
    out[norm[:, 0] == 0] = True
    return out


SEED_PEAK_THRESHOLD = 0.25      # pyAFQ's GPU tracker (cuslines): a seed's peaks above this x its largest ...
SEED_PEAK_SEPARATION = 45.0     # ... and at least this many degrees apart


def seeds_from_mask(mask, count, rng=0):
    """``count`` seeds in ``mask`` as DIPY's random_seeds_from_mask(seed_count_per_voxel=False), which
    pyAFQ uses for random seeds: each voxel count // voxels seeds, the remaining count % voxels in as
    many voxels drawn without replacement, each seed uniform in its voxel.  (count, 3) voxel
    coordinates (centers at integers)."""
    where = np.argwhere(np.asarray(mask, bool))
    nv, count = len(where), int(count)
    if nv == 0:
        raise ValueError("the seed mask is empty")
    if count < 1:
        raise ValueError("the seed count must be positive")
    r = np.random.default_rng(rng)
    q, extra = divmod(count, nv)
    vox = np.concatenate([np.repeat(where, q, axis=0), where[r.choice(nv, extra, replace=False)]])
    return vox + r.random(vox.shape) - 0.5


def seed_peaks(sh, seeds, sphere="symmetric362", relative=SEED_PEAK_THRESHOLD, separation=SEED_PEAK_SEPARATION,
               chunk=50000, what="seed"):
    """The streamlines pyAFQ's GPU tracker starts at each seed: one per peak of the fODF there (clipped
    at 0, interpolated trilinearly from the 8 voxel centers around the seed, values below
    PMF_THRESHOLD x its maximum zeroed: point_fodf), as DIPY's peak_directions finds them on
    ``sphere`` (above ``relative`` x the largest, ``separation`` degrees apart, a direction and its
    reverse one).  Returns (seed index, peak direction index) per streamline: Galerkin.seeded_bundle's
    ``starts``."""
    from dipy.core.sphere import Sphere
    from dipy.data import get_sphere
    from dipy.direction.peaks import peak_directions

    sp = sphere if isinstance(sphere, Sphere) else get_sphere(name=sphere)
    dirs = Directions(sp)
    sh = np.asarray(sh)
    seeds = np.asarray(seeds, np.float64).reshape(-1, 3)
    shape = sh.shape[:3]
    vox = np.floor(seeds + 0.5).astype(np.int64)
    ok = np.all((vox >= 0) & (vox < np.asarray(shape)), axis=1)
    sid, pk = [], []
    t0, last = time.perf_counter(), time.perf_counter()
    for a in range(0, len(seeds), chunk):
        idx = np.arange(a, min(a + chunk, len(seeds)))
        idx = idx[ok[idx]]
        if not len(idx):
            continue
        sf, rows = raw_sf(sh, np.unique(vox[idx], axis=0), shape, dirs)
        F = point_fodf(sf, rows, seeds[idx], dirs, normalise=False)
        del sf, rows
        for j, f in zip(idx, F):
            if not f.max() > 0:
                continue
            _, _, p = peak_directions(f.astype(np.float64), sp, relative_peak_threshold=relative,
                                      min_separation_angle=separation)
            sid.extend([j] * len(p))
            pk.extend(p)
        if time.perf_counter() - last > LOG_SECONDS:
            last = time.perf_counter()
            log.info("  %s peaks: %d of %d %ss (%s)", what, idx[-1] + 1, len(seeds), what, _secs(last - t0))
    sid, pk = np.asarray(sid, np.int64), np.asarray(pk, np.int64)
    log.info(f"{what} peaks: %d streamlines from %d {what}s (%.2f per {what}; relative threshold %g, %g deg apart) "
             "in %s",
             len(sid), len(seeds), len(sid) / max(len(seeds), 1), relative, separation,
             _secs(time.perf_counter() - t0))
    return sid, pk


SHARED_DOMAIN = 0.85     # a bundle whose exclusions leave more of the white matter than this uses the whole
                         # (run's batches: bundles share a model of which each one's own voxels are this much)


class _Bits:
    """A boolean array packed to bits (run keeps the bundles' specs until their batch)."""

    __slots__ = ("bits", "shape")

    def __init__(self, a):
        self.shape, self.bits = a.shape, np.packbits(a, axis=None)

    def array(self):
        return np.unpackbits(self.bits, count=int(np.prod(self.shape))).astype(bool).reshape(self.shape)


def _pack(v):
    if isinstance(v, np.ndarray) and v.dtype == bool:
        return _Bits(v)
    if type(v) in (list, tuple):
        return type(v)(_pack(a) for a in v)
    return v


def _unpack(v):
    if isinstance(v, _Bits):
        return v.array()
    if type(v) in (list, tuple):
        return type(v)(_unpack(a) for a in v)
    return v


def _pack_spec(spec):
    return {k: _pack(v) for k, v in spec.items()}


def _unpack_spec(spec):
    return {k: _unpack(v) for k, v in spec.items()}


def _join(groups, spec, i, transient):
    """run's batches: bundle ``i`` (its spec packed) into ``groups`` (dicts: region, the fewest
    voxels a member's exclusions leave it, items).  As Bundles._voxels, a bundle is solved on a
    model of which its own voxels are more than SHARED_DOMAIN: one that excludes little goes with
    the others on all of the white matter (region None), any other into the first group whose
    voxels, with its own, keep that for each member (a bundle kept to one side: with the others on
    that hemisphere), else a new one.  Exact: on a model of more voxels a bundle's exclusions are
    its channels' (mpat.channels)."""
    item = (_pack_spec(spec), i)
    exc = spec.get("exclude")
    dom = transient if exc is None else transient & ~np.asarray(exc, bool)
    n, total = int(dom.sum()), int(transient.sum())
    if exc is None or n > SHARED_DOMAIN * total or n == 0:
        for g in groups:
            if g["region"] is None:
                g["items"].append(item)
                return
        groups.append(dict(region=None, fewest=total, items=[item]))
        return
    for g in groups:
        if g["region"] is None:
            continue
        both = g["region"] | dom
        if SHARED_DOMAIN * int(both.sum()) < min(g["fewest"], n):
            g.update(region=both, fewest=min(g["fewest"], n))
            g["items"].append(item)
            return
    groups.append(dict(region=dom, fewest=n, items=[item]))


class Bundles:
    """Bundles, each solved on the white matter its exclusions leave it -- for a bundle kept to one
    side, a hemisphere: about half the work -- with the same results, since a walker entering an
    excluded voxel is lost either way (bundles that exclude little share one model of all of the
    white matter).  ``bundle(spec)`` as Galerkin's."""

    def __init__(self, sh, zooms, transient, absorb, cfg, device=None, graphs=None, verbose=False, log_every=None,
                 stop_map=None):
        self.args = (sh, zooms, np.asarray(transient, bool), absorb)
        self.cfg, self.device, self.graphs = cfg, device, graphs
        self.kw = dict(verbose=verbose, log_every=log_every, stop_map=stop_map)
        self.whole = None
        self.movie = None                # a SolveMovie for the next bundle (its models record into it)
        self.live_view = None            # an mpat.live.LiveView its models draw into
        self.interleave = False          # each forward and its backward together (Galerkin.interleave)
        self.flowlines = False           # Galerkin.flowlines for its models; their last flow in self.flow
        self.flow = None
        self.seeding = None              # (seeds, starts): every bundle from these seeded streamlines
                                         # (Galerkin.seeded_bundle; seeds_from_mask, seed_peaks), not launches

    def _solve(self, model, spec):
        model.movie, model.live_view, model.interleave = self.movie, self.live_view, self.interleave
        model.flowlines, model.flow = self.flowlines and self.seeding is None, None
        try:
            if self.seeding is None:
                return model.bundle(spec)
            return model.seeded_bundle(spec, *self.seeding)
        finally:
            self.flow = model.flow
            model.movie, model.live_view, model.interleave = None, None, False
            model.flowlines, model.flow = False, None

    def _model(self, cfg, region=None):
        sh, zooms, transient, absorb = self.args
        return Galerkin(sh, zooms, transient, absorb, cfg, device=self.device, graphs=self.graphs, region=region,
                        **self.kw)

    def _near_ends(self, spec):
        """spec["soft_max_len"] (mm, > 0): the voxels within that distance of both its start and its
        end ROI -- every point of a streamline no longer than that, from one to the other, is (a soft
        maximum length: walkers leaving them are lost, longer paths within them still count).  None
        without it; a ValueError if the bundle has no start or no end voxel."""
        L = float(spec.get("soft_max_len") or 0.0)
        if L <= 0:
            return None
        from scipy import ndimage as ndi

        sh, zooms, transient = self.args[:3]
        shape = transient.shape
        near = None
        for key in ("start", "end"):
            m = spec.get(key)
            m = None if m is None else np.asarray(m, bool).reshape(shape)
            if m is None or not m.any():
                raise ValueError(f"{spec['name']}: a soft maximum length ({L:g} mm) needs a start and an end ROI, and "
                                 f"its {key} ROI has no voxels")
            d = ndi.distance_transform_edt(~m, sampling=np.asarray(zooms, float)) <= L
            near = d if near is None else near & d
        return near

    def _voxels(self, spec, near=None):
        """The voxel model for a bundle, and whether it is the bundle's own (to release).  ``near``:
        _near_ends' voxels, the only ones it walks in."""
        transient = self.args[2]
        exc = spec.get("exclude")
        reg = transient if exc is None else transient & ~np.asarray(exc, bool)
        n, total = int(reg.sum()), int(transient.sum())
        if near is not None:
            reg = reg & near
            log.info("%s: within %g mm of both its start and its end ROI (soft maximum length): %d of the %d "
                     "white-matter voxels%s", spec["name"], float(spec["soft_max_len"]), int(reg.sum()), n,
                     "" if exc is None else " its exclusions leave it")
            if not reg.any():
                raise ValueError(f"{spec['name']}: no white matter within {float(spec['soft_max_len']):g} mm of both "
                                 f"its start and its end ROI")
            return self._model(self.cfg, reg), True
        if exc is None or n > SHARED_DOMAIN * total or n == 0:
            if self.whole is None:
                self.whole = self._model(self.cfg)
            return self.whole, False
        log.info("%s: solved on the %d white-matter voxels its exclusions leave it (of %d)", spec["name"], n, total)
        return self._model(self.cfg, reg), True

    def bundle(self, spec):
        near = self._near_ends(spec)
        model, own = self._voxels(spec, near)
        try:
            res = self._solve(model, spec)
        finally:
            if own:
                model.release()
        if near is not None:
            res.info["soft_max_len"] = float(spec["soft_max_len"])
        return res

    def release(self):
        if self.whole is not None:
            self.whole.release()


def _seeding(seed_mask, sh_img, sh, transient, sphere, count, threshold, rng):
    """run's seed_mask: the seeds (those in the white matter) and their streamlines' starts."""
    img = seed_mask if hasattr(seed_mask, "affine") else nib.load(str(seed_mask))
    if tuple(img.shape[:3]) != tuple(sh_img.shape[:3]) or not np.allclose(img.affine, sh_img.affine, atol=1e-4):
        raise ValueError(f"the seed mask's grid ({tuple(img.shape[:3])}, affine\n{img.affine}) is not the fODF's "
                         f"({tuple(sh_img.shape[:3])}, affine\n{sh_img.affine}): resample it first")
    data = np.asarray(img.dataobj)
    if data.ndim > 3:
        data = data.reshape(data.shape[:3] + (-1,))[..., 0]
    mask = data > threshold
    seeds = seeds_from_mask(mask, count, rng)
    vox = np.floor(seeds + 0.5).astype(np.int64)
    inwm = np.asarray(transient, bool)[tuple(vox.T)]
    log.info("seeds: %d in the %d voxels of %s above %g; %d (%.1f%%) in the white matter (the rest start no "
             "streamline here)", len(seeds), int(mask.sum()), getattr(seed_mask, "get_filename", lambda: None)()
             or seed_mask, threshold, int(inwm.sum()), 100.0 * inwm.mean())
    seeds = seeds[inwm]
    return seeds, seed_peaks(sh, seeds, sphere)


# ------------------------------------------------------------------ MPAT on top of pyAFQ
def run(afq, bundles=None, step=0.5, angle=35.0, sphere="symmetric362", tol=1e-6, max_steps=5000,
        interp="all", points=3, device=None, viz=True, cores=True, mni=False, lgn=None, no_midline=(),
        out_dir=None, fornix=True, viz_colormap=None, verbose=False, log_every=None, ends_only=False, movie=None,
        seed_mask=None, seed_count=1_000_000, seed_threshold=0.0, seed_rng=0, stop="interp", stop_threshold=0.4,
        stop_grid="fodf", until="ends", prune=1e-9, soft_max_len=0.0, live=None, steer=0.0,
        persistence_memory=0.0, flowlines=0, flowline_spacing=None,
        flowline_continue_floor=1e-4, flowline_formats=("trk",), flowline_seed="bundle", flowline_floor=1e-3,
        flowline_weights=False, batch="auto", **roi_kwargs):
    """Segment pyAFQ's bundles with fixed-step walkers, solved by Lagrange-Galerkin (module
    docstring), on a GPU with Warp.

    afq         ``ParticipantAFQ`` or ``GroupAFQ`` (every participant in turn)
    flowlines   N > 0: per bundle, up to N evenly seeded reactive flowlines (mpat.flowlines), weighted
                to its density; launched bundles only
    flowline_spacing  mm: about one line per spacing x spacing mm^2 of each voxel's cross-section
                (default: as many as N allows)
    flowline_continue_floor  lines stop where none of the 8 voxels around them has this x the
                density's peak (1e-4; seeds need 1e-3)
    flowline_formats  the lines' file formats: "trk" and / or "trx" (default trk)
    flowline_seed  seeds evenly over the bundle ("bundle"), over its voxels next to either end ROI
                ("ends"), or next to its start / end ROI only ("start" / "end")
    flowline_floor  seeds only where the density is at least this times its peak
    flowline_weights  fit each line's weight to the bundle's density (slower; default: no weights)
    bundles     pyAFQ bundle names (default: all in the bundle dictionary)
    batch       "auto" (default): as many bundles' solves at once as fit on the device, every round
                (avoid set x end kind) a channel (mpat.channels.bundles: the same results, the steps
                shared; the turns at points compute each point's fODF once for several solves).
                Bundles kept to one side are solved together on that hemisphere's white matter, the
                others on all of it, each with its own exclusions (_join).  N > 1: at most N bundles a
                batch.  0 or 1: one bundle at a time (its rounds still together, as many as fit).
                Launched bundles, not with live or movie (else one at a time; a bundle
                with a soft maximum length: on its own)
    step        step length: mm (a number, "0.5" or "0.5mm"; default 0.5, as pyAFQ's step_size) or a
                fraction of the smallest voxel side ("0.5vox"); outside 0.15-1 voxel it warns
    angle       largest turn per step, degrees
    sphere      the walkers' directions: a DIPY sphere holding each direction's reverse
    tol         a solve stops when the walkers still in the white matter are below this x those
                launched (1e-4 is plenty for maps; 1e-6 for exact identities)
    max_steps   steps per solve, at most
    interp      points: the fODF at a point, trilinear between voxel centers: "all" (default) from every
                voxel (grey matter too, as DIPY's trackers), "wm" from the white matter's voxels
    points      > 0: each voxel's walkers turn by the fODF interpolated at points^3 Gauss points of the
                voxel (DIPY's: where each walker is), not one fODF per voxel; 3 or more (default 3; more:
                finer detail of the fODF within a voxel; 0: off)
    device      the Warp device: None or "cuda" (the first GPU), "cuda:1", "cpu" (slow; testing)
    ends_only   drop the bundles' include ROIs (waypoints): only their start / end ROIs and exclusions
                (and hemisphere) define them; one avoid set instead of 2^(number of include ROIs).  The
                optic radiations' thalamic end is then cut to the LGN's eighth of the thalamus
                (mpat.afq.bundle_specs_iter; the same for every solver)
    movie       also write each bundle's solves as a video (mpat.solvemovie): at most this many frames
                per solve (e.g. 40); None: no videos.  The solves run as without it, one after the other;
                each frame shows a forward's walkers and its backward's importance at the same step
                (two rows), then the bundle.  With ``live`` too, the two solves advance together and a
                third row shows the bundle so far
    persistence_memory > 0: walkers prefer going straight, their headings correlated over about this many
                voxels (GalerkinConfig.persistence_memory); 0: off (the default)
    steer       > 0 (points only): curvature steering (GalerkinConfig.steer): each direction's fODF tilted
                toward the bend of its peak, measured from the neighbouring voxels' peaks; 1: the midpoint
                rule (walkers follow arcs, not chords); 0: off
    live        show the bundles in 3-D as they are solved, on a web page this process serves
                (mpat.live): True (port 8765, or the next free one), a port number, or a
                ``mpat.live.LiveView``.  Each forward and its backward are then solved together, as with
                ``movie``, and the page draws the bundle so far as they advance; ``until`` "walkers" and
                no pruning.  Bundles from launches only (not with seed_mask)
    seed_mask   a NIfTI (path or image) on the fODF's grid: the bundles from streamlines seeded in it as
                pyAFQ's GPU tracker seeds them (to match its maps; e.g. the seed mask pyAFQ wrote), not
                from launches at the white matter's edge: ``seed_count`` seeds where the mask exceeds
                ``seed_threshold`` (seeds_from_mask, as DIPY's random seeds; ``seed_rng``), one
                streamline per fODF peak at each (seed_peaks), its halves within the cone of the peak
                and of its reverse (Galerkin.seeded_bundle).  The solves cost the same for any count:
                more seeds, less sampling noise; the maps are for ``seed_count`` seeds
    stop        "interp" (default): as pyAFQ's GPU tracker, a walker stops where the WM PVE, trilinear at
                its landing point, is <= ``stop_threshold`` (default 0.4), and ends in that voxel whatever
                its tissue (CSF too); the start / end ROIs decide.  Walkers move in the voxels where the
                PVE exceeds the threshold somewhere; launches start at that domain's faces (from ROI
                voxels outside it).  Decided at each Gauss point of the turns: needs ``points`` (>= 3).
                "voxel": walkers move in the tissue labels' white-matter voxels (WM PVE > 0.4 per voxel)
                and end where they step into grey matter or the edge (CSF: lost)
    stop_grid   stop "interp": the WM PVE's grid it is interpolated on.  "fodf" (default): resampled to
                the fODF's grid first, as pyAFQ's tracker does; "native": on pyAFQ's PVE's own grid (the
                T1's resolution when it is there), mapped through the affines; walkers then go where a
                Gauss point of the turns is above the threshold (point_domain)
    Every include ROI is a gate (mpat.gates.gate_spec): the plane it lies on, outside it,
    excluded -- no avoid sets -- and the start / end ROIs are cut to (or made on) the outer sides
    of the first / last gate, voxels in both taken out of both: each bundle is two solves.
    until, prune  seeded bundles (seed_mask): how the forwards weighted by the partner stop, and what
                the solves drop (GalerkinConfig; defaults "ends", 1e-9; "walkers", 0: exact)
    soft_max_len  a soft maximum streamline length, mm (0: none), or {bundle name: mm}: a bundle's
                walkers move only within that distance of both its start and its end ROI (where every
                streamline no longer than that lies; walkers leaving are lost, longer paths within
                still count).  A bundle with it and no start or end voxel is an error
    verbose     progress every 5 s (not 30) and, once per solve, the time of each kernel in a step
    log_every   seconds between a solve's progress lines (default 30, or 5 with verbose)
    out_dir     outputs here instead of <pyAFQ output_dir>/mpat-galerkin
    viz, cores, viz_colormap, mni, lgn, no_midline, fornix, **roi_kwargs: as mpat.run
    Returns {bundle: TransportResult} (a dict per participant for a GroupAFQ)."""
    kw = dict(bundles=bundles, step=step, angle=angle, sphere=sphere, tol=tol, max_steps=max_steps,
              interp=interp, points=points, device=device, viz=viz, cores=cores,
              mni=mni, lgn=lgn, no_midline=no_midline, fornix=fornix, viz_colormap=viz_colormap, verbose=verbose, log_every=log_every,
              ends_only=ends_only, movie=movie, seed_mask=seed_mask, seed_count=seed_count,
              seed_threshold=seed_threshold, seed_rng=seed_rng, stop=stop, stop_threshold=stop_threshold,
              stop_grid=stop_grid, until=until, prune=prune, soft_max_len=soft_max_len, live=live,
              steer=steer, persistence_memory=persistence_memory,
              flowlines=flowlines, flowline_spacing=flowline_spacing,
              flowline_continue_floor=flowline_continue_floor, flowline_formats=flowline_formats,
              flowline_seed=flowline_seed, flowline_floor=flowline_floor, flowline_weights=flowline_weights,
              batch=batch, **roi_kwargs)
    if hasattr(afq, "pAFQ_list"):
        return {f"sub-{s}_ses-{t}": run(p, **kw, out_dir=out_dir and str(Path(out_dir) / f"sub-{s}" / f"ses-{t}"))
                for s, t, p in zip(afq.valid_sub_list, afq.valid_ses_list, afq.pAFQ_list)}
    from . import afq as mafq
    from .afq import (
        _thalami_if_synthseg,
        roi_specs,
        stopped,
        tissue_labels,
        visualize,
        write_table,
    )

    if live and seed_mask is not None:
        raise ValueError("live: bundles from launches only, not from seeds (seed_mask)")
    if live and (until != "walkers" or prune):
        log.info("live: until 'walkers', no pruning (was until %r, prune %g)", until, float(prune))
        until, prune = "walkers", 0.0
    t0 = time.time()
    clock = Clock()
    with clock("pyAFQ inputs"):
        sh_path = afq.export(f"{afq.export('tracking_params')['odf_model'].lower()}_params")
        sh_img = nib.load(sh_path)
        pve_img, bm_img = nib.load(afq.export("pve_internal")), nib.load(afq.export("brain_mask"))
    with clock("tissue labels"):
        transient, absorb, dseg = tissue_labels(sh_img, pve_img, bm_img)
    out = Path(out_dir) if out_dir else Path(afq.kwargs["output_dir"]) / "mpat-galerkin"
    out.mkdir(parents=True, exist_ok=True)
    stem = str(out / Path(afq.kwargs["base_fname"]).name)
    nib.save(nib.Nifti1Image(dseg, sh_img.affine), f"{stem}_desc-mpat_dseg.nii.gz")
    with clock("pyAFQ inputs"):
        thal = _thalami_if_synthseg(afq, sh_img, not mni)
    step_val, step_unit = parse_step(step)
    stop = "" if stop in (None, "", "voxel", "labels") else stop
    cfg = GalerkinConfig(step=step_val, step_unit=step_unit, angle=float(angle), sphere=sphere,
                         tol=float(tol), max_steps=int(max_steps),
                         interp=interp, points=int(points or 0),
                         stop=stop, stop_threshold=float(stop_threshold), until=until, prune=float(prune),
                         steer=float(steer or 0.0), persistence_memory=float(persistence_memory or 0.0))
    stop_map = None
    if stop:
        if not cfg.points:
            raise ValueError("stop 'interp' (the default) is decided at the points of the turns: pass points >= 3 "
                             "(--galerkin-points), or stop='voxel' (--galerkin-stop voxel)")
        from .afq import _on_grid

        if stop_grid == "native":
            pv = np.asarray(pve_img.dataobj, np.float32)
            stop_map = (np.ascontiguousarray(pv[..., 2] if pv.ndim == 4 else pv),       # WM PVE (csf, gm, wm)
                        np.linalg.inv(pve_img.affine) @ sh_img.affine)
            dom = point_domain(stop_map, sh_img.shape[:3], cfg.stop_threshold, cfg.points)
            zp = np.sqrt((pve_img.affine[:3, :3] ** 2).sum(0))
            log.info("stopping as pyAFQ's, on the PVE's own grid (%s, %s mm): walkers in the %d voxels with a turn "
                     "point where the WM PVE, trilinear, exceeds %g (the tissue labels' white matter: %d)",
                     "x".join(str(n) for n in pve_img.shape[:3]), "x".join(f"{z:.3g}" for z in zp), int(dom.sum()),
                     cfg.stop_threshold, int(transient.sum()))
        elif stop_grid == "fodf":
            stop_map = np.asarray(_on_grid(pve_img, sh_img), np.float32)[..., 2]       # WM PVE (csf, gm, wm)
            dom = interp_domain(stop_map, cfg.stop_threshold)
            log.info("stopping as pyAFQ's: walkers in the %d voxels where the WM PVE, trilinear, exceeds %g "
                     "somewhere (the tissue labels' white matter: %d)", int(dom.sum()), cfg.stop_threshold,
                     int(transient.sum()))
        else:
            raise ValueError(f"stop_grid: 'fodf' or 'native', not {stop_grid!r}")
        transient = dom
    sh = np.asarray(sh_img.dataobj, np.float32)
    zooms = sh_img.header.get_zooms()[:3]
    side = float(min(abs(z) for z in zooms))
    log.info("MPAT galerkin: step %g %s = %.4g mm = %.4g voxels (smallest voxel side %.4g mm)", step_val, step_unit,
             step_val * (side if step_unit == "vox" else 1.0), step_val / (1.0 if step_unit == "vox" else side), side)
    seeding = None
    if seed_mask is not None:
        with clock("seeds"):
            seeding = _seeding(seed_mask, sh_img, sh, transient, sphere, seed_count, seed_threshold, seed_rng)
    with clock("galerkin setup"):
        model = Bundles(sh, zooms, transient, absorb, cfg, device=device, verbose=verbose, log_every=log_every,
                        stop_map=stop_map)
        model.seeding = seeding
        model.interleave = bool(live) and seeding is None
        model.flowlines = bool(flowlines) and seeding is None
    view = None
    if live:
        from .live import LiveView

        view = live if isinstance(live, LiveView) else LiveView(
            sh_img.shape[:3], sh_img.affine, port=8765 if live is True else int(live), title=Path(stem).name)
        model.live_view = view
        log.info("live view: open %s in a browser (from another machine, first: "
                 "ssh -L %d:localhost:%d <this machine>)", view.url, view.port, view.port)
    rows, results = [], {}
    nb = len(bundles) if bundles else None
    specs = iter(_call(roi_specs, afq, sh_img, transient, stem, bundles, thalamus=thal, no_midline=no_midline,
                       ends_only=ends_only, mni=mni, lgn=lgn, fornix=fornix, **roi_kwargs))
    interrupted = False
    auto = batch in (None, "auto")
    batch = 0 if auto else int(batch or 0)
    if auto or batch > 1:
        why = [w for w, on in (("a seed mask", seeding is not None), ("live", bool(live)), ("movie", bool(movie)))
               if on]
        if why:
            (log.info if auto else log.warning)("batch: one bundle at a time with %s", ", ".join(why))
            auto, batch = False, 0
    batched = auto or batch > 1
    groups = []                 # the bundles to solve together, by the voxels they need (_join)
    order = {}                  # bundle name -> its number (the results and the table in pyAFQ's order)

    def finish_one(res, flow, i, tb):
        with clock("writing outputs"):
            _write(res, stem, sh_img.affine, cfg, rows)
        if flow is not None:
            from .flowlines import flowlines as _flowlines

            with clock("flowlines"):
                _flowlines(dict(flow, fit=res.density, pve=afq.export("pve_internal")), zooms, sh_img.affine,
                           f"{stem}_bundle-{re.sub(r'[^A-Za-z0-9]', '', res.name)}", n=int(flowlines),
                           spacing=flowline_spacing, continue_floor=flowline_continue_floor,
                           formats=tuple(flowline_formats), seed=flowline_seed, floor=flowline_floor,
                           weights=flowline_weights)
        results[res.name] = res
        write_table(stem, rows)
        if model.movie is not None:
            with clock("videos"):
                model.movie.density(res.density)
                model.movie.write()
            model.movie = None
        log.info("bundle %d%s (%s) done in %s; %s since the start", i, f" of {nb}" if nb else "", res.name,
                 _secs(time.time() - tb), _secs(time.time() - t0))

    def solve_group(g):
        """One of _join's groups on one model (its region; None: all of the white matter), in
        batches of as many bundles as fit on the device (mpat.channels.plan_groups; with batch > 1,
        at most that many)."""
        from . import channels

        if g["region"] is None:             # (all of the white matter: model.whole, released when done)
            if model.whole is None:
                model.whole = model._model(model.cfg)
            gm = model.whole
        else:
            gm = model._model(model.cfg, g["region"])
        gm.flowlines = model.flowlines
        try:
            items = g["items"]
            rounds = [len(channels._plan(gm, _unpack_spec(sp))["rounds"]) for sp, _ in items]
            plan = channels.plan_groups(gm, rounds, max_bundles=batch if batch > 1 else None)
            room = channels.budget(gm)
            log.info("%d bundle(s) on %s white-matter voxels%s, %d batch(es): a round %.2f GB, a bundle's density "
                     "%.2f GB, %s GB for a batch", len(items), f"{gm.Nv}", "" if g["region"] is None else
                     f" (of {int(transient.sum())})", len(plan), channels.channel_bytes(gm) / 1e9,
                     channels.density_bytes(gm) / 1e9, f"{room / 1e9:.1f}" if np.isfinite(room) else "unlimited")
            for grp, nch in plan:
                tb = time.time()
                chunk = [items[b] for b in grp]
                specs = [_unpack_spec(sp) for sp, _ in chunk]
                log.info("bundles %s together (%s): %d rounds, %d channels a batch",
                         ", ".join(str(i) for _, i in chunk), ", ".join(sp["name"] for sp in specs),
                         sum(rounds[b] for b in grp), nch)
                with clock("bundle solves"):
                    got = channels.bundles(gm, specs)
                del specs
                flows, gm.flows = gm.flows, {}
                for (_, i), res in zip(chunk, got):
                    finish_one(res, flows.pop(res.name, None), i, tb)
        finally:
            gm.flowlines = False
            gm.release()
            if gm is model.whole:
                model.whole = None

    nseen = 0
    try:
        while True:
            if verbose:
                log.info("making the next bundle's ROIs (pyAFQ)")
            with clock("bundle ROIs"):
                spec = next(specs, None)
            if spec is None:
                break
            nseen += 1
            i = nseen
            log.info("bundle %d%s: %s", i, f" of {nb}" if nb else "", spec["name"])
            from .gates import apply_gates             # include ROIs as gates (mpat.gates)

            with clock("gates"):
                spec = apply_gates(spec, transient, zooms, stem, sh_img.affine, end_tissue=np.isin(absorb, VALID_ENDS))
            L = soft_max_len.get(spec["name"], 0.0) if isinstance(soft_max_len, dict) else soft_max_len
            if L:
                spec = dict(spec, soft_max_len=float(L))
            order[spec["name"]] = i
            if batched and not L:           # (a soft maximum length: its own model, one bundle at a time)
                _join(groups, spec, i, transient)
                continue
            tb = time.time()
            if movie:
                from .solvemovie import SolveMovie

                b = f"{stem}_bundle-{re.sub(r'[^A-Za-z0-9]', '', spec['name'])}"
                model.movie = SolveMovie(spec["name"], f"{b}_desc-solves.mp4", sh_img.affine, transient,
                                         frames=int(movie), show=("sofar",) if seeding is not None else
                                         ("forward", "backward", "sofar"))
                model.movie.pair = not model.interleave       # one solve after the other: shown side by side
            with clock("bundle solves"):
                res = model.bundle(spec)
            flow, model.flow = model.flow, None
            finish_one(res, flow, i, tb)
        while groups:
            solve_group(groups.pop(0))
    except KeyboardInterrupt:       # keep what is done: its maps are written; the rest below
        interrupted = True
        stopped(len(results))
    finally:
        model.release()
        if view is not None:
            view.finish()
    last = len(order) + 1
    rows.sort(key=lambda r: order.get(r.get("bundle"), last))
    done = sorted(results.items(), key=lambda kv: order.get(kv[0], last))
    results.clear()
    results.update(done)
    write_table(stem, rows)
    if results:
        from .afq import subtract_densities

        with clock("subtractions"):
            subtract_densities(afq, out, list(results))
    names = [re.sub(r"[^A-Za-z0-9]", "", n) for n in results]
    if cores and names:
        from .core import write_cores

        with clock("cores"):
            write_cores(out)
    if viz and names:
        try:
            t1 = afq.export("t1_masked")
        except Exception:  # noqa: BLE001 -- the collage falls back to the tissue labels
            t1 = None
        everything = mafq.bundles_on_disk(afq, out) if hasattr(mafq, "bundles_on_disk") else None
        with clock("viz"):
            _call(visualize, out, stem, names, sh_path, t1=t1, rois=True, colormap=viz_colormap,
                  all_bundles=everything)
    clock.report("MPAT galerkin time per stage", time.time() - t0)
    log.info("MPAT galerkin: %d bundles in %.0fs -> %s", len(results), time.time() - t0, out)
    if view is not None and view is not live:
        view.close()        # after a moment, so that open pages get the last frame
    if interrupted:
        raise KeyboardInterrupt
    return results


def run_cli(afq, a):
    """``mpat ... --galerkin``: ``run`` with the command line's options (``a``, argparse's
    namespace).  Options of the chain (--moments, --flux, ...) do not apply."""
    off = [f for f, on in (("--moments", getattr(a, "moments", False)),
                           ("--single-odf", getattr(a, "single_odf", False)),
                           ("--pyafq", getattr(a, "pyafq", False)),
                           ("--flux", getattr(a, "flux", False)), ("--fixels", getattr(a, "fixels", False)),
                           ("--ptt", getattr(a, "ptt", False)), ("--sift2", getattr(a, "sift2", False)),
                           ("--arbor", getattr(a, "arbor", False)),
                           ("--save-transitions", getattr(a, "save_transitions", None) is not None)) if on]
    if off:
        log.warning("--galerkin: %s ignored (chain options)", ", ".join(off))
    return run(afq, bundles=a.bundles, step=a.galerkin_step, angle=a.angle,
               sphere=a.galerkin_sphere, tol=a.tol, max_steps=a.galerkin_max_steps,
               interp=getattr(a, "galerkin_interp", "all"),
               points=getattr(a, "galerkin_points", 3) or 0,
               device=getattr(a, "gpu", None), viz=not a.no_viz,
               mni=getattr(a, "mni", False), lgn=getattr(a, "lgn", None), no_midline=a.no_midline,
               out_dir=a.out_dir,
               fornix=not getattr(a, "no_fornix_exclude", False), viz_colormap=getattr(a, "colormap", None),
               verbose=getattr(a, "verbose", False), log_every=getattr(a, "galerkin_log_every", None),
               ends_only=getattr(a, "ends_only", False), movie=getattr(a, "movie", None),
               seed_mask=getattr(a, "galerkin_seed_mask", None), seed_count=getattr(a, "galerkin_seed_count", 1_000_000),
               seed_threshold=getattr(a, "galerkin_seed_threshold", 0.0), seed_rng=getattr(a, "galerkin_seed_rng", 0),
               stop=getattr(a, "galerkin_stop", "interp"), stop_threshold=getattr(a, "galerkin_stop_threshold", 0.4),
               stop_grid=getattr(a, "galerkin_stop_grid", "fodf"),
               until=getattr(a, "galerkin_until", "ends"), prune=getattr(a, "galerkin_prune", 1e-9),
               soft_max_len=getattr(a, "galerkin_soft_max_len", 0.0) or 0.0,
               live=getattr(a, "live", None), steer=getattr(a, "galerkin_steer", 0.0) or 0.0,
               persistence_memory=getattr(a, "galerkin_persistence_memory", 0.0) or 0.0,
               flowlines=getattr(a, "flowlines", 0) or 0, flowline_spacing=getattr(a, "flowline_spacing", None),
               flowline_continue_floor=getattr(a, "flowline_continue_floor", 1e-4),
               flowline_formats=tuple(getattr(a, "flowline_formats", None) or ("trk",)),
               flowline_seed=getattr(a, "flowline_seed", "bundle"),
               flowline_floor=getattr(a, "flowline_floor", 1e-3),
               flowline_weights=getattr(a, "flowline_weights", False),
               batch=getattr(a, "galerkin_batch", "auto"))
