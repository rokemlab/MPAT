"""Evenly seeded reactive flowlines: streamlines from a bundle's solves (``mpat --flowlines``).

From one round of the bundle's solves -- walkers launched from one end that reach the other (its
forward and backward), the round launched from the smaller end -- the lines follow the bundle's
current: per voxel, the round's bundle density in each heading times that heading, summed (the
net flow of the bundle's walkers, launch end -> target end).  Between the ends it has (up to
discretisation) no sources or sinks, so its lines run from one end to the other and do not cross.

Seeds: evenly spread, not in proportion to the flow, so the bundle's sparse parts get lines too.
Seeds go, in batches, to the bundle voxels the fewest lines have passed through so far (at random
among equals), one per voxel at a random point in it, until every voxel has ``per_voxel`` lines
through it (from ``spacing``: about one line per spacing x spacing mm^2 of a voxel's cross-section)
or there are ``n`` lines.  Lines are traced both ways from each seed with second-order (midpoint)
steps of ``step`` voxels on the trilinearly interpolated field.  They stop on entering either
end ROI; where none of the 8 voxels around a point has ``continue_floor`` (1e-4) x the density's
peak; where the field is zero (the current: no walkers of the bundle there); or after ``max_len``
mm.  Seeds go where the density is at least ``floor`` (1e-3) x its peak: hysteresis, as in edge
and ridge tracking (and MRtrix's -seed_cutoff / -cutoff) -- lines start in the bundle proper and
run on through its thin parts (the current has no sources or sinks between the ends; the weights
carry how much flows along each line), but not into the near-zero current around it, whose
direction is mostly noise.  The test is the voxels' around a point (not the interpolated density,
which halves at every edge of the bundle and cuts diagonal steps between its voxels; nor the
nearest voxel's, which a line along a thin bundle's edge or across a corner leaves for a moment);
they are
written with a point every ``out_step`` mm or so.

Weights: since the lines are spread evenly, each carries a weight (the .trk's per-streamline
"weight"), fitted so that the sum over lines of weight x length (mm) in a voxel is the bundle's
density map there, as near as non-negative weights can: non-negative least squares (fit_weights).
The summary (_desc-flowlines.json) has the fit's relative residual, and why the lines stopped.
"""
import json
import logging
import time

import numpy as np

log = logging.getLogger("mpat")

def _interp(field, p):
    """Trilinear values of ``field`` (X, Y, Z[, C]) at points p (n, 3) in voxel coordinates; 0 outside."""
    field = np.asarray(field)
    sx, sy, sz = field.shape[:3]
    flat = np.ascontiguousarray(field).reshape(sx * sy * sz, -1)   # (Fortran-ordered: one copy, as before)
    i0 = np.floor(p).astype(np.int64)
    f = p - i0
    ax = []
    for a, s in enumerate((sx, sy, sz)):
        lo, hi = i0[:, a], i0[:, a] + 1
        ax.append(((lo, (1.0 - f[:, a]) * ((lo >= 0) & (lo < s))), (hi, f[:, a] * ((hi >= 0) & (hi < s)))))
    out = np.zeros((len(p), flat.shape[1]))
    for x, wx in ax[0]:
        x = np.clip(x, 0, sx - 1) * sy
        for y, wy in ax[1]:
            xy, wxy = (x + np.clip(y, 0, sy - 1)) * sz, wx * wy
            for z, wz in ax[2]:
                out += (wxy * wz)[:, None] * flat[xy + np.clip(z, 0, sz - 1)]
    return out[:, 0] if field.ndim == 3 else out


def trace(seeds, direction, inside, stop, zooms, step=0.25, max_len=300.0, keep=1):
    """Lines through ``seeds`` (n, 3; voxel coordinates) along ``direction(p, sign)`` -> unit
    vectors (n, 3) in voxel coordinates (0 where undefined), both ways (sign +1 and -1, joined
    at the seed).  A line stops where ``inside(p)`` is False, after entering ``stop(p)``, where the
    direction is undefined, or after max_len mm.  Every ``keep``-th point is kept (and each half's
    last).  Returns a list of (m, 3) float32 arrays (voxel coords) and per line (reached the + end,
    reached the - end)."""
    zooms = np.asarray(zooms, np.float64)
    seeds = np.asarray(seeds, np.float64)
    n = len(seeds)
    nmax = int(max_len / (step * zooms.min())) + 1
    halves, reached = [], []
    for sign in (1.0, -1.0):
        p, idx = seeds.copy(), np.arange(n)
        hit = np.zeros(n, bool)
        rec_i, rec_p, rec_s = [idx], [seeds.astype(np.float32)], [np.zeros(n, np.int64)]
        last, lastk = seeds.copy(), np.zeros(n, np.int64)
        for s in range(1, nmax + 1):
            if not len(idx):
                break
            d1 = direction(p, sign)
            d2 = direction(p + 0.5 * step * d1, sign)
            ok = (np.abs(d1).sum(1) > 0) & (np.abs(d2).sum(1) > 0)
            q = p + step * d2
            ok &= inside(q)
            ent = ok & stop(q)
            io, qo = idx[ok], q[ok]
            last[io], lastk[io] = qo, s
            if s % keep == 0:
                rec_i.append(io), rec_p.append(qo.astype(np.float32)), rec_s.append(np.full(len(io), s))
            hit[idx[ent]] = True
            live = ok & ~ent
            idx, p = idx[live], q[live]
        m = lastk % keep != 0
        rec_i.append(np.flatnonzero(m)), rec_p.append(last[m].astype(np.float32)), rec_s.append(lastk[m])
        I, P, S = (np.concatenate(x) for x in (rec_i, rec_p, rec_s))
        o = np.lexsort((S, I))
        halves.append(np.split(P[o], np.cumsum(np.bincount(I, minlength=n))[:-1]))
        reached.append(hit)
    lines = [np.concatenate([b[::-1], a[1:]], 0) for a, b in zip(*halves)]
    return lines, np.stack(reached, 1)


def _segments(lines, shape):
    """Per segment of the lines: its line, the voxel (linear index) of its midpoint, its length in
    voxel coordinates (3,); and per point its line and voxel."""
    cnt = np.array([len(ln) for ln in lines])
    P = np.concatenate(lines, 0).astype(np.float64)
    L = np.repeat(np.arange(len(lines)), cnt)
    same = L[1:] == L[:-1]
    mid = 0.5 * (P[1:] + P[:-1])[same]
    lin = np.ravel_multi_index(tuple(np.clip(np.rint(mid).astype(np.int64), 0, np.asarray(shape) - 1).T), shape)
    pv = np.ravel_multi_index(tuple(np.clip(np.rint(P).astype(np.int64), 0, np.asarray(shape) - 1).T), shape)
    return L[1:][same], lin, (P[1:] - P[:-1])[same], L, pv


def even_lines(on, ends, tracer, n, per_voxel=None, rng=0, what="lines"):
    """Lines from one end to the other (``tracer(seeds)`` -> trace_fields's lines, the end labels
    reached -- 1 and 2 -- and why each half stopped), seeded evenly over the voxels ``on`` (not
    ``ends``): in batches, at random points in the voxels the fewest such lines have passed through
    so far (random among equals), until each has ``per_voxel`` lines through it (None: no limit) or
    there are ``n`` lines.  A line that does not reach end 1 at one side and end 2 at the other is
    dropped, and its seed voxel is tried twice at most.  Returns (lines, lines through each voxel
    (X, Y, Z), stats): every traced line's ends by why they stopped (line_ends, by STOPS), the lines
    dropped (and of them, those with both sides at the same end), the ends short of an end ROI per
    voxel (stops, X, Y, Z), seconds tracing and seeding (placing seeds, counting), batches."""
    rng = np.random.default_rng(rng)
    t_trace = t_rest = 0.0
    batches = 0
    shape = on.shape
    NV = on.size
    count = np.zeros(NV, np.int64)
    tries = np.zeros(NV, np.int8)
    cand0 = (on & ~ends).ravel()
    ijk = np.argwhere(on).astype(np.float64)
    ax = np.linalg.eigh(np.cov((ijk - ijk.mean(0)).T))[1][:, -1] if len(ijk) > 3 else np.ones(3) / 3 ** 0.5
    t = ijk @ ax
    lvox = max(2.0, float(t.max() - t.min()))               # voxels per line, a first guess
    top = np.inf if per_voxel is None else int(per_voxel)
    lines = []
    whys = np.zeros(len(STOPS), np.int64)
    stops = np.zeros(NV, np.float32)
    dropped = same = 0
    while len(lines) < n:
        cv = np.flatnonzero(cand0 & (tries < 2) & (count < top))
        if not len(cv):
            break
        # a batch: with per_voxel, about enough lines to bring the candidates up to it; without, 1/50
        # of n (fewer, longer batches); the fewest lines first either way
        need = np.sum(top - count[cv]) if per_voxel is not None else 0
        B = int(min(n - len(lines), len(cv), max(16, np.ceil(need / lvox), 0 if per_voxel else n // 50)))
        pick = cv[np.lexsort((rng.random(len(cv)), count[cv]))[:B]]
        seeds = np.stack(np.unravel_index(pick, shape), 1) + rng.random((B, 3)) - 0.5
        had = count[pick]
        t0 = time.perf_counter()
        ls, rc, why = tracer(seeds)
        t1 = time.perf_counter()
        # every traced line's ends: why they stopped, and where when short of an end ROI
        whys += np.bincount(why.ravel(), minlength=len(STOPS))
        cnt = np.array([len(ln) for ln in ls])
        P = np.concatenate(ls, 0)
        tips = np.stack([P[np.cumsum(cnt) - 1], P[np.cumsum(cnt) - cnt]], 1)   # + half's end, - half's end
        v = np.clip(np.rint(tips[why != 1]).astype(np.int64), 0, np.asarray(shape) - 1)
        np.add.at(stops, np.ravel_multi_index(tuple(v.T), shape), 1.0)
        good = (cnt >= 3) & (np.minimum(rc[:, 0], rc[:, 1]) == 1) & (np.maximum(rc[:, 0], rc[:, 1]) == 2)
        dropped += int((~good).sum())
        same += int(np.sum(~good & (rc[:, 0] == rc[:, 1]) & (rc[:, 0] > 0)))
        tries[pick[~good]] += 1
        if good.any():
            ls = [ln for ln, g in zip(ls, good) if g]
            _, _, _, L, pv = _segments(ls, shape)
            key = np.unique(L * NV + pv)
            count += np.bincount(key % NV, minlength=NV)
            lvox = max(2.0, float(np.median(np.bincount(key // NV))))
            lines += ls
        t2 = time.perf_counter()
        t_trace, t_rest, batches = t_trace + t1 - t0, t_rest + t2 - t1, batches + 1
        log.debug("%s: batch %d, %d seeds in voxels with %d-%d lines (%d candidates): traced in %.2f s, counted in "
                  "%.2f s; %d lines (%d dropped so far)", what, batches, B, had.min(), had.max(), len(cv),
                  t1 - t0, t2 - t1, len(lines), dropped)
    stats = dict(line_ends={k: int(whys[i]) for i, k in enumerate(STOPS)}, dropped=dropped, dropped_same_end=same,
                 stops=stops.reshape(shape), seconds_tracing=t_trace, seconds_seeding=t_rest, batches=batches)
    return lines, count.reshape(shape), stats


def fit_weights(lines, density, zooms, tol=1e-6, max_iter=500, segments=None):
    """Non-negative weights w (one per line) for which sum_l w_l x (mm of line l in voxel v) is as
    near ``density`` (v) as they can make it: least squares, by L-BFGS-B with w >= 0 (products a
    thread per row), from each line's mean of density / (mm of lines) over its length, until an
    iteration lowers the squared residual by less than tol of the density's own sum of squares (or
    max_iter).  ``segments``: _segments(lines), when at hand.  Returns (w, relative residual over all
    voxels: L1, L2, iterations)."""
    from scipy import sparse
    from scipy.optimize import minimize

    shape = density.shape
    D = np.clip(np.asarray(density, np.float64), 0, None).ravel()
    Ls, lin, d, _, _ = _segments(lines, shape) if segments is None else segments
    mm = np.linalg.norm(d * np.asarray(zooms, np.float64), axis=1)
    rows, r = np.unique(lin, return_inverse=True)
    A = sparse.csr_matrix((mm, (r, Ls)), shape=(len(rows), len(lines)))
    At = A.T.tocsr()
    scale = max(float(np.linalg.norm(D)), 1e-30)
    y = D[rows] / scale                                     # 0.5 |y|^2 <= 0.5: tol is relative to the density
    w = _dot(At, y / np.maximum(_dot(A, np.ones(len(lines))), 1e-30)) / np.maximum(_dot(At, np.ones(len(rows))), 1e-30)

    def f(w):
        res = _dot(A, w) - y
        return 0.5 * float(res @ res), _dot(At, res)

    out = minimize(f, w, jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(w),
                   options={"maxiter": max_iter, "ftol": tol, "gtol": 0.0, "maxcor": 20})
    w, it = np.clip(out.x, 0, None) * scale, int(out.nit)
    Aw = _dot(A, w)
    y = D[rows]
    rest = D.copy()
    rest[rows] = 0                                          # density where no line goes
    l1 = (np.abs(Aw - y).sum() + rest.sum()) / max(D.sum(), 1e-30)
    l2 = np.sqrt((np.sum((Aw - y) ** 2) + np.sum(rest ** 2)) / max(np.sum(D ** 2), 1e-30))
    return w, float(l1), float(l2), it


# --- the tracer and the fit's products, compiled and one line (row) per thread -------------------

from numba import njit, prange  # noqa: E402


@njit(cache=True, inline="always")
def _tri(F, x, y, z, c):
    """Trilinear value of F[..., c] (X, Y, Z, C) at (x, y, z), voxel coordinates; 0 outside (as _interp)."""
    sx, sy, sz = F.shape[0], F.shape[1], F.shape[2]
    i, j, k = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
    fx, fy, fz = x - i, y - j, z - k
    out = 0.0
    for a in range(2):
        ii = i + a
        if ii < 0 or ii >= sx:
            continue
        wx = fx if a else 1.0 - fx
        for b in range(2):
            jj = j + b
            if jj < 0 or jj >= sy:
                continue
            wy = fy if b else 1.0 - fy
            for e in range(2):
                kk = k + e
                if kk < 0 or kk >= sz:
                    continue
                out += wx * wy * (fz if e else 1.0 - fz) * F[ii, jj, kk, c]
    return out


@njit(cache=True, inline="always")
def _near(M, x, y, z):
    """Whether any of the 8 voxels around (x, y, z) -- its interpolation cell's corners -- is in M."""
    i, j, k = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
    for a in range(2):
        for b in range(2):
            for e in range(2):
                ii, jj, kk = i + a, j + b, k + e
                if 0 <= ii < M.shape[0] and 0 <= jj < M.shape[1] and 0 <= kk < M.shape[2] and M[ii, jj, kk]:
                    return True
    return False


@njit(cache=True)
def _direction(J, sign, x, y, z, d):
    """The unit direction of the current J at (x, y, z) into d (3,); False where J is zero (no walkers
    of the bundle there)."""
    d[0], d[1], d[2] = sign * _tri(J, x, y, z, 0), sign * _tri(J, x, y, z, 1), sign * _tri(J, x, y, z, 2)
    nrm = np.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    if not nrm > 0:
        return False
    d[0] /= nrm
    d[1] /= nrm
    d[2] /= nrm
    return True


STOPS = ("max_length", "end_roi", "no_direction", "left_volume", "below_floor")   # why a half line stopped (_trace_nb)


@njit(parallel=True, cache=True)
def _trace_nb(seeds, sign, J, dom, ends, step, nmax, keep, pts, npts, hit, why):
    """trace's half lines (``sign``) from each seed, a thread per line: the kept points into pts
    (n, m, 3), their number into npts, the label of the end it entered (``ends``: 0 none) into hit,
    and why it stopped into why (STOPS)."""
    sx, sy, sz = ends.shape[0], ends.shape[1], ends.shape[2]
    for i in prange(seeds.shape[0]):
        d1, d2 = np.empty(3), np.empty(3)
        x, y, z = seeds[i, 0], seeds[i, 1], seeds[i, 2]
        pts[i, 0, 0], pts[i, 0, 1], pts[i, 0, 2] = x, y, z
        m, last = 1, 0
        hit[i] = 0
        why[i] = 0
        for s in range(1, nmax + 1):
            if not _direction(J, sign, x, y, z, d1):
                why[i] = 2
                break
            if not _direction(J, sign, x + 0.5 * step * d1[0], y + 0.5 * step * d1[1], z + 0.5 * step * d1[2], d2):
                why[i] = 2
                break
            qx, qy, qz = x + step * d2[0], y + step * d2[1], z + step * d2[2]
            vx, vy, vz = int(np.rint(qx)), int(np.rint(qy)), int(np.rint(qz))
            if not (0 <= vx < sx and 0 <= vy < sy and 0 <= vz < sz):
                why[i] = 3
                break
            if not _near(dom, qx, qy, qz):
                why[i] = 4
                break
            x, y, z, last = qx, qy, qz, s
            if s % keep == 0:
                pts[i, m, 0], pts[i, m, 1], pts[i, m, 2] = x, y, z
                m += 1
            if ends[vx, vy, vz] > 0:
                hit[i] = ends[vx, vy, vz]
                why[i] = 1
                break
        if last % keep != 0:
            pts[i, m, 0], pts[i, m, 1], pts[i, m, 2] = x, y, z
            m += 1
        npts[i] = m


@njit(parallel=True, cache=True)
def _csr_dot(indptr, indices, data, x, out):
    for r in prange(len(indptr) - 1):
        acc = 0.0
        for k in range(indptr[r], indptr[r + 1]):
            acc += data[k] * x[indices[k]]
        out[r] = acc
    return out


def _dot(M, x):
    """M (scipy CSR) @ x, a thread per row."""
    return _csr_dot(M.indptr, M.indices, M.data, np.ascontiguousarray(x, np.float64), np.empty(M.shape[0]))


def trace_fields(seeds, J, ends, zooms, step=0.25, max_len=300.0, keep=1, dom=None):
    """trace, compiled and threaded, along the current J (X, Y, Z, 3; voxel coordinates).  Lines
    stop where J is zero, after entering ``ends`` (labels, 0 none; the voxel a point is in: nearest centre),
    where none of the 8 voxels around a point (its interpolation cell) is in ``dom`` (None: all;
    ends are always in it), on leaving the array, or after max_len mm.  Returns trace's lines, the
    end label each half reached (n, 2: + half, - half; 0 none), and why each half stopped (n, 2;
    indices into STOPS)."""
    zooms = np.asarray(zooms, np.float64)
    seeds = np.ascontiguousarray(seeds, np.float64)
    n = len(seeds)
    nmax = int(max_len / (step * zooms.min())) + 1
    J = np.ascontiguousarray(J, np.float64)
    ends = np.ascontiguousarray(ends, np.int8)
    dom = np.ones(ends.shape, np.bool_) if dom is None else np.ascontiguousarray(np.asarray(dom, bool) | (ends > 0))
    halves, reached, whys = [], [], []
    for sign in (1.0, -1.0):
        pts = np.empty((n, nmax // keep + 2, 3), np.float32)
        npts = np.empty(n, np.int64)
        hit = np.empty(n, np.int8)
        why = np.empty(n, np.int8)
        _trace_nb(seeds, sign, J, dom, ends, float(step), nmax, int(keep), pts, npts, hit, why)
        halves.append((pts, npts))
        reached.append(hit)
        whys.append(why)
    (pa, na), (pb, nb) = halves
    lines = [np.concatenate([pb[i, : nb[i]][::-1], pa[i, 1: na[i]]], 0) for i in range(n)]
    return lines, np.stack(reached, 1), np.stack(whys, 1)


def _save_trx(world, w, shape, affine, path):
    """Lines (RAS mm) with their weights (data_per_streamline "weight") as a TRX file (trx-python)."""
    import nibabel as nib
    import trx.trx_file_memmap as tmm
    from dipy.io.stateful_tractogram import Space, StatefulTractogram

    ref = nib.Nifti1Image(np.zeros(shape, np.uint8), affine)
    sft = StatefulTractogram(world, ref, Space.RASMM, data_per_streamline={"weight": w[:, None].astype(np.float32)})
    t = tmm.TrxFile.from_sft(sft)
    tmm.save(t, path)
    t.close()


def flowlines(flow, zooms, affine, stem, n=100000, floor=1e-3, step=0.25, save_fields=True, spacing=None,
              out_step=0.5, max_len=300.0, continue_floor=1e-4, formats=("trk",)):
    """Current lines for one bundle, from ``flow``: density (X, Y, Z: the round's, for where seeds
    go), current (X, Y, Z, 3; in the array's axes, mm-scaled), launch and target (bool (X, Y, Z): the
    round's end ROIs), and optionally fit (X, Y, Z: the density the weights reproduce; default
    ``density``).  Seeds where the density is at least ``floor`` x its peak; lines go on while one of
    the 8 voxels around them has ``continue_floor`` x it (or is an end's).  ``n`` lines at most;
    ``spacing`` (mm) sets the lines per voxel instead (None: as many as ``n`` allows).  Writes
    <stem>_desc-current_dwimap.nii.gz (save_fields), <stem>_desc-currentlines_tractography.{trk,trx}
    (``formats``: either or both; with each line's "weight"), <stem>_desc-currentlinestops_map.nii.gz
    and <stem>_desc-flowlines.json (a summary).  Returns the summary."""
    import nibabel as nib
    from nibabel.streamlines import Tractogram, save

    zooms = np.asarray(zooms, np.float64)
    D = np.clip(flow["density"], 0, None)
    J = flow["current"] / zooms                            # voxel coordinates
    fit = flow.get("fit")
    fit = D if fit is None else np.clip(np.asarray(fit, np.float64), 0, None)
    if save_fields:
        nib.save(nib.Nifti1Image(flow["current"].astype(np.float32), affine), f"{stem}_desc-current_dwimap.nii.gz")
    peak = D.max()
    ends = flow["launch"] | flow["target"]
    on = D >= floor * peak
    per_voxel = None if spacing is None else max(1, int(np.ceil(np.prod(zooms) ** (2 / 3) / spacing ** 2)))
    keep = max(1, round(out_step / (step * zooms.min())))

    # tracing sees only the current's box (and a margin), each field once, C-ordered float64
    box = np.argwhere(np.any(J != 0, axis=-1) | ends)
    lo, hi = np.maximum(box.min(0) - 2, 0), np.minimum(box.max(0) + 3, D.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    Jc = np.ascontiguousarray(J[sl], np.float64)
    Mc = np.ascontiguousarray((D >= continue_floor * peak)[sl] | ends[sl])   # where lines may go on
    Lc = np.ascontiguousarray((flow["launch"].astype(np.int8) + 2 * flow["target"].astype(np.int8))[sl])

    def tracer(seeds):
        ls, rc, why = trace_fields(seeds - lo, Jc, Lc, zooms, step, max_len, keep, Mc)
        return [ln + lo.astype(np.float32) for ln in ls], rc, why

    summary = dict(max_lines=int(n), spacing_mm=spacing, lines_per_voxel=per_voxel, floor=floor,
                   continue_floor=continue_floor, step_voxels=step,
                   out_step_mm=float(keep * step * zooms.min()), bundle_voxels=int(on.sum()))
    lines, count, st = even_lines(on, ends, tracer, n, per_voxel, what="current lines")
    nib.save(nib.Nifti1Image(st["stops"], affine), f"{stem}_desc-currentlinestops_map.nii.gz")
    t0 = time.perf_counter()
    if not lines:
        log.warning("current lines: none from one end to the other (%d traced, all dropped)", st["dropped"])
        summary["current"] = dict(lines=0, dropped=st["dropped"], line_ends=st["line_ends"])
    else:
        cnt = np.array([len(ln) for ln in lines])
        seg = _segments(lines, D.shape)
        lens = np.bincount(seg[0], np.linalg.norm(seg[2] * zooms, axis=1), minlength=len(lines))
        t1 = time.perf_counter()
        w, l1, l2, its = fit_weights(lines, fit, zooms, segments=seg)
        t2 = time.perf_counter()
        world = np.split(nib.affines.apply_affine(affine, np.concatenate(lines, 0)).astype(np.float32),
                         np.cumsum(cnt)[:-1])
        if "trk" in formats:
            save(Tractogram(world, data_per_streamline={"weight": w[:, None].astype(np.float32)},
                            affine_to_rasmm=np.eye(4)),
                 f"{stem}_desc-currentlines_tractography.trk",
                 header={"dimensions": np.array(D.shape, np.int16), "voxel_sizes": zooms.astype(np.float32),
                         "voxel_to_rasmm": affine, "voxel_order": "RAS"})
        if "trx" in formats:
            _save_trx(world, w, D.shape, affine, f"{stem}_desc-currentlines_tractography.trx")
        c = summary["current"] = dict(
            lines=len(lines), reach_both_ends=len(lines), dropped=st["dropped"],
            dropped_same_end=st["dropped_same_end"], median_length_mm=float(np.median(lens)),
            bundle_voxels_with_a_line=int(np.sum(count[on] > 0)), line_ends=st["line_ends"],
            lines_per_voxel_median=float(np.median(count[on])),
            weight_fit_residual_l1=l1, weight_fit_residual_l2=l2, weight_fit_iterations=its,
            seconds=dict(tracing=round(st["seconds_tracing"], 2), seeding_and_counting=round(st["seconds_seeding"], 2),
                         segments=round(t1 - t0, 2), weights=round(t2 - t1, 2),
                         writing=round(time.perf_counter() - t2, 2), batches=st["batches"]))
        log.info("current lines: %d, each from one end to the other (%d more traced and dropped: %d with both "
                 "sides at the same end, the rest short of an end); median length %.0f mm; through %d of %d bundle "
                 "voxels, median %.0f per voxel; weights fit the density to %.1f%% (L1)", len(lines), st["dropped"],
                 st["dropped_same_end"], c["median_length_mm"], c["bundle_voxels_with_a_line"], int(on.sum()),
                 c["lines_per_voxel_median"], 100 * l1)
        log.info("current lines took (s): %s", ", ".join(f"{k} {v}" for k, v in c["seconds"].items()))
    log.info("all traced current lines' ends (two per line): %s; where they stop short of an end ROI: "
             "_desc-currentlinestops_map", ", ".join(f"{k} {v}" for k, v in st["line_ends"].items()))
    with open(f"{stem}_desc-flowlines.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    return summary


def from_files(stem, n=100000, floor=1e-3, step=0.25, spacing=None, continue_floor=1e-4, formats=("trk",)):
    """Lines again from a bundle's written fields, without solving: ``stem`` the bundle's prefix
    (<subject>_bundle-<Name>, as its maps are written).  Reads its density map, current
    (_desc-current_dwimap) and start / end masks (the round's launch end: the smaller, as in the
    solve).  The density is the bundle's (both rounds), not the round's: where seeds go, and what
    the weights fit."""
    import nibabel as nib

    img = nib.load(f"{stem}_desc-density_map.nii.gz")
    zooms = img.header.get_zooms()[:3]
    start = np.asarray(nib.load(f"{stem}_desc-start_mask.nii.gz").dataobj) > 0
    end = np.asarray(nib.load(f"{stem}_desc-end_mask.nii.gz").dataobj) > 0
    launch, target = (start, end) if start.sum() <= end.sum() else (end, start)
    import os

    if os.path.exists(f"{stem}_desc-summary.json"):           # the solve's own choice, when it says
        toward = json.load(open(f"{stem}_desc-summary.json")).get("result", {}).get("current_toward")
        if toward in ("start", "end"):
            launch, target = (end, start) if toward == "start" else (start, end)
    flow = dict(density=np.asarray(img.dataobj, np.float32),
                current=np.asarray(nib.load(f"{stem}_desc-current_dwimap.nii.gz").dataobj, np.float32),
                launch=launch, target=target)
    return flowlines(flow, zooms, img.affine, stem, n=n, floor=floor, step=step, save_fields=False,
                     spacing=spacing, continue_floor=continue_floor, formats=tuple(formats))


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(prog="python -m mpat.flowlines",
                                description="Evenly seeded reactive flowlines again from a bundle's written "
                                            "current, without solving (mpat --flowlines writes it)")
    p.add_argument("stem", nargs="+", help="a bundle's prefix: <out>/<subject>_bundle-<Name> (as its maps)")
    p.add_argument("-n", type=int, default=100000, help="lines, at most (default 100000)")
    p.add_argument("--spacing", type=float, default=None, metavar="MM",
                   help="about one line per MM x MM of each voxel's cross-section (default: as many as -n allows)")
    p.add_argument("--floor", type=float, default=1e-3,
                   help="seeds only where the density is at least this x its peak (default 1e-3)")
    p.add_argument("--continue-floor", type=float, default=1e-4,
                   help="lines stop where none of the 8 voxels around them has this x the density's peak "
                        "(default 1e-4)")
    p.add_argument("--step", type=float, default=0.25, help="step, voxels (default 0.25)")
    p.add_argument("--format", nargs="+", choices=("trk", "trx"), default=["trk"],
                   help="the lines' file format(s) (default trk)")
    p.add_argument("-v", "--verbose", action="store_true", help="log each batch of lines (seconds tracing, counting)")
    p.add_argument("--threads", type=int, default=None, help="threads (default: numba's, all cores)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    if a.threads:
        import numba

        numba.set_num_threads(a.threads)
    for st in a.stem:
        st = st[: -len("_desc-density_map.nii.gz")] if st.endswith("_desc-density_map.nii.gz") else st
        from_files(st, n=a.n, floor=a.floor, step=a.step, spacing=a.spacing,
                   continue_floor=a.continue_floor, formats=tuple(a.format))


if __name__ == "__main__":
    main()
