"""Evenly seeded reactive flowlines: streamlines from a bundle's solves (``mpat --flowlines``).

The lines follow the bundle's current: per voxel, its density in each heading times that
heading, summed over headings (the net flow of the bundle's walkers), every round of its solves
-- walkers launched from one end that reach the other -- pointed the same way, from the smaller
end to the other (Galerkin: the rounds launched from the other end flow the other way; the chain:
its launch kind's columns negated), so that it describes the walkers of the bundle's density map,
which the weights fit.  Between the ends it has (up to discretisation) no sources or sinks, so its
lines run from one end to the other and do not cross.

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

Ends: each line is drawn up to the grey matter as the T1 sees it -- cut where the white-matter
PVE (pyAFQ's pve_internal, the map pyAFQ stops tracking on, trilinear on its own grid) falls to
PVE_THRESHOLD (pyAFQ's 0.4), at the crossing, when that happens within TRIM_MM of its end: lines
stop on entering an end ROI's voxel, so their ends would otherwise lie on the voxel faces of the
diffusion grid, and near a staircase boundary the current runs along the steps before turning
in (hooks in the last mm).  Only near the ends: the same test along the whole line would cut it
wherever the PVE dips in the bundle (the internal capsule beside the deep grey matter).  A line
whose end lies short of that boundary keeps it (the current is zero past the end ROI's face).

Weights (``weights``; off by default): since the lines are spread evenly, each can carry a weight
(the .trk's per-streamline "weight"), fitted so that the sum over lines of weight x length (mm) in
a voxel is the bundle's density map there, as near as non-negative weights can: non-negative
least squares (fit_weights).  The summary (_desc-flowlines.json) then has the fit's relative
residual; it always has why the lines stopped.

The lines are kept laid end to end, a batch of seeds' at a time (points, counts), from tracing to
writing: no array per line.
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
    return _segments_flat(np.concatenate(lines, 0), np.array([len(ln) for ln in lines]), shape)


def _segments_flat(P, cnt, shape):
    """_segments of lines laid end to end (``P`` their points, ``cnt`` each one's count)."""
    P = np.asarray(P).astype(np.float64)
    L = np.repeat(np.arange(len(cnt)), cnt)
    same = L[1:] == L[:-1]
    mid = 0.5 * (P[1:] + P[:-1])[same]
    lin = np.ravel_multi_index(tuple(np.clip(np.rint(mid).astype(np.int64), 0, np.asarray(shape) - 1).T), shape)
    pv = np.ravel_multi_index(tuple(np.clip(np.rint(P).astype(np.int64), 0, np.asarray(shape) - 1).T), shape)
    return L[1:][same], lin, (P[1:] - P[:-1])[same], L, pv


def _pieces(chunks, points=None):
    """Lines laid end to end, (points, counts) chunks, again in pieces of about ``points`` points
    (default CHUNK_POINTS) at most -- whole lines, in order."""
    points = int(points or CHUNK_POINTS)
    for P, cnt in chunks:
        cnt = np.asarray(cnt, np.int64)
        if not len(cnt):
            continue
        ends = np.cumsum(cnt)
        cut = np.searchsorted(ends, np.arange(points, int(ends[-1]), points), side="right")
        lo = 0
        for hi in list(np.unique(cut[(cut > 0) & (cut < len(cnt))])) + [len(cnt)]:
            if hi > lo:
                a = int(ends[lo - 1]) if lo else 0
                yield P[a:int(ends[hi - 1])], cnt[lo:hi]
                lo = hi


def _as_chunks(lines):
    """A list of lines (arrays), CHUNK at a time, laid end to end: (points, counts) chunks."""
    for i in range(0, len(lines), CHUNK):
        part = lines[i:i + CHUNK]
        yield np.concatenate(part, 0), np.array([len(ln) for ln in part], np.int64)


def _line_voxels(chunks, shape, zooms, skip=None):
    """Per (line, voxel): the mm of the line in the voxel (its segments, by their midpoints, as
    _segments), summed -- of lines laid end to end (``chunks``: (points, counts); or a list of
    lines), a piece (_pieces) at a time, sorted by line then voxel, without the voxels ``skip``
    (X, Y, Z bool) -- and each line's length (mm, all its segments).  Returns (lines' pair counts
    (one per line), voxel (linear index, int32 / int64), mm, lengths)."""
    if len(chunks) and not isinstance(chunks[0], tuple):
        chunks = _as_chunks(chunks)
    zooms = np.asarray(zooms, np.float64)
    NV = int(np.prod(shape))
    vt = np.int32 if NV < 2 ** 31 else np.int64
    sk = None if skip is None else np.asarray(skip, bool).ravel()
    per, vox, mms, lens = [], [], [], []
    for P, cnt in _pieces(chunks):
        Ls, lin, d, _, _ = _segments_flat(P, cnt, shape)
        mm = np.linalg.norm(d * zooms, axis=1)
        del d
        lens.append(np.bincount(Ls, mm, minlength=len(cnt)))
        if sk is not None:
            keep = ~sk[lin]
            Ls, lin, mm = Ls[keep], lin[keep], mm[keep]
        key, inv = np.unique(Ls * NV + lin, return_inverse=True)
        mms.append(np.bincount(inv.ravel(), mm, minlength=len(key)))
        per.append(np.bincount(key // NV, minlength=len(cnt)))
        vox.append((key % NV).astype(vt))
        del Ls, lin, mm, key, inv
    cat = (lambda x, dt: np.concatenate(x) if x else np.zeros(0, dt))
    return cat(per, np.int64), cat(vox, vt), cat(mms, np.float64), cat(lens, np.float64)


def even_lines(on, ends, tracer, n, per_voxel=None, rng=0, what="lines", seeds_in=None, shift=None):
    """Lines from one end to the other (``tracer(seeds)`` -> trace_halves's halves, the end labels
    reached -- 1 and 2 -- and why each half stopped; ``shift``: added to their points), seeded
    evenly over the voxels ``on`` (not
    ``ends``; or ``seeds_in``): in batches, at random points in the voxels the fewest such lines have passed through
    so far (random among equals), until each has ``per_voxel`` lines through it (None: no limit) or
    there are ``n`` lines (several seeds per voxel in a batch when there are fewer candidates than
    the batch needs).  A line that does not reach end 1 at one side and end 2 at the other is
    dropped, and its seed voxel is tried twice at most.  Returns (lines: a batch's at a time, laid
    end to end, (points float32, counts) -- lines through each voxel (X, Y, Z), stats): every traced
    line's ends by why they stopped (line_ends, by STOPS), the lines
    dropped (and of them, those with both sides at the same end), the ends short of an end ROI per
    voxel (stops, X, Y, Z), seconds tracing and seeding (placing seeds, counting), batches."""
    rng = np.random.default_rng(rng)
    t_trace = t_rest = 0.0
    batches = 0
    shape = on.shape
    NV = on.size
    count = np.zeros(NV, np.int64)
    tries = np.zeros(NV, np.int8)
    cand0 = (on & ~ends if seeds_in is None else seeds_in & ~ends).ravel()
    ijk = np.argwhere(on).astype(np.float64)
    ax = np.linalg.eigh(np.cov((ijk - ijk.mean(0)).T))[1][:, -1] if len(ijk) > 3 else np.ones(3) / 3 ** 0.5
    t = ijk @ ax
    lvox = max(2.0, float(t.max() - t.min()))               # voxels per line, a first guess
    top = np.inf if per_voxel is None else int(per_voxel)
    chunks, nl = [], 0
    last = np.full(NV, -1, np.int64)                       # the last line counted in each voxel
    whys = np.zeros(len(STOPS), np.int64)
    stops = np.zeros(NV, np.float32)
    dropped = same = 0
    while nl < n:
        cv = np.flatnonzero(cand0 & (tries < 2) & (count < top))
        if not len(cv):
            break
        # a batch: with per_voxel, about enough lines to bring the candidates up to it; without, 1/50
        # of n (fewer, longer batches); the fewest lines first either way
        need = np.sum(top - count[cv]) if per_voxel is not None else 0
        B = int(min(n - nl, max(16, np.ceil(need / lvox), 0 if per_voxel else n // 50)))
        order = cv[np.lexsort((rng.random(len(cv)), count[cv]))]
        reps = B // len(cv)                                # more lines than candidates: each gets reps (or reps + 1)
        pick = np.concatenate([np.tile(cv, reps), order[: B - reps * len(cv)]])
        seeds = np.stack(np.unravel_index(pick, shape), 1) + rng.random((B, 3)) - 0.5
        had = count[pick]
        t0 = time.perf_counter()
        halves, rc, why = tracer(seeds)
        t1 = time.perf_counter()
        # every traced line's ends: why they stopped, and where when short of an end ROI
        whys += np.bincount(why.ravel(), minlength=len(STOPS))
        pa, na, pb, nb = halves
        cnt = na + nb - 1
        r = np.arange(len(cnt))
        tips = np.stack([pa[r, na - 1], pb[r, nb - 1]], 1)  # + half's end, - half's end
        tips = tips if shift is None else tips + shift
        v = np.clip(np.rint(tips[why != 1]).astype(np.int64), 0, np.asarray(shape) - 1)
        np.add.at(stops, np.ravel_multi_index(tuple(v.T), shape), 1.0)
        good = (cnt >= 3) & (np.minimum(rc[:, 0], rc[:, 1]) == 1) & (np.maximum(rc[:, 0], rc[:, 1]) == 2)
        dropped += int((~good).sum())
        same += int(np.sum(~good & (rc[:, 0] == rc[:, 1]) & (rc[:, 0] > 0)))
        tries[pick[~good]] += 1
        if good.any():
            P, c = _joined(halves, np.flatnonzero(good))
            del halves
            P = P if shift is None else P + shift
            per = np.empty(len(c), np.int64)               # the voxels each line passes through (its points')
            _count_nb(P, c, shape[0], shape[1], shape[2], count, last, nl, per)
            lvox = max(2.0, float(np.median(per)))
            chunks.append((P, c))
            nl += len(c)
        t2 = time.perf_counter()
        t_trace, t_rest, batches = t_trace + t1 - t0, t_rest + t2 - t1, batches + 1
        log.debug("%s: batch %d, %d seeds in voxels with %d-%d lines (%d candidates): traced in %.2f s, counted in "
                  "%.2f s; %d lines (%d dropped so far)", what, batches, B, had.min(), had.max(), len(cv),
                  t1 - t0, t2 - t1, nl, dropped)
    stats = dict(line_ends={k: int(whys[i]) for i, k in enumerate(STOPS)}, dropped=dropped, dropped_same_end=same,
                 stops=stops.reshape(shape), seconds_tracing=t_trace, seconds_seeding=t_rest, batches=batches)
    return chunks, count.reshape(shape), stats


def fit_weights(lines, density, zooms, tol=1e-6, max_iter=500, pairs=None, skip=None):
    """Non-negative weights w (one per line) for which sum_l w_l x (mm of line l in voxel v) is as
    near ``density`` (v) as they can make it: least squares, by L-BFGS-B with w >= 0 (products a
    thread per row), from each line's mean of density / (mm of lines) over its length, until an
    iteration lowers the squared residual by less than tol of the density's own sum of squares (or
    max_iter).  ``pairs``: _line_voxels(lines, ..., skip=skip), when at hand (a list: emptied once
    the matrix holds them).  ``skip`` (X, Y, Z
    bool): voxels left out of the fit and the residual -- the end ROIs', where the lines stop (their
    last piece lies there) but the density, the walkers' between the ends, is 0, which would pull
    every line's weight down.  Returns (w, relative residual over the other voxels: L1, L2,
    iterations).  The matrix is built line by line from the pairs (each line's voxels and mm in
    them), no larger than the two copies of it the products need."""
    from scipy import sparse
    from scipy.optimize import minimize

    shape = density.shape
    D = np.clip(np.asarray(density, np.float64), 0, None).ravel()
    per, vox, mm = (_line_voxels(lines, shape, zooms, skip) if pairs is None else pairs)[:3]
    nl = len(per)
    if skip is not None:
        D = np.where(np.asarray(skip, bool).ravel(), 0.0, D)
    has = np.zeros(D.size, bool)
    has[vox] = True
    rows = np.flatnonzero(has)
    del has
    row_of = np.full(D.size, -1, np.int32 if len(rows) < 2 ** 31 else np.int64)
    row_of[rows] = np.arange(len(rows))
    indptr = np.zeros(nl + 1, np.int64)
    np.cumsum(per, out=indptr[1:])
    At = sparse.csr_matrix((mm, row_of[vox], indptr), shape=(nl, len(rows)))   # a line per row
    del row_of, vox, per, mm
    if isinstance(pairs, list):                           # handed over: let its voxels go before A is made
        pairs.clear()
    A = At.T.tocsr()
    scale = max(float(np.linalg.norm(D)), 1e-30)
    y = D[rows] / scale                                     # 0.5 |y|^2 <= 0.5: tol is relative to the density
    w = _dot(At, y / np.maximum(_dot(A, np.ones(nl)), 1e-30)) / np.maximum(_dot(At, np.ones(len(rows))), 1e-30)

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


@njit(parallel=True, cache=True)
def _join_nb(pa, na, pb, nb, sel, off, out):
    for q in prange(len(sel)):
        i, o = sel[q], off[q]
        for m in range(nb[i]):                  # the backward half, reversed, ending at the seed
            out[o + m] = pb[i, nb[i] - 1 - m]
        o += nb[i]
        for m in range(1, na[i]):               # then the forward half after the seed
            out[o + m - 1] = pa[i, m]


def _joined(halves, sel):
    """The lines ``sel`` of a tracer's halves (forward points, counts, backward points, counts),
    joined at their seeds and laid end to end: (points (m, 3) float32, each line's count)."""
    pa, na, pb, nb = halves
    sel = np.asarray(sel, np.int64)
    cnt = (na[sel] + nb[sel] - 1).astype(np.int64)
    P = np.empty((int(cnt.sum()), 3), np.float32)
    _join_nb(pa, na, pb, nb, sel, np.cumsum(cnt) - cnt, P)
    return P, cnt


@njit(cache=True)
def _count_nb(P, cnt, sx, sy, sz, count, last, l0, per):
    """count[v] += 1 for each line through voxel v (a point's nearest voxel centre, clipped to the
    array), once a line; per[l]: line l's voxels.  ``last``: the last line (l0 + l) counted in each."""
    o = 0
    for q in range(len(cnt)):
        k = 0
        tag = l0 + q
        for m in range(o, o + cnt[q]):
            x = min(max(int(np.rint(P[m, 0])), 0), sx - 1)
            y = min(max(int(np.rint(P[m, 1])), 0), sy - 1)
            z = min(max(int(np.rint(P[m, 2])), 0), sz - 1)
            v = (x * sy + y) * sz + z
            if last[v] != tag:
                last[v] = tag
                count[v] += 1
                k += 1
        per[q] = k
        o += cnt[q]


@njit(parallel=True, cache=True)
def _lengths_nb(P, off, cnt, zooms, out):
    for q in prange(len(cnt)):
        acc = 0.0
        for m in range(off[q] + 1, off[q] + cnt[q]):
            d0 = (np.float64(P[m, 0]) - np.float64(P[m - 1, 0])) * zooms[0]
            d1 = (np.float64(P[m, 1]) - np.float64(P[m - 1, 1])) * zooms[1]
            d2 = (np.float64(P[m, 2]) - np.float64(P[m - 1, 2])) * zooms[2]
            acc += np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
        out[q] = acc


def _lengths(chunks, zooms):
    """Each line's length (mm) of lines laid end to end (``chunks``: (points, counts))."""
    out = []
    zooms = np.asarray(zooms, np.float64)
    for P, cnt in chunks:
        cnt = np.asarray(cnt, np.int64)
        o = np.empty(len(cnt))
        _lengths_nb(P, np.cumsum(cnt) - cnt, cnt, zooms, o)
        out.append(o)
    return np.concatenate(out) if out else np.zeros(0)


def trace_halves(seeds, J, ends, zooms, step=0.25, max_len=300.0, keep=1, dom=None):
    """trace, compiled and threaded, along the current J (X, Y, Z, 3; voxel coordinates).  Lines
    stop where J is zero, after entering ``ends`` (labels, 0 none; the voxel a point is in: nearest centre),
    where none of the 8 voxels around a point (its interpolation cell) is in ``dom`` (None: all;
    ends are always in it), on leaving the array, or after max_len mm.  Returns trace's lines as
    their two halves from the seed (forward points (n, m, 3) float32, their counts; backward points,
    counts: _joined joins them), the end label each half reached (n, 2: + half, - half; 0 none), and
    why each half stopped (n, 2; indices into STOPS)."""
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
    return (pa, na, pb, nb), np.stack(reached, 1), np.stack(whys, 1)


PVE_THRESHOLD = 0.4     # the white matter ends where its PVE falls to this (pyAFQ's tracking threshold)
TRIM_MM = 3.0           # ... looked for this close to a line's end (mm along it)


def pve_on(path, affine):
    """The white-matter PVE of ``path`` (pyAFQ's pve_internal: csf, gm, wm; or one volume) and
    the 4x4 from the fODF grid's voxels (``affine``) to its own: (volume, A), as Galerkin's stop map."""
    import nibabel as nib

    img = nib.load(str(path))
    vol = np.asarray(img.dataobj, np.float32)
    if vol.ndim == 4:
        vol = vol[..., 2]
    return np.ascontiguousarray(vol), np.linalg.inv(img.affine) @ np.asarray(affine, np.float64)


CHUNK = 200000          # lines per pass over all their points, as a list of lines
CHUNK_POINTS = 20_000_000   # points per pass over lines laid end to end (_segments: ~2 GB)


def trim_ends(lines, pve, zooms, thr=PVE_THRESHOLD, reach=TRIM_MM, inplace=False):
    """Each line cut where the white matter ends (``pve``: (volume, A), pve_on): at either end, when
    the PVE (trilinear on its own grid) is <= thr there and rises above it within ``reach`` mm of
    that end, the line ends at the crossing (linear between the points either side).  Returns the
    lines and how many ends were cut, and the median mm cut off.  (trim_flat on them, CHUNK
    lines at a time; ``inplace``: into ``lines`` itself, a list, each chunk's old lines let go as
    it is cut.)"""
    out, n_cut, cut_mm = (lines if inplace else []), 0, []
    for i in range(0, len(lines), CHUNK):
        part = lines[i:i + CHUNK]
        if not len(part):
            continue
        cnt = np.array([len(ln) for ln in part], np.int64)
        dt = np.result_type(np.float32, *{ln.dtype for ln in part})
        P, cnt2, c, m = trim_flat(np.concatenate(part, 0).astype(dt, copy=False), cnt, pve, zooms, thr, reach)
        pieces = [piece.astype(np.result_type(np.float32, ln.dtype), copy=False)
                  for ln, piece in zip(part, np.split(P, np.cumsum(cnt2)[:-1]))]
        del part, P
        if inplace:
            out[i:i + len(pieces)] = pieces
        else:
            out += pieces
        n_cut += c
        cut_mm.append(m)
    cut_mm = np.concatenate(cut_mm) if cut_mm else np.zeros(0)
    return out, n_cut, float(np.median(cut_mm)) if len(cut_mm) else 0.0


def trim_flat(P, cnt, pve, zooms, thr=PVE_THRESHOLD, reach=TRIM_MM):
    """trim_ends on lines laid end to end: ``P`` (sum cnt, 3) voxel coordinates, ``cnt`` each line's
    points.  Returns (the cut lines' points (same dtype), their counts, the ends cut, the mm cut off
    at each cut end).  Parallel over the lines; the PVE is read only within ``reach`` of the ends."""
    vol, A = pve
    vol = np.ascontiguousarray(vol, np.float32 if np.asarray(vol).dtype != np.float64 else np.float64)
    if vol.ndim == 3:
        vol = vol[..., None]
    cnt = np.asarray(cnt, np.int64)
    off = np.cumsum(cnt) - cnt
    A = np.asarray(A, np.float64)
    zooms = np.asarray(zooms, np.float64)
    n = len(cnt)
    s = np.empty(len(P))
    ab = np.empty((n, 2), np.int64)
    ends = np.zeros((n, 2, 3), np.float32)               # (the new end points: float32, as before)
    mm = np.full((n, 2), -1.0)
    _trim_plan(np.ascontiguousarray(P), off, cnt, vol, A, zooms, float(thr), float(reach), s, ab, ends, mm)
    cut = mm >= 0
    cnt2 = ab[:, 1] - ab[:, 0] + 1 + cut[:, 0] + cut[:, 1]
    out = np.empty((int(cnt2.sum()), 3), P.dtype)
    _trim_write(np.ascontiguousarray(P), off, ab, cut, ends, np.cumsum(cnt2) - cnt2, out)
    return out, cnt2, int(cut.sum()), mm[cut]


@njit(parallel=True, cache=True)
def _trim_plan(P, off, cnt, vol, A, zooms, thr, reach, s, ab, ends, mm):
    """Per line: the points kept (ab: first, last, line-local), the new end points where cut
    (ends), and the mm cut off (mm; -1 where not cut).  ``s`` scratch: mm from each line's start."""
    for k in prange(len(cnt)):
        o, c = off[k], cnt[k]
        acc = 0.0
        s[o] = 0.0
        for g in range(1, c):
            d0 = (np.float64(P[o + g, 0]) - np.float64(P[o + g - 1, 0])) * zooms[0]
            d1 = (np.float64(P[o + g, 1]) - np.float64(P[o + g - 1, 1])) * zooms[1]
            d2 = (np.float64(P[o + g, 2]) - np.float64(P[o + g - 1, 2])) * zooms[2]
            acc += np.sqrt(d0 * d0 + d1 * d1 + d2 * d2)
            s[o + g] = acc
        tot = acc
        ab[k, 0], ab[k, 1] = 0, c - 1
        # from the start: the first point above thr within reach; the PVE at the point before it
        lo, pv_lo, pv_lo1, pv_first = -1, 0.0, 0.0, 0.0
        prev = 0.0
        for g in range(c):
            if s[o + g] > reach:
                break
            v = _pv(P, o + g, vol, A)
            if g == 0:
                pv_first = v
            if v > thr:
                lo, pv_lo, pv_lo1 = g, v, prev
                break
            prev = v
        # from the end: the last point above thr within reach
        hi, pv_hi, pv_hi1, pv_last = -1, 0.0, 0.0, 0.0
        prev = 0.0
        for g in range(c - 1, -1, -1):
            if tot - s[o + g] > reach:
                break
            v = _pv(P, o + g, vol, A)
            if g == c - 1:
                pv_last = v
            if v > thr:
                hi, pv_hi, pv_hi1 = g, v, prev
                break
            prev = v
        cut_a = pv_first <= thr and lo >= 0
        cut_b = pv_last <= thr and hi >= 0
        a = lo if cut_a else 0
        b = hi if cut_b else c - 1
        if not a < b:
            continue
        if cut_a:
            f = (pv_lo - thr) / max(pv_lo - pv_lo1, 1e-12)
            for q in range(3):
                x0 = np.float64(P[o + lo, q])
                ends[k, 0, q] = x0 + f * (np.float64(P[o + lo - 1, q]) - x0)
            mm[k, 0] = s[o + lo]
        if cut_b:
            f = (pv_hi - thr) / max(pv_hi - pv_hi1, 1e-12)
            for q in range(3):
                x0 = np.float64(P[o + hi, q])
                ends[k, 1, q] = x0 + f * (np.float64(P[o + hi + 1, q]) - x0)
            mm[k, 1] = tot - s[o + hi]
        ab[k, 0], ab[k, 1] = a, b


@njit(cache=True, inline="always")
def _pv(P, g, vol, A):
    x, y, z = np.float64(P[g, 0]), np.float64(P[g, 1]), np.float64(P[g, 2])
    return _tri(vol, A[0, 0] * x + A[0, 1] * y + A[0, 2] * z + A[0, 3],
                A[1, 0] * x + A[1, 1] * y + A[1, 2] * z + A[1, 3],
                A[2, 0] * x + A[2, 1] * y + A[2, 2] * z + A[2, 3], 0)


@njit(parallel=True, cache=True)
def _trim_write(P, off, ab, cut, ends, start, out):
    for k in prange(len(off)):
        j = start[k]
        if cut[k, 0]:
            out[j] = ends[k, 0]
            j += 1
        for g in range(off[k] + ab[k, 0], off[k] + ab[k, 1] + 1):
            out[j] = P[g]
            j += 1
        if cut[k, 1]:
            out[j] = ends[k, 1]


def find_pve(stem):
    """pyAFQ's PVE for a bundle's outputs (``stem``: <folder>/<subject>_bundle-<Name>): the path its
    flowlines' summary recorded, else <subject>*_desc-pve_probseg.nii.gz in its folder, the one
    above (pyAFQ's output folder, where MPAT's sits) or the one above that, or a folder in them."""
    import os
    from pathlib import Path

    js = f"{stem}_desc-flowlines.json"
    if os.path.exists(js):
        p = json.load(open(js)).get("pve")
        if p and os.path.exists(p):
            return p
    d = Path(stem).parent
    subject = Path(stem).name.split("_bundle-")[0]
    looked = []
    for base in (d, d.parent, d.parent.parent):
        for pat in (f"{subject}*_desc-pve_probseg.nii.gz", f"*/{subject}*_desc-pve_probseg.nii.gz"):
            looked.append(str(base / pat))
            hits = sorted(base.glob(pat))
            if hits:
                return str(hits[0])
    raise FileNotFoundError("pyAFQ's PVE (where the lines end: the T1's grey matter) not found; looked for "
                            + ", ".join(looked) + " -- pass --pve")


def _write_lines(chunks, w, affine, shape, zooms, base, formats):
    """Lines laid end to end (``chunks``: (points, counts), voxel coordinates) as <base>.trk / .trx
    (``formats``) in RAS mm, with their "weight" (``w``; None: none): the TRK as nibabel writes it
    (save_trk_flat), the TRX as trx-python does (save_trx_flat), a chunk's RAS copy at a time."""
    import nibabel as nib

    from .trxio import save_trk_flat, save_trx_flat

    def ras():
        for P, cnt in chunks:
            yield nib.affines.apply_affine(affine, P).astype(np.float32), cnt

    if "trk" in formats:
        save_trk_flat(f"{base}.trk", ras(), affine, shape, zooms, w)
    if "trx" in formats:
        save_trx_flat(f"{base}.trx", ras(), affine, shape, w)


COLOR_PERCENTILE = 99.5     # colorflow: full brightness at this percentile of the magnitude (pyAFQ's FA: 1)


def colorflow(rgb, magnitude=None, percentile=COLOR_PERCENTILE):
    """A colorflow map, as pyAFQ's color FA (dipy.reconst.dti.color_fa: |e1| x FA, red the array's
    first axis, green its second, blue its third): (X, Y, Z, 3) float32 in [0, 1], each voxel's
    colour the absolute components of ``rgb`` (X, Y, Z, 3: a flow, or a sum of axes weighted by
    their density) made unit, its brightness ``magnitude`` (default |rgb|) over its
    ``percentile``-th percentile among the voxels with any, clipped at 1."""
    rgb = np.abs(np.asarray(rgb, np.float64))
    norm = np.linalg.norm(rgb, axis=-1)
    mag = norm if magnitude is None else np.asarray(magnitude, np.float64)
    pos = mag[(mag > 0) & (norm > 0)]
    if not len(pos):
        return np.zeros(rgb.shape, np.float32)
    bright = np.clip(mag / np.percentile(pos, percentile), 0, 1)
    return (rgb / np.maximum(norm, 1e-300)[..., None] * bright[..., None]).astype(np.float32)


def save_colorflow(path, rgb, affine, magnitude=None, what="current"):
    import nibabel as nib

    img = nib.Nifti1Image(colorflow(rgb, magnitude), np.asarray(affine, np.float64))
    img.header["descrip"] = f"MPAT colorflow ({what}): |direction| x brightness, as color FA"[:79].encode()
    nib.save(img, path)


def flowlines(flow, zooms, affine, stem, n=100000, floor=1e-3, step=0.25, save_fields=True, spacing=None,
              out_step=0.5, max_len=300.0, continue_floor=1e-4, formats=("trk",), seed="bundle", weights=False):
    """Current lines for one bundle, from ``flow``: density (X, Y, Z: the bundle's, for where seeds
    go), current (X, Y, Z, 3; in the array's axes, mm-scaled), launch and target (bool (X, Y, Z): the
    end ROIs the current runs from and to), and optionally fit (X, Y, Z: the density the weights reproduce; default
    ``density``), and pve: pyAFQ's PVE (a path, or (volume, A) as pve_on's), where the lines end
    (trim_ends).  Seeds where the density is at least ``floor`` x its peak, evenly over (``seed``)
    the bundle ("bundle") or over its voxels next to either end ROI ("ends": the same lines through
    each, whatever its density); lines go on while one of the 8 voxels around them has
    ``continue_floor`` x it (or is an end's); "start" / "end": over its voxels next to that end ROI
    alone (flow["toward"], the end the current runs to, tells which is which).  ``n`` lines at
    most; ``spacing`` (mm) sets the lines per voxel seeded in instead (None: as many as ``n``
    allows).  Writes <stem>_desc-current_dwimap.nii.gz and its colorflow map,
    <stem>_desc-colorflow_dwimap.nii.gz (save_fields), <stem>_desc-currentlines_tractography.{trk,trx}
    (``formats``: either or both; with each line's "weight" when ``weights``: fit_weights),
    <stem>_desc-currentlinestops_map.nii.gz and <stem>_desc-flowlines.json (a summary).  Returns
    the summary."""
    import nibabel as nib

    zooms = np.asarray(zooms, np.float64)
    if flow.get("pve") is None:
        raise ValueError("flowlines: no PVE (flow['pve']): the lines end at the T1's grey matter (trim_ends)")
    pve = flow["pve"]
    pve_path = None if isinstance(pve, tuple) else str(pve)
    if pve_path is not None:
        pve = pve_on(pve_path, affine)
    D = np.clip(flow["density"], 0, None)
    J = flow["current"] / zooms                            # voxel coordinates
    fit = flow.get("fit")
    fit = D if fit is None else np.clip(np.asarray(fit, np.float64), 0, None)
    if save_fields:
        nib.save(nib.Nifti1Image(flow["current"].astype(np.float32), affine), f"{stem}_desc-current_dwimap.nii.gz")
        save_colorflow(f"{stem}_desc-colorflow_dwimap.nii.gz", flow["current"], affine)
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
        return trace_halves(seeds - lo, Jc, Lc, zooms, step, max_len, keep, Mc)

    seeds_in = None
    if seed in ("ends", "start", "end"):                  # the bundle's voxels next to either end, or one
        from scipy import ndimage as ndi

        if seed == "ends":
            side = ends
        else:
            if flow.get("toward") not in ("start", "end"):
                raise ValueError(f"seed {seed!r}: which end is the start is not known (flow['toward'])")
            side = flow["target"] if seed == flow["toward"] else flow["launch"]
        seeds_in = on & ~ends & ndi.binary_dilation(side, np.ones((3, 3, 3), bool))
    elif seed != "bundle":
        raise ValueError(f"seed: 'bundle', 'ends', 'start' or 'end', not {seed!r}")
    summary = dict(max_lines=int(n), seed=seed, weights=bool(weights), pve=pve_path, pve_threshold=PVE_THRESHOLD, trim_mm=TRIM_MM,
                   spacing_mm=spacing, lines_per_voxel=per_voxel, floor=floor,
                   continue_floor=continue_floor, step_voxels=step,
                   out_step_mm=float(keep * step * zooms.min()), bundle_voxels=int(on.sum()),
                   seed_voxels=int(on.sum() if seeds_in is None else seeds_in.sum()))
    chunks, count, st = even_lines(on, ends, tracer, n, per_voxel, what="current lines", seeds_in=seeds_in,
                                   shift=lo.astype(np.float32))
    nl = sum(len(c) for _, c in chunks)
    nib.save(nib.Nifti1Image(st["stops"], affine), f"{stem}_desc-currentlinestops_map.nii.gz")
    t0 = time.perf_counter()
    if not nl:
        log.warning("current lines: none from one end to the other (%d traced, all dropped)", st["dropped"])
        summary["current"] = dict(lines=0, dropped=st["dropped"], line_ends=st["line_ends"])
    else:
        trimmed, cut = 0, []
        for i, (P, c) in enumerate(chunks):                  # in place: each batch's old points let go
            P, c, k, mm = trim_flat(P, c, pve, zooms)
            chunks[i] = (P, c)
            trimmed += k
            cut.append(mm)
        cut = np.concatenate(cut)
        trim_mm = float(np.median(cut)) if len(cut) else 0.0
        t1 = time.perf_counter()
        w = None
        if weights:
            pairs = list(_line_voxels(chunks, D.shape, zooms, skip=ends))
            lens = pairs.pop()
            w, l1, l2, its = fit_weights(None, fit, zooms, pairs=pairs, skip=ends)
            del pairs
        else:
            lens = _lengths(chunks, zooms)
        t2 = time.perf_counter()
        _write_lines(chunks, w, affine, D.shape, zooms, f"{stem}_desc-currentlines_tractography", formats)
        secs = dict(tracing=round(st["seconds_tracing"], 2), seeding_and_counting=round(st["seconds_seeding"], 2),
                    trimming=round(t1 - t0, 2))
        secs.update({"weights": round(t2 - t1, 2)} if weights else {"lengths": round(t2 - t1, 2)})
        secs.update(writing=round(time.perf_counter() - t2, 2), batches=st["batches"])
        c = summary["current"] = dict(
            lines=nl, reach_both_ends=nl, dropped=st["dropped"],
            seed_voxels_with_a_line=int(np.sum(count[on if seeds_in is None else seeds_in] > 0)),
            dropped_same_end=st["dropped_same_end"], median_length_mm=float(np.median(lens)),
            ends_cut_at_grey_matter=trimmed, cut_mm_median=round(trim_mm, 2),
            bundle_voxels_with_a_line=int(np.sum(count[on] > 0)), line_ends=st["line_ends"],
            lines_per_voxel_median=float(np.median(count[on])))
        if weights:
            c.update(weight_fit_residual_l1=l1, weight_fit_residual_l2=l2, weight_fit_iterations=its)
        c["seconds"] = secs
        log.info("current lines: %d, each from one end to the other (%d more traced and dropped: %d with both "
                 "sides at the same end, the rest short of an end); median length %.0f mm; through %d of %d bundle "
                 "voxels, median %.0f per voxel%s", nl, st["dropped"], st["dropped_same_end"],
                 c["median_length_mm"], c["bundle_voxels_with_a_line"], int(on.sum()), c["lines_per_voxel_median"],
                 f"; weights fit the density to {100 * l1:.1f}% (L1)" if weights else "")
        log.info("current lines: %d of their %d ends cut where the white matter ends (PVE <= %g; median %.2f mm "
                 "off)", trimmed, 2 * nl, PVE_THRESHOLD, trim_mm)
        log.info("current lines took (s): %s", ", ".join(f"{k} {v}" for k, v in c["seconds"].items()))
    log.info("all traced current lines' ends (two per line): %s; where they stop short of an end ROI: "
             "_desc-currentlinestops_map", ", ".join(f"{k} {v}" for k, v in st["line_ends"].items()))
    with open(f"{stem}_desc-flowlines.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    return summary


def from_files(stem, n=100000, floor=1e-3, step=0.25, spacing=None, continue_floor=1e-4, formats=("trk",),
               seed="bundle", pve=None, weights=False):
    """Lines again from a bundle's written fields, without solving: ``stem`` the bundle's prefix
    (<subject>_bundle-<Name>, as its maps are written).  Reads its density map, current
    (_desc-current_dwimap) and start / end masks (the launch end: the smaller, as in the solve),
    and pyAFQ's PVE (``pve``, else find_pve).
    (A current written before both rounds were summed is one round's: the weights then fit a
    density it describes only in part.)"""
    import nibabel as nib

    img = nib.load(f"{stem}_desc-density_map.nii.gz")
    zooms = img.header.get_zooms()[:3]
    start = np.asarray(nib.load(f"{stem}_desc-start_mask.nii.gz").dataobj) > 0
    end = np.asarray(nib.load(f"{stem}_desc-end_mask.nii.gz").dataobj) > 0
    launch, target = (start, end) if start.sum() <= end.sum() else (end, start)
    import os

    toward = "end" if launch is start else "start"
    if os.path.exists(f"{stem}_desc-summary.json"):           # the solve's own choice, when it says
        t = json.load(open(f"{stem}_desc-summary.json")).get("result", {}).get("current_toward")
        if t in ("start", "end"):
            toward = t
            launch, target = (end, start) if toward == "start" else (start, end)
    flow = dict(density=np.asarray(img.dataobj, np.float32),
                current=np.asarray(nib.load(f"{stem}_desc-current_dwimap.nii.gz").dataobj, np.float32),
                launch=launch, target=target, toward=toward, pve=pve or find_pve(stem))
    return flowlines(flow, zooms, img.affine, stem, n=n, floor=floor, step=step, save_fields=False,
                     spacing=spacing, continue_floor=continue_floor, formats=tuple(formats), seed=seed,
                     weights=weights)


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
    p.add_argument("--pve", default=None, metavar="PATH",
                   help="pyAFQ's PVE (<subject>_desc-pve_probseg.nii.gz; default: found beside the outputs)")
    p.add_argument("--seed", choices=("bundle", "ends", "start", "end"), default="bundle",
                   help="seeds evenly over the bundle (default), over its voxels next to either end ROI, or next "
                        "to its start / end ROI only")
    p.add_argument("--format", nargs="+", choices=("trk", "trx"), default=["trk"],
                   help="the lines' file format(s) (default trk)")
    p.add_argument("--weights", action="store_true",
                   help="fit each line's weight to the bundle's density (slower; default: no weights)")
    p.add_argument("--colorflow-only", action="store_true",
                   help="only write each bundle's colorflow map from its current (<stem>_desc-colorflow_dwimap), "
                        "no lines")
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
        if a.colorflow_only:
            import nibabel as nib

            img = nib.load(f"{st}_desc-current_dwimap.nii.gz")
            save_colorflow(f"{st}_desc-colorflow_dwimap.nii.gz", np.asarray(img.dataobj, np.float32), img.affine)
            log.info("colorflow map: %s_desc-colorflow_dwimap.nii.gz", st)
            continue
        from_files(st, n=a.n, floor=a.floor, step=a.step, spacing=a.spacing,
                   continue_floor=a.continue_floor, formats=tuple(a.format), seed=a.seed,
                   pve=a.pve, weights=a.weights)


if __name__ == "__main__":
    main()
