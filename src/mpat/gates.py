"""Gates: include ROIs (waypoints) as exclusions.

A waypoint on a surface the bundle must cross anyway says "where the bundle crosses this
surface, it is in the ROI", so the surface outside the ROI can be excluded instead: walkers
crossing it elsewhere are lost.  For a solve that is one avoid set instead of two per include ROI
(inclusion-exclusion doubles the solves); the result differs only for streamlines that cross the
surface outside the ROI and come back through it, which the include ROI keeps and the gate does
not.

``planes_spec`` builds the surfaces from the ROIs' planes: every voxel goes to the stretch of the
bundle (before the first ROI, between the first and the second, ..., after the last) it lies
deepest inside, by its signed distances to the planes, and the walls between stretches stand --
on the planes, meeting in Ys where planes cross.  The ends
are cut to (or made from) the first and last stretches.  ``gate`` is one plane's gate.
"""
from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage

log = logging.getLogger("mpat")

HOLE_R = 0.75       # a gate's hole: where the plane is within this x the largest voxel side of the ROI's projection
FLAT = 1.5          # an ROI is flat when its thickness (std along the normal, voxels) is at most this ...
FLAT_RATIO = 0.5    # ... and at most this x its extent in the plane (std of the larger in-plane axis)
SIDE = 0.9          # each end's share of voxels that must lie on its side of the plane
MARGIN = 2.0        # and the ends' mean distances from the plane, voxels, at least


def _plane(roi, zooms):
    """Centre, unit normal, in-plane axes (u, v) in voxel units scaled by ``zooms``, and the ROI's
    thickness and in-plane extent (standard deviations)."""
    z = np.asarray(zooms, np.float64)
    P = np.argwhere(roi) * z
    c = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    return c, V[:, 0], V[:, 2], V[:, 1], np.sqrt(max(w[0], 0.0)), np.sqrt(max(w[2], 0.0))


def _columns(roi, zooms, reach=None):
    """The ROI's footprint on its fitted plane, as columns along the normal: the voxels whose
    projection onto the plane lies within HOLE_R x the largest voxel side of an ROI voxel's
    projection (with anisotropic voxels, the ROI's projections lie up to the largest side apart:
    the smallest would leave stripes between them), within ``reach`` voxels (of the smallest side)
    of the plane (None: all of them); and the plane's signed distance (voxels of the smallest
    side).  3-D bool, 3-D float."""
    from scipy.spatial import cKDTree

    z = np.asarray(zooms, np.float64)
    unit = float(z.min())
    c, n, u, v, _, _ = _plane(roi, z)
    shape = roi.shape
    X = np.indices(shape).reshape(3, -1).T * z - c
    d = (X @ n) / unit
    r = roi.ravel()
    UV = np.stack([X @ u, X @ v], 1) / unit
    near = np.ones(r.size, bool) if reach is None else np.abs(d) <= reach
    dist, _ = cKDTree(UV[r]).query(UV[near], distance_upper_bound=HOLE_R * float(z.max()) / unit)
    col = np.zeros(r.size, bool)
    col[np.flatnonzero(near)[np.isfinite(dist)]] = True
    return col.reshape(shape), d.reshape(shape)

def _walls(seg, cols):
    """The walls between stretches (``seg``: each voxel's stretch, -1 outside) and their holes:
    walls are the voxels with a 26-neighbour in another stretch; the hole of the ROI between
    stretches r and r + 1 (its footprint ``cols[r]``) is the walls there whose own stretch is r or
    r + 1 and whose other neighbours are all in the other of the two -- not a voxel that also
    touches a third stretch (where the planes cross), through which a walker would pass from one
    stretch into a stretch beyond the next, skipping an ROI.  (3-D bool, 3-D bool)."""
    shape = seg.shape
    P = np.pad(seg, 1, constant_values=-1)
    others = np.zeros(shape, np.int64)          # each voxel's neighbouring stretches but its own, a bit each
    for o in np.argwhere(np.ones((3, 3, 3))) - 1:
        if not o.any():
            continue
        nb = P[tuple(slice(1 + a, 1 + a + n_) for a, n_ in zip(o, shape))]
        diff = (seg >= 0) & (nb >= 0) & (nb != seg)
        others[diff] |= np.left_shift(1, nb[diff])
    walls = others != 0
    holes = np.zeros(shape, bool)
    for r, col in enumerate(cols):
        holes |= walls & col & (((seg == r) & (others == 1 << (r + 1))) | ((seg == r + 1) & (others == 1 << r)))
    return walls, holes


def gate(roi, start, end, domain=None, zooms=(1.0, 1.0, 1.0), force=False):
    """The gate of include ROI ``roi`` (3-D bool), given the bundle's ``start`` and ``end`` (3-D
    bool or None), within ``domain`` (where walkers move; None: the whole grid).  Returns (gate
    mask or None, why): None when the ROI is not flat or the ends are not on opposite sides of
    it -- unless ``force``: then the gate anyway (the plane fitted to the ROI), ``why`` saying
    which check it fails (a gate that is not between the ends does not make the streamlines
    pass the ROI; one that is not flat is a plane through it)."""
    roi = np.asarray(roi, bool)
    if roi.sum() < 4:
        return None, "too small"
    z = np.asarray(zooms, np.float64)
    unit = float(z.min())
    c, n, u, v, thick, extent = _plane(roi, z)
    fails = []
    if thick > FLAT * unit or thick > FLAT_RATIO * extent:
        fails.append(f"not flat (thickness {thick / unit:.2f} voxels, extent {extent / unit:.1f})")

    def side(m):
        d = ((np.argwhere(m) * z - c) @ n) / unit
        return d.mean(), max((d > 0).mean(), (d < 0).mean())

    ds = de = 0.0
    if start is None or end is None:
        fails.append("no start or no end ROI on either side of it")
    else:
        (ds, fs), (de, fe) = side(np.asarray(start, bool)), side(np.asarray(end, bool))
        if not (np.sign(ds) != np.sign(de) and min(abs(ds), abs(de)) >= MARGIN and min(fs, fe) >= SIDE):
            fails.append(f"its start and end are not on opposite sides (mean distances {ds:.1f}, {de:.1f} voxels; "
                         f"{100 * fs:.0f}%, {100 * fe:.0f}% on their side)")
    if fails and not force:
        return None, "; ".join(fails)
    shape = roi.shape
    X = np.indices(shape).reshape(3, -1).T * z - c
    d = (X @ n) / unit
    h = 0.5 * float(np.abs(n * z / unit).sum()) + 1.0        # a standard digital plane, thickened by a voxel
    slab = (np.abs(d) <= h).reshape(shape)
    # the ROI's footprint on the plane: in-plane cells (one voxel) holding an ROI voxel, holes filled
    U, Vv = np.rint((X @ u) / unit).astype(np.int64), np.rint((X @ v) / unit).astype(np.int64)
    r = roi.ravel()
    u0, v0 = U[r].min() - 1, Vv[r].min() - 1
    fp = np.zeros((U[r].max() - u0 + 2, Vv[r].max() - v0 + 2), bool)
    fp[U[r] - u0, Vv[r] - v0] = True
    fp = ndimage.binary_fill_holes(ndimage.binary_closing(fp, iterations=1))
    iu, iv = U - u0, Vv - v0
    ok = (iu >= 0) & (iu < fp.shape[0]) & (iv >= 0) & (iv < fp.shape[1])
    hole = np.zeros(r.size, bool)
    hole[ok] = fp[iu[ok], iv[ok]]
    g = slab & ~hole.reshape(shape) & ~roi
    for m in (start, end):
        if m is not None:
            g &= ~np.asarray(m, bool)
    if domain is not None:
        g &= np.asarray(domain, bool)
    if fails:
        return g, "gate, forced: " + "; ".join(fails)
    return g, f"gate (thickness {thick / unit:.2f} voxels; ends {ds:+.0f} / {de:+.0f} voxels from it)"


KEEP_WARN = 0.8     # warn when cutting an end ROI to its region keeps less than this share of it
PARALLEL = np.cos(np.radians(30))   # planes within 30 degrees of parallel: no Y between them (planes_spec)


def gate_spec(spec, domain=None, zooms=(1.0, 1.0, 1.0), affine=None, end_tissue=None):
    """``spec`` with its include ROIs as gates (added to ``exclude``): planes_spec."""
    if not spec.get("include"):
        return _apart(dict(spec))
    return planes_spec(spec, domain, zooms, end_tissue)


def planes_spec(spec, domain=None, zooms=(1.0, 1.0, 1.0), end_tissue=None):
    """``spec`` with its include ROIs as walls on their planes, ``spec["gates"]`` the walls.

    The include ROIs are taken in pyAFQ's order, which runs from the bundle's start to its end
    (its start ROI beyond its first include ROI's plane, its end ROI beyond its last's), reversed
    only when both ends lie nearer the other end of the list (the temporo-parietal tract's).  Each
    ROI's plane (fitted to it) is oriented along the bundle where it is: its normal points from
    what comes before it (the previous ROI or the start ROI's centroid) to what comes after (the
    next ROI or the end's).  With s_k the signed distance to plane k, stretch r (before plane r
    and after plane r - 1) has depth min(s_(r-1), -s_r) (one-sided at the first and last), and
    every voxel of ``domain`` less the bundle's exclusions (where walkers move) goes to the
    stretch it lies deepest in: inside one stretch's slab only that stretch is positive, so the
    walls between neighbours lie on the planes, flat, as far as they reach; where two planes
    cross, the region beyond both goes to whichever stretch it lies deeper in, so the walls meet
    in a Y -- unless those two planes are within 30 degrees of parallel (PARALLEL: the callosal
    ROIs either side, an arch's legs), whose Y would be a wall across them, perpendicular to both,
    wherever their slight tilts cross: there the voxel goes to the stretch whose plane's include
    ROI is nearer.  An ROI that its neighbour's plane separates from the ROIs beyond that
    neighbour (the callosal ROIs either side, by the midsagittal one) has its plane stop at the
    neighbour's, which runs on -- a T, not a Y: past the next ROI's plane every voxel is past it,
    before the previous one's every voxel is before it -- so the callosal ROIs either side meet
    only the midsagittal plane, each on its own side, and never each other.  The walls
    are the voxels next to another stretch (on both sides: no 26-connected step crosses them),
    less each ROI's hole (where the wall between the stretches on either side of it lies within
    its footprint, along its normal) and less every include voxel -- not the start / end ROIs'
    voxels: an end ROI such as a lobe holds white matter a wall must run through, and the ends,
    cut to their stretches, never touch a wall.  The start ROI is cut to what lies next to the
    first stretch and no other, the end ROI to the last's (each made there when missing: the
    voxels next to it outside ``domain`` that are in ``end_tissue`` -- the grey matter and the
    brain's edge, not the ventricles' CSF, whose walls would otherwise be ends wherever walkers
    may stop (Galerkin's stop "interp"); None: all of them); warned when an end keeps less than
    KEEP_WARN.  Voxels in both ends: _apart."""
    name = spec["name"]
    inc = [np.asarray(m, bool) for m in spec["include"]]
    shape = inc[0].shape
    z = np.asarray(zooms, np.float64)
    unit = float(z.min())
    dom = np.ones(shape, bool) if domain is None else np.asarray(domain, bool)
    if spec.get("exclude") is not None:        # where walkers move: not the other hemisphere and the like
        dom = dom & ~np.asarray(spec["exclude"], bool)
    start = None if spec.get("start") is None else np.asarray(spec["start"], bool)
    end = None if spec.get("end") is None else np.asarray(spec["end"], bool)
    dvox = np.argwhere(dom)
    dmm = dvox * z
    cen = lambda m: np.argwhere(m).mean(0) * z      # noqa: E731
    planes = []
    for k, m in enumerate(inc):
        c, n, _, _, thick, extent = _plane(m, z)
        if thick > FLAT * unit or thick > FLAT_RATIO * extent:
            log.warning("%s: include ROI %d is not flat (thickness %.1f voxels, extent %.1f): its plane is a rough "
                        "stand-in", name, k + 1, thick / unit, extent / unit)
        planes.append(dict(c=c, n=n, extent=extent))
    # pyAFQ's order of the include ROIs, as it is -- unless both ends say otherwise: the start
    # nearer the last ROI than the first and the end nearer the first than the last (pyAFQ's
    # temporo-parietal tract lists its temporal waypoint first and starts in the parietal lobe).
    # With one end only (the hippocampal cingulum's, between its planes) the order is kept.
    order = list(range(len(inc)))
    cs, ce = (None if start is None else cen(start)), (None if end is None else cen(end))
    if cs is not None and ce is not None and len(inc) > 1:
        dist = lambda a, k: float(np.linalg.norm(a - planes[k]["c"]))        # noqa: E731
        if dist(cs, order[-1]) < dist(cs, order[0]) and dist(ce, order[0]) < dist(ce, order[-1]):
            order.reverse()
            log.info("%s: its include ROIs run from its end to its start in pyAFQ's list: taken in reverse", name)
    n_r = len(order)
    for rank, k in enumerate(order):
        p = planes[k]
        # each ROI's normal points along the bundle where it is: from what comes before it (the
        # previous ROI, or the start) to what comes after (the next ROI, or the end)
        prev = planes[order[rank - 1]]["c"] if rank > 0 else cs
        nxt = planes[order[rank + 1]]["c"] if rank < n_r - 1 else ce
        d = (nxt - prev) if prev is not None and nxt is not None else \
            (nxt - p["c"]) if nxt is not None else (p["c"] - prev) if prev is not None else p["n"]
        p["n"] = p["n"] if p["n"] @ d >= 0 else -p["n"]
    # each voxel's depth in each stretch, from its signed distances to the planes (mm)
    sd = np.stack([(dmm - planes[k]["c"]) @ planes[k]["n"] for k in order])      # planes x voxels
    # a plane that its neighbour's plane separates from the include ROIs beyond that neighbour (the
    # callosal ROIs either side, by the midsagittal one) stops at the neighbour's plane, which runs
    # on (a T, not a Y): past the next plane, past it; before the previous, before it
    sgn = lambda j, q: float((q - planes[order[j]]["c"]) @ planes[order[j]]["n"])          # noqa: E731
    cut_by = {r: [] for r in range(n_r)}
    for r in range(n_r):
        for j, beyond in ((r + 1, range(r + 2, n_r)), (r - 1, range(0, r - 1))):
            if 0 <= j < n_r and len(beyond):
                me = sgn(j, planes[order[r]]["c"])
                if abs(me) > unit and all(sgn(j, planes[order[b]]["c"]) * me < 0 for b in beyond):
                    cut_by[r].append(j)
    for r in range(n_r):                            # not both of a pair: neither then
        for j in list(cut_by[r]):
            if r in cut_by[j]:
                cut_by[r].remove(j)
                cut_by[j].remove(r)
    done = [r for r in range(n_r) if not cut_by[r]]
    while len(done) < n_r:
        r = next((r for r in range(n_r) if r not in done and all(j in done for j in cut_by[r])), None)
        if r is None:
            break
        for j in cut_by[r]:
            if j == r + 1:
                sd[r][sd[j] > 0] = 1e9
            else:
                sd[r][sd[j] < 0] = -1e9
            log.info("%s: include ROI %d's plane stops at include ROI %d's", name, order[r] + 1, order[j] + 1)
        done.append(r)
    depth = np.full((n_r + 1, len(dmm)), np.inf)
    for r in range(n_r + 1):
        if r > 0:
            depth[r] = np.minimum(depth[r], sd[r - 1])
        if r < n_r:
            depth[r] = np.minimum(depth[r], -sd[r])
    # each voxel to the stretch it lies deepest in; where it lies inside more than one (beyond
    # where planes cross), stretches a < b compete across planes a and b - 1: by depth (a Y) when
    # those cross at an angle, by the nearer of their include ROIs when they are nearly parallel
    best = depth.argmax(0)
    idx = np.nonzero((depth > 0).sum(0) >= 2)[0]
    if idx.size:
        D, X = depth[:, idx], dmm[idx]
        win = np.full(idx.size, -1)
        for r in range(n_r + 1):
            inside = D[r] > 0
            other = inside & (win >= 0)
            for a in np.unique(win[other]):
                m = other & (win == a)
                pa, pb = planes[order[a]], planes[order[r - 1]]
                if abs(float(pa["n"] @ pb["n"])) > PARALLEL:
                    take = np.linalg.norm(X[m] - pb["c"], axis=1) < np.linalg.norm(X[m] - pa["c"], axis=1)
                else:
                    take = D[r, m] > D[a, m]
                w = win[m]
                w[take] = r
                win[m] = w
            win[inside & (win < 0)] = r
        best[idx] = win
    seg = np.full(shape, -1, np.int64)
    seg[tuple(dvox.T)] = best
    cols = [_columns(inc[k], z, 0.5 * float(np.abs(planes[k]["n"] * z / unit).sum()) + 2.0)[0] for k in order]
    walls, holes = _walls(seg, cols)
    gates = walls & ~holes
    for m in inc:                 # not the start / end ROIs: a lobe mask holds the white matter a wall
        gates &= ~m               # runs through (its ends are cut to their stretches below, off the walls)
    near = ndimage.binary_dilation(dom, np.ones((3, 3, 3)))

    def region(r):            # next to stretch r and to no other: an end there is reached only through it
        return (ndimage.binary_dilation(seg == r, np.ones((3, 3, 3))) &
                ~ndimage.binary_dilation((seg >= 0) & (seg != r), np.ones((3, 3, 3))))

    def cut(roi, r, key):
        if roi is None:
            log.info("%s: %s ROI made: the grey matter next to the %s stretch", name, key,
                     "first" if r == 0 else "last")
            made = region(r) & ~dom                   # not white matter: no wall voxel is lost to it
            return made if end_tissue is None else made & np.asarray(end_tissue, bool)
        c = roi & region(r)
        kept = (c & near).sum() / max((roi & near).sum(), 1)
        if not c.any():
            log.warning("%s: no voxel of its %s ROI next to its %s stretch: kept as it is", name, key,
                        "first" if r == 0 else "last")
            return roi
        (log.warning if kept < KEEP_WARN else log.info)("%s: %s ROI cut to the %s stretch: %.0f%% of it kept",
                                                         name, key, "first" if r == 0 else "last", 100 * kept)
        return c
    start, end = cut(start, 0, "start"), cut(end, len(order), "end")
    gates &= ~start & ~end
    out = dict(spec, include=[], start=start, end=end, gates=gates)
    out["exclude"] = gates if spec.get("exclude") is None else (np.asarray(spec["exclude"], bool) | gates)
    log.info("%s: %d include ROI(s) -> walls on their planes (%d voxels, holes %d): one avoid set instead of %d",
             name, len(inc), int(gates.sum()), int(holes.sum()), 2 ** len(inc))
    return _apart(out)


def _apart(spec):
    """``spec`` with the voxels its start and end ROIs share given to the smaller of the two and
    taken out of the larger (warned): two end kinds, not three.  Raises ValueError when that leaves
    the larger empty (the two are the same voxels)."""
    s, e = spec.get("start"), spec.get("end")
    if s is None or e is None:
        return spec
    s, e = np.asarray(s, bool), np.asarray(e, bool)
    both = s & e
    if not both.any():
        return spec
    small = "start" if s.sum() <= e.sum() else "end"
    big = "end" if small == "start" else "start"
    log.warning("%s: its start and end ROIs share %d voxels (%.0f%% / %.0f%% of them): they stay in the smaller, "
                "its %s ROI, and leave the %s ROI", spec["name"], int(both.sum()), 100 * both.sum() / s.sum(),
                100 * both.sum() / e.sum(), small, big)
    if small == "start":
        e = e & ~both
    else:
        s = s & ~both
    if not s.any() or not e.any():
        raise ValueError(f"{spec['name']}: its start and end ROIs are the same voxels: nothing is left of the "
                         f"{big} ROI once their shared voxels go to the {small}")
    return dict(spec, start=s, end=e)


def apply_gates(spec, domain, zooms, stem=None, affine=None, end_tissue=None):
    """gate_spec, writing the gates and any start / end ROI it changed as
    ``<stem>_bundle-<name>_desc-gates/start/end_mask.nii.gz`` (``stem`` and ``affine`` given).
    ``end_tissue``: where a missing end may be made (planes_spec)."""
    import re

    import nibabel as nib

    was = {k: spec.get(k) for k in ("start", "end")}
    spec = gate_spec(spec, domain, zooms, affine, end_tissue)
    if stem is not None and affine is not None:
        b = f"{stem}_bundle-{re.sub(r'[^A-Za-z0-9]', '', spec['name'])}"
        save = lambda m, desc: nib.save(nib.Nifti1Image(np.asarray(m, np.uint8), affine),  # noqa: E731
                                        f"{b}_desc-{desc}_mask.nii.gz")
        if spec.get("gates") is not None:
            save(spec["gates"], "gates")
        for k, m in was.items():
            if spec.get(k) is not None and spec.get(k) is not m:
                save(spec[k], k)
    return spec
