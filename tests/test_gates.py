"""Gates (mpat.gates): a flat include ROI between a bundle's ends as an exclusion of the rest of its plane."""
import numpy as np
from scipy import ndimage

from mpat.gates import gate, gate_spec, planes_spec


def _box(shape=(30, 21, 21)):
    I, J, K = np.indices(shape)
    start, end = I <= 2, I >= shape[0] - 3
    return I, J, K, start, end


def _seal(m):
    return ndimage.binary_dilation(m, ndimage.generate_binary_structure(3, 1))


def test_axis_plane():
    I, J, K, start, end = _box()
    roi = _seal((I == 15) & (abs(J - 10) <= 2) & (abs(K - 10) <= 2))
    g, why = gate(roi, start, end)
    assert g is not None, why
    assert g[15, 2, 2] and g[15, 18, 18] and g[14, 2, 10] and g[16, 18, 10]     # the plane, thickened
    assert not g[15, 10, 10] and not g[13, 10, 10] and not (g & roi).any()     # the hole: the ROI's columns
    assert not g[5].any() and not g[25].any() and not (g & (start | end)).any()
    # no 26-connected path across the plane outside the hole
    free = ~g
    free[:, 7:14, 7:14] = False                 # block the hole (and a voxel around it)
    lab, _ = ndimage.label(free, np.ones((3, 3, 3)))
    assert lab[0, 0, 0] != lab[-1, 0, 0]


def test_oblique_plane():
    I, J, K, start, end = _box((36, 36, 21))
    d = (I - 18) + (J - 18)                      # normal (1, 1, 0)
    roi = _seal((np.abs(d) <= 0.5) & (abs(I - J) <= 4) & (abs(K - 10) <= 2))
    start, end = (I + J) <= 6, (I + J) >= 64
    g, why = gate(roi, start, end)
    assert g is not None, why
    assert g[10, 26, 2] and not g[18, 18, 10]
    free = ~g
    free[np.abs(d) <= 3] &= ~((abs(I - J) <= 6) & (abs(K - 10) <= 4))[np.abs(d) <= 3]
    lab, _ = ndimage.label(free, np.ones((3, 3, 3)))
    assert lab[0, 0, 0] != lab[-1, -1, 0]


def test_gate_matches_include_on_a_tube():
    """On a straight tube (streamlines cross the plane once) a gate gives what its include ROI
    gives, with half the solves."""
    import pytest

    pytest.importorskip("warp")
    from test_galerkin import CFG, DEV, _tube

    from mpat.galerkin import Galerkin

    sh, wm, absorb, tube = _tube()
    I, J, K = np.indices(wm.shape)
    roi = (I == 10) & (J <= 4)                           # half the tube's cross-section
    spec = dict(tube, include=[roi])
    m = Galerkin(sh, (1.0, 1.0, 1.0), wm, absorb, CFG, device=DEV)
    inc = m.bundle(spec)
    gs = gate_spec(spec, wm)
    assert not gs["include"]
    gat = m.bundle(gs)
    assert gat.info["n_solves"] * 2 == inc.info["n_solves"]
    a, b = inc.density, gat.density
    on = roi & wm
    assert b[wm].max() > 0 and np.abs(a - b)[wm].max() < 0.1 * a[wm].max()
    # beside the gate the quadratic densities overshoot a little (a value cut off within a voxel)
    assert np.allclose(a[on], b[on], atol=0.1 * a[wm].max())


def test_overlapping_ends():
    I, J, K, start, end = _box()
    plane = _seal((I == 15) & (abs(J - 10) <= 3))
    both = dict(name="o", include=[], exclude=None, start=I <= 6, end=(I <= 6) | (I >= 25))
    import pytest

    o = gate_spec(both)                         # the start lies inside the end: it keeps its voxels
    assert np.array_equal(o["start"], I <= 6) and np.array_equal(o["end"], I >= 25)
    with pytest.raises(ValueError):
        gate_spec(dict(both, end=I <= 6))       # the same voxels
    o = gate_spec(dict(both, start=I <= 8, end=(I <= 3) | (I >= 25), include=[plane]))
    assert not (o["start"] & o["end"]).any() and o["start"].any() and o["end"].any()
    # one endpoint ROI, the include ROIs in pyAFQ's order (from the start): the made end beyond the
    # last, never on the start's side
    near, far = _seal((I == 10) & (abs(J - 10) <= 3)), _seal((I == 22) & (abs(J - 10) <= 3))
    inner = (I >= 1) & (I <= 28) & (J >= 1) & (J <= 19) & (K >= 1) & (K <= 19)     # grey matter around it
    for st in (I <= 2, I <= 5):
        m = gate_spec(dict(name="slf", include=[near, far], exclude=None, start=st, end=None), inner)  # pyAFQ's order
        assert m["end"][29, 10, 10] and not m["end"][:21].any() and not (m["start"] & m["end"]).any()


def test_gates_on_the_chain():
    """MPAT's chain: a bundle with two include ROIs, gated, is two columns (was eight) and keeps
    nearly all of its streamlines."""
    from phantoms import crossing_phantom
    from scipy import ndimage as ndi

    from mpat.chain import Chain, ChainConfig
    from mpat.solve import prepare_launches, segment_bundles

    sh, wm, cls, reg = crossing_phantom(n=25, width=5)
    c = reg["center"][0]
    A, B = np.zeros_like(wm), np.zeros_like(wm)
    A[c - 4], B[c + 4] = True, True
    start, end = np.zeros_like(wm), np.zeros_like(wm)
    start[:2], end[-2:] = True, True
    spec = dict(name="x", include=[A & wm, B & wm], start=start & reg["capx"], end=end & reg["capx"])
    ch = Chain.build(sh, (1.0, 1.0, 1.0), wm, cls, ChainConfig())
    seeds = np.argwhere(ndi.binary_dilation(reg["capx"], np.ones((3, 3, 3))) & wm)
    L = prepare_launches(ch, seeds)
    ref = segment_bundles(ch, [spec], L)["x"]
    g = segment_bundles(ch, [gate_spec(spec, wm)], L)["x"]
    assert ref.info["n_columns"] == 8 and g.info["n_columns"] == 2
    e0, e1 = ref.info["expected_bundle_streamlines"], g.info["expected_bundle_streamlines"]
    assert 0.9 * e0 <= e1 <= e0 + 1e-6 * e0


def _crossings(spec, wm):
    """Whether a 26-connected walk in ``wm`` (less the spec's exclusions) joins its start and end."""
    free = wm & ~spec["exclude"]
    reach = free | spec["start"] | spec["end"]
    lab, _ = ndimage.label(reach, np.ones((3, 3, 3)))
    s, e = set(np.unique(lab[spec["start"] & reach])) - {0}, set(np.unique(lab[spec["end"] & reach])) - {0}
    return bool(s & e)




def test_parallel_planes():
    """Two waypoints on parallel planes: start and end joined only through their holes."""
    I, J, K, start, end = _box()
    wm = np.ones(I.shape, bool)
    r1, r2 = _seal((I == 10) & (abs(J - 6) <= 2)), _seal((I == 20) & (abs(J - 14) <= 2))
    g = planes_spec(dict(name="p", include=[r1, r2], exclude=None, start=start, end=end), wm)
    assert not g["include"] and g["gates"][10, 1, 10] and g["gates"][20, 19, 10]   # the ROIs' planes, beside them
    assert np.array_equal(g["start"], start) and np.array_equal(g["end"], end)
    assert _crossings(g, wm)
    assert not _crossings(dict(g, exclude=g["exclude"] | r1), wm)
    assert not _crossings(dict(g, exclude=g["exclude"] | r2), wm)


def test_v_and_y():
    """An L-shaped route in open white matter (as the arcuate turns): the walls stop where they
    meet and keep start and end joined only through both ROIs; with one end missing, it is made
    from the last stretch."""
    shape = (32, 32, 12)
    I, J, K = np.indices(shape)
    wm = (I >= 1) & (I <= 30) & (J >= 1) & (J <= 30) & (K >= 1) & (K <= 10)   # grey matter around it
    r1 = _seal((I == 12) & (J >= 4) & (J <= 9) & (K >= 3) & (K <= 8))      # across the arm along x
    r2 = _seal((J == 18) & (I >= 24) & (I <= 29) & (K >= 3) & (K <= 8))    # across the arm along y
    start = (I <= 1) & (J >= 4) & (J <= 9)
    end = (J >= 30) & (I >= 24) & (I <= 29)
    r1, r2 = r1 & wm, r2 & wm
    g = planes_spec(dict(name="v", include=[r1, r2], exclude=None, start=start, end=end), wm)
    assert g["gates"][12, 6, 1] and g["gates"][26, 18, 1] and not (g["gates"] & (r1 | r2)).any()
    assert np.array_equal(g["start"], start) and np.array_equal(g["end"], end)
    assert _crossings(g, wm)
    assert not _crossings(dict(g, exclude=g["exclude"] | r1), wm)
    assert not _crossings(dict(g, exclude=g["exclude"] | r2), wm)
    one = planes_spec(dict(name="v1", include=[r1, r2], exclude=None, start=start, end=None), wm)
    assert one["end"][26, 31, 6] and not one["end"][0, 6, 6] and _crossings(one, wm)
    assert not _crossings(dict(one, exclude=one["exclude"] | r2), wm)

def test_one_include_no_ends():
    """One include ROI is enough: its plane is the wall, its two sides the ends."""
    I, J, K, start, end = _box()
    wm = (I >= 1) & (I <= 28) & (J >= 1) & (J <= 19) & (K >= 1) & (K <= 19)
    roi = _seal((I == 15) & (abs(J - 10) <= 3) & (abs(K - 10) <= 3))
    g = planes_spec(dict(name="o", include=[roi], exclude=None, start=None, end=None), wm)
    assert g["gates"][15, 1, 1] and not g["gates"][15, 10, 10]
    sides = {bool(g["start"][0, 10, 10]), bool(g["end"][0, 10, 10])}
    assert sides == {True, False} and not (g["start"] & g["end"]).any()
    assert _crossings(g, wm) and not _crossings(dict(g, exclude=g["exclude"] | roi), wm)


def test_sites_kept_in_the_white_matter():
    """An ROI at the white matter's edge: one of its sites lies outside the white matter, the
    wall is still its plane."""
    I, J, K, start, end = _box()
    wm = (I >= 3) & (I <= 26) & (J >= 5) & (J <= 15) & (K >= 5) & (K <= 15)
    roi = _seal((I == 4) & (J >= 7) & (J <= 13) & (K >= 7) & (K <= 13))   # a voxel inside the edge
    g = planes_spec(dict(name="w", include=[roi], exclude=None, start=None, end=None), wm)
    assert g["gates"][4, 6, 6] and _crossings(g, wm)


def test_callosal_order():
    """A callosal bundle: no ends, three include ROIs in pyAFQ's order (right region, midsagittal,
    left region).  The ends are made beyond the outer ROIs only: nothing between them is an end."""
    shape = (41, 30, 20)
    I, J, K = np.indices(shape)
    wm = (I >= 1) & (I <= 39) & (J >= 1) & (J <= 28) & (K >= 1) & (K <= 18)
    right = _seal((I == 30) & (J >= 10) & (J <= 16) & (K >= 8) & (K <= 13))
    mid = _seal((I == 20) & (J >= 6) & (J <= 22) & (K >= 9) & (K <= 11))       # the callosum
    left = _seal((I == 10) & (J >= 10) & (J <= 16) & (K >= 8) & (K <= 13))
    for inc in ([right, mid, left], [left, mid, right]):
        g = planes_spec(dict(name="cc", include=inc, exclude=None, start=None, end=None), wm)
        ends = g["start"] | g["end"]
        assert ends[40, 14, 10] and ends[0, 14, 10]                 # beyond the outer ROIs
        assert not ends[11:30].any()                                 # nothing between them
        assert _crossings(g, wm)
        for r in (right, mid, left):
            assert not _crossings(dict(g, exclude=g["exclude"] | r), wm)


def test_reversed_include_order():
    """Include ROIs listed from the end to the start (pyAFQ's temporo-parietal tract): with both
    ends nearer the other end of the list, the list is taken in reverse, and the bundle runs
    through both ROIs from start to end as it does in pyAFQ's order."""
    I, J, K, start, end = _box((40, 21, 21))
    a = _seal((I == 13) & (abs(J - 10) <= 2) & (abs(K - 10) <= 2))
    b = _seal((I == 26) & (abs(J - 10) <= 2) & (abs(K - 10) <= 2))
    wm = np.ones(I.shape, bool)
    ok = planes_spec(dict(name="t", include=[a, b], exclude=None, start=start, end=end), wm)
    rev = planes_spec(dict(name="t", include=[b, a], exclude=None, start=start, end=end), wm)
    for g in (ok, rev):
        assert g["start"][0, 10, 10] and g["end"][-1, 10, 10]
        assert _crossings(g, wm)
        for r in (a, b):
            assert not _crossings(dict(g, exclude=g["exclude"] | r), wm)
    assert (ok["gates"] == rev["gates"]).all()


def test_callosal_axial_rois():
    """Callosal ROIs that are axial planes above the callosum (the fibres rise from it to the
    cortex through them): each ROI's normal follows the bundle where it is, so the ends are above
    the outer ROIs, and nothing between an outer ROI and the midline is an end."""
    shape = (41, 30, 30)
    I, J, K = np.indices(shape)
    wm = (I >= 1) & (I <= 39) & (J >= 1) & (J <= 28) & (K >= 1) & (K <= 28)
    right = _seal((K == 20) & (I >= 26) & (I <= 34) & (J >= 11) & (J <= 17))
    mid = _seal((I == 20) & (J >= 6) & (J <= 22) & (K >= 8) & (K <= 10))       # the callosum, low
    left = _seal((K == 20) & (I >= 6) & (I <= 14) & (J >= 11) & (J <= 17))
    g = planes_spec(dict(name="cc", include=[right, mid, left], exclude=None, start=None, end=None), wm)
    ends = g["start"] | g["end"]
    assert ends[30, 14, 29] and ends[10, 14, 29]                   # above the outer ROIs
    assert not ends[:, :, :20].any()                                # nothing below them
    assert _crossings(g, wm)
    for r in (right, mid, left):
        assert not _crossings(dict(g, exclude=g["exclude"] | r), wm)


def test_callosal_tilted_rois():
    """The callosal ROIs either side as axial planes, tilted a little and differently (as warped
    ROIs are): each meets only the midsagittal plane, staying on its side of it, so above them the right and left stretches meet
    on the midline, not along a wall across the planes where their tilts cross, and no stretch
    reaches across into the other hemisphere between the two planes."""
    shape = (41, 30, 30)
    I, J, K = np.indices(shape)
    wm = (I >= 1) & (I <= 39) & (J >= 1) & (J <= 28) & (K >= 1) & (K <= 28)
    right = _seal((np.abs(K - (20 + (J - 14) / 5)) <= 0.5) & (I >= 26) & (I <= 34) & (J >= 6) & (J <= 22))
    mid = _seal((I == 20) & (J >= 6) & (J <= 22) & (K >= 8) & (K <= 10))
    left = _seal((np.abs(K - (20 - (J - 14) / 5)) <= 0.5) & (I >= 6) & (I <= 14) & (J >= 6) & (J <= 22))
    g = planes_spec(dict(name="cc", include=[right, mid, left], exclude=None, start=None, end=None), wm)
    s, e = g["start"][:, :, 29], g["end"][:, :, 29]                 # the grey matter above
    assert s[22:].all() and not e[22:].any()                       # right: the start only
    assert e[:19].all() and not s[:19].any()                       # left: the end only
    assert _crossings(g, wm)
    for r in (right, mid, left):            # (a tilted ROI's hole reaches a voxel past its edge)
        assert not _crossings(dict(g, exclude=g["exclude"] | ndimage.binary_dilation(r)), wm)


def test_slf_thirds():
    """The SLF sub-bundles: one coronal plane divided in thirds, each sub-bundle through its own,
    the start ROI a frontal-lobe mask that covers the white matter around the plane.  The wall
    must stand inside the start ROI's white matter, or the thirds stop mattering."""
    shape = (40, 24, 30)
    I, J, K = np.indices(shape)
    wm = (I >= 1) & (I <= 38) & (J >= 1) & (J <= 22) & (K >= 1) & (K <= 28)
    thirds = [_seal((I == 15) & (J >= 6) & (J <= 17) & (K >= lo) & (K <= lo + 7)) for lo in (20, 11, 2)]
    lobe = ndimage.binary_dilation(~wm, np.ones((3, 3, 3))) | (I <= 18)    # frontal lobe, white matter too
    lobe &= I <= 18
    pa = _seal((I == 30) & (J >= 6) & (J <= 17) & (K >= 2) & (K <= 27))
    gs = [planes_spec(dict(name=f"slf{n}", include=[t, pa], exclude=None, start=lobe, end=None), wm)
          for n, t in enumerate(thirds)]
    for n, g in enumerate(gs):
        assert _crossings(g, wm)
        for m, t in enumerate(thirds):
            if m != n:                     # only through its own third
                assert g["gates"][15, 10, (t.nonzero()[2].min() + t.nonzero()[2].max()) // 2]
        assert not _crossings(dict(g, exclude=g["exclude"] | thirds[n]), wm)


def test_arch():
    """A fornix-like arch: both ends low, the bundle rising behind, running forward along the top
    and descending in front; the waypoint a plane across the top.  Start and end are joined only
    over the arch through the hole -- not straight across underneath."""
    shape = (12, 40, 30)
    I, J, K = np.indices(shape)
    wm = (I >= 1) & (I <= 10) & (J >= 1) & (J <= 38) & (K >= 1) & (K <= 28)
    wall = (J >= 14) & (J <= 25) & (K <= 20) & (I >= 4) & (I <= 7)   # the thalamus: white matter round it
    wm &= ~wall
    start = ~wm & (J <= 8) & (K <= 6) & (I >= 1) & (I <= 10) & ~wall   # posterior, low (hippocampus)
    end = ~wm & (J >= 31) & (K <= 6) & (I >= 1) & (I <= 10) & ~wall    # anterior, low (hypothalamus)
    start |= (J == 0) & (K <= 6) & (I >= 1) & (I <= 10)
    end |= (J == 39) & (K <= 6) & (I >= 1) & (I <= 10)
    body = _seal((J == 20) & (K >= 23) & (K <= 27) & (I >= 3) & (I <= 8))   # across the top
    g = planes_spec(dict(name="fx", include=[body], exclude=None, start=start, end=end), wm)
    assert _crossings(g, wm)
    assert not _crossings(dict(g, exclude=g["exclude"] | body), wm)   # not round the thalamus either
    assert _crossings(dict(start=start, end=end, exclude=np.zeros_like(wm)), wm)   # (which the walls shut)


def test_sites_not_in_the_excluded_hemisphere():
    """A bundle kept to one hemisphere whose waypoint lies on the midline: its sites and stretches
    stay where walkers move, so its ends are not cut away into the other hemisphere."""
    shape = (24, 30, 16)
    I, J, K = np.indices(shape)
    wm = (I >= 1) & (I <= 22) & (J >= 1) & (J <= 28) & (K >= 1) & (K <= 14)
    other = I >= 12                                              # the other hemisphere, excluded
    near = ndimage.binary_dilation(wm, np.ones((3, 3, 3))) & ~wm
    start, end = near & (J <= 1) & ~other, near & (J >= 28) & ~other
    roi = _seal((J == 15) & (I >= 8) & (I <= 15) & (K >= 5) & (K <= 10))   # across the midline
    g = planes_spec(dict(name="h", include=[roi], exclude=other, start=start, end=end), wm)
    assert g["start"].sum() >= 0.8 * start.sum() and g["end"].sum() >= 0.8 * end.sum()
    assert not (g["gates"] & other).any()
    assert _crossings(dict(g, exclude=g["exclude"] | other), wm)


def test_made_ends_only_in_end_tissue():
    """A made end is the voxels next to its stretch outside the white matter that may be ends
    (``end_tissue``: grey matter and the brain's edge), not the CSF beside it: with Galerkin's stop
    "interp" every voxel is a valid end, so ventricle walls would launch and end walkers."""
    I, J, K, start, end = _box()
    wm = (I >= 1) & (I <= 28) & (J >= 1) & (J <= 19) & (K >= 1) & (K <= 19)
    roi = _seal((I == 15) & (abs(J - 10) <= 3) & (abs(K - 10) <= 3))
    csf = ~wm & (J <= 10)                                # half the shell around the white matter: "ventricles"
    spec = dict(name="o", include=[roi], exclude=None, start=None, end=None)
    g = planes_spec(spec, wm)
    assert (g["start"] & csf).any() and (g["end"] & csf).any()
    g = planes_spec(spec, wm, end_tissue=~csf)
    assert not (g["start"] & csf).any() and not (g["end"] & csf).any()
    assert g["start"].any() and g["end"].any()


def test_no_hole_into_a_stretch_beyond():
    """A wall voxel that also touches a third stretch (where planes cross) is no hole: no two
    26-neighbours outside the walls lie in stretches 0 and 2, so nothing skips the ROI between."""
    from mpat.gates import _walls

    seg = np.zeros((7, 7, 3), np.int64)
    seg[2:4] = 1
    seg[4:] = 2
    seg[2:4, :2] = 2                                     # stretch 2 reaches back to touch stretch 0
    walls, holes = _walls(seg, [np.ones(seg.shape, bool)] * 2)
    assert holes[1, 5, 1] and holes[2, 5, 1]             # between 0 and 1 alone: a hole
    assert not holes[1, 1, 1] and not holes[2, 1, 1]     # touching 2 as well: wall
    opn = seg.copy()
    opn[walls & ~holes] = -1
    P = np.pad(opn, 1, constant_values=-1)
    for o in np.argwhere(np.ones((3, 3, 3))) - 1:
        nb = P[tuple(slice(1 + a, 1 + a + n) for a, n in zip(o, seg.shape))]
        assert not ((opn == 0) & (nb == 2)).any()


def test_holes_whole_with_anisotropic_voxels():
    """With anisotropic voxels the ROI's projections onto an oblique plane lie up to the largest
    side apart: the hole covers the column between them (HOLE_R x the largest side), no stripes."""
    from mpat.gates import _columns

    z = np.array([1.0, 1.0, 2.5])
    X = np.indices((30, 30, 14)).transpose(1, 2, 3, 0) * z
    for n in ([1.0, 0.3, 1.0], [0.2, 1.0, 1.0]):
        n = np.asarray(n) / np.linalg.norm(n)
        d = (X - np.array([15.0, 15.0, 17.5])) @ n
        across = np.linalg.norm(X - np.array([15.0, 15.0, 17.5]) - d[..., None] * n, axis=-1)
        roi = (np.abs(d) <= 1.0) & (across <= 9)
        col, _ = _columns(roi, z, reach=4.0)
        inside = (np.abs(d) > 1.0) & (np.abs(d) <= 3.0) & (across <= 6)
        assert col[inside].all()
