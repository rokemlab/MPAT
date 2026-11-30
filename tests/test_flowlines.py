"""Evenly seeded reactive flowlines: streamlines along a bundle's current (mpat.flowlines)."""
import json

import numpy as np
import pytest

pytest.importorskip("warp")


def test_flowlines_on_the_arc(tmp_path):
    """On the arc: the bundle is unchanged by keeping its flow; current lines run from cap to cap
    (the few that do not are dropped); the lines' weights reproduce the density; the files are
    written."""
    import nibabel as nib
    from test_galerkin import CFG, DEV, arc_phantom

    from mpat.flowlines import flowlines
    from mpat.galerkin import Bundles

    sh, wm, cls, reg = arc_phantom()
    absorb = np.where(wm, 0, cls).astype(np.int8)
    spec = dict(name="arc", include=[], exclude=None, start=reg["cap_start"], end=reg["cap_end"])
    m = Bundles(sh, (1.0, 1.0, 1.0), wm, absorb, CFG, device=DEV)
    ref = m.bundle(spec)
    assert m.flow is None
    m.flowlines = True
    r = m.bundle(spec)
    assert np.allclose(r.density, ref.density) and r.info["n_solves"] == ref.info["n_solves"]
    f = m.flow                                          # the bundle's density, both rounds' current
    assert np.allclose(f["density"], r.density)
    lo, hi = (np.argwhere(f[k]).mean(0) for k in ("launch", "target"))
    net = f["current"].reshape(-1, 3).sum(0)            # sum of J = flux x (target - launch) centroid: along it
    assert net @ (hi - lo) > 0.99 * np.linalg.norm(net) * np.linalg.norm(hi - lo)
    on = f["density"] > 1e-3 * f["density"].max()
    stem = str(tmp_path / "arc")
    f = dict(f, pve=(wm.astype(np.float32), np.eye(4)))     # the white matter as the T1's
    s = flowlines(f, (1, 1, 1), np.eye(4), stem, n=40)
    assert s["current"]["lines"] == s["current"]["reach_both_ends"] == 40 and s["current"]["dropped"] <= 10
    t = nib.streamlines.load(f"{stem}_desc-currentlines_tractography.trk")
    ends = np.array([[ln[0], ln[-1]] for ln in t.streamlines])          # (affine: identity) cap to cap
    near = lambda p, c: np.linalg.norm(p - c, axis=-1) < 4.0           # noqa: E731
    assert np.all((near(ends[:, 0], lo) & near(ends[:, 1], hi)) | (near(ends[:, 0], hi) & near(ends[:, 1], lo)))
    assert len(t.streamlines) == 40 and "weight" not in t.tractogram.data_per_streamline   # no fit asked for
    assert json.load(open(f"{stem}_desc-flowlines.json"))["current"]["lines"] == 40
    s = flowlines(f, (1, 1, 1), np.eye(4), stem, n=4000, weights=True)
    t = nib.streamlines.load(f"{stem}_desc-currentlines_tractography.trk")
    assert np.all(t.tractogram.data_per_streamline["weight"] >= 0)
    assert s["current"]["bundle_voxels_with_a_line"] == int(on.sum()) and s["current"]["weight_fit_residual_l1"] < 0.1
    c = s["current"]                                    # every traced line counted, kept or dropped
    assert sum(c["line_ends"].values()) == 2 * (c["lines"] + c["dropped"]) and 0 < c["dropped"] < 0.2 * c["lines"]
    assert nib.load(f"{stem}_desc-current_dwimap.nii.gz").shape == wm.shape + (3,)


def test_flowlines_from_files(tmp_path):
    """Lines again from the written fields (python -m mpat.flowlines), any number, no solve; spread
    evenly over a bundle that thins out (one line per voxel and spacing x spacing mm^2), with
    weights that reproduce its density."""
    import nibabel as nib

    from mpat.flowlines import flowlines, main

    shape = (30, 12, 12)
    I, J, K = np.indices(shape)
    tube = (J >= 3) & (J <= 8) & (K >= 3) & (K <= 8)
    start, end = tube & (I == 2), tube & (I == 27)
    dens = ((tube & (I > 2) & (I < 27)) * np.exp(-((J - 5.5) ** 2 + (K - 5.5) ** 2) / 4.0)).astype(np.float32)
    cur = np.zeros(shape + (3,), np.float32)
    cur[..., 0] = dens                                  # flow along +x, start -> end
    st = str(tmp_path / "s_bundle-tube")
    pve = np.stack([np.zeros(shape), np.zeros(shape), tube & (I > 2) & (I < 27)], -1).astype(np.float32)
    nib.save(nib.Nifti1Image(pve, np.eye(4)), str(tmp_path / "s_desc-pve_probseg.nii.gz"))   # as pyAFQ's
    flow = dict(density=dens, current=cur, launch=start, target=end, pve=str(tmp_path / "s_desc-pve_probseg.nii.gz"))
    flowlines(flow, (1, 1, 1), np.eye(4), st, n=20)
    nib.save(nib.Nifti1Image(dens, np.eye(4)), st + "_desc-density_map.nii.gz")
    for k, m in (("start", start), ("end", end)):
        nib.save(nib.Nifti1Image(m.astype(np.uint8), np.eye(4)), st + f"_desc-{k}_mask.nii.gz")
    main([st, "-n", "500"])
    lines = nib.streamlines.load(st + "_desc-currentlines_tractography.trk").streamlines
    assert len(lines) == 500
    assert all(abs(ln[:, 0].min() - 2) < 1.5 and abs(ln[:, 0].max() - 27) < 1.5 for ln in lines)
    s = json.load(open(st + "_desc-flowlines.json"))
    assert not s["weights"] and "weight_fit_residual_l1" not in s["current"]
    main([st, "--spacing", "0.5", "--weights"])             # 4 lines through each voxel; not many more
    s = json.load(open(st + "_desc-flowlines.json"))["current"]
    t = nib.streamlines.load(st + "_desc-currentlines_tractography.trk")
    assert s["lines"] == len(t.streamlines) < 2 * 4 * 36 and s["lines_per_voxel_median"] < 8
    assert s["bundle_voxels_with_a_line"] == 36 * 24
    w = t.tractogram.data_per_streamline["weight"][:, 0]
    y = np.array([np.mean(ln[:, 1:], 0) for ln in t.streamlines])
    near, far = np.hypot(*(y - 5.5).T) < 1.5, np.hypot(*(y - 5.5).T) > 2.5
    assert s["weight_fit_residual_l1"] < 0.05 and w[near].mean() > 3 * w[far].mean()
    assert sum(s["line_ends"].values()) == 2 * s["lines"] and s["line_ends"]["end_roi"] == 2 * s["lines"]
    assert nib.load(st + "_desc-currentlinestops_map.nii.gz").get_fdata().sum() == 0
    main([st, "--spacing", "0.5", "--seed", "ends", "--weights"])    # seeds next to the ends: 4 through each
    s = json.load(open(st + "_desc-flowlines.json"))
    assert s["seed"] == "ends" and s["seed_voxels"] == 2 * 36 and s["current"]["seed_voxels_with_a_line"] == 72
    assert s["current"]["lines"] < 2 * 4 * 36 and s["current"]["weight_fit_residual_l1"] < 0.05
    main([st, "--spacing", "0.5", "--seed", "start"])   # next to the start alone
    s = json.load(open(st + "_desc-flowlines.json"))
    assert s["seed"] == "start" and s["seed_voxels"] == 36 and s["current"]["seed_voxels_with_a_line"] == 36
    main([st, "--colorflow-only"])                       # as color FA: |direction| x brightness, red along x
    cf = nib.load(st + "_desc-colorflow_dwimap.nii.gz").get_fdata()
    assert cf.shape == shape + (3,) and cf.max() <= 1 and cf[..., 0].max() == 1 and cf[..., 1:].max() == 0
    main([st, "--spacing", "0.5", "--format", "trk", "trx", "--weights"])  # the same lines and weights as TRX
    import trx.trx_file_memmap as tmm

    t = nib.streamlines.load(st + "_desc-currentlines_tractography.trk")
    import zipfile                                          # offsets unsigned, as the TRX spec requires

    assert "offsets.uint64" in zipfile.ZipFile(st + "_desc-currentlines_tractography.trx").namelist()
    x = tmm.load(st + "_desc-currentlines_tractography.trx")
    assert len(x.streamlines) == len(t.streamlines)
    assert all(np.allclose(a, b, atol=1e-4) for a, b in zip(x.streamlines, t.streamlines))
    assert np.allclose(x.data_per_streamline["weight"][:, 0], t.tractogram.data_per_streamline["weight"][:, 0])
    x.close()
    main([st, "--spacing", "0.5", "--format", "trx"])        # no weights: no dps
    x = tmm.load(st + "_desc-currentlines_tractography.trx")
    assert len(x.streamlines) == len(t.streamlines) and not len(x.data_per_streamline)
    x.close()
    import os

    from mpat.flowlines import find_pve

    os.remove(st + "_desc-flowlines.json")               # found beside the outputs, as pyAFQ names it
    assert find_pve(st) == str(tmp_path / "s_desc-pve_probseg.nii.gz")


def test_trace_fields_matches_trace():
    """The compiled tracer (trace_fields) draws trace's lines along the current, on a bent field;
    and stops them at the edge of where they may go."""
    from mpat.flowlines import _interp, trace, trace_fields

    shape = (24, 20, 14)
    I, J, K = np.indices(shape).astype(np.float64)
    D = np.exp(-((J - 9.5) ** 2 + (K - 6.5) ** 2) / 30.0) * (I > 1) * (I < 22)
    cur = np.stack([np.ones(shape), 0.3 * np.sin(I / 4.0), 0.1 * np.ones(shape)], -1) * D[..., None]
    ends = (I == 2) | (I == 21)
    zooms = np.array([1.0, 1.0, 1.25])
    rng = np.random.default_rng(3)
    seeds = np.stack([rng.uniform(4, 19, 50), rng.uniform(7, 12, 50), rng.uniform(4, 9, 50)], 1)

    def stop(p):
        v = np.rint(p).astype(np.int64)
        ok = np.all((v >= 0) & (v < np.asarray(shape)), 1)
        out = np.zeros(len(p), bool)
        out[ok] = ends[tuple(v[ok].T)]
        return out

    def unit(d):
        nrm = np.linalg.norm(d, axis=1, keepdims=True)
        return np.divide(d, nrm, out=np.zeros_like(d), where=nrm > 0)

    def inside(p):
        return np.all((np.rint(p) >= 0) & (np.rint(p) < np.asarray(shape)), 1)

    a, ra = trace(seeds, lambda p, sign: unit(sign * _interp(cur, p)), inside, stop, zooms, 0.25, 300.0, 2)
    b, rb, _ = trace_fields(seeds, cur, ends, zooms, 0.25, 300.0, 2)
    assert np.array_equal(ra, rb > 0) and ra.sum() > 50
    assert all(x.shape == y.shape and np.allclose(x, y, atol=1e-4) for x, y in zip(a, b))
    # lines stop once no voxel of their cell is in dom (below_floor); dom's edge at I = 10
    from mpat.flowlines import STOPS

    past = seeds[seeds[:, 0] > 11]
    ln, _, why = trace_fields(past, cur, ends, zooms, 0.25, 300.0, 2, I >= 10)
    assert np.all(why[:, 1] == STOPS.index("below_floor")) and np.all(why[:, 0] == STOPS.index("end_roi"))
    assert all(9 - 1e-6 <= x[0, 0] < 9.25 for x in ln)


def test_fit_leaves_the_ends_out():
    """Lines stop just inside an end ROI, where the density (the walkers' between the ends) is 0:
    the fit leaves those voxels out, or every line's weight is pulled down by its last piece."""
    from mpat.flowlines import fit_weights

    shape = (14, 5, 5)
    D = np.zeros(shape)
    D[2:12, 2, 2] = 1.0                                 # one line's worth per mm, between the ends
    ends = np.zeros(shape, bool)
    ends[1, 2, 2] = ends[12, 2, 2] = True
    line = np.stack([np.arange(1.0, 12.01, 0.5), np.full(23, 2.0), np.full(23, 2.0)], 1).astype(np.float32)
    w, l1, _, _ = fit_weights([line], D, (1, 1, 1), skip=ends)
    assert abs(w[0] - 1.0) < 1e-6 and l1 < 1e-6
    w, l1, _, _ = fit_weights([line], D, (1, 1, 1))     # the ends in the fit: biased low
    assert w[0] < 0.99 and l1 > 0.01


def test_ends_cut_at_the_grey_matter():
    """trim_ends: a line's ends cut where the white-matter PVE (trilinear on its own grid, here
    twice as fine) falls to 0.4, at the crossing -- only within TRIM_MM of an end: a dip in the
    middle leaves the line whole, and an end still in white matter stays."""
    from mpat.flowlines import PVE_THRESHOLD, trim_ends

    x = np.arange(1.0, 20.01, 0.25)
    line = np.stack([x, np.full_like(x, 4.0), np.full_like(x, 4.0)], 1).astype(np.float32)
    pv = np.zeros((44, 10, 10), np.float32)                 # the PVE's grid: 0.5 voxel of the lines'
    X = np.arange(44) * 0.5                                 # its voxel i at the lines' x = i / 2
    pv[:, :, :] = ((X >= 3.0) & (X <= 18.6))[:, None, None]
    pv[(X >= 9.9) & (X <= 10.1)] = 0.0                      # a dip mid-bundle: not cut
    A = np.diag([2.0, 2.0, 2.0, 1.0])                       # the lines' voxels -> the PVE's
    (out,), n, mm = trim_ends([line], (pv, A), (1.0, 1.0, 1.0))
    assert n == 2 and out[0, 0] < out[-1, 0]
    # the PVE (linear between its voxels) is 0.4 at x = 2.5 + 0.5 * 0.4 and 18.5 + 0.5 * 0.6
    assert abs(out[0, 0] - 2.7) < 1e-4 and abs(out[-1, 0] - 18.8) < 1e-4
    assert np.allclose(out[1:-1], line[(line[:, 0] > 2.7) & (line[:, 0] < 18.8)])
    pv[X >= 3.0] = 1.0                                       # white matter to the end: that end stays
    (out,), n, _ = trim_ends([line], (pv, A), (1.0, 1.0, 1.0))
    assert n == 1 and out[-1, 0] == 20.0 and PVE_THRESHOLD == 0.4
