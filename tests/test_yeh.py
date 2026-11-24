"""mpat.yeh: Yeh's atlas as a prior for one shared Galerkin solve, split afterwards."""
import os
import os.path as op
import types

import nibabel as nib
import numpy as np

from mpat import yeh


class _Identity:                    # a registration that moves nothing (template = subject)
    def transform(self, d, **kw):
        return d

    def transform_points_inverse(self, s):
        return s


def _tube_map(shape=(20, 20, 20), y=10):
    g = np.mgrid[:shape[0], :shape[1], :shape[2]]
    p = np.exp(-((g[1] - y) ** 2 + (g[2] - 10) ** 2) / 4.0) * (g[0] > 2) * (g[0] < 17)
    return np.where(p > 0.05, p, 0).astype(np.float32)


def test_build_and_assign(tmp_path):
    A = np.diag([2.0, 2, 2, 1])
    img = nib.Nifti1Image(np.zeros((20, 20, 20), np.float32), A)
    (tmp_path / "maps" / "a").mkdir(parents=True)
    nib.save(nib.Nifti1Image(_tube_map(y=8), A), tmp_path / "maps" / "a" / "T1_L.nii.gz")
    nib.save(nib.Nifti1Image(_tube_map(y=12), A), tmp_path / "maps" / "a" / "T2_L.nii.gz")
    W, union, names = yeh.build(yeh.stems(str(tmp_path / "maps"), (".nii.gz",)), {}, _Identity(), img, img,
                                str(tmp_path / "out"), "sub", tau=0.3, dilate=1)
    assert names == ["T1_L", "T2_L"] and W.shape == (20, 20, 20, 2)
    assert W.max() == 1.0 and W.min() == 0.0 and union[10, 8, 10] and union[10, 12, 10] and not union[10, 2, 10]
    # the split keeps the totals; overlap is shared, each tract's own side is its own
    dens = np.zeros((20, 20, 20), np.float32)
    dens[3:17, 7:14, 9:12] = 1.0
    res = types.SimpleNamespace(density=dens, endpoints=0.1 * dens, seed_prob=0 * dens, odf_ijk=None, odf_coef=None,
                                info={"expected_bundle_streamlines": 2.0})
    d, e, _, _, conf = yeh.split(res, W, names)
    assert np.allclose(d.sum(-1), dens, atol=1e-6) and np.allclose(e.sum(-1), 0.1 * dens, atol=1e-6)
    assert np.isclose(d[..., 0].sum(), d[..., 1].sum(), rtol=1e-3)                          # symmetric
    assert d[10, 8, 10, 0] > d[10, 8, 10, 1] and d[10, 12, 10, 1] > d[10, 12, 10, 0]
    assert np.isclose(conf[10, 10, 10], 0.5, atol=1e-3) and conf[10, 7, 10] > 0.9
    sharp = yeh.split(res, W, names, alpha=8.0)[0]
    assert sharp[10, 9, 10, 0] / dens[10, 9, 10] > d[10, 9, 10, 0] / dens[10, 9, 10]          # sharper split


def test_track_directions():
    s = [np.c_[np.linspace(3, 16, 30), np.full(30, 10.0 + d), np.full(30, 10.0)] for d in (-1, 0, 1)]
    odf, sup = yeh.track_odf(s, (20, 20, 20), np.array([2.0, 2, 2]), 6.0)
    assert sup[10, 10, 10] > sup[10, 3, 10]
    v = odf[10, 10, 10] @ yeh.sh_matrix(np.eye(3)).T
    assert v[0] > 5 * max(abs(v[1]), abs(v[2]))              # along the streamlines (x)


def test_union_solve():
    """The union's white matter is the walk: none of the bundle outside it."""
    from mpat.galerkin import Galerkin, GalerkinConfig
    from phantoms import tube_phantom

    sh, wm, cls = tube_phantom(shape=(20, 9, 9), radius=2.5)
    absorb = np.where(wm, 0, cls).astype(np.int8)
    union = np.zeros(wm.shape, bool)
    union[:, :5] = True                                     # half the tube
    cfg = GalerkinConfig(sphere="repulsion100", tol=1e-6, step_unit="vox", until="walkers", prune=0.0)
    r = Galerkin(sh, (2.0, 2.0, 2.0), wm, absorb, cfg, device=os.environ.get("MPAT_TEST_DEVICE", "cpu")).bundle(yeh.union_spec(wm, union))
    assert r.density[wm & union].sum() > 0 and r.density[wm & ~union].sum() == 0
    assert r.info["transport_identity"] < 1e-5


def test_fetch_once(tmp_path, monkeypatch):
    """Downloaded and unpacked the first time (a zip's single top folder flattened), then reused."""
    import urllib.request
    import zipfile

    calls = []

    def fake(url, dest):
        calls.append(url)
        name = url.rsplit("/", 1)[1][:-4]
        with zipfile.ZipFile(dest, "w") as z:
            z.writestr(f"{name}/association/AF_L.x", "atlas")

    monkeypatch.setattr(urllib.request, "urlretrieve", fake)
    maps, trk = yeh.fetch(str(tmp_path))
    assert (tmp_path / "hcp1065_prob_coverage_nifti" / "association" / "AF_L.x").exists() and len(calls) == 2
    assert yeh.fetch(str(tmp_path)) == (maps, trk) and len(calls) == 2


def test_moved_streamlines_marked(tmp_path):
    """The atlas streamlines moved to the subject are kept, in a folder marked as the atlas."""
    pytest = __import__("pytest")
    pytest.importorskip("AFQ")
    from AFQ.utils.streamlines import move_streamlines
    from dipy.io.stateful_tractogram import Space, StatefulTractogram
    from dipy.io.streamline import save_tractogram

    A = np.diag([2.0, 2, 2, 1])
    img = nib.Nifti1Image(np.zeros((20, 20, 20), np.float32), A)
    (tmp_path / "maps").mkdir()
    (tmp_path / "trk").mkdir()
    nib.save(nib.Nifti1Image(_tube_map(), A), tmp_path / "maps" / "T_L.nii.gz")
    sl = [np.c_[np.linspace(3, 16, 30), np.full(30, 10.0), np.full(30, 10.0)]]
    save_tractogram(StatefulTractogram(sl, img, Space.VOX), str(tmp_path / "trk" / "T_L.trk"), bbox_valid_check=False)
    yeh.build(yeh.stems(str(tmp_path / "maps"), (".nii.gz",)), yeh.stems(str(tmp_path / "trk"), (".trk",)),
              _Identity(), img, img, str(tmp_path / "out"), "sub", move_streamlines=move_streamlines)
    d = tmp_path / "out" / yeh.MOVED
    assert (d / "README.txt").read_text().startswith("These are Yeh's") and (d / "T_L_desc-yehatlasmoved_tractography.trk").exists()
    assert (tmp_path / "out" / "directions" / "T_L_desc-yehdirections_dwimap.nii.gz").exists()


def _crossing(tmp_path):
    """Two tracts crossing at right angles: T_L along x (y = 10), U_L along y (x = 10); the union
    bundle's walkers along both; their atlas directions from streamlines."""
    from mpat.galerkin import TransportResult

    A = np.diag([2.0, 2, 2, 1])
    g = np.mgrid[:20, :20, :20]
    pt = np.exp(-((g[1] - 10) ** 2 + (g[2] - 10) ** 2) / 4.0) * (g[0] > 2) * (g[0] < 17)
    pu = np.exp(-((g[0] - 10) ** 2 + (g[2] - 10) ** 2) / 4.0) * (g[1] > 2) * (g[1] < 17)
    W = np.stack([yeh.membership(np.where(p > 0.05, p, 0), 0.3) for p in (pt, pu)], -1).astype(np.float32)
    ad = tmp_path / "atlas"
    (ad / "directions").mkdir(parents=True)
    for name, s in (("T_L", [np.c_[np.linspace(3, 16, 30), np.full(30, 10.0 + d), np.full(30, 10.0)] for d in (-1, 0, 1)]),
                    ("U_L", [np.c_[np.full(30, 10.0 + d), np.linspace(3, 16, 30), np.full(30, 10.0)] for d in (-1, 0, 1)])):
        odf, sup = yeh.track_odf(s, (20, 20, 20), np.array([2.0, 2, 2]), 6.0)
        nib.save(nib.Nifti1Image(odf, A), ad / "directions" / f"{name}_desc-yehdirections_dwimap.nii.gz")
        nib.save(nib.Nifti1Image(sup.astype(np.float32), A), ad / "directions" / f"{name}_desc-yehsupport_map.nii.gz")
    dens = ((pt > 0.05) | (pu > 0.2)).astype(np.float32)        # U's walkers narrower than its membership
    ijk = np.argwhere(dens > 0)
    B = yeh.sh_matrix(np.eye(3))
    # each voxel's walkers: along x where T is, along y where U is (both at the crossing)
    from dipy.data import get_sphere

    sph = get_sphere(name="symmetric362")
    Bs = yeh.sh_matrix(sph.vertices)
    sf = np.zeros((len(ijk), len(sph.vertices)))
    for n, (i, j, k) in enumerate(ijk):
        if pt[i, j, k] > 0.05:
            sf[n] += np.abs(sph.vertices[:, 0]) ** 20
        if pu[i, j, k] > 0.2:
            sf[n] += np.abs(sph.vertices[:, 1]) ** 20
    coef = (sf @ np.linalg.pinv(Bs).T).astype(np.float32)
    res = TransportResult(yeh.UNION, dens, 0.1 * dens, 0.0 * dens, ijk, coef, {"expected_bundle_streamlines": 3.0,
                          "launched_walkers": 10.0, "n_solves": 1, "n_columns": 1, "sweeps": 1, "seconds": 1.0})
    return res, W, ["T_L", "U_L"], str(ad), A, B


def test_split_by_direction(tmp_path):
    """At a crossing the walkers along x go to the tract along x: membership alone splits 50/50."""
    res, W, names, ad, A, _ = _crossing(tmp_path)
    flat = yeh.split(res, W, names, None)[0]
    by_dir = yeh.split(res, W, names, ad)[0]
    c = (10, 10, 10)
    assert np.isclose(flat[c][0], flat[c][1], rtol=1e-3)
    assert np.allclose(by_dir.sum(-1), res.density, atol=1e-5)                      # totals kept
    assert np.isclose(by_dir[c][0], by_dir[c][1], rtol=0.05)        # each tract's walkers: half each, by direction
    # a voxel on T's arm, inside U's membership tail but with walkers along x only: T takes (nearly) all
    v = (13, 10, 10)
    assert W[v][1] > 0 and by_dir[v][0] / res.density[v] > flat[v][0] / res.density[v] and by_dir[v][0] / res.density[v] > 0.9


def test_write_split_and_montage(tmp_path):
    from mpat.galerkin import GalerkinConfig
    from mpat.yeh_montage import montage

    res, W, names, ad, A, _ = _crossing(tmp_path)
    stem = str(tmp_path / "sub")
    rows = []
    written = yeh.write_split(res, W, names, stem, A, GalerkinConfig(), rows, atlas_dir=ad)
    assert written == names and len(rows) == 2
    for t in ("TL", "UL"):
        for d in ("density_map", "endpoints_map", "visitodf_dwimap"):
            assert (tmp_path / f"sub_bundle-{t}_desc-{d}.nii.gz").exists()
    t1 = tmp_path / "t1.nii.gz"
    nib.save(nib.Nifti1Image((np.ones((20, 20, 20)) * 100).astype(np.float32), A), t1)
    png = montage(stem, written, t1=str(t1))
    assert op.exists(png)


def test_yeh_names(tmp_path):
    """Maps named in full and streamlines by abbreviation match; the CC's four maps share the CC
    streamlines; a tract with streamlines only gets its membership from them."""
    from AFQ.utils.streamlines import move_streamlines
    from dipy.io.stateful_tractogram import Space, StatefulTractogram
    from dipy.io.streamline import save_tractogram

    assert yeh.canon("Arcuate_Fasciculus_L") == "AF_L" and yeh.canon("Corpus_Callosum_Body") == "CC_Body"
    assert yeh.canon("Cingulum_Rarolfactory_R") == "C_PO_R" and yeh.canon("AF_L") == "AF_L"
    A = np.diag([2.0, 2, 2, 1])
    img = nib.Nifti1Image(np.zeros((20, 20, 20), np.float32), A)
    for d in ("maps", "trk"):
        (tmp_path / d).mkdir()
    nib.save(nib.Nifti1Image(_tube_map(), A), tmp_path / "maps" / "Arcuate_Fasciculus_L.nii.gz")
    nib.save(nib.Nifti1Image(_tube_map(y=12), A), tmp_path / "maps" / "Corpus_Callosum_Body.nii.gz")
    sl = [np.c_[np.linspace(3, 16, 30), np.full(30, 10.0 + d), np.full(30, 10.0)] for d in (-1, 0, 1)]
    for t in ("AF_L", "CC", "MCP"):
        save_tractogram(StatefulTractogram(sl, img, Space.VOX), str(tmp_path / "trk" / f"{t}.trk"), bbox_valid_check=False)
    W, union, names = yeh.build(yeh.stems(str(tmp_path / "maps"), (".nii.gz",)), yeh.stems(str(tmp_path / "trk"), (".trk",)),
                                _Identity(), img, img, str(tmp_path / "out"), "sub", move_streamlines=move_streamlines)
    assert names == ["AF_L", "CC_Body", "MCP"] and (W.reshape(-1, 3) > 0).any(0).all()
    for t in names:
        assert (tmp_path / "out" / "directions" / f"{t}_desc-yehdirections_dwimap.nii.gz").exists()
    rows = (tmp_path / "out" / "tracts.tsv").read_text().splitlines()
    assert rows[3].endswith("atlas streamlines") and rows[1].endswith("probability map")


def test_shared_warp_matches_whole_warp():
    """A map sampled at the once-warped subject voxels is what pyAFQ's way gives (resampled onto the
    template grid, then the mapping's image transform) everywhere, edges included: a large prealign
    (rotation and shift), a smooth warp, and three grids."""
    from dipy.align.imwarp import DiffeomorphicMap

    tmpl_aff = np.diag([1.0, 1, 1, 1])
    tmpl_aff[:3, 3] = -30
    subj_aff = np.diag([2.0, 2, 2, 1])
    subj_aff[:3, 3] = -26
    yeh_aff = np.diag([1.5, 1.5, 1.5, 1])
    yeh_aff[:3, 3] = -31
    tshape, sshape = (60, 60, 60), (26, 26, 26)
    c, s_ = np.cos(0.25), np.sin(0.25)
    pre = np.eye(4)
    pre[:3, :3] = [[c, -s_, 0], [s_, c, 0], [0, 0, 1]]
    pre[:3, 3] = [6.0, -4.0, 3.0]                  # subject world -> template world, before the warp
    m = DiffeomorphicMap(3, sshape, subj_aff, sshape, subj_aff, tshape, tmpl_aff, prealign=pre)
    m.allocate()
    g = np.mgrid[:26, :26, :26].astype(np.float32)
    m.forward[..., 0] = 2.0 * np.sin(g[1] / 6.0)
    m.forward[..., 2] = 1.5 * np.cos(g[0] / 7.0)
    m.backward[...] = -m.forward
    G = np.mgrid[:42, :42, :42].astype(np.float32)
    world = np.einsum("ij,j...->i...", yeh_aff[:3, :3], G) + yeh_aff[:3, 3, None, None, None]
    data = np.exp(-((world[0] - 2) ** 2 + (world[1] + 3) ** 2 + world[2] ** 2) / 200.0).astype(np.float32)
    img = nib.Nifti1Image(data, yeh_aff)
    subj = nib.Nifti1Image(np.zeros(sshape, np.float32), subj_aff)
    tmpl = nib.Nifti1Image(np.zeros(tshape, np.float32), tmpl_aff)
    whole = np.asarray(m.transform(yeh.to_template_grid(img, tmpl), interpolation="linear"))
    pts = yeh.warped_points(m, subj, np.ones(sshape, bool), template_img=tmpl)
    shared = yeh.sample(img, pts, sshape)
    inside = np.zeros(sshape, bool)
    inside[tuple(pts[0].T)] = True
    assert inside.mean() > 0.9
    assert np.abs(shared - whole)[inside].max() < 0.01 * data.max()


def test_split_chain(tmp_path):
    """The chain's union bundle split: totals kept (density, classes, endpoints, flux); where two
    tracts' memberships overlap equally, the one whose atlas direction runs with the walkers takes
    (nearly) all of them."""
    from mpat import Chain, ChainConfig, prepare_launches, segment_bundles
    from test_fields import NX, NY, NZ, WM, _sh_rows

    fiber, iso = _sh_rows()
    sh = np.zeros((NX, NY, NZ, fiber.size), np.float32)
    transient = np.zeros((NX, NY, NZ), bool)
    transient[WM] = True
    absorb = np.zeros((NX, NY, NZ), np.int8)
    gm = np.zeros((NX, NY, NZ), bool)
    gm[1, 1:6, 1:6] = gm[12, 1:6, 1:6] = True
    absorb[gm] = 1
    sh[transient] = fiber
    sh[gm] = iso
    chain = Chain.build(sh, (2.0, 2.0, 2.0), transient, absorb, ChainConfig())
    launches = prepare_launches(chain, np.argwhere(transient & (np.isin(np.arange(NX), [2, 11])[:, None, None])))
    union = np.zeros((NX, NY, NZ), bool)
    union[1:13] = True
    res = segment_bundles(chain, [yeh.union_spec(transient, union)], launches, tol=1e-12)[yeh.UNION]
    # two tracts with the same membership everywhere: X runs along x (as the walkers), Y along y
    W = np.zeros((NX, NY, NZ, 2), np.float32)
    W[1:13, 1:6, 1:6] = 1.0
    A = np.diag([2.0, 2, 2, 1])
    ad = tmp_path / "atlas"
    (ad / "directions").mkdir(parents=True)
    for name, s in (("X_L", [np.c_[np.linspace(1, 12, 40), np.full(40, 2.0 + d), np.full(40, 3.0)] for d in (0, 1, 2)]),
                    ("Y_L", [np.c_[np.full(40, 2.0 + d), np.linspace(0, 6, 40), np.full(40, 3.0)] for d in range(11)])):
        odf, sup = yeh.track_odf(s, (NX, NY, NZ), np.array([2.0, 2, 2]), 4.0)
        nib.save(nib.Nifti1Image(odf, A), ad / "directions" / f"{name}_desc-yehdirections_dwimap.nii.gz")
        nib.save(nib.Nifti1Image(sup.astype(np.float32), A), ad / "directions" / f"{name}_desc-yehsupport_map.nii.gz")
    t_ijk = np.stack(np.unravel_index(chain.t_lin, chain.pshape), 1) - 1
    sh_rows = sh[tuple(t_ijk.T)]
    flat = yeh.split_chain(res, chain, sh_rows, W, ["X_L", "Y_L"])
    by_dir = yeh.split_chain(res, chain, sh_rows, W, ["X_L", "Y_L"], atlas_dir=str(ad))
    for parts in (flat, by_dir):
        assert np.allclose(sum(r.density_t for r in parts.values()), res.density_t, rtol=1e-4, atol=1e-6)
        assert np.allclose(sum(r.density_class for r in parts.values()), res.density_class, rtol=1e-4, atol=1e-6)
        assert np.allclose(sum(r.endpoints_a for r in parts.values()), res.endpoints_a, rtol=1e-5, atol=1e-7)
        assert np.allclose(sum(r.flux26 for r in parts.values()), res.flux26, rtol=1e-4, atol=1e-6)
        assert np.isclose(sum(r.info["expected_bundle_streamlines"] for r in parts.values()),
                          res.info["expected_bundle_streamlines"], rtol=1e-5)
    assert np.isclose(flat["X_L"].density_t.sum(), flat["Y_L"].density_t.sum(), rtol=1e-4)   # membership: 50/50
    assert by_dir["X_L"].density_t.sum() > 0.8 * res.density_t.sum()                            # direction: X's


def test_chain_end_to_end(tmp_path):
    """mpat.run(yeh_atlas=...) on the synthetic subject (pyAFQ, the chain, an affine registration):
    the union solved once and split into its two tracts as ordinary bundles, totals kept, each
    tract's own voxels its own, and at the crossing each tract takes its own direction's walkers."""
    pytest = __import__("pytest")
    pytest.importorskip("AFQ")
    from dipy.io.stateful_tractogram import Space, StatefulTractogram
    from dipy.io.streamline import save_tractogram
    from synthetic_subject import make_afq, make_subject

    import mpat

    f = make_subject(tmp_path / "raw")
    aff, A, B = f["affine"], f["A"], f["B"]
    for d in ("maps", "trk"):
        (tmp_path / d).mkdir()
    img = nib.Nifti1Image(np.zeros(A.shape, np.float32), aff)
    lines = {"A_L": [np.c_[np.linspace(2, 19, 40), np.full(40, 7.5 + d), np.full(40, 4.5)] for d in (-1, 0, 1)],
             "B_L": [np.c_[np.full(40, 13.5 + d), np.linspace(2, 19, 40), np.full(40, 4.5)] for d in (-1, 0, 1)]}
    for n, m in (("A_L", A), ("B_L", B)):
        nib.save(nib.Nifti1Image(m.astype(np.float32) * 0.8, aff), tmp_path / "maps" / f"{n}.nii.gz")
        save_tractogram(StatefulTractogram(lines[n], img, Space.VOX), str(tmp_path / "trk" / f"{n}.trk"),
                        bbox_valid_check=False)
    out = tmp_path / "out"
    mpat.run(make_afq(f, tmp_path / "afq"), n_proc=2, max_mem="2GB", out_dir=str(out),
             yeh_atlas=(str(tmp_path / "maps"), str(tmp_path / "trk")))
    get = lambda t, d: nib.load(out / f"sub-01_bundle-{t}_desc-{d}.nii.gz").get_fdata()  # noqa: E731
    a, b, u = (get(t, "density_map") for t in ("AL", "BL", "Yehunion"))
    assert np.allclose(a + b, u, rtol=1e-4, atol=1e-6) and u.sum() > 0
    assert a[A & ~B].sum() > 0.99 * u[A & ~B].sum() and b[B & ~A].sum() > 0.99 * u[B & ~A].sum()
    E = yeh.sh_matrix(np.eye(3))
    va = (get("AL", "visitodf_dwimap")[A & B] @ E.T).sum(0)
    vb = (get("BL", "visitodf_dwimap")[A & B] @ E.T).sum(0)
    assert va[0] > 5 * va[1] and vb[1] > 5 * vb[0]                    # x walkers to A, y walkers to B
    for p in ("sub-01_desc-yehmontage_figure.png", "sub-01_desc-yehmontageall_figure.png", "sub-01_desc-mpat_view.html", "sub-01_bundle-AL_desc-view.html",
              "sub-01_bundle-AL_desc-core.trx"):
        assert (out / p).exists(), p
