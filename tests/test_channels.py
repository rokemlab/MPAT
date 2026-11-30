"""Many Galerkin solves at once on one model (mpat.channels): every bundle, and every pair of a
connectome, the same as solved on its own (up to the order floating-point sums are taken in)."""
import numpy as np
import pytest
from test_galerkin import CFG, DEV, _tube

wp = pytest.importorskip("warp")

from mpat import channels  # noqa: E402
from mpat.galerkin import Galerkin, GalerkinConfig, interp_domain  # noqa: E402

TOL = 1e-4          # of each result's largest value: float32 sums in another order (atomics on a GPU)


def _close(a, b, what):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    sc = max(float(np.abs(a).max(initial=0.0)), 1e-12)
    err = float(np.abs(a - b).max(initial=0.0)) / sc
    assert err <= TOL, f"{what}: {err:.1e} of the largest"


def _same_bundles(ref, flows, got, model):
    for r, b in zip(ref, got):
        assert b.name == r.name
        assert np.isclose(b.info["expected_bundle_streamlines"], r.info["expected_bundle_streamlines"], rtol=TOL,
                          atol=1e-9), r.name
        for k in ("density", "endpoints", "seed_prob"):
            _close(getattr(r, k), getattr(b, k), f"{r.name} {k}")
        if len(r.odf_coef):
            assert np.array_equal(r.odf_ijk, b.odf_ijk)
            _close(r.odf_coef, b.odf_coef, f"{r.name} odf")
        assert b.info["transport_identity"] < 1e-5 and b.info["sweeps"] == r.info["sweeps"]
        assert (flows[r.name] is None) == (model.flows[r.name] is None)
        if flows[r.name] is not None:
            _close(flows[r.name]["current"], model.flows[r.name]["current"], f"{r.name} current")


def _specs(wm, spec):
    slab = np.zeros(wm.shape, bool)
    slab[10] = True
    half = np.zeros(wm.shape, bool)
    half[:, 5:] = True
    return [spec, dict(spec, name="inc", include=[slab]), dict(spec, name="exc", exclude=half),
            dict(spec, name="one", end=None)]


def _one_by_one(model, specs):
    ref, flows = [], {}
    for s in specs:
        ref.append(model.bundle(s))
        flows[s["name"]] = model.flow
    return ref, flows


def test_channels_bundles():
    """Bundles batched -- with include ROIs (rounds of opposite sign), an exclusion (an alive row
    of its own) and one end only -- as one by one: in one batch, and in batches of at most 3
    channels (the 4-round bundle's rounds in two)."""
    sh, wm, absorb, spec = _tube()
    m = Galerkin(sh, (2.0, 2.0, 2.0), wm, absorb, CFG, device=DEV)
    m.flowlines = True
    specs = _specs(wm, spec)
    ref, flows = _one_by_one(m, specs)
    for kw in (dict(), dict(max_batch=3)):
        _same_bundles(ref, flows, channels.bundles(m, specs, **kw), m)
        assert m.flow is None


def test_channels_bundles_points():
    """The turns at points, 2 channels a thread block: 3 channels (an exclusion's two, one end's
    one), the second block half empty."""
    sh, wm, absorb, spec = _tube()
    m = Galerkin(sh, (2.0, 2.0, 2.0), wm, absorb, GalerkinConfig(**{**CFG.key(), "points": 3}), device=DEV)
    m.flowlines = True
    specs = _specs(wm, spec)[2:]
    ref, flows = _one_by_one(m, specs)
    _same_bundles(ref, flows, channels.bundles(m, specs, bc=2), m)


def test_slabs(monkeypatch):
    """The steps slab by slab, in place (galerkin.SLABS; the landings' ring of 3 slabs), as all at
    once: the same bundles, one at a time and batched."""
    from mpat import galerkin

    sh, wm, absorb, spec = _tube()
    cfg = GalerkinConfig(**{**CFG.key(), "points": 3})
    specs = _specs(wm, spec)[2:3]
    monkeypatch.setattr(galerkin, "SLABS", 1)
    one = Galerkin(sh, (2.0, 2.0, 2.0), wm, absorb, cfg, device=DEV)
    assert one.NS == 1 and one.W == one.Lt
    ref = [one.bundle(s) for s in specs]
    monkeypatch.setattr(galerkin, "SLABS", 16)
    m = Galerkin(sh, (2.0, 2.0, 2.0), wm, absorb, cfg, device=DEV)
    assert m.NS > 3 and m.W < 0.5 * m.Lt
    for got in ([m.bundle(s) for s in specs], channels.bundles(m, specs, bc=2)):
        for r, b in zip(ref, got):
            assert np.isclose(b.info["expected_bundle_streamlines"], r.info["expected_bundle_streamlines"], rtol=TOL)
            _close(r.density, b.density, "density")
            _close(r.endpoints, b.endpoints, "endpoints")


def test_channels_stop_interp():
    """With stop "interp" (walkers stop at points inside the domain): the stopped walkers, channel by
    channel, and the worth of stopping in the backward's turn."""
    from scipy import ndimage as ndi

    sh, wm, absorb, spec = _tube()
    smap = ndi.gaussian_filter(wm.astype(float), 0.8)
    cfg = GalerkinConfig(**{**CFG.key(), "points": 3, "stop": "interp"})
    m = Galerkin(sh, (2.0, 2.0, 2.0), interp_domain(smap, 0.4), absorb, cfg, device=DEV, stop_map=smap)
    specs = _specs(wm, spec)[2:]
    ref, flows = _one_by_one(m, specs)
    _same_bundles(ref, flows, channels.bundles(m, specs, bc=2), m)


def test_channels_connectome():
    """Every pair of 3 labels from a forward and a backward per label: each pair's expected walkers,
    density and current as its bundle's (Galerkin.bundle, start i, end j); the arrivals the
    forwards counted where their walkers ended agree (the transport identity); a forward at a time
    gives the same."""
    sh, wm, absorb, _ = _tube()
    lab = np.zeros(wm.shape, np.int32)
    lab[:3] = 1
    lab[-3:, :4] = 2
    lab[-3:, 4:] = 7                    # (labels need not be 1..R; ends of different sizes)
    m = Galerkin(sh, (2.0, 2.0, 2.0), wm, absorb, CFG, device=DEV)
    m.flowlines = True
    con = channels.connectome(m, lab, densities=True)
    assert list(con["labels"]) == [1, 2, 7] and con["transport_identity"] < 1e-5
    assert np.allclose(con["expected"], con["expected"].T) and np.all(np.diag(con["expected"]) == 0)
    ids = list(con["labels"])
    big = 0.0
    for a in range(3):
        for b in range(a + 1, 3):
            i, j = ids[a], ids[b]
            r = m.bundle(dict(name=f"{i}-{j}", include=[], exclude=None, start=lab == i, end=lab == j))
            e = r.info["expected_bundle_streamlines"]
            big = max(big, e)
            assert np.isclose(con["expected"][a, b], e, rtol=TOL, atol=1e-6 * max(big, 1.0)), (i, j)
            if e > 1e-3:
                _close(r.density, con["density"][(i, j)], f"{i}-{j} density")
                _close(m.flow["current"], con["flow"][(i, j)]["current"], f"{i}-{j} current")
    assert con["expected"][0, 1] > 0.1 and con["expected"][0, 2] > 0.1      # the tube's two ends: walkers both ways
    one = channels.connectome(m, lab, max_batch=1)
    assert np.allclose(one["expected"], con["expected"], rtol=TOL, atol=1e-9)
    assert np.array_equal(one["steps"], con["steps"])


def test_run_batch(tmp_path, monkeypatch):
    """mpat --galerkin (--galerkin-batch auto: as many bundles at once as fit) and --galerkin-batch
    2: the bundles, their maps and their current lines as one at a time, in pyAFQ's order.  (B
    excludes 16% of the white matter: with SHARED_DOMAIN 0.8, batched with A on all of it.)"""
    pytest.importorskip("AFQ")
    from synthetic_subject import make_afq, make_subject

    from mpat import galerkin

    f = make_subject(tmp_path / "raw")
    afq = make_afq(f, tmp_path / "afq")
    monkeypatch.setattr(galerkin, "SHARED_DOMAIN", 0.8)
    kw = dict(viz=False, cores=False, device=DEV, sphere="repulsion100", tol=1e-4, points=0, stop="voxel",
              flowlines=50)
    one = galerkin.run(afq, out_dir=str(tmp_path / "one"), batch=1, **kw)
    auto = galerkin.run(afq, out_dir=str(tmp_path / "auto"), **kw)
    bat = galerkin.run(afq, out_dir=str(tmp_path / "bat"), batch=2, **kw)
    sep = galerkin.run(afq, out_dir=str(tmp_path / "sep"), rounds_together=False, **kw)   # a round at a time
    for name, r in sep.items():
        assert "batched_with" not in r.info
        _close(r.density, one[name].density, f"{name} density, rounds apart")
    assert list(bat) == list(one) == list(auto) and len(one) >= 2
    for got in (auto, bat):
        for name, r in one.items():
            b = got[name]
            assert np.isclose(b.info["expected_bundle_streamlines"], r.info["expected_bundle_streamlines"],
                              rtol=TOL)
            _close(r.density, b.density, f"{name} density")
            assert b.info["batched_with"] and not r.info.get("batched_with")   # (rounds together: with none)
    for d in ("one", "auto", "bat"):
        assert len(list((tmp_path / d).glob("*_bundle-*tractography.trk"))) == len(one)


def test_bundles_rounds_together(monkeypatch):
    """One bundle at a time (Bundles), its rounds together as channels (the default) as one after
    the other: two ends (2 rounds), an include ROI's bundle (4), an exclusion's (its own model),
    one end's; and one after the other when only one fits."""
    from mpat.galerkin import Bundles

    sh, wm, absorb, spec = _tube()
    specs = _specs(wm, spec)

    def solve(together):
        b = Bundles(sh, (2.0, 2.0, 2.0), wm, absorb, CFG, device=DEV)
        b.flowlines, b.rounds_together = True, together
        out, flows = [], {}
        for s in specs:
            out.append(b.bundle(s))
            flows[s["name"]] = b.flow
        b.release()
        return out, flows

    ref, rflows = solve(False)
    got, gflows = solve(True)
    holder = type("M", (), {"flows": gflows})
    _same_bundles(ref, rflows, got, holder)
    assert all("batched_with" not in r.info for r in ref)
    assert all("batched_with" in g.info for g in got)                               # solved as channels
    monkeypatch.setattr(channels, "max_channels", lambda *a, **k: 1)                # room for one round only
    low, lflows = solve(True)
    assert all("batched_with" not in r.info for r in low)
    _same_bundles(ref, rflows, low, type("M", (), {"flows": lflows}))


def test_batch_groups():
    """run's batches (galerkin._join): a bundle that excludes nothing on all of the white matter;
    those kept to one side together on that side's voxels (one excluding a little more: its own
    still more than SHARED_DOMAIN of them; one with an include ROI); the other side's apart.  Each group's bundles batched on
    its model, at most 2 a batch, as each on its own (Bundles: on the voxels its exclusions leave
    it).  The specs' masks packed to bits and back."""
    from mpat import galerkin
    from mpat.galerkin import Bundles

    sh, wm, absorb, spec = _tube()
    half = np.zeros(wm.shape, bool)
    half[:, 5:] = True
    nick = half.copy()
    nick[:1, :5] = True                                         # the near side less a twentieth
    slab = np.zeros(wm.shape, bool)
    slab[10] = True
    specs = [spec, dict(spec, name="near", exclude=half), dict(spec, name="far", exclude=~half),
             dict(spec, name="nick", exclude=nick), dict(spec, name="inc", include=[slab], exclude=half)]
    b = Bundles(sh, (2.0, 2.0, 2.0), wm, absorb, CFG, device=DEV)
    b.flowlines = True
    ref, flows = [], {}
    for s in specs:
        ref.append(b.bundle(s))
        flows[s["name"]] = b.flow
    groups = []
    for i, s in enumerate(specs, 1):
        galerkin._join(groups, s, i, wm)
    assert [[i for _, i in g["items"]] for g in groups] == [[1], [2, 4, 5], [3]]
    assert groups[0]["region"] is None and np.array_equal(groups[1]["region"], wm & ~half)
    back = galerkin._unpack_spec(groups[1]["items"][2][0])
    assert isinstance(groups[1]["items"][2][0]["exclude"], galerkin._Bits)
    for k in ("start", "end", "exclude"):
        assert back[k].dtype == bool and np.array_equal(back[k], specs[4][k])
    assert len(back["include"]) == 1 and np.array_equal(back["include"][0], slab)
    got, holder = {}, type("M", (), {"flows": {}})
    for g in groups:
        gm = b._model(b.coarse, g["region"])
        gm.flowlines = True
        items = [galerkin._unpack_spec(sp) for sp, _ in g["items"]]
        plan = channels.plan_groups(gm, [len(channels._plan(gm, s)["rounds"]) for s in items], max_bundles=2)
        assert [len(grp) for grp, _ in plan] == ([2, 1] if len(items) == 3 else [1])
        for grp, _ in plan:
            for res in channels.bundles(gm, [items[k] for k in grp]):
                got[res.name] = res
            holder.flows.update(gm.flows)
        gm.release()
    b.release()
    _same_bundles(ref, flows, [got[s["name"]] for s in specs], holder)
