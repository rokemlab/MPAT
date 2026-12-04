"""MPAT's own bundle rules (mpat.bundles.MPAT_RULES, SYNTHSEG_RULES)."""
import numpy as np
import nibabel as nib

from mpat.bundles import SYNTHSEG_RULES


def test_callosum_temporal_rule():
    """Temporal cortex to temporal cortex (SynthSeg), through the midsagittal waypoint alone."""
    from mpat.bundles import synthseg_values

    r = SYNTHSEG_RULES["Callosum Temporal"]
    assert r["keep_include"] == [1] and r["synthseg_tol_mm"] == 0.0
    assert len(synthseg_values(r["start_synthseg"])) == len(synthseg_values(r["end_synthseg"])) == 9
    assert all("RH" in n for n in r["start_synthseg"]) and all("LH" in n for n in r["end_synthseg"])


def test_subtract_densities(tmp_path):
    """The vertical occipital fasciculus less the posterior arcuate, floored at 0."""
    from mpat.afq import subtract_densities

    def write(key, d):
        nib.save(nib.Nifti1Image(d.astype(np.float32), np.eye(4)), tmp_path / f"s_bundle-{key}_desc-density_map.nii.gz")
    vof = np.zeros((4, 4, 4))
    vof[1:3] = 3.0
    par = np.zeros((4, 4, 4))
    par[2:] = 5.0
    write("LeftVerticalOccipital", vof)
    write("LeftPosteriorArcuate", par)

    class AFQ:
        def export(self, key):
            return {}
    subtract_densities(AFQ(), str(tmp_path), ["Left Vertical Occipital", "Left Posterior Arcuate"])
    out = np.asarray(nib.load(tmp_path / "s_bundle-LeftVerticalOccipital_desc-density_map.nii.gz").dataobj)
    assert out[1].max() == 3.0 and out[2].max() == 0.0 and out.min() == 0.0
    assert np.asarray(nib.load(tmp_path / "s_bundle-LeftPosteriorArcuate_desc-density_map.nii.gz").dataobj).max() == 5


def test_behind_others():
    """The temporal callosal bundle's midsagittal waypoint cut to behind its two temporal ones."""
    from mpat.afq import behind_others

    shape = (20, 30, 10)
    I, J, K = np.indices(shape)
    aff = np.eye(4)
    aff[1, 3] = -15.0                                    # world y = j - 15
    right = (I == 16) & (J >= 12) & (J <= 20)            # y -3 .. 5
    mid = (I == 10) & (J >= 2) & (J <= 26)               # y -13 .. 11
    left = (I == 4) & (J >= 14) & (J <= 22)
    cut, back = behind_others([right, mid, left], 1, aff)
    assert back == -3.0 and cut.any() and not cut[:, 12:].any() and np.array_equal(cut, mid & (J < 12))


def test_mask_ends(tmp_path):
    """start_mask / end_mask: the subject's masks, nearest neighbour onto the grid, not grown with
    synthseg_tol_mm 0, grown as SynthSeg ends otherwise."""
    from mpat.afq import bundle_specs_iter

    ref = nib.Nifti1Image(np.zeros((10, 10, 10), np.uint8), np.diag([2.0, 2, 2, 1]))
    fine = np.zeros((20, 20, 20), np.uint8)                     # the masks on a 1 mm grid
    fine[2:6, 8:12, 8:12] = 1
    nib.save(nib.Nifti1Image(fine, np.eye(4)), tmp_path / "a.nii.gz")
    b = np.zeros((10, 10, 10), np.uint8)
    b[7, 5, 5] = 1

    class BD(dict):
        def transform_rois(self, name, mapping, ref_img):
            return {}
    bd = BD(X=dict(cross_midline=None, mpat=dict(start_mask=str(tmp_path / "a.nii.gz"), synthseg_tol_mm=0.0,
                                                 end_mask=nib.Nifti1Image(b, ref.affine))),
            Y=dict(cross_midline=None, mpat=dict(start_mask=nib.Nifti1Image(b, ref.affine), synthseg_tol_mm=2.0)))

    class AFQ:
        def export(self, key):
            return {"bundle_dict": bd, "mapping": None, "segmentation_params": {}}[key]
    x, y = bundle_specs_iter(AFQ(), ref, np.zeros((10, 10, 10), bool), ["X", "Y"])
    want = np.zeros((10, 10, 10), bool)
    want[1:3, 4:6, 4:6] = True                                   # 1 mm voxels 2-5 -> 2 mm voxels 1-2
    assert np.array_equal(x["start"], want) and np.array_equal(x["end"], b > 0)
    assert y["start"].sum() > 1 and y["start"][7, 5, 5] and "end" not in y


def test_ends_only_rules_resolve():
    """Every SynthSeg name in ENDS_ONLY_RULES is a label; ends on the bundle's own side."""
    from mpat.bundles import ENDS_ONLY_RULES, synthseg_values

    for name, r in ENDS_ONLY_RULES.items():
        names = list(r.get("start_synthseg") or []) + list(r.get("end_synthseg") or []) + list(r["exclude_synthseg"])
        for k in ("start_front", "end_front"):
            if r[k]:
                names += list(r[k][0]) + list(r[k][1])
        names += list(r["exclude_posterior_of"] or []) + list(r["exclude_lateral_of"] or []) + \
            list(r["exclude_medial_of"] or [])
        if r["include_coronal"]:
            names += [n for part in r["include_coronal"] for n in part]
        names += [n for pair in r["exclude_between"] for part in pair for n in part]
        assert synthseg_values(names)
        other = ("CTX_RH_", "RIGHT_") if name.startswith("Left") else ("CTX_LH_", "LEFT_")
        assert not any(n.startswith(other) for n in names), name


def test_synthseg_frame():
    """The midline plane, A-P axis and white-matter parcels from a toy SynthSeg volume tilted 10 deg."""
    from mpat.bundles import synthseg_values
    from mpat.ends import SynthSegFrame

    v = lambda n: synthseg_values([n])[0]   # noqa: E731
    I, J, K = np.indices((40, 40, 20))
    side = (I - 20) + 0.18 * (J - 20)        # the midline, tilted
    seg = np.where(side < 0, v("LEFT_CEREBRAL_WHITE_MATTER"), v("RIGHT_CEREBRAL_WHITE_MATTER"))
    for h, s in (("LH", side < -2), ("RH", side > 2)):
        seg[s & (J >= 36)] = v(f"CTX_{h}_SUPERIORFRONTAL")
        seg[s & (J <= 3)] = v(f"CTX_{h}_LATERALOCCIPITAL")
    seg[(I >= 8) & (I <= 12) & (J >= 18) & (J <= 20) & (K < 3)] = v("LEFT_HIPPOCAMPUS")
    f = SynthSegFrame(seg, np.eye(4))
    assert f.other_hemisphere(True)[39, 20, 10] and not f.other_hemisphere(True)[0, 20, 10]
    assert abs(abs(f.normal[0]) - np.cos(np.arctan(0.18))) < 0.02 and f.normal[0] > 0
    front = f.anterior_of(["LEFT_HIPPOCAMPUS"])
    assert front[5, 23, 10] and not front[5, 18, 10]
    out = f.lateral_of(["LEFT_HIPPOCAMPUS"])          # hippocampus: i 8-12, about 8-12 voxels from the midline
    assert out[2, 20, 10] and not out[14, 20, 10]
    inner = f.medial_of(["LEFT_HIPPOCAMPUS"])
    assert inner[14, 20, 10] and not inner[2, 20, 10]
    sheet = f.coronal_plane(["LEFT_HIPPOCAMPUS"])     # through the hippocampus's centroid (i 10, j 19)
    assert sheet[10, 19, 10] and not sheet[10, 21, 10] and sheet.sum(1).max() <= 2 and sheet.sum(1).min() >= 1
    wm = f.wm
    assert wm[5, 33, 10] == v("CTX_LH_SUPERIORFRONTAL") and wm[5, 20, 10] == 0
    # between: a putamen block and an insula sheet 6 voxels lateral of it
    seg2 = np.full((30, 30, 30), v("LEFT_CEREBRAL_WHITE_MATTER"))
    seg2[14:18, 10:20, 10:20] = v("LEFT_PUTAMEN")
    seg2[8, 8:22, 8:22] = v("CTX_LH_INSULA")
    seg2[25:, :, :] = v("RIGHT_CEREBRAL_WHITE_MATTER")
    b = SynthSegFrame(seg2, np.eye(4)).between(["LEFT_PUTAMEN"], ["CTX_LH_INSULA"])
    assert b[11, 15, 15] and b[9, 15, 15] and b[13, 15, 15]          # in the gap, beside the putamen
    assert not b[11, 15, 26] and not b[20, 15, 15] and not b[5, 15, 15]   # above it, past each side
    assert wm[35, 33, 10] == v("CTX_RH_SUPERIORFRONTAL")


def test_ends_only_uncinate(monkeypatch):
    """--ends-only: the uncinate from SynthSeg alone -- frontal parcels to the temporal cortex in
    front of the amygdala, behind the putamen and the other hemisphere (SynthSeg's midline) excluded,
    no template ROI asked for."""
    import mpat.afq as ma
    from mpat.bundles import synthseg_values

    v = lambda n: synthseg_values([n])[0]   # noqa: E731
    I, J, K = np.indices((40, 40, 20))
    seg = np.where(I < 20, v("LEFT_CEREBRAL_WHITE_MATTER"), v("RIGHT_CEREBRAL_WHITE_MATTER"))
    for h, s in (("LH", I < 18), ("RH", I > 21)):
        seg[s & (J >= 36)] = v(f"CTX_{h}_LATERALORBITOFRONTAL")
        seg[s & (J <= 3)] = v(f"CTX_{h}_LATERALOCCIPITAL")
    seg[(I <= 2) & (J > 3) & (J < 36)] = v("CTX_LH_SUPERIORTEMPORAL")
    seg[(I >= 4) & (I <= 6) & (J >= 20) & (J <= 22) & (K < 4)] = v("LEFT_AMYGDALA")
    seg[(I >= 8) & (I <= 10) & (J >= 15) & (J <= 25) & (K > 8)] = v("LEFT_PUTAMEN")
    monkeypatch.setattr(ma, "_synthseg_on_grid", lambda *a, **k: seg)
    ref = nib.Nifti1Image(np.zeros(seg.shape, np.uint8), np.eye(4))

    class BD(dict):
        def transform_rois(self, name, mapping, ref_img):
            raise AssertionError("no template ROI under --ends-only")
    bd = BD({"Left Uncinate": dict(cross_midline=False)})

    class AFQ:
        def export(self, key):
            return {"bundle_dict": bd, "mapping": None, "segmentation_params": {}}[key]
    (u,) = ma.bundle_specs_iter(AFQ(), ref, np.zeros(seg.shape, bool), ["Left Uncinate"], ends_only=True)
    assert np.array_equal(u["start"], seg == v("CTX_LH_LATERALORBITOFRONTAL"))
    assert np.array_equal(u["end"], (seg == v("CTX_LH_SUPERIORTEMPORAL")) & (J > 22))
    assert u["exclude"][30, 20, 10] and u["exclude"][5, 10, 10] and not u["exclude"][5, 30, 10]
    assert u["exclude"][5, 2, 10]                     # the occipital cortex (and the white matter under it)
    assert not u["include"]
