"""The optic radiations' LGN from SynthSeg's labels (mpat.afq.lgn_guess, lgn_mask) or given masks
(HIPS-THOMAS's: _lgn_given), and the SynthSeg ends by default (mpat.bundles.SYNTHSEG_RULES)."""
import nibabel as nib
import numpy as np
import pytest

pytest.importorskip("AFQ")


def _phantom(n=72):
    """SynthSeg-like labels on a 1 mm grid centred on world 0 (RAS): thalami, ventral diencephalon
    under them, hippocampi lateral-inferior, brainstem, striatum ahead, cerebellum behind."""
    from AFQ.nn.synthseg import SynthSegLabels as SL

    aff = np.eye(4)
    aff[:3, 3] = -(n // 2)
    xyz = nib.affines.apply_affine(aff, np.indices((n,) * 3).reshape(3, -1).T).reshape(n, n, n, 3)
    lab = np.zeros((n,) * 3, np.int32)

    def ell(c, r, name):
        inside = (((xyz - np.asarray(c, float)) / np.asarray(r, float)) ** 2).sum(-1) <= 1
        lab[inside & (lab == 0)] = int(SL[name])
    for s, sx in (("LEFT", -1), ("RIGHT", 1)):
        ell((10 * sx, 0, 8), (7, 15, 8), f"{s}_THALAMUS")
        ell((22 * sx, -6, -9), (4, 12, 4), f"{s}_HIPPOCAMPUS")
        ell((22 * sx, 14, 4), (4, 9, 7), f"{s}_PUTAMEN")
        ell((12 * sx, 18, 14), (3, 7, 4), f"{s}_CAUDATE")
        ell((15 * sx, -30, -26), (9, 6, 6), f"{s}_CEREBELLUM_CORTEX")
    for s, sx in (("LEFT", -1), ("RIGHT", 1)):
        ell((12 * sx, -2, -3), (7, 9, 5), f"{s}_VENTRAL_DC")
    ell((0, -6, -24), (6, 7, 12), "BRAIN_STEM")
    return lab, aff


def test_lgn_guess_place_and_invariance():
    """Lateral, inferior, in the thalamus's middle A-P band, on the thalamus / ventral diencephalon;
    the same voxel with the head turned (the affine rotated) and smaller (an infant's: scaled)."""
    from mpat.afq import LGN_AP, LGN_ML, LGN_SI, lgn_guess, lgn_mask

    lab, aff = _phantom()
    g = lgn_guess(lab, aff, "left")
    p = g["point"]
    assert p[0] < -10 and p[2] < 8 and g["u"][0] > LGN_ML and g["u"][2] < LGN_SI
    assert LGN_AP[0] <= g["u"][1] <= LGN_AP[1] and abs(g["ap_length"] - 30) < 2
    assert 10 < g["tilt"] < 11                  # (the brainstem 6 mm behind the thalami: SI leans back)
    r = lgn_guess(lab, aff, "right")
    assert np.allclose(r["point"] * [-1, 1, 1], p)                 # mirror images
    c, sn = np.cos(0.4), np.sin(0.4)
    rot = np.eye(4)
    rot[:3, :3] = np.array([[1, 0, 0], [0, c, -sn], [0, sn, c]]) @ np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
    for a2 in (rot @ aff, np.diag([0.6, 0.6, 0.6, 1.0]) @ aff):
        h = lgn_guess(lab, a2, "left")
        assert np.allclose(h["point"], nib.affines.apply_affine(a2 @ np.linalg.inv(aff), p), atol=1e-6)
        assert np.allclose(h["u"], g["u"], atol=1e-6)
    m = lgn_mask(g, lab, aff, "left")
    d = np.linalg.norm(nib.affines.apply_affine(aff, np.argwhere(m)) - p, axis=1)
    assert m.sum() > 50 and d.max() <= g["radius"] + 1e-9
    big = aff.copy()                                               # a 2 mm grid: still within the ball
    big[:3, :3] *= 2
    big[:3, 3] = -36
    from AFQ.nn.synthseg import SynthSegLabels as SL
    lab2 = np.rint(np.asarray(nib.processing.resample_from_to(nib.Nifti1Image(lab, aff), ((36,) * 3, big),
                                                            order=0).dataobj)).astype(np.int32)
    m2 = lgn_mask(g, lab2, big, "left")
    assert m2.any() and np.isin(lab2[m2], [int(SL.LEFT_THALAMUS), int(SL.LEFT_VENTRAL_DC)]).all()
    lab[lab == int(SL.LEFT_HIPPOCAMPUS)] = 0
    with pytest.raises(ValueError, match="HIPPOCAMPUS"):
        lgn_guess(lab, aff, "left")


def test_lgn_given_thomas(tmp_path):
    """A HIPS-THOMAS folder: label 9 of left/thomasfull_L.nii.gz and right/thomasfull_R.nii.gz."""
    from mpat.afq import _lgn_given

    aff = np.eye(4)
    for side, k in (("left", "L"), ("right", "R")):
        v = np.zeros((20, 20, 20), np.int16)
        v[2:6, 2:6, 2:6] = 8                                          # the pulvinar: not it
        v[10:14, 10:14, 10:14] = 9
        (tmp_path / side).mkdir()
        nib.save(nib.Nifti1Image(v, aff), tmp_path / side / f"thomasfull_{k}.nii.gz")
    ref = nib.Nifti1Image(np.zeros((10, 10, 10), np.uint8), np.diag([2.0, 2.0, 2.0, 1.0]))
    out = _lgn_given(str(tmp_path), ref)
    for side in ("left", "right"):
        assert out[side].sum() == 8 and out[side][5:7, 5:7, 5:7].all()


def test_synthseg_rules_default():
    """SynthSeg's ends unless mni: the corticospinal tracts' central cortex to the brainstem, the
    optic radiations' LGN to the calcarine, cuneus and lingual cortex, the temporal callosal bundle's."""
    from mpat.bundles import PYAFQ_SYNTHSEG_ENDS, rules, synthseg_values

    for side, h in (("Left", "LH"), ("Right", "RH")):
        r = rules({}, f"{side} Optic Radiation")
        assert r["lgn"] == "start" and r["synthseg_tol_mm"] == 0.0 and r["start_synthseg"] is None
        assert r["drop_include"] and r["drop_exclude"]                         # by its ends alone
        assert r["end_synthseg"] == [f"CTX_{h}_CUNEUS", f"CTX_{h}_PERICALCARINE", f"CTX_{h}_LINGUAL"]
        assert len(synthseg_values(r["end_synthseg"])) == 3
        c = rules({}, f"{side} Corticospinal")
        assert c["end_synthseg"] == ["BRAIN_STEM"] and len(synthseg_values(c["start_synthseg"])) == 3
        for n in (f"{side} Optic Radiation", f"{side} Corticospinal"):
            m = rules({}, n, mni=True)
            assert m["lgn"] is None and m["start_synthseg"] is None and m["end_synthseg"] is None
            assert not m["drop_include"] and not m["drop_exclude"]
            assert n in PYAFQ_SYNTHSEG_ENDS
    assert rules({}, "Callosum Temporal")["keep_include"] == [1]
    assert rules({}, "Callosum Temporal", mni=True)["keep_include"] is None
    own = {"Left Optic Radiation": {"mpat": {"lgn": None}}}               # an entry's own rules still win
    assert rules(own, "Left Optic Radiation")["lgn"] is None
