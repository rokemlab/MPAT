"""MPAT's own bundle rules (mpat.bundles.MPAT_RULES)."""
import numpy as np
import nibabel as nib

from mpat.bundles import MPAT_RULES


def test_callosum_temporal_rule():
    """Temporal cortex to temporal cortex (SynthSeg), through the midsagittal waypoint alone."""
    from mpat.bundles import synthseg_values

    r = MPAT_RULES["Callosum Temporal"]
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
