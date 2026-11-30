"""mpat.parcels: DK parcels in thirds along their atlas axes, geodesically."""
import numpy as np

from mpat import parcels as P


def _box(shape=(20, 60, 20)):
    return np.zeros(shape, np.int16)


def test_names_round_trip():
    for n in P.all_region_names():
        assert P.region_name(P.region_code(n)) == n
    assert P.region_name(4 * P.parcel_label("precentral", "lh") + 1) == "lh.precentral.inferior"
    assert P.region_name(4 * P.parcel_label("superiorfrontal", "rh") + 3) == "rh.superiorfrontal.anterior"
    assert P.region_name(4 * P.parcel_label("bankssts", "lh")) == "lh.bankssts"
    assert len(P.SPLIT) == 24 and all(P.AXES[n][1] >= P.MIN_LENGTH_MM for n in P.SPLIT)


def test_axes_mirror():
    u, v = P.axis("precentral", "lh"), P.axis("precentral", "rh")
    assert np.isclose(np.linalg.norm(u), 1) and np.allclose(u * [-1, 1, 1], v)
    assert P.axis("bankssts", "lh") is None


def test_straight_parcel_thirds():
    """A parcel along y (posterior cingulate's axis is ~y): three equal thirds, posterior first."""
    lab = _box()
    v = P.parcel_label("posteriorcingulate", "lh")
    lab[8:12, :, 8:12] = v
    codes = P.region_codes(lab, np.eye(4))
    third = codes[10, :, 10] - 4 * v                    # 1, 2, 3 along y
    assert set(np.unique(third)) == {1, 2, 3}
    assert np.all(np.diff(third) >= 0)
    sizes = np.bincount(third)[1:]
    assert sizes.max() - sizes.min() <= 4


def test_whole_parcel_and_others_kept():
    lab = _box()
    lab[2:6, 5:20, 2:6] = P.parcel_label("bankssts", "rh")
    lab[10:14, 30:40, 10:14] = 10                      # a subcortical label
    codes = P.region_codes(lab, np.eye(4))
    assert set(np.unique(codes)) == {0, 4 * P.parcel_label("bankssts", "rh"), 40}


def test_geodesic_on_a_bent_parcel():
    """A U-shaped parcel (down, across, up along y): the geodesic thirds follow the U, where
    straight projections on y would put both arms' tips in the same third."""
    lab = np.zeros((10, 40, 40), np.int16)
    v = P.parcel_label("posteriorcingulate", "lh")
    lab[3:7, 2:6, 5:36] = v          # posterior arm, along z
    lab[3:7, 2:38, 5:9] = v          # the bottom, along y
    lab[3:7, 34:38, 5:36] = v        # anterior arm
    codes = P.region_codes(lab, np.eye(4))
    t = codes - 4 * v
    # the two arms' top ends are the geodesic extremes: posterior arm low, anterior arm high
    assert t[5, 4, 34] == 1 and t[5, 36, 34] == 3
    assert t[5, 20, 6] == 2           # the bottom's middle is the middle third


def test_regions_of_points():
    lab = _box()
    v = P.parcel_label("bankssts", "lh")
    lab[:, :, 15:] = v
    lab[:, :, :15] = 2                                  # (cortex label 2: not a DK parcel)
    R = P.Regions(P.region_codes(lab, np.eye(4)), np.eye(4), near_mm=4.0)
    out = R.of_points([[10, 30, 12], [10, 30, 5], [100, 0, 0]])
    assert list(out) == [4 * v, 4 * 2, 0]
    assert R.mask(["lh.bankssts"]).sum() == (lab == v).sum()
