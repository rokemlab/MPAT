"""As fig_galerkin_examples, with more points per voxel side: 5 (125 points) and 7 (343)."""
from fig_galerkin_examples import make as _make


def make():
    return _make(((5, "the fODF at 125 points (points 5)"), (7, "the fODF at 343 points (points 7)")))
