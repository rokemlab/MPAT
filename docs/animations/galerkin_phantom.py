"""Small phantoms for the Galerkin page (``docs/source/galerkin.md``), and the solves its figures draw.

Every number and picture there is computed by ``mpat.galerkin`` itself, on bends: a band of white
matter (``WIDTH`` voxels across, ``WIDTH`` thick) along an arc of a circle in the x-y plane, 2 mm
voxels, a grey-matter cap at each end and nothing else around it (no fODF outside the white
matter, as a multi-tissue CSD's white-matter fODF in CSF).  Each white-matter voxel's fODF is one
Watson lobe along the arc's tangent at its centre, optionally tilted by a random angle (``jitter``:
the noise of a measured fODF, from voxel to voxel).

The solves run on a GPU when Warp sees one, else on Warp's CPU device (slower, the same
results), and are cached in ``phantom.CACHE`` (keyed by their settings and MPAT's Galerkin source).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import phantom as P

ZOOM = 2.0                  # mm
WIDTH = 3                   # voxels across the band, and its thickness
KAPPA = 30.0                # Watson lobe sharpness
SPHERE = "repulsion100"     # the walkers' directions (pyAFQ runs use symmetric362; 100 keep the docs quick)
ANGLE = 30.0                # largest turn per step, degrees
STEP = 0.5                  # mm, as pyAFQ's step_size
TOL = 1e-4                  # walkers left, of those launched
NPER = 2000                 # Monte Carlo walkers per seed
HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src" / "mpat"
TESTS = HERE.parents[1] / "tests"          # phantoms.lobes_to_sh, galerkin_mc (the Monte Carlo)
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

# the page's examples: a tight hairpin (radius 2 voxels = 4 mm) and a wider quarter arc with noise
HAIRPIN = dict(R=2.0, span=1.0, jitter=0.0)
NOISY = dict(R=5.0, span=0.5, jitter=15.0)


def device():
    import warp as wp

    wp.config.quiet = True
    wp.init()
    return "cuda" if wp.is_cuda_available() else "cpu"


def bend(R, span=0.5, jitter=0.0, seed=1, width=WIDTH, kappa=KAPPA):
    """A band of white matter along an arc of radius ``R`` voxels (its centre line) turning
    through ``span`` x 180 degrees, ``width`` voxels across and thick, with a grey-matter cap
    beyond each end.  ``jitter``: each voxel's fibre direction tilted by about this many degrees
    (the unit tangent plus a Gaussian vector, standard deviation ``jitter`` degrees, as radians, per axis,
    normalised; seeded).  Returns a dict: sh, wm, absorb (1 at the caps: valid ends; 2 elsewhere:
    walkers leaving there are lost), start, end (the caps), theta (each voxel's angle on the
    arc), the arc's centre (voxel coordinates) and the white matter's seeds region (its first
    quarter, for seeded walkers)."""
    from phantoms import lobes_to_sh

    n = int(np.ceil(2 * R + width + 6))
    c = (n - 1) / 2.0
    shape = (n, n, width + 4)
    ii, jj, kk = np.indices(shape).astype(float)
    r = np.hypot(ii - c, jj - c)
    zin = (kk >= 2) & (kk < 2 + width)
    band = (np.abs(r - R) <= width / 2) & zin
    theta = np.mod(np.arctan2(jj - c, ii - c), 2 * np.pi)
    lo, hi = 0.15, span * np.pi - 0.15
    wm = band & (theta > lo) & (theta < hi)
    start = band & ((theta <= lo) | (theta > 2 * np.pi - 0.45))
    end = band & (theta >= hi) & (theta < hi + 0.45)
    rng = np.random.default_rng(seed)
    dirs = []
    for t in theta[wm]:
        d = np.array([-np.sin(t), np.cos(t), 0.0]) + np.deg2rad(jitter) * rng.standard_normal(3)
        dirs.append([tuple(d / np.linalg.norm(d))])
    nsh = lobes_to_sh([[(1, 0, 0)]], kappa).shape[1]
    sh = np.zeros(shape + (nsh,), np.float32)
    sh[wm] = lobes_to_sh(dirs, kappa)
    absorb = np.full(shape, 2, np.int8)
    absorb[start | end] = 1
    absorb[wm] = 0
    seeds_region = wm & (theta < lo + 0.25 * (hi - lo))
    return dict(sh=sh, wm=wm, absorb=absorb, start=start, end=end, theta=theta, center=(c, c),
                seeds=seeds_region, R=R, span=span, jitter=jitter)


def config(points):
    from mpat.galerkin import GalerkinConfig

    return GalerkinConfig(sphere=SPHERE, angle=ANGLE, step=STEP, step_unit="mm", tol=TOL, until="walkers",
                          prune=0.0, points=int(points), interp="")


def model(ph, points):
    from mpat.galerkin import Galerkin

    return Galerkin(ph["sh"], (ZOOM,) * 3, ph["wm"], ph["absorb"], config(points), device=device())


# ------------------------------------------------------------------ cached solves
def _source_hash():
    h = hashlib.sha1()
    for f in [SRC / "galerkin.py", *sorted((SRC / "_warp").glob("*.py"))]:
        h.update(f.read_bytes())
    h.update((TESTS / "galerkin_mc.py").read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:12]


def _cached(what, params, fn):
    key = hashlib.sha1(json.dumps([what, params, _source_hash()], sort_keys=True).encode()).hexdigest()[:16]
    f = P.CACHE / f"galerkin_{what}_{key}.npz"
    if f.exists():
        with np.load(f, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    out = fn()
    P.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, **out)
    return out




FINE = (np.arange(8) + 0.5) / 8.0                    # midpoints, 8 per side of a voxel


def _xy_grid(C):
    """(voxels, 10) quadratics -> (voxels, 8, 8): the walkers in each of 8 x 8 cells of the voxel's
    x-y face (summed over z), the density clipped at zero (a quadratic can dip below zero where
    the walkers thin out fast; the maps are clipped there too), by the midpoint rule on 8^3 points."""
    from mpat.galerkin import basis

    g = np.stack(np.meshgrid(FINE, FINE, FINE, indexing="ij"), -1).reshape(-1, 3)
    rho = np.maximum(C @ basis(g).T, 0.0) / len(g)               # (voxels, points)
    return rho.reshape(-1, 8, 8, 8).sum(3)


class _FirstForward:
    """A stand-in for Galerkin's movie: the walkers per voxel (summed over z) at every step of a
    bundle's first forward solve (the walkers launched from its start), and their shape per column
    of voxels (``_shapes``)."""

    def __init__(self, model):
        self.frames, self.clouds, self.steps, self._on, self._done = [], [], [], False, False
        self.m, self.x = model, None
        pic = model._picture

        def picture(x, importance):
            if not importance:
                self.x = x
            return pic(x, importance)

        model._picture = picture

    def begin(self, kind, title, total=None):
        self._on = kind == "forward" and not self._done

    def want(self, n):
        return self._on

    def _shapes(self):
        """(X, Y, 8, 8): per column of voxels, the walkers in 8 x 8 cells of each voxel's x-y face
        (the shape its 10 quadratics give, summed over directions and the column's voxels)."""
        m = self.m
        assert m.k3 == 1, "one bin per voxel"
        x = self.x.numpy().reshape(-1, 10)                     # (states, the 10 quadratics)
        C = np.zeros((len(m.ijk), 10))
        np.add.at(C, m.d_evox.numpy(), x)
        out = np.zeros(m.shape[:2] + (8, 8))
        np.add.at(out, (m.ijk[:, 0], m.ijk[:, 1]), _xy_grid(C))
        return out.astype(np.float32)

    def add(self, n, vol, note=""):
        if self._on:
            self.frames.append(np.asarray(vol, np.float32).sum(2))
            self.clouds.append(self._shapes())
            self.steps.append(n)

    def end(self):
        if self._on:
            self._done = True
        self._on = False


def bundle(params, points):
    """The bend's bundle (walkers launched from both caps, those ending in the other): its density
    (path length per voxel, mm), expected and launched walkers, and the first forward's walkers
    per voxel step by step (frames, (steps, X, Y); clouds, (steps, X, Y, 8, 8), the shape per column;
    steps)."""
    def run():
        ph = bend(**params)
        m = model(ph, points)
        rec = _FirstForward(m)
        m.movie = rec
        res = m.bundle(dict(name="bend", include=[], exclude=None, start=ph["start"], end=ph["end"]))
        m.movie = None
        m.release()
        return dict(density=res.density, expected=np.float64(res.info["expected_bundle_streamlines"]),
                    launched=np.float64(res.info["launched_walkers"]), frames=np.stack(rec.frames),
                    clouds=np.stack(rec.clouds),
                    steps=np.asarray(rec.steps))

    return _cached("bundle", dict(params, points=points), run)


def connect(params, points):
    """Streamlines seeded at the voxel centres of the bend's first quarter (both halves: a
    bidirectional streamline per seed) joining its two caps, per seed: Galerkin's (exact for its
    model), and a Monte Carlo of the same model's walkers one by one (with points: each turning
    by the fODF at its own position, as DIPY's tracker), with its standard error."""
    def run():
        from galerkin_mc import monte_carlo_seeds, monte_carlo_seeds_points

        ph = bend(**params)
        m = model(ph, points)
        seeds = np.argwhere(ph["seeds"]).astype(np.float64)
        targets = [ph["start"], ph["end"]]
        r = m.seeded(seeds, targets)
        gk = (r["pairs"][0, 1] + r["pairs"][1, 0]) / len(seeds)
        mc = (monte_carlo_seeds_points if points else monte_carlo_seeds)(m, ph["sh"], seeds, targets, nper=NPER)[1]
        m.release()
        c = (mc[0, 1] + mc[1, 0]) / len(seeds)
        return dict(galerkin=np.float64(gk), monte_carlo=np.float64(c),
                    se=np.float64(np.sqrt(max(c * (1 - c), 1e-12) / (NPER * len(seeds)))), seeds=np.int64(len(seeds)))

    return _cached("connect", dict(params, points=points), run)


def connect_galerkin(params, points):
    """``connect``'s Galerkin count alone (no Monte Carlo): {"galerkin": per seed}."""
    def run():
        ph = bend(**params)
        m = model(ph, points)
        seeds = np.argwhere(ph["seeds"]).astype(np.float64)
        r = m.seeded(seeds, [ph["start"], ph["end"]])
        m.release()
        return dict(galerkin=np.float64((r["pairs"][0, 1] + r["pairs"][1, 0]) / len(seeds)))

    return _cached("connect_gk", dict(params, points=points), run)


# ------------------------------------------------------------------ drawing
def crop(ph, pad=1):
    """(slice x, slice y): the band's bounding box in the plane, plus ``pad`` voxels."""
    band = (ph["wm"] | ph["start"] | ph["end"]).any(2)
    ix, iy = np.flatnonzero(band.any(1)), np.flatnonzero(band.any(0))
    return slice(max(ix[0] - pad, 0), ix[-1] + pad + 1), slice(max(iy[0] - pad, 0), iy[-1] + pad + 1)


def background(ph):
    """(X, Y, 3) opaque colours: white matter, the caps (grey matter), elsewhere the page."""
    from matplotlib.colors import to_rgb

    wm, caps = ph["wm"].any(2), (ph["start"] | ph["end"]).any(2)
    out = np.empty(wm.shape + (3,))
    out[:] = to_rgb(P.SURFACE)
    out[wm] = to_rgb(P.TISSUE_COLORS[1])
    out[caps] = to_rgb(P.TISSUE_COLORS[2])
    return out


def log_rgb(vals, bg, ref, decades=3.0, cmap=None):
    """(X, Y, 3): ``vals`` on a log scale from ref / 10^decades to ref in ``cmap`` (default the docs'
    mass ramp), ``bg`` where below.  No transparency."""
    cmap = cmap or P.mass_cmap()
    vals = np.asarray(vals, np.float64)
    t = np.log10(np.maximum(vals, 1e-300) / ref) / decades + 1.0
    on = (vals > 0) & (t > 0)
    out = bg.copy()
    out[on] = np.asarray(cmap(np.clip(t[on], 0, 1)))[:, :3]
    return out


def show(ax, rgb, sx, sy):
    """An (X, Y, 3) image cropped to (sx, sy), x right and y up, voxel centres at integers."""
    ax.imshow(np.transpose(rgb[sx, sy], (1, 0, 2)), origin="lower", interpolation="nearest",
              extent=(sx.start - 0.5, sx.stop - 0.5, sy.start - 0.5, sy.stop - 0.5))
    ax.set_xlim(sx.start - 0.5, sx.stop - 0.5)
    ax.set_ylim(sy.start - 0.5, sy.stop - 0.5)
    ax.set_aspect("equal")
    ax.set_axis_off()


def centre_line(ax, ph, color=None, lw=1.0):
    """The arc's centre line, dashed."""
    c, R = ph["center"], ph["R"]
    t = np.linspace(0.0, ph["span"] * np.pi, 200)
    ax.plot(c[0] + R * np.cos(t), c[1] + R * np.sin(t), ls=(0, (3, 3)), color=color or P.INK2, lw=lw)
