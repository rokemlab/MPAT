"""Current lines on the two bends (points 3): ten lines seeded evenly across the white matter next
to the launch cap, in the band's middle layer, traced along the bundle's current (mpat.flowlines)
to the other cap, drawn growing over the bundle's density."""
import textwrap

import numpy as np

import galerkin_phantom as G
import phantom as P
from anim_galerkin_walkers import ROWS

N = 10               # lines per bend
POINTS = 3
GROW = 40            # frames the lines take to grow
HOLD = 14            # frames the full lines are held for
Z = 2 + (G.WIDTH - 1) / 2       # the band's middle layer (voxel coordinates)


def _seeds(ph, launch_at_start):
    """N seeds evenly across the band, in its middle layer, on the first radial line past the launch
    cap whose points all lie in white-matter voxels (a point's voxel: its nearest centre, as the
    tracer's).  A line seeded in an end ROI's voxel would stop at its first step: in the tight
    hairpin, the cap's voxels reach past its edge angle at the inner radius."""
    r = ph["R"] - G.WIDTH / 2 + (np.arange(N) + 0.5) * G.WIDTH / N           # evenly across the band
    c, sign = ph["center"], (1.0 if launch_at_start else -1.0)
    th0 = ph["lo"] if launch_at_start else ph["hi"]
    for d in np.arange(0.02, 2.0, 0.02) / ph["R"]:                           # 0.02 voxel steps along the arc
        th = th0 + sign * d
        seeds = np.stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th), np.full(N, Z)], -1)
        if ph["wm"][tuple(np.rint(seeds).astype(int).T)].all():
            return seeds
    raise RuntimeError("no radial line past the cap in the white matter")


def lines(params):
    """The bend, its flow, its N lines ((m, 3) voxel coordinates each, from the launch cap), whether
    each joins the two caps, and why each half stopped (mpat.flowlines.STOPS)."""
    from mpat.flowlines import STOPS, _joined, trace_halves

    ph, f = G.bend(**params), G.flow(params, POINTS)
    zooms = np.full(3, G.ZOOM)
    D = f["density"]
    ends = f["launch"].astype(np.int8) + 2 * f["target"].astype(np.int8)
    seeds = _seeds(ph, bool((f["launch"] & ph["start"]).any()))
    halves, hit, why = trace_halves(seeds, f["current"] / zooms, ends, zooms, step=0.1, dom=D >= 1e-4 * D.max())
    pts, cnt = _joined(halves, np.arange(N))          # each: the backward half (to the launch cap), then forward
    joined = (hit[:, 0] == 2) & (hit[:, 1] == 1)
    stops = [STOPS[w] for w in why[~joined].ravel() if STOPS[w] != "end_roi"]
    return ph, f, np.split(pts.astype(np.float64), np.cumsum(cnt)[:-1]), joined, stops


def _upto(line, frac):
    """The first ``frac`` of a line, by length, its tip interpolated."""
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = frac * s[-1]
    k = int(np.searchsorted(s, t, side="right"))
    if k >= len(line):
        return line
    w = (t - s[k - 1]) / max(seg[k - 1], 1e-12)
    return np.vstack([line[:k], line[k - 1] + w * (line[k] - line[k - 1])])


def make():
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11.0, 5.5))
    drawn = []
    for j, (title, params) in enumerate(ROWS):
        ph, f, ls, joined, stops = lines(params)
        sx, sy = G.crop(ph)
        bg = G.background(ph)
        d = f["density"].sum(2)
        ax = fig.add_axes([0.01 + 0.5 * j, 0.1, 0.47, 0.72])
        G.show(ax, G.log_rgb(d, bg, float(d.max())), sx, sy)
        ax.text(0.0, 1.1, textwrap.fill(title, 46), transform=ax.transAxes, fontsize=12, va="bottom")
        why = "" if not stops else " (the others: " + ", ".join(sorted(set(s.replace("_", " ") for s in stops))) + ")"
        ax.text(0.0, 1.02, f"{int(joined.sum())} of {N} lines join the two caps{why}", transform=ax.transAxes,
                fontsize=10.5, va="bottom", color=P.INK2)
        arts = [ax.plot([], [], color=P.INK, lw=1.6, solid_capstyle="round", zorder=4)[0] for _ in ls]
        tips = ax.plot([], [], "o", color=P.INK, ms=4, zorder=5)[0]
        drawn.append((ls, arts, tips))
    fig.text(0.01, 0.015, "Points 3.  Lines seeded evenly across the white matter next to the launch cap, in the "
             "band's middle layer,\nand traced along the bundle's current to the other cap.  Background: bundle "
             "density (path length per voxel, summed over the band's 3 layers;\nlog scale, 3 decades below its peak).",
             fontsize=9.5, color=P.INK2)

    def update(k):
        frac = min(k / GROW, 1.0)
        for ls, arts, tips in drawn:
            heads = []
            for line, art in zip(ls, arts):
                part = _upto(line, frac)
                art.set_data(part[:, 0], part[:, 1])
                heads.append(part[-1, :2])
            tips.set_data(*(np.array(heads).T if frac < 1 else ([], [])))

    return dict(fig=fig, update=update, frames=GROW + 1 + HOLD, fps=10, poster=GROW)
