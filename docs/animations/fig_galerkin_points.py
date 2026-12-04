"""Galerkin's point cloud: the 27 Gauss points of a voxel, and the fODF a bin's walkers turn by,
one per voxel (left) or interpolated at each point (right), on the noisy bend."""
import textwrap

import numpy as np

import galerkin_phantom as G
import phantom as P

WINDOW = (slice(11, 15), slice(11, 15))     # x, y voxels of the noisy bend drawn


BINS = 72                                    # azimuth bins of a glyph's outline


def _outline(f, v):
    """An fODF's glyph (each direction v scaled by f) projected onto the x-y plane: its outline as
    (azimuth, radius / the largest), the largest projected radius in each azimuth bin."""
    p = f[:, None] * v[:, :2]
    rad = np.hypot(p[:, 0], p[:, 1])
    b = ((np.arctan2(p[:, 1], p[:, 0]) + np.pi) / (2 * np.pi) * BINS).astype(int) % BINS
    r = np.zeros(BINS)
    np.maximum.at(r, b, rad)
    r = r / max(r.max(), 1e-30)
    phi = (np.arange(BINS) + 0.5) / BINS * 2 * np.pi - np.pi
    return np.append(phi, phi[0]), np.append(r, r[0])


def _glyph(ax, x, y, f, v, scale, color, edge):
    if f.max() <= 0:
        return
    phi, r = _outline(f, v)
    ax.fill(x + scale * r * np.cos(phi), y + scale * r * np.sin(phi), color=color, ec=edge, lw=0.5, zorder=3)


def make():
    import matplotlib.pyplot as plt

    from mpat.galerkin import Directions, gauss_points, point_fodf, raw_sf

    ph = G.bend(**G.NOISY)
    shape = ph["wm"].shape
    k = shape[2] // 2                                  # the band's middle layer
    dirs = Directions("repulsion724", G.ANGLE)
    ijk = np.argwhere(ph["wm"])
    sf, rows = raw_sf(ph["sh"], ijk, shape, dirs)
    sx, sy = WINDOW
    u, _ = gauss_points(3)
    lay = u[np.isclose(u[:, 2], 0.5)][:, :2]          # the 3 x 3 points of the middle layer (unit voxel)

    fig = plt.figure(figsize=(11.0, 4.8))
    # (a) one voxel's 27 points, and the 8 voxel centres one of them is interpolated from
    a3 = fig.add_axes([0.0, 0.04, 0.27, 0.78], projection="3d")
    for e in ([0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3], [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7]):
        c = np.array([[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in e], float) - 0.5
        a3.plot(*c.T, color=P.MUTED, lw=0.8)
    pts = u - 0.5
    hi = 26                                            # the point at (+, +, +)
    a3.scatter(*np.delete(pts, hi, 0).T, s=26, color=P.ORANGE, depthshade=False)
    a3.scatter(*pts[hi], s=60, color=P.ORANGE, edgecolor=P.INK, depthshade=False)
    cent = np.array([[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(8)], float)
    a3.scatter(*cent.T, s=34, marker="s", color=P.BLUE, depthshade=False)
    for q in cent:
        a3.plot(*np.stack([pts[hi], q]).T, color=P.BLUE, lw=0.7)
    a3.set_box_aspect((1, 1, 1))
    a3.set_axis_off()
    a3.view_init(elev=20, azim=-58)
    fig.text(0.01, 0.95, "a  A voxel's 27 Gauss points", fontsize=13)
    fig.text(0.01, 0.87, textwrap.fill(
        "orange: the points (3 per side); blue: the 8 voxel centres the outlined point's fODF is interpolated from "
        "(trilinear, as DIPY's tracker): its own voxel's (inside the cube) and 7 neighbours'", 40), fontsize=9.5,
        color=P.INK2, va="top")

    bg = G.background(ph)[sx, sy]
    for n, (title, pos) in enumerate((("b  One fODF per voxel (points off)", None),
                                      ("c  The fODF at each point (points 3)", lay))):
        ax = fig.add_axes([0.29 + 0.355 * n, 0.02, 0.34, 0.76])
        ax.imshow(np.transpose(bg, (1, 0, 2)), origin="lower", interpolation="nearest",
                  extent=(sx.start - 0.5, sx.stop - 0.5, sy.start - 0.5, sy.stop - 0.5))
        for g in range(sx.start, sx.stop + 1):
            ax.plot([g - 0.5, g - 0.5], [sy.start - 0.5, sy.stop - 0.5], color=P.MUTED, lw=0.6)
        for g in range(sy.start, sy.stop + 1):
            ax.plot([sx.start - 0.5, sx.stop - 0.5], [g - 0.5, g - 0.5], color=P.MUTED, lw=0.6)
        G.centre_line(ax, ph, color=P.INK2, lw=0.9)
        vox = [(i, j) for i in range(sx.start, sx.stop) for j in range(sy.start, sy.stop) if ph["wm"][i, j, k]]
        if pos is None:
            at = np.array([(i, j, k) for i, j in vox], float)
            f = point_fodf(sf, rows, at, dirs, normalise=False)
            for (i, j), fi in zip(vox, f):
                _glyph(ax, i, j, fi, dirs.v, 0.46, P.INK2, P.INK)
        else:
            at = np.array([(i - 0.5 + a, j - 0.5 + b, k) for i, j in vox for a, b in pos], float)
            f = point_fodf(sf, rows, at, dirs, normalise=False)
            for p, fi in zip(at, f):
                _glyph(ax, p[0], p[1], fi, dirs.v, 0.17, P.ORANGE, P.INK)
        ax.set_xlim(sx.start - 0.5, sx.stop - 0.5)
        ax.set_ylim(sy.start - 0.5, sy.stop - 0.5)
        ax.set_aspect("equal")
        ax.set_axis_off()
        fig.text(0.29 + 0.355 * n, 0.95, title, fontsize=13)
    fig.text(0.29, 0.875, "Part of the noisy bend's middle layer, 2 mm voxels (grid).\nGlyphs: each fODF "
             "projected onto the plane, scaled to its own peak.  Dashed: the bend's centre line.", fontsize=9.5,
             color=P.INK2, va="top")
    return fig
