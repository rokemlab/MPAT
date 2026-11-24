"""The walkers launched from one cap of each bend, step by step, points off and on, drawn as point
clouds: per column of voxels, a fixed set of points pushed through the walkers' density there (the
shape the voxels' 10 quadratics give, seen from above), coloured by how many walkers there are.  In the
hairpin they spill out of the turn without points; in the noisy arc they scatter at every voxel."""
import numpy as np

import galerkin_phantom as G
import phantom as P
from fig_galerkin_examples import ROWS

HOLD = 10            # frames the last step is held for
DECADES = 3.0
K = 64               # points per cloud


def _halton(n, b):
    out = np.zeros(n)
    for k in range(n):
        f, i = 1.0, k + 1
        while i:
            f /= b
            out[k] += f * (i % b)
            i //= b
    return out


U = np.stack([_halton(K, 2), _halton(K, 3)], -1)      # fixed, evenly spread in the unit square


def _inverse_cdf(w, u):
    """w (n, G) cell weights, u (K,) in [0, 1] -> (n, K) positions in [0, 1] whose distribution is
    w (uniform within a cell), and their cells (n, K)."""
    G = w.shape[1]
    cdf = np.concatenate([np.zeros((len(w), 1)), np.cumsum(w, 1)], 1)
    cdf /= np.maximum(cdf[:, -1:], 1e-300)
    cell = np.clip((cdf[:, None, 1:] <= u[None, :, None]).sum(2), 0, G - 1)        # (n, K)
    lo = np.take_along_axis(cdf, cell, 1)
    hi = np.take_along_axis(cdf, cell + 1, 1)
    frac = np.clip((u[None, :] - lo) / np.maximum(hi - lo, 1e-300), 0, 1)
    return (cell + frac) / G, cell


def _clouds(grid, cols, ref):
    """(columns, G, G) walkers per cell -> (columns * K, 2) points spread as the walkers are (x, y
    in voxels, centres at integers), (columns,) log-scale values in [0, 1] (-1: fewer walkers than
    ref / 10^DECADES, not drawn)."""
    grid = np.asarray(grid, np.float64)
    M = grid.sum((1, 2))
    t = np.where(M > 0, np.log10(np.maximum(M, 1e-300) / ref) / DECADES + 1.0, -1.0)
    t[t <= 0] = -1.0
    ux, cx = _inverse_cdf(grid.sum(2), U[:, 0])                     # x from the x marginal
    rows = np.take_along_axis(grid, cx[:, :, None], 1)              # (n, K, G): y in that x cell
    uy = _conditional(rows, U[:, 1])                               # y from x's cell
    px = cols[:, 0, None] - 0.5 + ux
    py = cols[:, 1, None] - 0.5 + uy
    return np.stack([px.ravel(), py.ravel()], -1), t


def _conditional(rows, u):
    """rows (n, K, G): each point's own cell weights; u (K,) -> (n, K) positions in [0, 1]."""
    n, k, G = rows.shape
    cdf = np.concatenate([np.zeros((n, k, 1)), np.cumsum(rows, 2)], 2)
    cdf /= np.maximum(cdf[:, :, -1:], 1e-300)
    cell = np.clip((cdf[:, :, 1:] <= u[None, :, None]).sum(2), 0, G - 1)
    lo = np.take_along_axis(cdf, cell[:, :, None], 2)[..., 0]
    hi = np.take_along_axis(cdf, cell[:, :, None] + 1, 2)[..., 0]
    frac = np.clip((u[None, :] - lo) / np.maximum(hi - lo, 1e-300), 0, 1)
    return (cell + frac) / G


LABEL = {0: P.INK2, 3: P.ORANGE, 5: P.BLUE, 7: P.AQUA}
COLS = ((0, "one fODF per voxel (points off)"), (3, "the fODF at 27 points (points 3)"))


def make(settings=COLS):
    """Two columns (points, title), labelled in the sweep's colour for their points."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    rows = []
    for title, params in ROWS:
        ph = G.bend(**params)
        res = [G.bundle(params, p) for p, _ in settings]
        ref = max(float(r["clouds"][0].sum((2, 3)).max()) for r in res)    # the launch: the row's scale
        rows.append((title, ph, G.crop(ph), G.background(ph), res, ref))
    n = max(len(r["clouds"]) for row in rows for r in row[4])
    fig = plt.figure(figsize=(11.0, 9.6))
    cmap = P.mass_cmap()
    grid = 0.85 * np.asarray(to_rgb(P.TISSUE_COLORS[1])) + 0.15 * np.asarray(to_rgb(P.INK2))
    clouds, notes = [], []
    for i, (title, ph, (sx, sy), bg, res, ref) in enumerate(rows):
        y0 = 0.5 - 0.48 * i
        fig.text(0.01, y0 + 0.445, title, fontsize=13)
        labels = [t for _, t in settings]
        cols = np.argwhere((ph["wm"] | ph["start"] | ph["end"]).any(2))      # the band's columns
        for j, (lab, r) in enumerate(zip(labels, res)):
            ax = fig.add_axes([0.01 + 0.5 * j, y0, 0.47, 0.37])
            G.show(ax, bg, sx, sy)
            for k in range(sx.start, sx.stop + 1):
                ax.axvline(k - 0.5, color=grid, lw=0.6, zorder=2)
            for k in range(sy.start, sy.stop + 1):
                ax.axhline(k - 0.5, color=grid, lw=0.6, zorder=2)
            G.centre_line(ax, ph)
            fig.canvas.draw()
            pt = (ax.transData.transform((1, 0)) - ax.transData.transform((0, 0)))[0] * 72.0 / fig.dpi
            sc = ax.scatter(np.zeros(len(cols) * K), np.zeros(len(cols) * K), s=(0.07 * pt) ** 2, c="k",
                            linewidths=0, zorder=3)
            ax.set_xlim(sx.start - 0.5, sx.stop - 0.5)
            ax.set_ylim(sy.start - 0.5, sy.stop - 0.5)
            clouds.append((sc, r, ref, cols, (0.07 * pt) ** 2))
            notes.append(ax.text(0.0, 1.01, "", transform=ax.transAxes, fontsize=10.5, va="bottom"))
            ax.text(0.0, 1.07, lab, transform=ax.transAxes, fontsize=11.5, va="bottom",
                    color=LABEL[settings[j][0]], fontweight="bold")
    fig.text(0.01, 0.01, "Walkers launched from the cap at the bend's lower right.  Per column of voxels (the band's "
             "3 layers): points spread as the walkers are, seen from above,\ncoloured by how many "
             "there are (log scale, 3 decades below the launch's peak; none drawn below).  Steps of 0.5 mm.",
             fontsize=9.5, color=P.INK2)

    def update(k):
        for (sc, r, ref, cols, size), note in zip(clouds, notes):
            c, f = r["clouds"], r["frames"]
            s = min(k, len(c) - 1)
            xy, t = _clouds(c[s][cols[:, 0], cols[:, 1]], cols, ref)
            on = np.repeat(t > 0, K)
            sc.set_offsets(xy)
            sc.set_facecolors(np.asarray(cmap(np.repeat(np.clip(t, 0, 1), K)))[:, :3])
            sc.set_sizes(np.where(on, size, 0.0))
            left = 100.0 * f[s].sum() / max(f[0].sum(), 1e-30) if k < len(f) else 0.0
            note.set_text(f"step {int(r['steps'][s])}: {left:.1f}% of the launched walkers still walking")

    return dict(fig=fig, update=update, frames=n + HOLD, fps=6, poster=min(12, n - 1))
