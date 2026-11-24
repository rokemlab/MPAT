"""One step of Galerkin's walkers, in 2-D: a bin's walkers heading m shift by the step (cut into
pieces by the cells their paths cross, each projected onto the bin it lands in), then turn."""
import numpy as np

import phantom as P

D = np.array([0.47, 0.31])          # the step, in bins (enlarged: 0.5 mm in a 2 mm voxel is 0.25)
COLORS = [P.BLUE, P.ORANGE, P.AQUA, "#8f6bd1", "#c49a1c"]


def _pieces(n=500):
    """Sample the source bin [0, 1)^2: each point's path p -> p + D, the cells it crosses in order;
    returns (points, piece index per point, the pieces' cell sequences)."""
    u = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(u, u, indexing="ij")
    p = np.stack([X.ravel(), Y.ravel()], 1)
    keys = []
    for q in p:
        t = np.linspace(0.0, 1.0, 64)[:, None]
        cells = np.floor(q + t * D).astype(int)
        seq = [tuple(cells[0])]
        for c in map(tuple, cells[1:]):
            if c != seq[-1]:
                seq.append(c)
        keys.append(tuple(seq))
    count = {k: keys.count(k) for k in set(keys)}
    uniq = sorted((k for k in count if count[k] > 1e-2 * len(keys)), key=lambda k: (len(k), k))   # not corners
    near = {k: min(uniq, key=lambda u: (u[0] != k[0], u[-1] != k[-1], len(u))) for k in count}
    idx = np.array([uniq.index(k if k in uniq else near[k]) for k in keys])
    return p, idx, uniq


def _density(p):
    x, y = p[:, 0] - 0.5, p[:, 1] - 0.5
    return 1.0 + 0.9 * x - 0.6 * y + 1.2 * x * x - 0.8 * x * y      # a quadratic, as in a bin


def _grid(ax, lo=-1, hi=2):
    for g in range(lo, hi + 1):
        ax.plot([g, g], [lo, hi], color=P.MUTED, lw=0.8)
        ax.plot([lo, hi], [g, g], color=P.MUTED, lw=0.8)
    ax.set_xlim(lo - 0.05, hi + 0.05)
    ax.set_ylim(lo - 0.05, hi + 0.05)
    ax.set_aspect("equal")
    ax.set_axis_off()


def make():
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    p, idx, uniq = _pieces()
    n = int(np.sqrt(len(p)))
    fig = plt.figure(figsize=(13.2, 5.2))

    # a: the bin's walkers heading m, a quadratic density
    ax = fig.add_axes([0.0, 0.02, 0.31, 0.7])
    _grid(ax)
    d = _density(p).reshape(n, n)
    cm = P.mass_cmap()
    img = np.asarray(cm(0.15 + 0.7 * (d - d.min()) / (d.max() - d.min())))[..., :3]
    ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower", extent=(0, 1, 0, 1), interpolation="bilinear")
    ax.annotate("", xy=(0.5 + D[0], 0.5 + D[1]), xytext=(0.5, 0.5),
                arrowprops=dict(arrowstyle="-|>", color=P.INK, lw=2.0))
    ax.text(0.55, 0.38, "m", fontsize=13, style="italic")
    fig.text(0.01, 0.95, "a  A bin's walkers heading m", fontsize=13)
    fig.text(0.01, 0.87, "their density: a quadratic in the bin (10 coefficients)\nper direction; "
             "arrow: one step", fontsize=9.5, color=P.INK2, va="top")

    # b: cut into pieces by the cells their paths cross; each lands, shifted, in one bin
    ax = fig.add_axes([0.335, 0.02, 0.31, 0.7])
    _grid(ax)
    rgb = np.array([to_rgb(COLORS[i % len(COLORS)]) for i in idx]).reshape(n, n, 3)
    shade = 0.55 + 0.45 * (d - d.min()) / (d.max() - d.min())
    moved = 1.0 - (1.0 - rgb) * shade[..., None]
    ax.imshow(np.transpose(moved, (1, 0, 2)), origin="lower", extent=(D[0], 1 + D[0], D[1], 1 + D[1]),
              interpolation="nearest")
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color=P.INK2, lw=1.0, ls=(0, (3, 2)))
    for k, seq in enumerate(uniq):
        sel = idx == k
        c = p[sel].mean(0) + D
        path = " → ".join(f"({a},{b})" for a, b in seq)
        if sel.mean() > 0.04:
            ax.text(c[0], c[1], str(k + 1), ha="center", va="center", fontsize=11, color=P.INK, fontweight="bold")
        fig.text(0.345, 0.66 - 0.042 * k, f"{k + 1}: cells {path}", fontsize=9, color=COLORS[k % len(COLORS)])
    fig.text(0.345, 0.95, "b  Shift: one step, in pieces", fontsize=13)
    fig.text(0.345, 0.87, "the walkers one step on (dashed: the bin they left), in pieces\nby the cells "
             "their paths cross; each piece is projected onto\nthe quadratics of the bin it lands in "
             "(exactly), or lost\nwhere a cell it crosses is not white matter", fontsize=9.5, color=P.INK2,
             va="top")

    # c: the turn, in the bin they land in
    ax = fig.add_axes([0.67, 0.02, 0.31, 0.7])
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.0, 1.5)
    ax.set_aspect("equal")
    ax.set_axis_off()
    m = D / np.linalg.norm(D)
    am = np.arctan2(m[1], m[0])
    cone = np.deg2rad(30.0)
    t = np.linspace(am - cone, am + cone, 60)
    ax.fill(np.r_[0, 1.2 * np.cos(t), 0], np.r_[0, 1.2 * np.sin(t), 0], color="#eef2f6", ec=P.MUTED, lw=0.8)
    lobe = am + np.deg2rad(14.0)                    # the fODF's lobe, near m
    for a in np.linspace(am - cone, am + cone, 13):
        f = np.exp(30.0 * (np.cos(a - lobe) ** 2 - 1.0))
        if f < 0.05:
            continue
        ax.annotate("", xy=(1.15 * f * np.cos(a), 1.15 * f * np.sin(a)), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color=P.ORANGE, lw=1.6, mutation_scale=10))
    ax.annotate("", xy=(-0.0, 0.0), xytext=(-0.75 * m[0], -0.75 * m[1]),
                arrowprops=dict(arrowstyle="-|>", color=P.INK, lw=2.0))
    ax.text(-0.62 * m[0] + 0.05, -0.62 * m[1] - 0.16, "m", fontsize=13, style="italic")
    ax.text(0.95 * np.cos(am - cone) - 0.1, 0.95 * np.sin(am - cone) - 0.2, "30° cone", fontsize=9.5,
            color=P.INK2)
    fig.text(0.675, 0.95, "c  Turn: a new direction m′ in the cone", fontsize=13)
    fig.text(0.675, 0.87, "with probability f(m′) w(m′) / the cone's sum\n(arrows), f the "
             "fODF: the voxel's (points off), or\ninterpolated at each of the bin's 27 Gauss points\n"
             "(points 3), w the direction's solid angle",
             fontsize=9.5, color=P.INK2, va="top")
    return fig
