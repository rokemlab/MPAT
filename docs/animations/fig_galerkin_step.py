"""The 10 quadratics a bin's walkers are held in, and one step of Galerkin's walkers, in 2-D: a bin's
walkers heading m shift by the step (cut into pieces by the cells their paths cross, each
projected onto the bin it lands in), then turn."""
import textwrap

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


NAMES = ("1", "x", "y", "z", "x²", "y²", "z²", "xy", "xz", "yz")    # EXPONENTS' order


def _basis_row(fig):
    """a: the 10 quadratics, each drawn in the plane of its variables (it is constant along the third)."""
    from mpat.galerkin import EXPONENTS, SQ3, SQ5

    leg = (lambda t: np.ones_like(t), lambda t: SQ3 * (2 * t - 1), lambda t: SQ5 * (6 * t * t - 6 * t + 1))
    u = (np.arange(64) + 0.5) / 64
    A, B = np.meshgrid(u, u, indexing="xy")        # A across, B up
    cm = P.div_cmap()
    lim = 3.0                                      # the largest |value|: xy, xz, yz at the corners
    fig.text(0.01, 0.93, "a  The 10 numbers per bin and direction", fontsize=13)
    fig.text(0.01, 0.8, textwrap.fill(
        "The walkers heading one way in a bin have a density c₁ φ₁ + … + c₁₀ φ₁₀ over the bin (x, y, z from 0 to 1 "
        "across it): the 10 quadratics φ below (products of Legendre polynomials, total degree up to 2, orthonormal "
        "on the bin), so each c is the density times its φ, integrated. c for 1: how many walkers; x, y, z: tilted "
        "toward a face; x², y², z²: piled at both faces (c > 0) or in the middle (c < 0); xy, xz, yz: toward two "
        "opposite edges of the bin, or the other two. Each is drawn in the plane of its variables (constant along "
        "the third); red > 0, blue < 0.", 160), fontsize=9.5, color=P.INK2, va="top")
    for k, (e, name) in enumerate(zip(EXPONENTS, NAMES)):
        on = [a for a in range(3) if e[a]]
        plane = (on + [a for a in range(3) if a not in on])[:2]
        plane = sorted(plane)
        v = leg[e[plane[0]]](A) * leg[e[plane[1]]](B)
        ax = fig.add_axes([0.035 + 0.096 * k, 0.12, 0.072, 0.072 * fig.get_figure(root=True).get_figwidth()
                                                              / (fig.bbox.height / fig.dpi)])
        ax.imshow(np.asarray(cm(np.clip(0.5 + 0.5 * v / lim, 0, 1)))[..., :3], origin="lower",
                  extent=(0, 1, 0, 1), interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("xyz"[plane[0]], fontsize=9, color=P.INK2, labelpad=1)
        ax.set_ylabel("xyz"[plane[1]], fontsize=9, color=P.INK2, labelpad=4, rotation=0, va="center")
        ax.set_title(name, fontsize=12)


def _example_row(fig):
    """b: c's density (panel c's bin) as the sum of the quadratics, each times its coefficient (the
    density times the quadratic, integrated: here by Gauss-Legendre, exact for these degrees)."""
    from mpat.galerkin import EXPONENTS, basis

    g, w = np.polynomial.legendre.leggauss(4)
    g, w = (g + 1) / 2, w / 2
    X, Y = np.meshgrid(g, g, indexing="ij")
    q = np.stack([X.ravel(), Y.ravel(), np.full(X.size, 0.5)], 1)
    W = np.outer(w, w).ravel()
    B = basis(q) * (EXPONENTS[:, 2] == 0)          # the density is the same along z: only these
    c = (B * (_density(q[:, :2]) * W)[:, None]).sum(0)
    u = (np.arange(64) + 0.5) / 64
    A, Bv = np.meshgrid(u, u, indexing="xy")
    grid = np.stack([A.ravel(), Bv.ravel(), np.full(A.size, 0.5)], 1)
    G = basis(grid) * (EXPONENTS[:, 2] == 0)
    terms = [k for k in range(10) if abs(c[k]) > 1e-9]
    total = (G @ c).reshape(64, 64)
    assert np.allclose(total.ravel(), _density(grid[:, :2])), "the 10 quadratics hold a quadratic exactly"
    lim = max(float(np.abs(c[k] * G[:, k]).max()) for k in terms if k)      # the first, the mean, is off it
    div, cm = P.div_cmap(), P.mass_cmap()
    fig.text(0.01, 0.9, "b  The walkers in c's bin, from the 10", fontsize=13)
    zero = ", ".join(NAMES[k] for k in range(10) if k not in terms)
    fig.text(0.01, 0.78, textwrap.fill(
        "Each c times its φ (colours as in a, scaled to the largest term after the first: the first, the mean, is far "
        f"off the scale), summed: the density in c (its own scale, as in c). The other {10 - len(terms)} c are 0 "
        f"here ({zero}): it does not change along z, nor bulge along y.", 160), fontsize=9.5, color=P.INK2, va="top")
    size = 0.085
    h = size * fig.get_figure(root=True).get_figwidth() / (fig.bbox.height / fig.dpi)
    x = 0.035
    for n, k in enumerate(terms):
        ax = fig.add_axes([x, 0.1, size, h])
        v = (c[k] * G[:, k]).reshape(64, 64)
        ax.imshow(np.asarray(div(np.clip(0.5 + 0.5 * v / lim, 0, 1)))[..., :3], origin="lower",
                  extent=(0, 1, 0, 1), interpolation="bilinear")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{c[k]:+.2f} × {NAMES[k]}".replace("-", "−"), fontsize=11)
        x += size
        fig.text(x + 0.0175, 0.1 + h / 2, "=" if n == len(terms) - 1 else "+", fontsize=18, ha="center",
                 va="center")
        x += 0.035
    ax = fig.add_axes([x, 0.1, size, h])
    ax.imshow(np.asarray(cm(0.15 + 0.7 * (total - total.min()) / (total.max() - total.min())))[..., :3],
              origin="lower", extent=(0, 1, 0, 1), interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("the walkers in c", fontsize=11)


def make():
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    p, idx, uniq = _pieces()
    n = int(np.sqrt(len(p)))
    whole = plt.figure(figsize=(11.0, 10.2))
    top, mid, fig = whole.subfigures(3, 1, height_ratios=(2.9, 2.5, 4.8))
    _basis_row(top)
    _example_row(mid)

    # c: the bin's walkers heading m, a quadratic density
    ax = fig.add_axes([0.0, 0.02, 0.31, 0.6])
    _grid(ax)
    d = _density(p).reshape(n, n)
    cm = P.mass_cmap()
    img = np.asarray(cm(0.15 + 0.7 * (d - d.min()) / (d.max() - d.min())))[..., :3]
    ax.imshow(np.transpose(img, (1, 0, 2)), origin="lower", extent=(0, 1, 0, 1), interpolation="bilinear")
    ax.annotate("", xy=(0.5 + D[0], 0.5 + D[1]), xytext=(0.5, 0.5),
                arrowprops=dict(arrowstyle="-|>", color=P.INK, lw=2.0))
    ax.text(0.55, 0.38, "m", fontsize=13, style="italic")
    fig.text(0.01, 0.95, "c  A bin's walkers heading m", fontsize=13)
    fig.text(0.01, 0.87, textwrap.fill("their density: a quadratic in the bin (10 coefficients) per direction; "
                                       "arrow: one step", 44), fontsize=9.5, color=P.INK2, va="top")

    # d: cut into pieces by the cells their paths cross; each lands, shifted, in one bin
    ax = fig.add_axes([0.335, 0.02, 0.31, 0.6])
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
        fig.text(0.345, 0.57 - 0.042 * k, f"{k + 1}: cells {path}", fontsize=9, color=COLORS[k % len(COLORS)])
    fig.text(0.345, 0.95, "d  Shift: one step, in pieces", fontsize=13)
    fig.text(0.345, 0.87, textwrap.fill(
        "the walkers one step on (dashed: the bin they left), in pieces by the cells their paths cross; each piece "
        "is projected onto the quadratics of the bin it lands in (exactly), or lost where a cell it crosses is not "
        "white matter", 44), fontsize=9.5, color=P.INK2, va="top")

    # e: the turn, in the bin they land in
    ax = fig.add_axes([0.67, 0.02, 0.31, 0.6])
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
    fig.text(0.675, 0.95, "e  Turn: a new direction m′ in the cone", fontsize=13)
    fig.text(0.675, 0.87, textwrap.fill(
        "with probability f(m′) w(m′) / the cone's sum (arrows), f the fODF: the voxel's (points off), or "
        "interpolated at each of the bin's 27 Gauss points (points 3), w the direction's solid angle", 44),
        fontsize=9.5, color=P.INK2, va="top")
    return whole
