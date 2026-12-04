"""The walkers launched from one cap of each bend, step by step, points off and on, drawn as the
shapes a solve pushes: per column of voxels, the density its voxels' 10 quadratics give, seen from
above (summed over the directions and the column's voxels), opaque where it is densest and
see-through where it thins, coloured by how many walkers the column holds.  In the hairpin they
spill out of the turn without points; in the noisy arc they scatter at every voxel."""
import numpy as np

import galerkin_phantom as G
import phantom as P

ROWS = (("Tight hairpin: radius 4 mm (2 voxels), clean fODFs", G.HAIRPIN),
        ("Quarter arc: radius 10 mm, each voxel's fibre tilted by about 15° at random", G.NOISY))
HOLD = 10            # frames the last step is held for
DECADES = 3.0
F = 24               # pixels per voxel side
OPACITY = 0.85       # at a column's densest


def _face_basis():
    """(F * F, 10): the quadratics on a column's x-y face, integrated over z (only the terms constant
    in z survive: the others are Legendre polynomials of degree 1 or 2 in z, integrating to 0)."""
    from mpat.galerkin import EXPONENTS, basis

    u = (np.arange(F) + 0.5) / F
    yy, xx = np.meshgrid(u, u, indexing="ij")                  # rows: y, columns: x (as the image)
    B = basis(np.stack([xx.ravel(), yy.ravel(), np.full(F * F, 0.5)], -1))
    return B * (EXPONENTS[:, 2] == 0)


FACE = _face_basis()


def _image(coef, cols, ref, cmap, box):
    """(columns, 10) quadratics -> an RGBA image of the crop ``box`` (sx, sy), F pixels per voxel:
    each column's density (clipped at zero: a quadratic can dip below where the walkers thin out
    fast) as opacity, relative to its own peak; its colour, its walkers on a log scale (DECADES
    below ref; columns below are not drawn)."""
    sx, sy = box
    img = np.zeros(((sy.stop - sy.start) * F, (sx.stop - sx.start) * F, 4))
    M = coef[:, 0]                                             # the walkers (the quadratics' mean)
    t = np.where(M > 0, np.log10(np.maximum(M, 1e-300) / ref) / DECADES + 1.0, -1.0)
    rho = np.maximum(coef @ FACE.T, 0.0)                       # (columns, F * F)
    peak = rho.max(1)
    rgb = np.asarray(cmap(np.clip(t, 0, 1)))[:, :3]
    for k in np.flatnonzero((t > 0) & (peak > 0)):
        i, j = (cols[k, 0] - sx.start) * F, (cols[k, 1] - sy.start) * F
        img[j:j + F, i:i + F, :3] = rgb[k]
        img[j:j + F, i:i + F, 3] = OPACITY * (rho[k] / peak[k]).reshape(F, F)
    return img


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
        ref = max(float(r["shapes"][0][..., 0].max()) for r in res)    # the launch: the row's scale
        rows.append((title, ph, G.crop(ph), G.background(ph), res, ref))
    n = max(len(r["shapes"]) for row in rows for r in row[4])
    fig = plt.figure(figsize=(11.0, 9.6))
    cmap = P.mass_cmap()
    grid = 0.85 * np.asarray(to_rgb(P.TISSUE_COLORS[1])) + 0.15 * np.asarray(to_rgb(P.INK2))
    shapes, notes = [], []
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
            box = (sx, sy)
            im = ax.imshow(np.zeros((1, 1, 4)), origin="lower", interpolation="nearest", zorder=3,
                           extent=(sx.start - 0.5, sx.stop - 0.5, sy.start - 0.5, sy.stop - 0.5))
            ax.set_xlim(sx.start - 0.5, sx.stop - 0.5)
            ax.set_ylim(sy.start - 0.5, sy.stop - 0.5)
            shapes.append((im, r, ref, cols, box))
            notes.append(ax.text(0.0, 1.01, "", transform=ax.transAxes, fontsize=10.5, va="bottom"))
            ax.text(0.0, 1.07, lab, transform=ax.transAxes, fontsize=11.5, va="bottom",
                    color=LABEL[settings[j][0]], fontweight="bold")
    fig.text(0.01, 0.01, "Walkers launched from the cap at the bend's lower right.  Per column of voxels (the band's "
             "3 layers):\nthe density its quadratics give, seen from above, opaque where densest, coloured by how many "
             "walkers it holds\n(log scale, 3 decades below the launch's peak; none drawn below).  Steps of 0.5 mm.",
             fontsize=9.5, color=P.INK2)

    def update(k):
        for (im, r, ref, cols, box), note in zip(shapes, notes):
            c, f = r["shapes"], r["frames"]
            s = min(k, len(c) - 1)
            im.set_data(_image(c[s][cols[:, 0], cols[:, 1]], cols, ref, cmap, box))
            left = 100.0 * f[s].sum() / max(f[0].sum(), 1e-30) if k < len(f) else 0.0
            note.set_text(f"step {int(r['steps'][s])}: {left:.1f}% of the launched walkers still walking")

    return dict(fig=fig, update=update, frames=n + HOLD, fps=6, poster=min(12, n - 1))
