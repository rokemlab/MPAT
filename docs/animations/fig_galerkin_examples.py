"""Points on and off, on two bends: a tight hairpin (fails to curve without points) and a wider
arc whose fODFs are noisy from voxel to voxel (blurs without points)."""
import numpy as np

import galerkin_phantom as G
import phantom as P

DIFF = {0: "points off", 3: "points 3", 5: "points 5", 7: "points 7"}
ROWS = (("Tight hairpin: radius 4 mm (2 voxels), clean fODFs", G.HAIRPIN),
        ("Quarter arc: radius 10 mm, each voxel's fibre tilted by about 15° at random", G.NOISY))


def make(cols=((0, "one fODF per voxel (points off)"), (3, "the fODF at 27 points (points 3)"))):
    """Two columns of densities (points, title) and their difference (second minus first)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    fig = plt.figure(figsize=(13.2, 9.4))
    div = P.div_cmap()
    for r, (title, params) in enumerate(ROWS):
        ph = G.bend(**params)
        sx, sy = G.crop(ph)
        bg = G.background(ph)
        res = [G.bundle(params, p) for p, _ in cols]
        dens = [x["density"].sum(2) for x in res]
        ref = max(float(d.max()) for d in dens)
        y0 = 0.52 - 0.49 * r
        fig.text(0.01, y0 + 0.445, title, fontsize=13)
        for c, (lab, d, x) in enumerate(zip([t for _, t in cols], dens, res)):
            ax = fig.add_axes([0.01 + 0.33 * c, y0, 0.31, 0.39])
            G.show(ax, G.log_rgb(d, bg, ref), sx, sy)
            G.centre_line(ax, ph)
            pct = 100 * float(x["expected"]) / float(x["launched"])
            ax.set_title(f"{lab}\n{pct:.0f} of 100 launched walkers reach the other cap", fontsize=10.5, loc="left")
        diff = (dens[1] - dens[0]) / ref
        lim = max(float(np.abs(diff).max()), 1e-12)
        rgb = bg.copy()
        on = (ph["wm"].any(2)) | (np.abs(diff) > 1e-3 * lim)
        rgb[on] = np.asarray(div(np.clip(0.5 + 0.5 * diff[on] / lim, 0, 1)))[:, :3]
        ax = fig.add_axes([0.67, y0, 0.31, 0.39])
        G.show(ax, rgb, sx, sy)
        G.centre_line(ax, ph)
        ax.set_title(f"{DIFF[cols[1][0]]} minus {DIFF[cols[0][0]]} (red: more with\n"
                     f"{DIFF[cols[1][0]]}, blue: fewer), of the larger peak", fontsize=10.5, loc="left")
    fig.text(0.01, 0.012, "Bundle density: path length of the walkers joining the two caps (grey) per voxel, "
             "summed over the band's 3 layers; log scale, 3 decades below the row's larger peak.  "
             "White: white matter.", fontsize=9.5, color=to_rgb(P.INK2))
    return fig
