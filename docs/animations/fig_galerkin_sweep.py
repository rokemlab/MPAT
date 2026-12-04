"""Streamlines joining a bend's two ends as the hairpin tightens and as the fODFs get noisier:
Galerkin's (lines: 3, 4, 5 and 6 points per voxel side) and DIPY-style walkers sampled
one by one, each turning by the fODF interpolated at its own position (markers)."""

import galerkin_phantom as G
import phantom as P

RADII = (2.0, 3.0, 4.0, 6.0)                 # hairpins (half turns), voxels
JITTER = (0.0, 10.0, 15.0, 20.0, 30.0)       # quarter arcs of radius 5 voxels, degrees
LINES = ((3, P.ORANGE, "-", "Galerkin, points 3"), (5, P.BLUE, "-", "Galerkin, points 5"),      # odd: solid
         (4, P.ORANGE, "--", "Galerkin, points 4"), (6, P.BLUE, "--", "Galerkin, points 6"))    # even: dashed


def galerkin(c, points):
    return (G.connect(c, 3) if points == 3 else G.connect_galerkin(c, points))["galerkin"]


def make():
    import matplotlib.pyplot as plt

    sweeps = (("a  Hairpins: radius", [dict(R=r, span=1.0, jitter=0.0) for r in RADII],
               [2 * r for r in RADII], "radius of the turn (mm; voxels are 2 mm)"),
              ("b  Quarter arcs (radius 10 mm): noise", [dict(R=5.0, span=0.5, jitter=j) for j in JITTER],
               list(JITTER), "each voxel's fibre tilted by about (degrees)"))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.14, wspace=0.25)
    for ax, (title, configs, x, xlabel) in zip(axes, sweeps):
        for points, color, ls, lab in LINES:
            ax.plot(x, [float(galerkin(c, points)) for c in configs], ls=ls, color=color, lw=2.0, label=lab)
        res = [G.connect(c, 3) for c in configs]   # walkers turning by the fODF at their own position
        ax.errorbar(x, [float(r["monte_carlo"]) for r in res], yerr=[2 * float(r["se"]) for r in res],
                    fmt="o", ms=7, mfc="white", mec=P.INK, mew=1.8, ecolor=P.INK, capsize=3,
                    label="DIPY-style walkers sampled one by one")
        ax.set_title(title, fontsize=13)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("streamlines joining the two ends, per seed")
        ax.set_ylim(bottom=0)
        ax.set_xticks(x)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", ncol=3, fontsize=9.5, bbox_to_anchor=(0.06, 0.995))
    return fig
