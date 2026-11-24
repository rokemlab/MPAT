"""The Yeh tracts of a ``--yeh-atlas`` run in the layout of Yeh's HCP1065 atlas figure: columns by
category (projection, association, commissural and brainstem, cerebellum and cranial nerves), a
row per tract (sub-components merged as the figure does: CS_A / CS_P / CS_S as CS, SLF1-3 as SLF,
TR_* as CT, ...), each row a left and a right sagittal view (the left one seen from the left,
anterior to the left; the right from the right).  Each view: the tract's density, its maximum over
x (all of a side's tract, which may cross the midline, as the fornix's body does; a midline tract's
half on that side), on a T1 sagittal slice, in magma on a log
scale (down to 1e-4 of the tract's own peak; the T1 below that).  Nothing is drawn translucent.
Two figures: <stem>_desc-yehmontage_figure.png (sub-components merged, as Yeh's) and
<stem>_desc-yehmontageall_figure.png (every tract its own row).

    python -m mpat.yeh_montage <mpat-galerkin dir> [--t1 T1.nii.gz]
"""
import argparse
import os.path as op
import re
from glob import glob

import nibabel as nib
import numpy as np

COLUMNS = (
    (("Projection", (
        ("AR", ["AR"]), ("CS", ["CS_A", "CS_P", "CS_S"]), ("CST/CBT", ["CST", "CBT"]),
        ("CT", ["TR_A", "TR_P", "TR_S"]), ("F", ["F"]), ("FPT", ["CPT_F"]), ("OPT", ["CPT_O"]),
        ("OR", ["OR"]), ("PPT", ["CPT_P"]), ("TPT", ["CPT_T"]))),),
    (("Association", (
        ("AF", ["AF"]), ("PAT", ["PAT"]), ("C", ["C_FP", "C_FPH", "C_PH", "C_PHP", "C_PO"]), ("EMC", ["EMC"]),
        ("FAT", ["FAT"]), ("IFOF", ["IFOF"]), ("ILF", ["ILF"]), ("MdLF", ["MdLF"]),
        ("SLF", ["SLF1", "SLF2", "SLF3"]), ("U", ["U"]), ("UF", ["UF"]), ("VOF", ["VOF"]))),),
    (("Commissural", (("AC", ["AC"]), ("CC", ["CC", "CC_Body", "CC_Major", "CC_Minor", "CC_Tapetum"]), ("PC", ["PC"]))),
     ("Brainstem", (("CTT", ["CTT"]), ("DLF", ["DLF"]), ("DRTT", ["DRTT"]), ("LL", ["LL"]), ("ML", ["ML"]),
                    ("MLF", ["MLF"]), ("RST", ["RST"]), ("STT", ["STT"])))),
    (("Cerebellum", (("CB", ["CB"]), ("ICP", ["ICP"]), ("MCP", ["MCP"]), ("SCP", ["SCP"]), ("V", ["V"]))),
     ("Cranial Nerves", (("CN-II", ["CNII"]), ("CN-III", ["CNIII"]), ("CN-V", ["CNV"]), ("CN-VII", ["CNVII"]),
                         ("CN-VIII", ["CNVIII"])))),
)
DECADES = 4.0       # the density shown down to 1e-4 of each tract's peak


def _key(name):
    return re.sub(r"[^A-Za-z0-9]", "", name)


def _load(stem, tract):
    b = f"{stem}_bundle-{_key(tract)}"
    fd, fo = f"{b}_desc-density_map.nii.gz", f"{b}_desc-visitodf_dwimap.nii.gz"
    if not op.exists(fd):
        return None
    d = nib.as_closest_canonical(nib.load(fd))
    o = nib.as_closest_canonical(nib.load(fo)) if op.exists(fo) else None
    return d, o


def _side(tracts, base, side):
    """The tracts of a row's base names on one side: X_L / X_R, or X itself (midline)."""
    out = []
    for b in base:
        if f"{b}_{side}" in tracts:
            out.append((f"{b}_{side}", False))
        elif b in tracts:
            out.append((b, True))
    return out


def _panel(stem, members, half, bg, cmap):
    """(Y, Z, 3) RGB: the members' summed density, its maximum over x (a side's tract: all of it; a
    midline tract: over ``half``, a boolean over x, so its two views are its two halves), on the magma scale (log, DECADES below the tract's peak), over
    ``bg`` (Y, Z, 3) below that."""
    dens = None
    midline = all(m for _, m in members)
    for t, _ in members:
        got = _load(stem, t)
        if got is None:
            continue
        d = np.asarray(got[0].dataobj, np.float32)
        dens = d if dens is None else dens + d
    if dens is None or dens.max() <= 0:
        return bg
    sel = half if midline else np.ones(dens.shape[0], bool)      # a side's tract: all of it (it may cross the midline)
    v = np.where(sel[:, None, None], dens, 0.0).max(0)              # (Y, Z): the MIP
    t = np.log10(np.maximum(v, 1e-30) / dens.max()) / DECADES + 1.0
    on = (v > 0) & (t > 0)
    rgb = bg.copy()
    rgb[on] = np.asarray(cmap(np.clip(t[on], 0, 1)))[:, :3]
    return rgb


def montages(stem, tracts, t1=None, fallback=None):
    """Both figures (merged rows, then every tract its own row); returns their paths."""
    return [montage(stem, tracts, t1=t1, fallback=fallback),
            montage(stem, tracts, t1=t1, fallback=fallback, merge=False)]


def montage(stem, tracts, t1=None, fallback=None, out=None, panel_in=1.25, merge=True):
    """The figure (PNG) for the tracts of a --yeh-atlas run under ``stem``; returns its path.
    ``merge``: sub-components share a row (CS_A / CS_P / CS_S as CS, ...), as Yeh's figure; False:
    every tract its own row."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from nibabel.processing import resample_from_to

    tracts = set(tracts)
    ref = None
    for t in tracts:
        got = _load(stem, t)
        if got is not None:
            ref = got[0]
            break
    if ref is None:
        raise FileNotFoundError(f"no tract densities under {stem}")
    shape = ref.shape[:3]
    if t1 is not None:
        img = t1 if isinstance(t1, nib.spatialimages.SpatialImage) else nib.load(t1)
        if img.ndim > 3:
            img = nib.Nifti1Image(np.asarray(img.dataobj)[..., 0], img.affine)
        bgv = np.asarray(resample_from_to(img, ref, order=1).dataobj, np.float32)
    else:
        sh = nib.as_closest_canonical(nib.load(fallback))
        bgv = np.asarray(sh.dataobj[..., 0], np.float32)
    lo, hi = np.percentile(bgv[bgv > 0], (1, 99)) if (bgv > 0).any() else (0.0, 1.0)
    grey = np.clip((bgv - lo) / max(hi - lo, 1e-6), 0, 1)
    brain = np.argwhere(bgv > 0)
    xs = brain[:, 0] if len(brain) else np.arange(shape[0])
    mid = 0.5 * (xs.min() + xs.max())
    half_w = 0.5 * (xs.max() - xs.min())
    left = np.arange(shape[0]) < mid
    bgs = {}
    for side, x in (("L", mid - 0.45 * half_w), ("R", mid + 0.45 * half_w)):
        g = 0.25 + 0.7 * grey[int(round(x))]                       # (Y, Z): a lateral sagittal slice
        bgs[side] = np.repeat(g[..., None], 3, -1)
    cmap = plt.get_cmap("magma")

    # which rows exist
    cols = []
    used = set()
    for col in COLUMNS:
        blocks = []
        for title, rows in col:
            present = []
            for label, base in (rows if merge else [(b, [b]) for _, bs in rows for b in bs]):
                L, R = _side(tracts, base, "L"), _side(tracts, base, "R")
                if L or R:
                    present.append((label, L, R))
                    used.update(t for t, _ in L + R)
            if present:
                blocks.append((title, present))
        cols.append(blocks)
    other = sorted(tracts - used)
    if other:
        cols[-1].append(("Other", [(t, [(t, True)], [(t, True)]) for t in other]))
    nrow = max(sum(len(r) + 1 for _, r in blocks) for blocks in cols)
    ny, nz = shape[1], shape[2]
    ph = panel_in * nz / ny
    fig = plt.figure(figsize=(len(cols) * (2 * panel_in + 0.55), nrow * (ph + 0.08) + 0.3), facecolor="white")
    W, H = fig.get_size_inches()
    for c, blocks in enumerate(cols):
        x0 = c * (2 * panel_in + 0.55) + 0.45
        y = H - 0.15
        for title, rows in blocks:
            fig.text((x0 + panel_in) / W, (y - 0.1) / H, title, ha="center", va="top", fontsize=13)
            y -= 0.45
            for label, L, R in rows:
                fig.text((x0 - 0.08) / W, (y - ph / 2) / H, label, ha="right", va="center", rotation=90, fontsize=10)
                for j, (side, members) in enumerate((("L", L), ("R", R))):
                    ax = fig.add_axes([(x0 + j * (panel_in + 0.05)) / W, (y - ph) / H, panel_in / W, ph / H])
                    img = _panel(stem, members, left if side == "L" else ~left, bgs[side], cmap) if members \
                        else bgs[side]
                    img = np.transpose(img, (1, 0, 2))[::-1]           # rows: superior at the top; columns: y
                    if side == "L":
                        img = img[:, ::-1]                             # seen from the left: anterior to the left
                    ax.imshow(img, interpolation="nearest")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for s in ax.spines.values():
                        s.set_color("0.75")
                y -= ph + 0.08
    out = out or f"{stem}_desc-yehmontage{'' if merge else 'all'}_figure.png"
    fig.savefig(out, dpi=200, facecolor="white")
    plt.close(fig)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("mpat_dir", help="the run's mpat-galerkin folder")
    p.add_argument("--t1", help="T1 aligned with the DWI, any grid (default: pyAFQ's *_desc-masked_T1w beside the "
                                "run; else the fODF's l = 0 term as the background)")
    a = p.parse_args(argv)
    tsv = sorted(glob(op.join(a.mpat_dir, "*_desc-yehtracts.tsv")))
    if not tsv:
        raise SystemExit(f"no *_desc-yehtracts.tsv in {a.mpat_dir}: not a --yeh-atlas run")
    stem = tsv[0][: -len("_desc-yehtracts.tsv")]
    tracts = [r.split("\t")[0] for r in open(tsv[0]).read().splitlines()[1:] if r]
    from .collage import _find_t1

    fallback = None
    if a.t1 is None:
        a.t1 = _find_t1(a.mpat_dir)          # pyAFQ's masked T1, beside the run
    if a.t1 is None:
        sh = sorted(glob(op.join(op.dirname(a.mpat_dir.rstrip("/")), "*_model-*_param-fod_dwimap.nii.gz")) +
                    glob(op.join(op.dirname(a.mpat_dir.rstrip("/")), "**", "*fod*dwimap.nii.gz"), recursive=True))
        if not sh:
            raise SystemExit("no T1 given and no fODF found beside the run: pass --t1")
        fallback = sh[0]
    for f in montages(stem, tracts, t1=a.t1, fallback=fallback):
        print(f)


if __name__ == "__main__":
    main()
