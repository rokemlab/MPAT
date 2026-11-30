#!/usr/bin/env python3
"""Analyze where pyAFQ white-matter bundles end in BrainParc FreeSurfer labels.

Standalone script using only numpy, scipy, nibabel, trx-python, and mpat.brainparc.LABELS.
Writes bundle_ends.csv and bundle_ends.json next to this script, prints readable tables,
and finishes with a short markdown summary per bundle.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import distance_transform_edt
from trx.trx_file_memmap import load as load_trx

try:
    from mpat.brainparc import LABELS
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from mpat.brainparc import LABELS

DEFAULT_BUNDLES_DIR = Path("/home/john/AFQ_data/ixi_out/bundles")
DEFAULT_LABELS_PATH = Path("/home/john/AFQ_data/ixi_out/mpat_cc/brainparc_dseg.nii.gz")

TARGET_BASE_BUNDLES = [
    "AnteriorThalamic",
    "Arcuate",
    "CingulumCingulate",
    "InferiorFrontooccipital",
    "InferiorLongitudinal",
    "SuperiorLongitudinal",
    "SuperiorLongitudinalI",
    "SuperiorLongitudinalII",
    "SuperiorLongitudinalIII",
    "Uncinate",
]

INSULA_BUNDLES = {"Arcuate", "InferiorFrontooccipital"}

TEMPORAL_PARCELS = {
    "superiortemporal",
    "middletemporal",
    "inferiortemporal",
    "bankssts",
    "transversetemporal",
    "temporalpole",
    "fusiform",
    "entorhinal",
    "parahippocampal",
}

FRONTAL_PARCELS = {
    "superiorfrontal",
    "rostralmiddlefrontal",
    "caudalmiddlefrontal",
    "parsopercularis",
    "parstriangularis",
    "parsorbitalis",
    "lateralorbitofrontal",
    "medialorbitofrontal",
    "frontalpole",
    "precentral",
}

TEMPORAL_AND_FRONTAL = TEMPORAL_PARCELS | FRONTAL_PARCELS

NO_GM_LABEL = "(no grey matter within 4 mm)"
NO_GM_ID = -1
MAX_GM_DIST_MM = 4.0

# Non-grey-matter FreeSurfer labels to exclude:
# 0 (background), white matter (Cerebral-White-Matter, Cerebellum-White-Matter,
# WM-hypointensities), ventricles / CSF / choroid plexus, corpus callosum (251-255).
NON_GM_IDS = {
    0,
    2, 41,          # Cerebral-White-Matter
    7, 46,          # Cerebellum-White-Matter
    77, 78, 79,     # WM-hypointensities
    4, 43,          # Lateral-Ventricle
    5, 44,          # Inf-Lat-Vent
    14, 15,         # 3rd/4th-Ventricle
    24,             # CSF
    31, 63,         # choroid-plexus
    251, 252, 253, 254, 255,  # Corpus callosum
}


def build_label_maps() -> tuple[dict[int, str], set[int]]:
    """Return FreeSurfer ID -> cleaned name (ctx- stripped) and excluded non-GM IDs."""
    id_to_name: dict[int, str] = {}
    non_gm = set(NON_GM_IDS)
    for _, _, fs_id, fs_name in LABELS:
        clean = fs_name[4:] if fs_name.startswith("ctx-") else fs_name
        id_to_name[int(fs_id)] = clean
        lower = fs_name.lower()
        if (
            "white-matter" in lower
            or "wm-hypointensities" in lower
            or "ventricle" in lower
            or "inf-lat-vent" in lower
            or lower == "csf"
            or "choroid-plexus" in lower
            or fs_name.startswith("CC_")
            or 251 <= int(fs_id) <= 255
        ):
            non_gm.add(int(fs_id))
    id_to_name[NO_GM_ID] = NO_GM_LABEL
    return id_to_name, non_gm


def discover_bundles(bundles_dir: Path) -> list[tuple[str, str, str, Path]]:
    """Find matching Left/Right TRX bundle files in canonical order.

    Returns list of (bundle_name, hemisphere, base_name, path).
    """
    pattern = re.compile(r"_desc-(Left|Right)([A-Za-z0-9]+)_tractography\.trx$")
    found: dict[tuple[str, str], Path] = {}
    for p in sorted(bundles_dir.glob("*.trx")):
        if "_desc-core" in p.name:
            continue
        m = pattern.search(p.name)
        if not m:
            continue
        hemi, base = m.group(1), m.group(2)
        if base in TARGET_BASE_BUNDLES:
            found[(hemi, base)] = p

    ordered: list[tuple[str, str, str, Path]] = []
    for base in TARGET_BASE_BUNDLES:
        for hemi in ("Left", "Right"):
            p = found.get((hemi, base))
            if p is not None:
                ordered.append((f"{hemi}{base}", hemi, base, p))
    return ordered


def mm_to_voxel(pts_mm: np.ndarray, inv_affine: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Map RAS mm coordinates to nearest clipped voxel indices."""
    pts = np.asarray(pts_mm, dtype=np.float64)
    ijk = np.rint(pts @ inv_affine[:3, :3].T + inv_affine[:3, 3]).astype(np.int64)
    for d in range(3):
        np.clip(ijk[:, d], 0, shape[d] - 1, out=ijk[:, d])
    return ijk


def sanity_check_alignment(
    bundle_name: str,
    bundle_path: Path,
    label_data: np.ndarray,
    inv_affine: np.ndarray,
    min_wm_share: float = 0.90,
) -> dict:
    """Check share of every 20th point landing in Left-/Right-Cerebral-White-Matter."""
    trx = load_trx(str(bundle_path))
    try:
        pts = np.asarray(trx.streamlines._data[::20], dtype=np.float64)
    finally:
        trx.close()
    ijk = mm_to_voxel(pts, inv_affine, label_data.shape)
    labs = label_data[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    wm_mask = (labs == 2) | (labs == 41)
    wm_share = float(wm_mask.mean()) if len(labs) else 0.0
    result = {
        "bundle": bundle_name,
        "n_sampled_points": int(len(labs)),
        "cerebral_wm_share_pct": round(100.0 * wm_share, 2),
        "passed": wm_share >= min_wm_share,
    }
    return result


def compute_nearest_gm_lookup(
    label_data: np.ndarray,
    zooms: tuple[float, float, float],
    non_gm_ids: set[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute nearest grey-matter label volume and distance (mm) via EDT."""
    non_gm_arr = np.array(sorted(non_gm_ids), dtype=label_data.dtype)
    grey_mask = ~np.isin(label_data, non_gm_arr)
    dist, indices = distance_transform_edt(~grey_mask, sampling=zooms, return_indices=True)
    nearest_label = label_data[indices[0], indices[1], indices[2]].astype(np.int32)
    nearest_label[dist > MAX_GM_DIST_MM] = NO_GM_ID
    return nearest_label, dist


def determine_principal_axis(
    end_a: np.ndarray,
    end_b: np.ndarray,
    hemi: str,
) -> tuple[np.ndarray, str, tuple[str, str], np.ndarray, np.ndarray]:
    """Compute bundle principal axis from sign-aligned end-to-end vectors and sort ends.

    Returns:
        axis_vec: oriented unit principal axis vector (3,)
        axis_world: 'x', 'y', or 'z'
        end_names: (first_end_name, second_end_name)
        end1: (N, 3) first ends (posterior / inferior / medial)
        end2: (N, 3) second ends (anterior / superior / lateral)
    """
    v = end_b - end_a  # (N, 3), float64
    # Second-moment matrix (invariant to individual sign flips of v; equivalent to
    # covariance of sign-flipped end-to-end vectors around the origin).
    scatter = (v.T @ v) / max(len(v), 1)
    _, evecs = np.linalg.eigh(scatter)
    u = evecs[:, -1].copy()

    # Flip vectors to agree in sign with u, verify orientation
    signs = np.where((v @ u) >= 0.0, 1.0, -1.0)
    v_aligned = v * signs[:, None]
    # Recompute uncentered principal axis from aligned vectors (identical up to sign)
    _, evecs2 = np.linalg.eigh((v_aligned.T @ v_aligned) / max(len(v_aligned), 1))
    u = evecs2[:, -1].copy()

    dom = int(np.argmax(np.abs(u)))
    if dom == 0:
        axis_world = "x"
        end_names = ("medial", "lateral")
        hemi_sign = 1.0 if hemi == "Right" else -1.0
        if u[0] * hemi_sign < 0:
            u = -u
        coord_a = np.abs(end_a[:, 0])
        coord_b = np.abs(end_b[:, 0])
    elif dom == 1:
        axis_world = "y"
        end_names = ("posterior", "anterior")
        if u[1] < 0:
            u = -u
        coord_a = end_a @ u
        coord_b = end_b @ u
    else:
        axis_world = "z"
        end_names = ("inferior", "superior")
        if u[2] < 0:
            u = -u
        coord_a = end_a @ u
        coord_b = end_b @ u

    swap = coord_a > coord_b
    end1 = np.where(swap[:, None], end_b, end_a)
    end2 = np.where(swap[:, None], end_a, end_b)
    return u, axis_world, end_names, end1, end2


def base_parcel_name(clean_label: str) -> str:
    """Strip lh-/rh- hemisphere prefix from a cleaned cortical label."""
    if clean_label.startswith(("lh-", "rh-")):
        return clean_label[3:]
    return clean_label


def summarize_end(
    ends_mm: np.ndarray,
    inv_affine: np.ndarray,
    nearest_gm_vol: np.ndarray,
    id_to_name: dict[int, str],
) -> dict:
    """Compute label shares (>= 1%), position stats, and temporal/frontal median y."""
    n = len(ends_mm)
    ijk = mm_to_voxel(ends_mm, inv_affine, nearest_gm_vol.shape)
    lab_ids = nearest_gm_vol[ijk[:, 0], ijk[:, 1], ijk[:, 2]]

    abs_x = np.abs(ends_mm[:, 0])
    y = ends_mm[:, 1]
    z = ends_mm[:, 2]

    def med_iqr(arr: np.ndarray) -> dict[str, float]:
        q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
        return {
            "median": round(float(med), 2),
            "iqr": round(float(q75 - q25), 2),
            "q25": round(float(q25), 2),
            "q75": round(float(q75), 2),
        }

    uniq, counts = np.unique(lab_ids, return_counts=True)
    order = np.argsort(-counts)

    labels_ge1: list[dict] = []
    tf_median_y: dict[str, dict] = {}
    for lid, cnt in zip(uniq[order], counts[order]):
        lid_int = int(lid)
        pct = 100.0 * float(cnt) / n if n else 0.0
        name = id_to_name.get(lid_int, f"label-{lid_int}")
        base = base_parcel_name(name)
        is_tf = base in TEMPORAL_AND_FRONTAL
        if pct >= 1.0:
            entry = {
                "label": name,
                "fs_id": lid_int,
                "count": int(cnt),
                "percent": round(pct, 2),
            }
            if is_tf:
                med_y = round(float(np.median(y[lab_ids == lid_int])), 2)
                entry["median_y_mm"] = med_y
                tf_median_y[name] = {
                    "lobe": "temporal" if base in TEMPORAL_PARCELS else "frontal",
                    "percent": round(pct, 2),
                    "count": int(cnt),
                    "median_y_mm": med_y,
                }
            labels_ge1.append(entry)

    return {
        "n_streamlines": int(n),
        "position_mm": {
            "abs_x": med_iqr(abs_x),
            "y": med_iqr(y),
            "z": med_iqr(z),
        },
        "labels": labels_ge1,
        "temporal_frontal_median_y": tf_median_y,
    }


def fit_insula_plane(
    label_data: np.ndarray,
    affine: np.ndarray,
    hemi: str,
) -> dict:
    """Fit plane to hemisphere's insula voxels (normal = smallest-variance eigenvector, lateral)."""
    ins_id = 1035 if hemi == "Left" else 2035
    ijk = np.argwhere(label_data == ins_id).astype(np.float64)
    if len(ijk) < 3:
        raise ValueError(f"Insufficient insula voxels for {hemi} hemisphere (id={ins_id})")
    pts_mm = ijk @ affine[:3, :3].T + affine[:3, 3]
    centroid = pts_mm.mean(axis=0)
    cov = np.cov(pts_mm.T)
    _, evecs = np.linalg.eigh(cov)
    normal = evecs[:, 0].copy()  # smallest variance eigenvector
    hemi_sign = 1.0 if hemi == "Right" else -1.0
    if normal[0] * hemi_sign < 0:
        normal = -normal
    return {
        "hemisphere": hemi,
        "fs_id": ins_id,
        "n_voxels": int(len(ijk)),
        "centroid_mm": centroid,
        "normal_lateral": normal,
        "y_min_mm": float(pts_mm[:, 1].min()),
        "y_max_mm": float(pts_mm[:, 1].max()),
    }


def analyze_insula_relation(
    pts_raw: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    insula: dict,
) -> dict:
    """Classify each streamline (points within insula y range) relative to insula plane and centroid z."""
    n_streamlines = len(lengths)
    valid = lengths > 0
    if not np.all(valid):
        offsets = offsets[valid]
        lengths = lengths[valid]
        n_streamlines = len(lengths)

    pts = np.asarray(pts_raw, dtype=np.float64)
    y = pts[:, 1]
    z = pts[:, 2]
    in_y = (y >= insula["y_min_mm"]) & (y <= insula["y_max_mm"])

    signed = (pts - insula["centroid_mm"]) @ insula["normal_lateral"]
    lat_mask = (in_y & (signed > 0.0)).astype(np.int32)
    med_mask = (in_y & (signed < 0.0)).astype(np.int32)
    abv_mask = (in_y & (z > insula["centroid_mm"][2])).astype(np.int32)
    blw_mask = (in_y & (z < insula["centroid_mm"][2])).astype(np.int32)
    iny_int = in_y.astype(np.int32)

    # offsets may not be contiguous if streamlines were sliced; handle both contiguous and general safely
    if (
        len(offsets) > 0
        and offsets[0] == 0
        and offsets[-1] + lengths[-1] == len(pts)
        and np.all(offsets[:-1] + lengths[:-1] == offsets[1:])
    ):
        n_iny = np.add.reduceat(iny_int, offsets)
        n_lat = np.add.reduceat(lat_mask, offsets)
        n_med = np.add.reduceat(med_mask, offsets)
        n_abv = np.add.reduceat(abv_mask, offsets)
        n_blw = np.add.reduceat(blw_mask, offsets)
    else:
        n_iny = np.empty(n_streamlines, dtype=np.int32)
        n_lat = np.empty(n_streamlines, dtype=np.int32)
        n_med = np.empty(n_streamlines, dtype=np.int32)
        n_abv = np.empty(n_streamlines, dtype=np.int32)
        n_blw = np.empty(n_streamlines, dtype=np.int32)
        for i, (o, l) in enumerate(zip(offsets, lengths)):
            sl = slice(o, o + l)
            n_iny[i] = iny_int[sl].sum()
            n_lat[i] = lat_mask[sl].sum()
            n_med[i] = med_mask[sl].sum()
            n_abv[i] = abv_mask[sl].sum()
            n_blw[i] = blw_mask[sl].sum()

    has_pts = n_iny > 0
    mostly_medial = has_pts & (n_med > n_lat)
    mostly_lateral = has_pts & (n_lat > n_med)
    ml_tie = has_pts & (n_med == n_lat)

    mostly_above = has_pts & (n_abv > n_blw)
    mostly_below = has_pts & (n_blw > n_abv)
    ab_tie = has_pts & (n_abv == n_blw)

    denom = max(n_streamlines, 1)
    return {
        "n_streamlines": int(n_streamlines),
        "n_in_insula_y_range": int(has_pts.sum()),
        "pct_in_insula_y_range": round(100.0 * float(has_pts.sum()) / denom, 2),
        "insula_y_range_mm": [round(insula["y_min_mm"], 2), round(insula["y_max_mm"], 2)],
        "insula_centroid_mm": [round(float(c), 2) for c in insula["centroid_mm"]],
        "insula_normal_lateral": [round(float(c), 4) for c in insula["normal_lateral"]],
        "mostly_medial_pct": round(100.0 * float(mostly_medial.sum()) / denom, 2),
        "mostly_lateral_pct": round(100.0 * float(mostly_lateral.sum()) / denom, 2),
        "medial_lateral_tie_pct": round(100.0 * float(ml_tie.sum()) / denom, 2),
        "mostly_above_pct": round(100.0 * float(mostly_above.sum()) / denom, 2),
        "mostly_below_pct": round(100.0 * float(mostly_below.sum()) / denom, 2),
        "above_below_tie_pct": round(100.0 * float(ab_tie.sum()) / denom, 2),
    }


def print_results(results: dict) -> None:
    """Print readable tables and a short markdown summary per bundle."""
    sc = results["sanity_check"]
    print("=" * 88)
    print("ALIGNMENT SANITY CHECK")
    print("=" * 88)
    print(
        f"Bundle: {sc['bundle']} | Sampled points (every 20th): {sc['n_sampled_points']:,} | "
        f"In Left-/Right-Cerebral-White-Matter: {sc['cerebral_wm_share_pct']:.2f}% "
        f"({'PASS' if sc['passed'] else 'FAIL'})"
    )
    print()

    print("=" * 88)
    print("PER-BUNDLE ENDPOINT ANALYSIS (BrainParc labels, <= 4 mm to nearest GM, >= 1%)")
    print("=" * 88)
    for bname, bdata in results["bundles"].items():
        u = bdata["principal_vector"]
        end_pair = "/".join(bdata["end_names"])
        print(
            f"\n### {bname} (n = {bdata['n_streamlines']:,}) | "
            f"Axis: {bdata['axis_world']} ({end_pair}), "
            f"u = [{u[0]:+.3f}, {u[1]:+.3f}, {u[2]:+.3f}]"
        )
        print("-" * 88)
        for ename in bdata["end_names"]:
            edata = bdata["ends"][ename]
            pos = edata["position_mm"]
            print(
                f"  End: {ename.upper():<10s} | "
                f"|x| = {pos['abs_x']['median']:5.1f} (IQR {pos['abs_x']['iqr']:4.1f}) mm | "
                f"y = {pos['y']['median']:+6.1f} (IQR {pos['y']['iqr']:4.1f}) mm | "
                f"z = {pos['z']['median']:+6.1f} (IQR {pos['z']['iqr']:4.1f}) mm"
            )
            print(f"    {'Label':<34s} {'Share (%)':>10s} {'Count':>8s} {'Med y (T/F, mm)':>17s}")
            for row in edata["labels"]:
                med_y_str = f"{row['median_y_mm']:+7.1f}" if "median_y_mm" in row else ""
                print(
                    f"    {row['label']:<34s} {row['percent']:9.2f}% {row['count']:8d} {med_y_str:>17s}"
                )

    print("\n" + "=" * 88)
    print("INSULA RELATIONSHIP (Arcuate & Inferior Fronto-occipital)")
    print("=" * 88)
    print(
        f"{'Bundle':<30s} {'In y-rng':>9s} {'Medial':>9s} {'Lateral':>9s} "
        f"{'Above z':>9s} {'Below z':>9s}"
    )
    print("-" * 88)
    for bname, idata in results["insula_relations"].items():
        print(
            f"{bname:<30s} {idata['pct_in_insula_y_range']:8.2f}% "
            f"{idata['mostly_medial_pct']:8.2f}% {idata['mostly_lateral_pct']:8.2f}% "
            f"{idata['mostly_above_pct']:8.2f}% {idata['mostly_below_pct']:8.2f}%"
        )
    print("\nInsula plane parameters:")
    for hemi, ip in results["insula_planes"].items():
        c = ip["centroid_mm"]
        n = ip["normal_lateral"]
        yr = ip["y_range_mm"]
        print(
            f"  {hemi:<5s} (id={ip['fs_id']}, n={ip['n_voxels']:,} vox): "
            f"centroid=({c[0]:+.1f}, {c[1]:+.1f}, {c[2]:+.1f}) mm, "
            f"lateral normal=({n[0]:+.3f}, {n[1]:+.3f}, {n[2]:+.3f}), "
            f"y in [{yr[0]:+.1f}, {yr[1]:+.1f}] mm"
        )

    print("\n" + "=" * 88)
    print("MARKDOWN SUMMARY PER BUNDLE")
    print("=" * 88)
    for bname, bdata in results["bundles"].items():
        e1_name, e2_name = bdata["end_names"]
        parts = []
        for ename in (e1_name, e2_name):
            edata = bdata["ends"][ename]
            top = ", ".join(
                f"`{r['label']}` ({r['percent']:.1f}%)" for r in edata["labels"][:4]
            )
            pos = edata["position_mm"]
            pos_str = (
                f"|x|={pos['abs_x']['median']:.1f}, "
                f"y={pos['y']['median']:+.1f}, "
                f"z={pos['z']['median']:+.1f} mm"
            )
            parts.append(f"**{ename}**: {top} [{pos_str}]")
        extra = ""
        if bname in results["insula_relations"]:
            ir = results["insula_relations"][bname]
            extra = (
                f" | *insula*: {ir['mostly_medial_pct']:.1f}% medial / "
                f"{ir['mostly_lateral_pct']:.1f}% lateral, "
                f"{ir['mostly_above_pct']:.1f}% above / {ir['mostly_below_pct']:.1f}% below"
            )
        print(f"- **{bname}** (n={bdata['n_streamlines']:,}, axis `{bdata['axis_world']}`): {parts[0]}; {parts[1]}{extra}")


def write_outputs(results: dict, out_dir: Path) -> tuple[Path, Path]:
    """Write bundle_ends.csv and bundle_ends.json next to the script."""
    csv_path = out_dir / "bundle_ends.csv"
    json_path = out_dir / "bundle_ends.json"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["bundle", "end", "label", "percent"])
        for bname, bdata in results["bundles"].items():
            for ename in bdata["end_names"]:
                for row in bdata["ends"][ename]["labels"]:
                    writer.writerow([bname, ename, row["label"], f"{row['percent']:.2f}"])

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return csv_path, json_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles-dir", type=Path, default=DEFAULT_BUNDLES_DIR)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)

    bundles = discover_bundles(args.bundles_dir)
    if not bundles:
        print(f"ERROR: No target bundles found in {args.bundles_dir}", file=sys.stderr)
        return 1

    label_img = nib.load(str(args.labels))
    label_data = np.asarray(label_img.dataobj, dtype=np.int32)
    affine = np.asarray(label_img.affine, dtype=np.float64)
    inv_affine = np.linalg.inv(affine)
    zooms = tuple(float(z) for z in label_img.header.get_zooms()[:3])
    id_to_name, non_gm_ids = build_label_maps()

    # 1. Sanity check alignment on a large cerebral bundle first (prefer LeftArcuate if present)
    check_bundle = next((b for b in bundles if b[0] == "LeftArcuate"), bundles[0])
    sc = sanity_check_alignment(check_bundle[0], check_bundle[3], label_data, inv_affine)
    if not sc["passed"]:
        print(
            f"SANITY CHECK FAILED: Only {sc['cerebral_wm_share_pct']:.2f}% of sampled points in "
            f"{sc['bundle']} landed in Left-/Right-Cerebral-White-Matter (expected ~95%+). "
            "Spaces do not appear to line up; stopping.",
            file=sys.stderr,
        )
        return 2

    # 2. Precompute nearest grey matter lookup within 4 mm
    nearest_gm_vol, _ = compute_nearest_gm_lookup(label_data, zooms, non_gm_ids)

    # 3. Precompute insula planes for Left and Right hemispheres
    insula_planes_raw = {
        hemi: fit_insula_plane(label_data, affine, hemi) for hemi in ("Left", "Right")
    }
    insula_planes_json = {
        hemi: {
            "fs_id": p["fs_id"],
            "n_voxels": p["n_voxels"],
            "centroid_mm": [round(float(c), 2) for c in p["centroid_mm"]],
            "normal_lateral": [round(float(c), 4) for c in p["normal_lateral"]],
            "y_range_mm": [round(p["y_min_mm"], 2), round(p["y_max_mm"], 2)],
        }
        for hemi, p in insula_planes_raw.items()
    }

    # 4. Analyze each bundle
    bundles_out: dict[str, dict] = {}
    insula_out: dict[str, dict] = {}
    for bname, hemi, base, path in bundles:
        trx = load_trx(str(path))
        try:
            pts_raw = trx.streamlines._data
            offsets = np.asarray(trx.streamlines._offsets, dtype=np.int64)
            lengths = np.asarray(trx.streamlines._lengths, dtype=np.int64)
            valid = lengths > 0
            offsets_v = offsets[valid]
            lengths_v = lengths[valid]

            end_a = np.asarray(pts_raw[offsets_v], dtype=np.float64)
            end_b = np.asarray(pts_raw[offsets_v + lengths_v - 1], dtype=np.float64)

            u, axis_world, end_names, end1, end2 = determine_principal_axis(end_a, end_b, hemi)
            e1_summary = summarize_end(end1, inv_affine, nearest_gm_vol, id_to_name)
            e2_summary = summarize_end(end2, inv_affine, nearest_gm_vol, id_to_name)

            bundles_out[bname] = {
                "file": path.name,
                "hemisphere": hemi,
                "base_bundle": base,
                "n_streamlines": int(len(lengths_v)),
                "axis_world": axis_world,
                "end_names": list(end_names),
                "principal_vector": [round(float(c), 4) for c in u],
                "ends": {
                    end_names[0]: e1_summary,
                    end_names[1]: e2_summary,
                },
            }

            if base in INSULA_BUNDLES:
                insula_out[bname] = analyze_insula_relation(
                    pts_raw, offsets_v, lengths_v, insula_planes_raw[hemi]
                )
        finally:
            trx.close()

    results = {
        "bundles_dir": str(args.bundles_dir),
        "labels_path": str(args.labels),
        "max_gm_distance_mm": MAX_GM_DIST_MM,
        "sanity_check": sc,
        "insula_planes": insula_planes_json,
        "insula_relations": insula_out,
        "bundles": bundles_out,
    }

    csv_path, json_path = write_outputs(results, args.out_dir)
    print_results(results)
    print(f"\nWrote:\n  - {csv_path}\n  - {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
