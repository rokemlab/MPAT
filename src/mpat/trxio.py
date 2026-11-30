"""TRK and TRX files, fast, and TRX that keeps to the spec: offsets as unsigned integers.

trx-python (0.6) writes a tractogram converted from DIPY or nibabel (TrxFile.from_sft) with
nibabel's int64 offsets ("offsets.int64"), which the TRX specification does not allow (offsets
are uint32 or uint64) and strict readers (trx-rs, TRXViz) refuse.  save_trx casts them first.

Lines laid end to end (points, counts), a chunk at a time, without an array per line:
save_trk_flat writes a TRK as nibabel does and save_trx_flat a TRX as save_trx does (byte for
byte, both).
"""
import json

import numpy as np
from numba import njit


def save_trx(sft, path):
    """``sft`` (a DIPY StatefulTractogram) as a TRX file at ``path``, its offsets uint64."""
    import trx.trx_file_memmap as tmm

    t = tmm.TrxFile.from_sft(sft)
    try:
        t.streamlines._offsets = np.asarray(t.streamlines._offsets).astype(np.uint64)
        for v in t.data_per_vertex.values():          # their offsets are the streamlines'
            v._offsets = t.streamlines._offsets
        tmm.save(t, str(path))
    finally:
        t.close()
    return str(path)


def trk_header(affine, shape, zooms, weights=True):
    """The 1000-byte TRK header nibabel writes for lines on this grid (one float "weight" per line
    when ``weights``), as a structured array; its nb_streamlines is set by the writer."""
    import io

    import nibabel as nib
    from nibabel.streamlines import Tractogram
    from nibabel.streamlines.trk import TrkFile, header_2_dtype

    dps = {"weight": np.zeros((1, 1), np.float32)} if weights else {}
    probe = Tractogram([np.zeros((2, 3), np.float32)], data_per_streamline=dps, affine_to_rasmm=np.eye(4))
    buf = io.BytesIO()
    TrkFile(probe, header={"dimensions": np.asarray(shape, np.int16), "voxel_sizes": np.asarray(zooms, np.float32),
                           "voxel_to_rasmm": np.asarray(affine, np.float64),
                           "voxel_order": "".join(nib.aff2axcodes(affine))}).save(buf)
    return np.frombuffer(buf.getvalue()[: header_2_dtype.itemsize], header_2_dtype).copy().reshape(())


@njit(cache=True)
def _trk_fill(tv, cnt, start, poff, w, npr, base, rec, reci):
    """The records of lines laid end to end: each its count (``reci``, the int32 view of ``rec``),
    its points (``tv`` float32) and its weight (when npr)."""
    for q in range(len(cnt)):
        s, o, c = start[q], poff[q], cnt[q]
        reci[s] = c
        for m in range(c):
            rec[s + 1 + 3 * m] = tv[o + m, 0]
            rec[s + 2 + 3 * m] = tv[o + m, 1]
            rec[s + 3 + 3 * m] = tv[o + m, 2]
        if npr:
            rec[s + 1 + 3 * c] = w[base + q]


def save_trk_flat(path, chunks, affine, shape, zooms, weights=None):
    """Lines as a TRK file, byte for byte as nibabel writes them (with a "weight" per line when
    ``weights`` is given), from ``chunks``: (points (m, 3) RAS mm, each line's count) with the
    lines laid end to end -- written a chunk at a time, without nibabel's loop over the lines."""
    from nibabel.streamlines.trk import Field, get_affine_rasmm_to_trackvis

    head = trk_header(affine, shape, zooms, weights is not None)
    to_tv = get_affine_rasmm_to_trackvis(head)
    npr = 0 if weights is None else 1
    w = np.zeros(1, np.float32) if weights is None else np.ascontiguousarray(weights, np.float32)
    total = 0
    with open(path, "wb") as f:
        f.write(head.tobytes())
        for P, cnt in chunks:
            cnt = np.asarray(cnt, np.int64)
            tv = np.ascontiguousarray((np.asarray(P, np.float64) @ to_tv[:3, :3].T + to_tv[:3, 3]).astype("<f4"))
            size = 1 + 3 * cnt + npr
            rec = np.empty(int(size.sum()), "<f4")
            _trk_fill(tv, cnt, np.cumsum(size) - size, np.cumsum(cnt) - cnt, w, npr, total, rec, rec.view("<i4"))
            rec.tofile(f)
            total += len(cnt)
        head[Field.NB_STREAMLINES] = total
        f.seek(0)
        f.write(head.tobytes())
    return str(path)


def save_trx_flat(path, chunks, affine, shape, weights=None):
    """Lines as a TRX file, as trx-python writes them (save_trx: header.json, positions.3.float32,
    offsets.uint64 -- every line's start and the end -- and dps/weight.float32 when ``weights`` is
    given; stored, not compressed), from ``chunks``: (points (m, 3) RAS mm, each line's count) laid
    end to end, a chunk at a time.  ``chunks`` is read once: the counts are gathered as the points
    go, and the header written last."""
    import zipfile

    cnts = []
    with zipfile.ZipFile(str(path), "w", zipfile.ZIP_STORED, allowZip64=True) as z:
        with z.open("positions.3.float32", "w", force_zip64=True) as f:
            for P, cnt in chunks:
                f.write(memoryview(np.ascontiguousarray(P, "<f4")).cast("B"))
                cnts.append(np.asarray(cnt, np.int64))
        cnt = np.concatenate(cnts) if cnts else np.zeros(0, np.int64)
        off = np.zeros(len(cnt) + 1, "<u8")
        np.cumsum(cnt, out=off[1:])
        z.writestr("offsets.uint64", off.tobytes())
        if weights is not None:
            z.writestr("dps/weight.float32", np.ascontiguousarray(weights, "<f4").tobytes())
        z.writestr("header.json", json.dumps({
            "DIMENSIONS": [int(x) for x in shape], "VOXEL_TO_RASMM": np.asarray(affine, np.float64).tolist(),
            "NB_VERTICES": int(cnt.sum()), "NB_STREAMLINES": int(len(cnt))}))
    return str(path)
