"""Once per solve: the launches, the walkers leaving the white matter, and the bundle density."""
import warp as wp

from .globals import DEAD, FORWARD, LAUNCHED, OUTSIDE_VOLUME, REACH, mat10, vec10
from .helpers import fate_d, look_d, sublin_d, subvec_d, tval_d, vox_d

wp.set_module_options({"enable_backward": False})


# ================================================================== launches
@wp.kernel
def launch_k(
        mode:  int,                             # LAUNCHED, FORWARD or REACH
        # the faces between grey and white matter the walkers launch through
        fvox:  wp.array(dtype=wp.int32),        # face f's white-matter voxel (domain index)
        fgv:   wp.array(dtype=wp.vec3i),        # its grey-matter voxel
        fax:   wp.array(dtype=wp.int32),        # its normal's axis
        fsg:   wp.array(dtype=wp.int32),        # and sign (into the white matter)
        fb0:   wp.array(dtype=wp.vec3i),        # its first white-matter bin
        fu:    wp.array(dtype=wp.vec3i),        # the face's two in-plane axes, in bins
        fv:    wp.array(dtype=wp.vec3i),
        gpts:  wp.array(dtype=wp.vec2),         # the points of a face (bins)
        # the domain and the fODF
        vid:   wp.array3d(dtype=wp.int32),
        alive: wp.array(dtype=wp.uint8),
        eidx:  wp.array2d(dtype=wp.int32),
        efw:   wp.array2d(dtype=wp.float32),
        ib:    int,
        omega: wp.array(dtype=wp.vec3),
        kb:    int,
        bval:  wp.array3d(dtype=wp.float32),    # FORWARD: the walkers launched per grey-matter voxel
        # the landings
        lidx:  wp.array2d(dtype=wp.int32),
        lzi:   wp.array2d(dtype=wp.float32),
        h:     wp.array2d(dtype=vec10),         # REACH: the importance of landing
        # out
        y:     wp.array2d(dtype=vec10),         # FORWARD: the walkers landed
        outv:  wp.array3d(dtype=wp.float64),    # LAUNCHED, REACH: per launch voxel
        ldir:  wp.vec3,                         # != 0: only the directions with omega . ldir > 0
        W:     int):
    # Walkers launched through face f (from the grey-matter voxel fgv into the white-matter
    # voxel fvox) at its point g, in each direction of the fODF there that enters: f w |omega . n|
    # per face, shared evenly by its points.  They start spread evenly over the white-matter bin
    # next to the face (its constant: exact, as a seed anywhere in the voxel), heading that way --
    # not in a sheet at the face, which a bin's quadratic cannot hold without dipping below zero
    # and overshooting (speckles beside every launch).
    #
    # By mode: LAUNCHED, count them (outv, at the launch voxel); FORWARD (bval-weighted), put them
    # in that bin's landing (y, divided by their cone's fODF mass as fwd_shift_k's): the turn and
    # the steps take them on; REACH, add up their importance there (h: its mean over the bin) at
    # the launch voxel (outv).

    f, g = wp.tid()                 # thread (f, g): face f, its point g

    cv = fvox[f]
    if alive[cv] == DEAD:
        return
    gv = fgv[f]
    bv = float(1.0)
    if mode == FORWARD:
        bv = bval[gv[0], gv[1], gv[2]]
        if bv == 0.0:
            return

    # The bin the walkers start in, and its fODF
    pt = gpts[g]
    B0 = fb0[f] + int(wp.floor(pt[0])) * fu[f] + int(wp.floor(pt[1])) * fv[f]
    ax = fax[f]
    sg = float(fsg[f])
    sb = sublin_d(B0, vox_d(B0, kb), kb) * ib
    share = bv / float(gpts.shape[0])
    gated = wp.length_sq(ldir) > 0.0

    # Each direction that enters the white matter
    acc = float(0.0)
    for m in range(omega.shape[0]):
        cosv = omega[m][ax] * sg
        if cosv <= 0.0:
            continue
        if gated and wp.dot(omega[m], ldir) <= 0.0:
            continue
        e = eidx[m, cv]
        if e < 0:
            continue
        Wt = cosv * efw[e, sb] * share
        if mode == LAUNCHED:
            acc += Wt
            continue
        l = lidx[cv, m]                   # the launch bin's landing heading m
        if l < 0:
            continue
        sl = sublin_d(B0, vox_d(B0, kb), kb)
        if mode == FORWARD:
            wp.atomic_add(y, l % W, sl, vec10(Wt * lzi[l, sl * ib], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        else:
            acc += Wt * h[l % W, sl][0]

    if (mode == LAUNCHED or mode == REACH) and acc != 0.0:
        wp.atomic_add(outv, gv[0], gv[1], gv[2], wp.float64(acc))


# ================================================================== the walkers leaving the white matter
@wp.kernel
def exit_tally_k(
        C:     wp.array2d(dtype=vec10),         # the walkers, summed over the steps
        edir:  wp.array(dtype=wp.int32),
        evox:  wp.array(dtype=wp.int32),
        vijk:  wp.array(dtype=wp.vec3i),
        vid:   wp.array3d(dtype=wp.int32),
        alive: wp.array(dtype=wp.uint8),
        gptr:  wp.array(dtype=wp.int32),
        amass: wp.array(dtype=vec10),
        cptr:  wp.array(dtype=wp.int32),
        cell:  wp.array(dtype=wp.vec3i),
        kb:    int,
        out:   wp.array3d(dtype=wp.float64)):   # out: per voxel of the volume
    # the walkers of C leaving the white matter, into each voxel they leave into (none outside
    # the volume)
    p, s = wp.tid()
    cv = evox[p]
    if alive[cv] == DEAD:
        return
    cvec = C[p, s]
    if wp.length_sq(cvec) == 0.0:
        return
    m = edir[p]
    src = vijk[cv] * kb + subvec_d(s, kb)
    for r in range(gptr[m], gptr[m + 1]):
        fr = fate_d(src, r, cptr, cell, kb, vid, alive)
        if fr[0] < cptr[r + 1] and fr[1] != OUTSIDE_VOLUME:
            v = vox_d(src + cell[fr[0]], kb)
            wp.atomic_add(out, v[0], v[1], v[2], wp.float64(wp.dot(amass[r], cvec)))


# ================================================================== the bundle density
@wp.kernel
def density_k(
        edir:  wp.array(dtype=wp.int32),
        evox:  wp.array(dtype=wp.int32),
        vijk:  wp.array(dtype=wp.vec3i),
        vid:   wp.array3d(dtype=wp.int32),
        alive: wp.array(dtype=wp.uint8),
        tgrid: wp.array3d(dtype=wp.float32),
        # the step's geometry, with each cell's path weights
        gptr:  wp.array(dtype=wp.int32),
        land:  wp.array(dtype=wp.vec3i),
        cptr:  wp.array(dtype=wp.int32),
        cell:  wp.array(dtype=wp.vec3i),
        Wc:    wp.array(dtype=mat10),           # cell i: path length x the importance at landing
        Bc:    wp.array(dtype=vec10),           # cell i: path length
        kb:    int,
        lidx:  wp.array2d(dtype=wp.int32),
        # the forward's walkers (summed over the steps) and the importance of landing
        C:     wp.array2d(dtype=vec10),
        h:     wp.array2d(dtype=vec10),
        sign:  float,
        # out
        rho:   wp.array2d(dtype=wp.float32),    # rho[m, voxel] += ...
        W:     int):
    # rho(m, voxel) += sign x the path length there of C's walkers (heading m) times their
    # importance after the step: at landing (h) or where they leave (tgrid).  Scattered: the
    # pieces of many bins cross one voxel (atomics).
    #
    # The same in NumPy:
    #     for each state p, bin src, piece r of its direction m:
    #         lands:  for each cell i of r:              rho[m, voxel(i)] += sign * C[p, src] . (Wc[i] @ h[landing])
    #         leaves: for each cell i before the exit:   rho[m, voxel(i)] += sign * tgrid[exit] * Bc[i] . C[p, src]
    p, s = wp.tid()
    cv = evox[p]
    if alive[cv] == DEAD:
        return
    cvec = C[p, s]
    if wp.length_sq(cvec) == 0.0:               # most bins: no walkers ever there
        return
    m = edir[p]
    src = vijk[cv] * kb + subvec_d(s, kb)
    for r in range(gptr[m], gptr[m + 1]):
        fr = fate_d(src, r, cptr, cell, kb, vid, alive)

        # The piece lands: its cells, weighted by the importance at landing
        if fr[0] == cptr[r + 1]:
            l = lidx[fr[1], m]
            if l < 0:
                continue
            lb = src + land[r]
            hv = h[l % W, sublin_d(lb, vox_d(lb, kb), kb)]
            if wp.length_sq(hv) != 0.0:
                for i in range(cptr[r], cptr[r + 1]):
                    c = look_d(vid, vox_d(src + cell[i], kb))
                    wp.atomic_add(rho, m, c, sign * wp.dot(cvec, Wc[i] @ hv))

        # It leaves the white matter: its cells up to there, worth tgrid where it leaves
        else:
            tv = tval_d(tgrid, vox_d(src + cell[fr[0]], kb))
            if tv != 0.0:
                for i in range(cptr[r], fr[0]):
                    c = look_d(vid, vox_d(src + cell[i], kb))
                    wp.atomic_add(rho, m, c, sign * tv * wp.dot(Bc[i], cvec))
