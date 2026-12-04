"""Once per solve: the launches, the walkers leaving the white matter, and the bundle density."""
import warp as wp

from .globals import DEAD, FORWARD, LAUNCHED, OUTSIDE_VOLUME, REACH, mat10, vec10
from .helpers import arow_d, fate_d, look_d, tval_d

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
        # the domain and the fODF
        alive: wp.array2d(dtype=wp.uint8),
        eidx:  wp.array2d(dtype=wp.int32),
        efw:   wp.array2d(dtype=wp.float32),
        omega: wp.array(dtype=wp.vec3),
        bval:  wp.array4d(dtype=wp.float32),    # FORWARD: bval[channel, voxel], the walkers launched per grey-matter voxel
        # the landings
        lidx:  wp.array2d(dtype=wp.int32),
        lzi:   wp.array(dtype=wp.float32),
        h:     wp.array2d(dtype=vec10),         # REACH: the importance of landing
        # out
        y:     wp.array2d(dtype=vec10),         # FORWARD: the walkers landed
        outv:  wp.array4d(dtype=wp.float64),    # LAUNCHED, REACH: outv[channel, launch voxel]
        ldir:  wp.vec3,                         # != 0: only the directions with omega . ldir > 0
        W:     int):
    # Walkers launched through face f (from the grey-matter voxel fgv into the white-matter
    # voxel fvox), in each direction of the fODF there that enters: f w |omega . n| per face.
    # They start spread evenly over the white-matter voxel next to the face (its constant:
    # exact, as a seed anywhere in the voxel), heading that way -- not in a sheet at the face,
    # which a voxel's quadratic cannot hold without dipping below zero and overshooting
    # (speckles beside every launch).
    #
    # By mode: LAUNCHED, count them (outv, at the launch voxel); FORWARD (bval-weighted), put them
    # in that voxel's landing (y, divided by their cone's fODF mass as fwd_shift_k's): the turn and
    # the steps take them on; REACH, add up their importance there (h: its mean over the voxel) at
    # the launch voxel (outv).

    f, c = wp.tid()                 # thread (f, c): face f, channel c
    ca = arow_d(c, alive)

    cv = fvox[f]
    if alive[ca, cv] == DEAD:
        return
    gv = fgv[f]
    bv = float(1.0)
    if mode == FORWARD:
        bv = bval[c, gv[0], gv[1], gv[2]]
        if bv == 0.0:
            return

    ax = fax[f]
    sg = float(fsg[f])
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
        Wt = cosv * efw[e, 0] * bv
        if mode == LAUNCHED:
            acc += Wt
            continue
        l = lidx[cv, m]                   # the launch voxel's landing heading m
        if l < 0:
            continue
        if mode == FORWARD:
            wp.atomic_add(y, l % W, c, vec10(Wt * lzi[l], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        else:
            acc += Wt * h[l % W, c][0]

    if (mode == LAUNCHED or mode == REACH) and acc != 0.0:
        wp.atomic_add(outv, c, gv[0], gv[1], gv[2], wp.float64(acc))


# ================================================================== the walkers leaving the white matter
@wp.kernel
def exit_tally_k(
        C:     wp.array2d(dtype=vec10),         # the walkers (summed over the steps, or a step's)
        edir:  wp.array(dtype=wp.int32),
        evox:  wp.array(dtype=wp.int32),
        vijk:  wp.array(dtype=wp.vec3i),
        vid:   wp.array3d(dtype=wp.int32),
        alive: wp.array2d(dtype=wp.uint8),
        gptr:  wp.array(dtype=wp.int32),
        amass: wp.array(dtype=vec10),
        cptr:  wp.array(dtype=wp.int32),
        cell:  wp.array(dtype=wp.vec3i),
        out:   wp.array4d(dtype=wp.float64)):   # out[channel, voxel of the volume]
    # the walkers of C leaving the white matter, into each voxel they leave into (none outside
    # the volume)
    p, c = wp.tid()
    ca = arow_d(c, alive)
    cv = evox[p]
    if alive[ca, cv] == DEAD:
        return
    cvec = C[p, c]
    if wp.length_sq(cvec) == 0.0:
        return
    m = edir[p]
    src = vijk[cv]
    for r in range(gptr[m], gptr[m + 1]):
        fr = fate_d(src, r, cptr, cell, vid, alive, ca)
        if fr[0] < cptr[r + 1] and fr[1] != OUTSIDE_VOLUME:
            v = src + cell[fr[0]]
            wp.atomic_add(out, c, v[0], v[1], v[2], wp.float64(wp.dot(amass[r], cvec)))


# ================================================================== the bundle density
@wp.kernel
def density_k(
        edir:    wp.array(dtype=wp.int32),
        evox:    wp.array(dtype=wp.int32),
        vijk:    wp.array(dtype=wp.vec3i),
        vid:     wp.array3d(dtype=wp.int32),
        alive:   wp.array2d(dtype=wp.uint8),
        tgrid:   wp.array4d(dtype=wp.float32),
        # the step's geometry, with each cell's path weights
        gptr:    wp.array(dtype=wp.int32),
        land:    wp.array(dtype=wp.vec3i),
        cptr:    wp.array(dtype=wp.int32),
        cell:    wp.array(dtype=wp.vec3i),
        Wc:      wp.array(dtype=mat10),         # cell i: path length x the importance at landing
        Bc:      wp.array(dtype=vec10),         # cell i: path length
        lidx:    wp.array2d(dtype=wp.int32),
        # the forwards' walkers (summed over the steps) and the backwards' importance of landing
        C:       wp.array2d(dtype=vec10),
        h:       wp.array2d(dtype=vec10),
        # the pairs: pair q is forward channel pf[q] with backward channel pb[q]
        pf:      wp.array(dtype=wp.int32),
        pb:      wp.array(dtype=wp.int32),
        slot:    wp.array(dtype=wp.int32),      # pair q's slot of rho
        sign:    wp.array(dtype=wp.float32),
        omega:   wp.array(dtype=wp.vec3),
        # out: per direction (rho), and/or per voxel (dens, and cur: times the heading)
        use_rho: int,
        rho:     wp.array3d(dtype=wp.float32),
        use_vox: int,
        vslot:   wp.array(dtype=wp.int32),
        vsign:   wp.array(dtype=wp.float32),
        dens:    wp.array2d(dtype=wp.float32),
        cur:     wp.array2d(dtype=wp.vec3),
        W:       int):
    # Pair q's walkers are forward channel pf[q] of C, their importance backward channel pb[q] of
    # h (its tgrid and alive row).  rho(slot[q], m, voxel) += sign[q] x the path length there of
    # C's walkers (heading m) times their importance after the step: at landing (h) or where they
    # leave (tgrid) (use_rho); that times vsign[q], summed over the headings, into dens[vslot[q],
    # voxel] and, times the heading, cur[vslot[q], voxel]: the current (use_vox).  Scattered: the
    # pieces of many voxels cross one voxel (atomics).
    #
    # The same in NumPy, per pair:
    #     for each state p (voxel src), piece r of its direction m:
    #         lands:  for each cell i of r:              rho[m, voxel(i)] += sign * C[p] . (Wc[i] @ h[landing])
    #         leaves: for each cell i before the exit:   rho[m, voxel(i)] += sign * tgrid[exit] * Bc[i] . C[p]
    p, q = wp.tid()                 # thread (p, q): state p, pair q
    cf = pf[q]
    cb = pb[q]
    sl = slot[q]
    ca = arow_d(cb, alive)
    cv = evox[p]
    if alive[ca, cv] == DEAD:
        return
    cvec = C[p, cf]
    if wp.length_sq(cvec) == 0.0:               # most voxels: no walkers ever there
        return
    sg = sign[q]
    vs = vsign[q]
    vq = vslot[q]
    m = edir[p]
    om = omega[m]
    src = vijk[cv]
    for r in range(gptr[m], gptr[m + 1]):
        fr = fate_d(src, r, cptr, cell, vid, alive, ca)

        # The piece lands: its cells, weighted by the importance at landing
        if fr[0] == cptr[r + 1]:
            l = lidx[fr[1], m]
            if l < 0:
                continue
            hv = h[l % W, cb]
            if wp.length_sq(hv) != 0.0:
                for i in range(cptr[r], cptr[r + 1]):
                    cc = look_d(vid, src + cell[i])
                    val = sg * wp.dot(cvec, Wc[i] @ hv)
                    if use_rho != 0:
                        wp.atomic_add(rho, sl, m, cc, val)
                    if use_vox != 0:
                        wp.atomic_add(dens, vq, cc, vs * val)
                        wp.atomic_add(cur, vq, cc, (vs * val) * om)

        # It leaves the white matter: its cells up to there, worth tgrid where it leaves
        else:
            tv = tval_d(tgrid, cb, src + cell[fr[0]])
            if tv != 0.0:
                for i in range(cptr[r], fr[0]):
                    cc = look_d(vid, src + cell[i])
                    val = sg * tv * wp.dot(Bc[i], cvec)
                    if use_rho != 0:
                        wp.atomic_add(rho, sl, m, cc, val)
                    if use_vox != 0:
                        wp.atomic_add(dens, vq, cc, vs * val)
                        wp.atomic_add(cur, vq, cc, (vs * val) * om)
