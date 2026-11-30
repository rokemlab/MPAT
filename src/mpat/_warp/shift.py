"""One step's shift: the walkers move along their direction, bin to bin (forward), and its
transpose (backward).  Threads go direction by direction, so neighboring threads take
neighboring voxels and the same pieces."""
import warp as wp

from .globals import DEAD, DEBUG, mat10, vec10
from .helpers import fate_d, look_d, same_d, sublin_d, subvec_d, tval_d, vox_d

wp.set_module_options({"enable_backward": False})


# ================================================================== one step, forward
@wp.kernel
def fwd_shift_k(
        # the landings, and the order the threads take them in
        lperm: wp.array(dtype=wp.int32),        # thread t's landing
        ldir:  wp.array(dtype=wp.int32),        # landing l's direction m
        lvox:  wp.array(dtype=wp.int32),        # landing l's voxel (domain index)
        lzi:   wp.array2d(dtype=wp.float32),    # 1 / landing l's cone's fODF mass: per bin (ib = 1) or voxel
        ib:    int,
        # the walkers before the step: x[p, sub], p a state (voxel, direction)
        x:     wp.array2d(dtype=vec10),
        eidx:  wp.array2d(dtype=wp.int32),      # eidx[m, voxel]: the state, -1 if the fODF is 0 there
        # the domain
        vid:   wp.array3d(dtype=wp.int32),      # the volume's voxels -> domain index (-1: not in it)
        alive: wp.array(dtype=wp.uint8),        # DEAD: walkers may not be in that voxel
        vijk:  wp.array(dtype=wp.vec3i),        # domain index -> voxel
        # the step's geometry, direction by direction (mpat.galerkin.geometry)
        gptr:  wp.array(dtype=wp.int32),        # direction m's pieces: gptr[m] .. gptr[m + 1]
        land:  wp.array(dtype=wp.vec3i),        # piece r's landing bin, relative to its source bin
        A:     wp.array(dtype=mat10),           # piece r: source coefficients -> landing coefficients
        cptr:  wp.array(dtype=wp.int32),        # piece r's cells: cptr[r] .. cptr[r + 1]
        cell:  wp.array(dtype=wp.vec3i),        # the bins it crosses, source first, landing last
        kb:    int,                             # bins per voxel side
        # out
        y:     wp.array2d(dtype=vec10),         # the walkers landed, before they turn (a ring of W rows)
        W:     int):
    # y(l, sub) = zi(l) * sum over the pieces r of l's direction m: A_r x(bin - land_r, m),
    # for the pieces whose cells all lie in live voxels.  Gathered, no atomics: each thread
    # writes only its own landing.  Landing l is row l % W of y (the ring: W < Lt when the
    # steps go slab by slab).
    #
    # The same in NumPy:
    #     for each landing bin L of direction m:
    #         out = 0
    #         for r in pieces[m]:
    #             src = L - land[r]
    #             if all cells of r from src are in live voxels:
    #                 out += A[r] @ x[state(src, m), sub(src)]
    #         y[l, sub(L)] = zi[l] * out

    t, s = wp.tid()                 # thread (t, s): landing lperm[t], bin s of its voxel

    l = lperm[t]
    m = ldir[l]
    cv = lvox[l]

    out = vec10()

    # A dead voxel lands nothing
    if alive[cv] == DEAD:
        y[l % W, s] = out
        return

    L = vijk[cv] * kb + subvec_d(s, kb)         # the landing bin, in global bin coordinates

    # Sum the pieces of direction m that land in L
    for r in range(gptr[m], gptr[m + 1]):

        # The piece's source bin, and the walkers there heading m
        src = L - land[r]
        sv = vox_d(src, kb)
        cs = look_d(vid, sv)
        if cs < 0:                              # outside the domain: no walkers
            continue
        if alive[cs] == DEAD:
            continue
        p = eidx[m, cs]
        if p < 0:                               # no fODF along m there: no walkers
            continue
        xv = x[p, sublin_d(src, sv, kb)]
        if wp.length_sq(xv) == 0.0:             # most bins early in a solve: skip the cells
            continue

        # Walk the piece's cells (not its source or landing): any in a dead voxel and its
        # walkers left the white matter there instead (bwd_shift_k counts them)
        ok = int(1)
        prev = sv
        for i in range(cptr[r] + 1, cptr[r + 1] - 1):
            v = vox_d(src + cell[i], kb)
            if not same_d(v, prev):             # a new voxel: look it up once
                prev = v
                c = look_d(vid, v)
                if c < 0:
                    ok = 0
                    break
                if alive[c] == DEAD:
                    ok = 0
                    break

        # The piece's walkers, moved to the landing bin's coefficients
        if ok == 1:
            out = out + A[r] @ xv               # the step's arithmetic: one 10 x 10 product a piece

    if wp.static(DEBUG):
        if t == 0 and s == 0:
            wp.printf("fwd_shift_k: landing %d (direction %d, voxel %d): walkers %g\n", l, m, cv, out[0])

    # Divide by the cone's fODF mass: the turn's normalizer, applied here once
    y[l % W, s] = lzi[l, s * ib] * out


# ================================================================== one step, backward (the transpose)
@wp.kernel
def bwd_shift_k(
        # the states
        edir:  wp.array(dtype=wp.int32),        # state p's direction m
        evox:  wp.array(dtype=wp.int32),        # state p's voxel (domain index)
        vijk:  wp.array(dtype=wp.vec3i),        # domain index -> voxel
        # the domain, and what leaving it is worth
        vid:   wp.array3d(dtype=wp.int32),
        alive: wp.array(dtype=wp.uint8),
        tgrid: wp.array3d(dtype=wp.float32),    # a walker leaving the white matter into a voxel: its worth
        # the step's geometry
        gptr:  wp.array(dtype=wp.int32),
        land:  wp.array(dtype=wp.vec3i),
        AT:    wp.array(dtype=mat10),           # piece r's A, transposed
        amass: wp.array(dtype=vec10),           # piece r: source coefficients -> its walkers
        cptr:  wp.array(dtype=wp.int32),
        cell:  wp.array(dtype=wp.vec3i),
        kb:    int,
        # the importance of landing, after the step
        lidx:  wp.array2d(dtype=wp.int32),      # lidx[voxel, m]: the landing, -1 if none
        h:     wp.array2d(dtype=vec10),         # (a ring of W rows)
        # out
        gn:    wp.array2d(dtype=vec10),         # the importance before the step, per state
        W:     int):
    # gn(p) = sum over the pieces r of p's direction: A_r^T h(landing bin), or, where the piece
    # leaves the white matter, tgrid(its first dead voxel) x its walkers.  Gathered, as the
    # forward: each thread follows its own bin's pieces out (the forward follows them in).
    #
    # The same in NumPy:
    #     for each state p, bin src:
    #         out = 0
    #         for r in pieces[m]:
    #             if r leaves the white matter at voxel d:   out += tgrid[d] * amass[r]
    #             else:                                       out += AT[r] @ h[landing(src + land[r], m)]
    #         gn[p, sub(src)] = out

    p, s = wp.tid()                 # thread (p, s): state p, bin s of its voxel

    m = edir[p]
    cv = evox[p]

    out = vec10()

    if alive[cv] != DEAD:
        src = vijk[cv] * kb + subvec_d(s, kb)

        for r in range(gptr[m], gptr[m + 1]):
            fr = fate_d(src, r, cptr, cell, kb, vid, alive)

            # The piece leaves the white matter: its walkers are worth tgrid there
            if fr[0] < cptr[r + 1]:
                tv = tval_d(tgrid, vox_d(src + cell[fr[0]], kb))
                if tv != 0.0:
                    out = out + tv * amass[r]

            # It lands: the landing's importance, back to the source's coefficients
            else:
                l = lidx[fr[1], m]
                if l >= 0:
                    lb = src + land[r]
                    out = out + AT[r] @ h[l % W, sublin_d(lb, vox_d(lb, kb), kb)]

    gn[p, s] = out
