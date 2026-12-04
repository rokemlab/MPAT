"""One step's shift: the walkers move along their direction, voxel to voxel (forward), and its
transpose (backward).  Threads go direction by direction, so neighboring threads take
neighboring voxels and the same pieces; a thread per (landing or state, channel)."""
import warp as wp

from .globals import DEAD, STOPPED, mat10, vec10
from .helpers import arow_d, fate_d, look_d, tval_d

wp.set_module_options({"enable_backward": False})


# ================================================================== one step, forward
@wp.kernel
def fwd_shift_k(
        # the landings, and the order the threads take them in
        lperm: wp.array(dtype=wp.int32),        # thread t's landing
        ldir:  wp.array(dtype=wp.int32),        # landing l's direction m
        lvox:  wp.array(dtype=wp.int32),        # landing l's voxel (domain index)
        lzi:   wp.array(dtype=wp.float32),      # 1 / landing l's cone's fODF mass
        # the walkers before the step: x[p, channel], p a state (voxel, direction)
        x:     wp.array2d(dtype=vec10),
        eidx:  wp.array2d(dtype=wp.int32),      # eidx[m, voxel]: the state, -1 if the fODF is 0 there
        # the domain
        vid:   wp.array3d(dtype=wp.int32),      # the volume's voxels -> domain index (-1: not in it)
        alive: wp.array2d(dtype=wp.uint8),      # DEAD: walkers may not be in that voxel (a row per channel, or one)
        vijk:  wp.array(dtype=wp.vec3i),        # domain index -> voxel
        # the step's geometry, direction by direction (mpat.galerkin.geometry)
        gptr:  wp.array(dtype=wp.int32),        # direction m's pieces: gptr[m] .. gptr[m + 1]
        land:  wp.array(dtype=wp.vec3i),        # piece r's landing voxel, relative to its source
        A:     wp.array(dtype=mat10),           # piece r: source coefficients -> landing coefficients
        cptr:  wp.array(dtype=wp.int32),        # piece r's cells: cptr[r] .. cptr[r + 1]
        cell:  wp.array(dtype=wp.vec3i),        # the voxels it crosses, source first, landing last
        act:   wp.array(dtype=wp.uint8),        # STOPPED: the channel no longer moves
        # out
        y:     wp.array2d(dtype=vec10),         # the walkers landed, before they turn (a ring of W rows)
        W:     int):
    # y(l) = zi(l) * sum over the pieces r of l's direction m: A_r x(voxel - land_r, m),
    # for the pieces whose cells all lie in live voxels.  Gathered, no atomics: each thread
    # writes only its own landing.  Landing l is row l % W of y (the ring: W < Lt when the
    # steps go slab by slab).
    #
    # The same in NumPy, per channel:
    #     for each landing voxel L of direction m:
    #         out = 0
    #         for r in pieces[m]:
    #             src = L - land[r]
    #             if all cells of r from src are in live voxels:
    #                 out += A[r] @ x[state(src, m)]
    #         y[l] = zi[l] * out

    t, c = wp.tid()                 # thread (t, c): landing lperm[t], channel c
    ca = arow_d(c, alive)

    l = lperm[t]
    m = ldir[l]
    cv = lvox[l]

    out = vec10()

    # A stopped channel, or a dead voxel, lands nothing
    if act[c] == STOPPED or alive[ca, cv] == DEAD:
        y[l % W, c] = out
        return

    L = vijk[cv]

    # Sum the pieces of direction m that land in L
    for r in range(gptr[m], gptr[m + 1]):

        # The piece's source voxel, and the walkers there heading m
        src = L - land[r]
        cs = look_d(vid, src)
        if cs < 0:                              # outside the domain: no walkers
            continue
        if alive[ca, cs] == DEAD:
            continue
        p = eidx[m, cs]
        if p < 0:                               # no fODF along m there: no walkers
            continue
        xv = x[p, c]
        if wp.length_sq(xv) == 0.0:             # most voxels early in a solve: skip the cells
            continue

        # Walk the piece's cells (not its source or landing): any in a dead voxel and its
        # walkers left the white matter there instead (bwd_shift_k counts them)
        ok = int(1)
        for i in range(cptr[r] + 1, cptr[r + 1] - 1):
            cc = look_d(vid, src + cell[i])
            if cc < 0:
                ok = 0
                break
            if alive[ca, cc] == DEAD:
                ok = 0
                break

        # The piece's walkers, moved to the landing voxel's coefficients
        if ok == 1:
            out = out + A[r] @ xv               # the step's arithmetic: one 10 x 10 product a piece

    # Divide by the cone's fODF mass: the turn's normalizer, applied here once
    y[l % W, c] = lzi[l] * out


# ================================================================== one step, backward (the transpose)
@wp.kernel
def bwd_shift_k(
        # the states
        edir:  wp.array(dtype=wp.int32),        # state p's direction m
        evox:  wp.array(dtype=wp.int32),        # state p's voxel (domain index)
        vijk:  wp.array(dtype=wp.vec3i),        # domain index -> voxel
        # the domain, and what leaving it is worth
        vid:   wp.array3d(dtype=wp.int32),
        alive: wp.array2d(dtype=wp.uint8),
        tgrid: wp.array4d(dtype=wp.float32),    # tgrid[channel, voxel]: a walker leaving into it, its worth
        # the step's geometry
        gptr:  wp.array(dtype=wp.int32),
        land:  wp.array(dtype=wp.vec3i),
        AT:    wp.array(dtype=mat10),           # piece r's A, transposed
        amass: wp.array(dtype=vec10),           # piece r: source coefficients -> its walkers
        cptr:  wp.array(dtype=wp.int32),
        cell:  wp.array(dtype=wp.vec3i),
        # the importance of landing, after the step
        lidx:  wp.array2d(dtype=wp.int32),      # lidx[voxel, m]: the landing, -1 if none
        h:     wp.array2d(dtype=vec10),         # (a ring of W rows)
        act:   wp.array(dtype=wp.uint8),        # STOPPED: the channel's importance is left as it is
        # out
        gn:    wp.array2d(dtype=vec10),         # the importance before the step, per state
        W:     int):
    # gn(p) = sum over the pieces r of p's direction: A_r^T h(landing), or, where the piece
    # leaves the white matter, tgrid(its first dead voxel) x its walkers.  Gathered, as the
    # forward: each thread follows its own voxel's pieces out (the forward follows them in).
    #
    # The same in NumPy, per channel:
    #     for each state p (voxel src, direction m):
    #         out = 0
    #         for r in pieces[m]:
    #             if r leaves the white matter at voxel d:   out += tgrid[d] * amass[r]
    #             else:                                       out += AT[r] @ h[landing(src + land[r], m)]
    #         gn[p] = out

    p, c = wp.tid()                 # thread (p, c): state p, channel c
    if act[c] == STOPPED:
        return
    ca = arow_d(c, alive)

    m = edir[p]
    cv = evox[p]

    out = vec10()

    if alive[ca, cv] != DEAD:
        src = vijk[cv]

        for r in range(gptr[m], gptr[m + 1]):
            fr = fate_d(src, r, cptr, cell, vid, alive, ca)

            # The piece leaves the white matter: its walkers are worth the channel's tgrid there
            if fr[0] < cptr[r + 1]:
                tv = tval_d(tgrid, c, src + cell[fr[0]])
                if tv != 0.0:
                    out = out + tv * amass[r]

            # It lands: the landing's importance, back to the source's coefficients
            else:
                l = lidx[fr[1], m]
                if l >= 0:
                    out = out + AT[r] @ h[l % W, c]

    gn[p, c] = out
