"""Many solves at once on one Galerkin model (mpat.channels): the same steps, with a channel axis.

A channel is one solve's walkers (forward) or importance (backward).  Every channel moves by the
same rules -- the same fODF, pieces, cones and turns -- and differs only in where its walkers
start (``bval``), what ending where is worth (``tgrid``), which voxels it may be in (``alive``:
its exclusions; one row shared by all, or a row each) and when it stops (``act``).  A state
array holds every channel: (entry, sub x B + channel) of vec10, the channel fastest, so that the
threads of one (entry, sub) -- the same lookups, pieces and cells -- run side by side.  The
turns at points (fused_channel_kernels) go further: each thread block computes the fODF at a
bin's points once and turns BC channels with it.

``act[c]`` 0: channel c no longer moves -- forward, its landings are zero (its walkers dropped,
as a single solve that stops); backward, its importance is left as it is.
"""
import warp as wp

from .globals import DEAD, FORWARD, LAUNCHED, OUTSIDE_VOLUME, REACH, STOPPED, mat10, vec10
from .helpers import arow_d, corner_d, fate_c_d, look_d, same_d, steer_d, sublin_d, subvec_d, tval_c_d, vox_d
from .points import fused_block, regs_cap

wp.set_module_options({"enable_backward": False})

_TURNS = {}


# ================================================================== one step, forward
@wp.kernel
def fwd_shift_c_k(
        lperm: wp.array(dtype=wp.int32),
        ldir:  wp.array(dtype=wp.int32),
        lvox:  wp.array(dtype=wp.int32),
        lzi:   wp.array2d(dtype=wp.float32),
        ib:    int,
        x:     wp.array2d(dtype=vec10),         # x[p, sub x B + channel]
        eidx:  wp.array2d(dtype=wp.int32),
        vid:   wp.array3d(dtype=wp.int32),
        alive: wp.array2d(dtype=wp.uint8),      # a row per channel, or one shared
        vijk:  wp.array(dtype=wp.vec3i),
        gptr:  wp.array(dtype=wp.int32),
        land:  wp.array(dtype=wp.vec3i),
        A:     wp.array(dtype=mat10),
        cptr:  wp.array(dtype=wp.int32),
        cell:  wp.array(dtype=wp.vec3i),
        kb:    int,
        B:     int,                             # channels
        act:   wp.array(dtype=wp.uint8),        # 0: the channel no longer moves
        # out
        y:     wp.array2d(dtype=vec10),
        W:     int):
    # fwd_shift_k, channel by channel
    t, s2 = wp.tid()                # thread (t, s2): landing lperm[t], bin s, channel c (s2 = s B + c)
    s = s2 // B
    c = s2 - s * B
    ca = arow_d(c, alive)

    l = lperm[t]
    m = ldir[l]
    cv = lvox[l]

    out = vec10()

    # A stopped channel, or a dead voxel, lands nothing
    if act[c] == STOPPED or alive[ca, cv] == DEAD:
        y[l % W, s2] = out
        return

    L = vijk[cv] * kb + subvec_d(s, kb)

    for r in range(gptr[m], gptr[m + 1]):

        # The piece's source bin, and the channel's walkers there heading m
        src = L - land[r]
        sv = vox_d(src, kb)
        cs = look_d(vid, sv)
        if cs < 0:
            continue
        if alive[ca, cs] == DEAD:
            continue
        p = eidx[m, cs]
        if p < 0:
            continue
        xv = x[p, sublin_d(src, sv, kb) * B + c]
        if wp.length_sq(xv) == 0.0:
            continue

        # Its cells: all in live voxels of the channel
        ok = int(1)
        prev = sv
        for i in range(cptr[r] + 1, cptr[r + 1] - 1):
            v = vox_d(src + cell[i], kb)
            if not same_d(v, prev):
                prev = v
                cc = look_d(vid, v)
                if cc < 0:
                    ok = 0
                    break
                if alive[ca, cc] == DEAD:
                    ok = 0
                    break
        if ok == 1:
            out = out + A[r] @ xv

    y[l % W, s2] = lzi[l, s * ib] * out


@wp.kernel
def accum_c_k(xn:   wp.array2d(dtype=vec10),
              C:    wp.array2d(dtype=vec10),   # in/out (add != 0)
              k3:   int,
              B:    int,
              nblk: int,
              red:  wp.array(dtype=wp.float64),  # out: per channel
              add:  int):
    # per channel c: red[c] += sum |walkers| of xn; add: C += xn
    i0, c = wp.tid()                # thread (block i0, channel c)
    acc = wp.float64(0.0)
    ntot = xn.shape[0] * k3
    for i in range(i0, ntot, nblk):
        p = i // k3
        s = i - p * k3
        v = xn[p, s * B + c]
        if add != 0:
            C[p, s * B + c] = C[p, s * B + c] + v
        acc += wp.float64(wp.abs(v[0]))
    wp.atomic_add(red, c, acc)


# ================================================================== one step, backward
@wp.kernel
def bwd_shift_c_k(
        edir:  wp.array(dtype=wp.int32),
        evox:  wp.array(dtype=wp.int32),
        vijk:  wp.array(dtype=wp.vec3i),
        vid:   wp.array3d(dtype=wp.int32),
        alive: wp.array2d(dtype=wp.uint8),
        tgrid: wp.array4d(dtype=wp.float32),    # tgrid[channel, voxel]
        gptr:  wp.array(dtype=wp.int32),
        land:  wp.array(dtype=wp.vec3i),
        AT:    wp.array(dtype=mat10),
        amass: wp.array(dtype=vec10),
        cptr:  wp.array(dtype=wp.int32),
        cell:  wp.array(dtype=wp.vec3i),
        kb:    int,
        lidx:  wp.array2d(dtype=wp.int32),
        h:     wp.array2d(dtype=vec10),
        B:     int,
        act:   wp.array(dtype=wp.uint8),
        # out
        gn:    wp.array2d(dtype=vec10),
        W:     int):
    # bwd_shift_k, channel by channel; a channel no longer active is left as it is
    p, s2 = wp.tid()
    s = s2 // B
    c = s2 - s * B
    if act[c] == STOPPED:
        return
    ca = arow_d(c, alive)

    m = edir[p]
    cv = evox[p]

    out = vec10()

    if alive[ca, cv] != DEAD:
        src = vijk[cv] * kb + subvec_d(s, kb)
        for r in range(gptr[m], gptr[m + 1]):
            fr = fate_c_d(src, r, cptr, cell, kb, vid, alive, ca)

            # The piece leaves the white matter: worth the channel's tgrid there
            if fr[0] < cptr[r + 1]:
                tv = tval_c_d(tgrid, c, vox_d(src + cell[fr[0]], kb))
                if tv != 0.0:
                    out = out + tv * amass[r]

            # It lands
            else:
                l = lidx[fr[1], m]
                if l >= 0:
                    lb = src + land[r]
                    out = out + AT[r] @ h[l % W, sublin_d(lb, vox_d(lb, kb), kb) * B + c]

    gn[p, s2] = out


# ================================================================== tallies, once per solve
@wp.kernel
def exit_tally_c_k(
        C:     wp.array2d(dtype=vec10),
        edir:  wp.array(dtype=wp.int32),
        evox:  wp.array(dtype=wp.int32),
        vijk:  wp.array(dtype=wp.vec3i),
        vid:   wp.array3d(dtype=wp.int32),
        alive: wp.array2d(dtype=wp.uint8),
        gptr:  wp.array(dtype=wp.int32),
        amass: wp.array(dtype=vec10),
        cptr:  wp.array(dtype=wp.int32),
        cell:  wp.array(dtype=wp.vec3i),
        kb:    int,
        B:     int,
        out:   wp.array4d(dtype=wp.float64)):   # out[channel, voxel]
    # exit_tally_k, channel by channel
    p, s2 = wp.tid()
    s = s2 // B
    c = s2 - s * B
    ca = arow_d(c, alive)
    cv = evox[p]
    if alive[ca, cv] == DEAD:
        return
    cvec = C[p, s2]
    if wp.length_sq(cvec) == 0.0:
        return
    m = edir[p]
    src = vijk[cv] * kb + subvec_d(s, kb)
    for r in range(gptr[m], gptr[m + 1]):
        fr = fate_c_d(src, r, cptr, cell, kb, vid, alive, ca)
        if fr[0] < cptr[r + 1] and fr[1] != OUTSIDE_VOLUME:
            v = vox_d(src + cell[fr[0]], kb)
            wp.atomic_add(out, c, v[0], v[1], v[2], wp.float64(wp.dot(amass[r], cvec)))


@wp.kernel
def density_c_k(
        edir:    wp.array(dtype=wp.int32),
        evox:    wp.array(dtype=wp.int32),
        vijk:    wp.array(dtype=wp.vec3i),
        vid:     wp.array3d(dtype=wp.int32),
        alive:   wp.array2d(dtype=wp.uint8),
        tgrid:   wp.array4d(dtype=wp.float32),
        gptr:    wp.array(dtype=wp.int32),
        land:    wp.array(dtype=wp.vec3i),
        cptr:    wp.array(dtype=wp.int32),
        cell:    wp.array(dtype=wp.vec3i),
        Wc:      wp.array(dtype=mat10),
        Bc:      wp.array(dtype=vec10),
        kb:      int,
        lidx:    wp.array2d(dtype=wp.int32),
        # the forwards (BF channels) and the backwards (BB channels)
        C:       wp.array2d(dtype=vec10),
        BF:      int,
        h:       wp.array2d(dtype=vec10),
        BB:      int,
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
    # density_k, pair by pair: pair q's walkers are forward channel pf[q] of C, their importance
    # backward channel pb[q] of h (its tgrid and alive row); sign[q] x the path length there
    # times the importance after the step into rho[slot[q], m, voxel] (use_rho) and, that times
    # vsign[q] and summed over the headings, into dens[vslot[q], voxel] and cur[vslot[q], voxel]
    # (times the heading: the current; use_vox)
    p, s2 = wp.tid()                # thread (p, s2): state p, bin s, pair q (s2 = s NQ + q)
    NQ = pf.shape[0]
    s = s2 // NQ
    q = s2 - s * NQ
    cf = pf[q]
    cb = pb[q]
    sl = slot[q]
    ca = arow_d(cb, alive)
    cv = evox[p]
    if alive[ca, cv] == DEAD:
        return
    cvec = C[p, s * BF + cf]
    if wp.length_sq(cvec) == 0.0:
        return
    sg = sign[q]
    vs = vsign[q]
    vq = vslot[q]
    m = edir[p]
    om = omega[m]
    src = vijk[cv] * kb + subvec_d(s, kb)
    for r in range(gptr[m], gptr[m + 1]):
        fr = fate_c_d(src, r, cptr, cell, kb, vid, alive, ca)

        # The piece lands
        if fr[0] == cptr[r + 1]:
            l = lidx[fr[1], m]
            if l < 0:
                continue
            lb = src + land[r]
            hv = h[l % W, sublin_d(lb, vox_d(lb, kb), kb) * BB + cb]
            if wp.length_sq(hv) != 0.0:
                for i in range(cptr[r], cptr[r + 1]):
                    cc = look_d(vid, vox_d(src + cell[i], kb))
                    val = sg * wp.dot(cvec, Wc[i] @ hv)
                    if use_rho != 0:
                        wp.atomic_add(rho, sl, m, cc, val)
                    if use_vox != 0:
                        wp.atomic_add(dens, vq, cc, vs * val)
                        wp.atomic_add(cur, vq, cc, (vs * val) * om)

        # It leaves the white matter
        else:
            tv = tval_c_d(tgrid, cb, vox_d(src + cell[fr[0]], kb))
            if tv != 0.0:
                for i in range(cptr[r], fr[0]):
                    cc = look_d(vid, vox_d(src + cell[i], kb))
                    val = sg * tv * wp.dot(Bc[i], cvec)
                    if use_rho != 0:
                        wp.atomic_add(rho, sl, m, cc, val)
                    if use_vox != 0:
                        wp.atomic_add(dens, vq, cc, vs * val)
                        wp.atomic_add(cur, vq, cc, (vs * val) * om)


# ================================================================== launches
@wp.kernel
def launch_c_k(
        mode:  int,
        fvox:  wp.array(dtype=wp.int32),
        fgv:   wp.array(dtype=wp.vec3i),
        fax:   wp.array(dtype=wp.int32),
        fsg:   wp.array(dtype=wp.int32),
        fb0:   wp.array(dtype=wp.vec3i),
        fu:    wp.array(dtype=wp.vec3i),
        fv:    wp.array(dtype=wp.vec3i),
        gpts:  wp.array(dtype=wp.vec2),
        alive: wp.array2d(dtype=wp.uint8),
        eidx:  wp.array2d(dtype=wp.int32),
        efw:   wp.array2d(dtype=wp.float32),
        ib:    int,
        omega: wp.array(dtype=wp.vec3),
        kb:    int,
        bval:  wp.array4d(dtype=wp.float32),    # bval[channel, voxel]
        lidx:  wp.array2d(dtype=wp.int32),
        lzi:   wp.array2d(dtype=wp.float32),
        h:     wp.array2d(dtype=vec10),
        B:     int,
        # out
        y:     wp.array2d(dtype=vec10),
        outv:  wp.array4d(dtype=wp.float64),    # outv[channel, voxel]
        ldir:  wp.vec3,
        W:     int):
    # launch_k, channel by channel: LAUNCHED, count them into outv[channel]; FORWARD
    # (bval[channel]-weighted), into the channel's landings (y); REACH, their importance (h, the
    # channel's) into outv[channel]
    f, g, c = wp.tid()              # thread (f, g, c): face f, its point g, channel c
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
    pt = gpts[g]
    B0 = fb0[f] + int(wp.floor(pt[0])) * fu[f] + int(wp.floor(pt[1])) * fv[f]
    ax = fax[f]
    sg = float(fsg[f])
    sl = sublin_d(B0, vox_d(B0, kb), kb)
    sb = sl * ib
    share = bv / float(gpts.shape[0])
    gated = wp.length_sq(ldir) > 0.0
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
        l = lidx[cv, m]
        if l < 0:
            continue
        if mode == FORWARD:
            yl = vec10(Wt * lzi[l, sl * ib], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            wp.atomic_add(y, l % W, sl * B + c, yl)
        else:
            acc += Wt * h[l % W, sl * B + c][0]
    if (mode == LAUNCHED or mode == REACH) and acc != 0.0:
        wp.atomic_add(outv, c, gv[0], gv[1], gv[2], wp.float64(acc))


# ================================================================== the turns in shared memory
def turn_kernels_c(M):
    """turn_kernels with a channel axis: a thread block per (voxel, sub x B + channel)."""
    if M in _TURNS:
        return _TURNS[M]

    @wp.kernel(module="unique")
    def fwd_turn_tiled_c_k(
            lidx:  wp.array2d(dtype=wp.int32),
            yf:    wp.array2d(dtype=wp.float32),
            vptr:  wp.array(dtype=wp.int32),
            sperm: wp.array(dtype=wp.int32),
            edir:  wp.array(dtype=wp.int32),
            efw:   wp.array2d(dtype=wp.float32),
            ib:    int,
            conep: wp.array(dtype=wp.int32),
            conei: wp.array(dtype=wp.int32),
            B:     int,
            # out
            xn:    wp.array2d(dtype=vec10)):
        v, s2, lane = wp.tid()
        s = s2 // B

        # Gather the bin's landings, this channel's, into shared memory
        ind = wp.tile_load(lidx[v], shape=M)
        Y = wp.tile_load_indexed(yf, ind, shape=(M, 10), offset=(0, s2 * 10), axis=0, storage="shared")

        # Each thread: its states' cone sums
        for t in range(vptr[v] + lane, vptr[v + 1], wp.block_dim()):
            p = sperm[t]
            mp = edir[p]
            acc = vec10()
            for q in range(conep[mp], conep[mp + 1]):
                i = conei[q]
                acc = acc + vec10(Y[i, 0], Y[i, 1], Y[i, 2], Y[i, 3], Y[i, 4], Y[i, 5], Y[i, 6], Y[i, 7], Y[i, 8],
                                  Y[i, 9])
            xn[p, s2] = efw[p, s * ib] * acc

    @wp.kernel(module="unique")
    def bwd_turn_tiled_c_k(
            eidxT: wp.array2d(dtype=wp.int32),
            gf:    wp.array2d(dtype=wp.float32),
            efw:   wp.array2d(dtype=wp.float32),
            ib:    int,
            alive: wp.array2d(dtype=wp.uint8),
            lptr:  wp.array(dtype=wp.int32),
            ldir:  wp.array(dtype=wp.int32),
            lzi:   wp.array2d(dtype=wp.float32),
            conep: wp.array(dtype=wp.int32),
            conei: wp.array(dtype=wp.int32),
            B:     int,
            # out
            h:     wp.array2d(dtype=vec10)):
        v, s2, lane = wp.tid()
        s = s2 // B
        c = s2 - s * B

        # Gather the bin's states, this channel's, and their f w
        ind = wp.tile_load(eidxT[v], shape=M)
        G = wp.tile_load_indexed(gf, ind, shape=(M, 10), offset=(0, s2 * 10), axis=0, storage="shared")
        Fw = wp.tile_load_indexed(efw, ind, shape=(M, 1), offset=(0, s * ib), axis=0, storage="shared")
        live = alive[arow_d(c, alive), v] != DEAD

        # Each thread: its landings' cone sums
        for l in range(lptr[v] + lane, lptr[v + 1], wp.block_dim()):
            out = vec10()
            if live:
                m = ldir[l]
                for q in range(conep[m], conep[m + 1]):
                    i = conei[q]
                    fw = Fw[i, 0]
                    if fw != 0.0:
                        out = out + fw * vec10(G[i, 0], G[i, 1], G[i, 2], G[i, 3], G[i, 4], G[i, 5], G[i, 6],
                                               G[i, 7], G[i, 8], G[i, 9])
                out = lzi[l, s * ib] * out
            h[l, s2] = out

    _TURNS[M] = (fwd_turn_tiled_c_k, bwd_turn_tiled_c_k)
    return _TURNS[M]


# ================================================================== the turns at points
def fused_channel_kernels(M, BC):
    """The turns at points (points.fused_point_kernels) for BC channels per thread block: a block
    per (voxel v0 + i, sub x NCH + chunk), chunk k turning channels k BC .. k BC + BC - 1 (v0: a
    slab's first voxel; landing l in row l % W of the buffer).

    The fODF at each point -- its corners, the threshold, the normalization, each landing's cone
    sum -- is computed once and shared by the BC channels; per channel, each thread keeps its
    landing's walkers (forward) or its state's importance (backward) and its accumulated
    coefficients in registers (20 floats a channel), and the cone sums read a (directions, BC)
    tile.

    The register cap: with BC 1 fused_point_kernels' (two blocks share an SM: 80 at 384 threads);
    above, one block an SM (168 at 384 threads) -- a block's threads must fit the SM's 64K
    registers or it cannot launch at all (CUDA error 701), and more channels need more registers;
    MPAT_GALERKIN_FUSED_REGS=N: another cap (0: the compiler's choice)."""
    MP = fused_block(M)
    BC = int(BC)
    regs = regs_cap(MP, 2 if BC == 1 else 1)
    key = ("fused_c", M, BC, regs)
    if key in _TURNS:
        return _TURNS[key]
    opts = {"cuda_max_registers": regs} if regs > 0 else {}
    matB = wp.types.matrix(shape=(BC, 10), dtype=wp.float32)    # per channel, a row: in registers
    vecB = wp.types.vector(length=BC, dtype=wp.float32)

    # ============================================================== forward
    @wp.kernel(module="unique", **opts)
    def fwd_fused_c_k(
            vijk:     wp.array(dtype=wp.vec3i),
            rows:     wp.array3d(dtype=wp.int32),
            sf:       wp.array2d(dtype=wp.float32),
            w:        wp.array(dtype=wp.float32),
            thr:      float,
            qorder:   wp.array(dtype=wp.int32),
            qoff:     wp.array(dtype=wp.vec3i),
            qfrac:    wp.array(dtype=wp.vec3),
            Q:        int,
            wq:       wp.array(dtype=wp.float32),
            phi:      wp.array(dtype=vec10),
            lidx:     wp.array2d(dtype=wp.int32),
            eidxT:    wp.array2d(dtype=wp.int32),
            conep:    wp.array(dtype=wp.int32),
            conei:    wp.array(dtype=wp.uint16),
            y:        wp.array2d(dtype=vec10),
            stopq:    wp.array2d(dtype=wp.uint8),
            use_stop: int,
            ends:     wp.array2d(dtype=wp.float64),   # out: ends[channel, voxel]
            xn:       wp.array2d(dtype=vec10),        # out
            omega:    wp.array(dtype=wp.vec3),
            kpk:      wp.array2d(dtype=wp.vec3),
            kpu:      wp.array2d(dtype=wp.vec3),
            steer:    int,
            B:        int,                            # channels
            NCH:      int,                            # chunks of BC channels
            act:      wp.array(dtype=wp.uint8),
            W:        int,
            v0:       int):                           # the slab's first voxel
        vt, s2, m = wp.tid()            # a block per (voxel, bin s, chunk); thread m: direction m
        v = vt + v0
        s = s2 // NCH
        c0 = (s2 - s * NCH) * BC        # the chunk's first channel

        F = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")
        A = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")
        AC = wp.tile_zeros(shape=(MP, BC), dtype=wp.float32, storage="shared")
        SY = wp.tile_zeros(shape=1, dtype=wp.float32, storage="shared")
        vi = vijk[v]

        # Fixed over the bin: this thread's direction m, and each channel's walkers landed
        l = int(-1)
        p = int(-1)
        wm = float(0.0)
        q0 = int(0)
        q1 = int(0)
        if m < M:
            l = lidx[v, m]
            p = eidxT[v, m]
            wm = w[m]
            q0 = conep[m]
            q1 = conep[m + 1]
        em = steer_d(m, M, v, steer, omega, kpk, kpu)
        Y = matB()
        nz = float(0.0)
        for j in range(wp.static(BC)):
            c = c0 + j
            if l >= 0 and c < B:
                if act[c] != STOPPED:
                    Y[j] = y[l % W, s * B + c]
                    nz += wp.length_sq(Y[j])

        # The active set: a bin no walker of these channels has landed in turns none
        F[m] = nz
        if wp.tile_sum(F)[0] == 0.0:
            if p >= 0:
                for j in range(wp.static(BC)):
                    c = c0 + j
                    if c < B:
                        xn[p, s * B + c] = vec10()
            return

        O = matB()
        ST = vecB()
        c_0 = float(0.0)
        c_1 = float(0.0)
        c_2 = float(0.0)
        c_3 = float(0.0)
        c_4 = float(0.0)
        c_5 = float(0.0)
        c_6 = float(0.0)
        c_7 = float(0.0)
        px = int(-9)
        py = int(-9)
        pz = int(-9)

        for t in range(Q):
            SY[0] = 0.0         # a barrier: the last point's cone sums are done
            k = qorder[s * Q + t]

            # A stop point: the walkers landed here end in this voxel
            st = int(0)
            if use_stop != 0:
                st = int(stopq[v, s * Q + k])
            if st != 0:
                if l >= 0:
                    for j in range(wp.static(BC)):
                        ST[j] = ST[j] + wq[k] * wp.dot(Y[j], phi[k])
                continue

            # The 8 corners
            off = qoff[s * Q + k]
            if off[0] != px or off[1] != py or off[2] != pz:
                px = off[0]
                py = off[1]
                pz = off[2]
                bx = vi[0] + px
                by = vi[1] + py
                bz = vi[2] + pz
                c_0 = corner_d(rows, sf, bx, by, bz, m, M)
                c_1 = corner_d(rows, sf, bx, by, bz + 1, m, M)
                c_2 = corner_d(rows, sf, bx, by + 1, bz, m, M)
                c_3 = corner_d(rows, sf, bx, by + 1, bz + 1, m, M)
                c_4 = corner_d(rows, sf, bx + 1, by, bz, m, M)
                c_5 = corner_d(rows, sf, bx + 1, by, bz + 1, m, M)
                c_6 = corner_d(rows, sf, bx + 1, by + 1, bz, m, M)
                c_7 = corner_d(rows, sf, bx + 1, by + 1, bz + 1, m, M)

            # The fODF at the point, once for all the chunk's channels
            fr = qfrac[s * Q + k]
            gx = 1.0 - fr[0]
            gy = 1.0 - fr[1]
            gz = 1.0 - fr[2]
            val = (gx * (gy * (gz * c_0 + fr[2] * c_1) + fr[1] * (gz * c_2 + fr[2] * c_3))
                   + fr[0] * (gy * (gz * c_4 + fr[2] * c_5) + fr[1] * (gz * c_6 + fr[2] * c_7))) * em
            F[m] = val
            cut = thr * wp.tile_max(F)[0]
            x = val
            if x < cut:
                x = 0.0
            fw = x * wm
            A[m] = fw
            tot = wp.tile_sum(A)[0]

            if tot > 0.0:
                f = fw / tot
                F[m] = f                                        # f w, normalized (shared by the channels)
                z = float(0.0)
                if l >= 0:
                    for q in range(q0, q1):
                        z += F[int(conei[q])]

                # Each landing, channel by channel: its walkers / its cone's f w
                for j in range(wp.static(BC)):
                    a = float(0.0)
                    if l >= 0 and z > 0.0:
                        a = wp.dot(Y[j], phi[k]) / z
                    AC[m, j] = a

                # Each state, channel by channel: f w x its cone's walkers
                if p >= 0 and f != 0.0:
                    accs = vecB()
                    for q in range(q0, q1):
                        i = int(conei[q])
                        for j in range(wp.static(BC)):
                            accs[j] = accs[j] + AC[i, j]
                    for j in range(wp.static(BC)):
                        O[j] = O[j] + (wq[k] * f * accs[j]) * phi[k]

        if p >= 0:
            for j in range(wp.static(BC)):
                c = c0 + j
                if c < B:
                    xn[p, s * B + c] = O[j]

        # The stopped walkers, channel by channel
        if use_stop != 0:
            for j in range(wp.static(BC)):
                SY[0] = 0.0         # a barrier (Warp syncs after a shared write): the last channel's sum is read
                A[m] = ST[j]
                tot = wp.tile_sum(A)[0]
                c = c0 + j
                if m == 0 and c < B and tot != 0.0:
                    wp.atomic_add(ends, c, v, wp.float64(tot))

    # ============================================================== backward (the transpose)
    @wp.kernel(module="unique", **opts)
    def bwd_fused_c_k(
            vijk:     wp.array(dtype=wp.vec3i),
            rows:     wp.array3d(dtype=wp.int32),
            sf:       wp.array2d(dtype=wp.float32),
            w:        wp.array(dtype=wp.float32),
            thr:      float,
            qorder:   wp.array(dtype=wp.int32),
            qoff:     wp.array(dtype=wp.vec3i),
            qfrac:    wp.array(dtype=wp.vec3),
            Q:        int,
            wq:       wp.array(dtype=wp.float32),
            phi:      wp.array(dtype=vec10),
            lidx:     wp.array2d(dtype=wp.int32),
            eidxT:    wp.array2d(dtype=wp.int32),
            conep:    wp.array(dtype=wp.int32),
            conei:    wp.array(dtype=wp.uint16),
            alive:    wp.array2d(dtype=wp.uint8),
            g:        wp.array2d(dtype=vec10),
            stopq:    wp.array2d(dtype=wp.uint8),
            use_stop: int,
            tgrid:    wp.array4d(dtype=wp.float32),
            h:        wp.array2d(dtype=vec10),        # out
            omega:    wp.array(dtype=wp.vec3),
            kpk:      wp.array2d(dtype=wp.vec3),
            kpu:      wp.array2d(dtype=wp.vec3),
            steer:    int,
            B:        int,
            NCH:      int,
            W:        int,
            v0:       int):
        vt, s2, m = wp.tid()
        v = vt + v0
        s = s2 // NCH
        c0 = (s2 - s * NCH) * BC

        F = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")
        Bt = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")
        BCt = wp.tile_zeros(shape=(MP, BC), dtype=wp.float32, storage="shared")
        SY = wp.tile_zeros(shape=1, dtype=wp.float32, storage="shared")
        vi = vijk[v]

        # Fixed over the bin: direction m; per channel its importance, tgrid here and liveness
        l = int(-1)
        p = int(-1)
        wm = float(0.0)
        q0 = int(0)
        q1 = int(0)
        if m < M:
            l = lidx[v, m]
            p = eidxT[v, m]
            wm = w[m]
            q0 = conep[m]
            q1 = conep[m + 1]
        em = steer_d(m, M, v, steer, omega, kpk, kpu)
        G = matB()
        TV = vecB()
        LV = vecB()
        nz = float(0.0)
        anylive = int(0)
        for j in range(wp.static(BC)):
            c = c0 + j
            if c < B:
                if alive[arow_d(c, alive), v] != DEAD:
                    LV[j] = 1.0
                    anylive = 1
                if p >= 0:
                    G[j] = g[p, s * B + c]
                    nz += wp.length_sq(G[j])
                if use_stop != 0:
                    TV[j] = tgrid[c, vi[0], vi[1], vi[2]]
                    nz += wp.abs(TV[j])

        # The active set: states worth exactly nothing, with no stop-point source, give their landings 0
        F[m] = nz
        if wp.tile_sum(F)[0] == 0.0:
            if l >= 0:
                for j in range(wp.static(BC)):
                    c = c0 + j
                    if c < B:
                        h[l % W, s * B + c] = vec10()
            return

        O = matB()
        c_0 = float(0.0)
        c_1 = float(0.0)
        c_2 = float(0.0)
        c_3 = float(0.0)
        c_4 = float(0.0)
        c_5 = float(0.0)
        c_6 = float(0.0)
        c_7 = float(0.0)
        px = int(-9)
        py = int(-9)
        pz = int(-9)
        nq = int(0)                     # no channel alive here: no points
        if anylive != 0:
            nq = Q

        for t in range(nq):
            SY[0] = 0.0         # a barrier: the last point's cone sums are done before F and the tiles are rewritten
            k = qorder[s * Q + t]

            # A stop point: landing here, the walker ends here, worth the channel's tgrid of this voxel
            st = int(0)
            if use_stop != 0:
                st = int(stopq[v, s * Q + k])
            if st != 0:
                if l >= 0:
                    for j in range(wp.static(BC)):
                        O[j] = O[j] + (wq[k] * TV[j]) * phi[k]
                continue

            # The 8 corners
            off = qoff[s * Q + k]
            if off[0] != px or off[1] != py or off[2] != pz:
                px = off[0]
                py = off[1]
                pz = off[2]
                bx = vi[0] + px
                by = vi[1] + py
                bz = vi[2] + pz
                c_0 = corner_d(rows, sf, bx, by, bz, m, M)
                c_1 = corner_d(rows, sf, bx, by, bz + 1, m, M)
                c_2 = corner_d(rows, sf, bx, by + 1, bz, m, M)
                c_3 = corner_d(rows, sf, bx, by + 1, bz + 1, m, M)
                c_4 = corner_d(rows, sf, bx + 1, by, bz, m, M)
                c_5 = corner_d(rows, sf, bx + 1, by, bz + 1, m, M)
                c_6 = corner_d(rows, sf, bx + 1, by + 1, bz, m, M)
                c_7 = corner_d(rows, sf, bx + 1, by + 1, bz + 1, m, M)

            # The fODF at the point
            fr = qfrac[s * Q + k]
            gx = 1.0 - fr[0]
            gy = 1.0 - fr[1]
            gz = 1.0 - fr[2]
            val = (gx * (gy * (gz * c_0 + fr[2] * c_1) + fr[1] * (gz * c_2 + fr[2] * c_3))
                   + fr[0] * (gy * (gz * c_4 + fr[2] * c_5) + fr[1] * (gz * c_6 + fr[2] * c_7))) * em
            F[m] = val
            cut = thr * wp.tile_max(F)[0]
            x = val
            if x < cut:
                x = 0.0
            fw = x * wm
            Bt[m] = fw
            tot = wp.tile_sum(Bt)[0]

            if tot > 0.0:
                f = fw / tot
                F[m] = f

                # Each state, channel by channel: wq f w (g . phi)
                for j in range(wp.static(BC)):
                    b = float(0.0)
                    if p >= 0 and f != 0.0:
                        b = wq[k] * f * wp.dot(G[j], phi[k])
                    BCt[m, j] = b

                # Each landing: its cone's, over its cone's f w
                if l >= 0:
                    z = float(0.0)
                    accs = vecB()
                    for q in range(q0, q1):
                        i = int(conei[q])
                        z += F[i]
                        for j in range(wp.static(BC)):
                            accs[j] = accs[j] + BCt[i, j]
                    if z > 0.0:
                        for j in range(wp.static(BC)):
                            O[j] = O[j] + (accs[j] / z) * phi[k]

        if l >= 0:
            for j in range(wp.static(BC)):
                c = c0 + j
                if c < B:
                    h[l % W, s * B + c] = LV[j] * O[j]

    _TURNS[key] = (fwd_fused_c_k, bwd_fused_c_k)
    return _TURNS[key]
