"""The turns at points: each part of a voxel's walkers turns by the fODF where it is.

The fODF at a point is the clipped fODF trilinear from the 8 voxel centers around it,
thresholded and normalized as galerkin.point_fodf.  The pt_*_k kernels compute it on the
device, one point at a time for every voxel at once (galerkin.point_fodf, there on the host);
the fused kernels compute it inside the turn, with no tables.
"""
import os

import warp as wp

from .globals import DEAD, STOPPED, vec10
from .helpers import arow_d, corner_d, f3_d, steer_d

wp.set_module_options({"enable_backward": False})

_TURNS = {}


# ================================================================== the fODF at points, table by table
@wp.kernel
def pt_interp_k(ijk:  wp.array(dtype=wp.vec3i),        # the domain's voxels
                off:  wp.vec3,                         # the point, from the voxel center (voxels)
                rows: wp.array3d(dtype=wp.int32),      # voxel -> its row of sf, -1 if none
                sf:   wp.array2d(dtype=wp.float32),    # the clipped fODF, row by row
                fd:   wp.array2d(dtype=wp.float32)):   # out: (voxel, m)
    # fd(v, m) = the clipped fODF at voxel v's point (its center + off, voxel centers at
    # integers), trilinear from the 8 voxel centers around it (a voxel with no row counts as zero)
    v, m = wp.tid()
    p = f3_d(ijk[v]) + off
    lx = int(wp.floor(p[0]))
    ly = int(wp.floor(p[1]))
    lz = int(wp.floor(p[2]))
    fx = p[0] - float(lx)
    fy = p[1] - float(ly)
    fz = p[2] - float(lz)
    acc = float(0.0)
    for c in range(8):                  # corner c = (cx, cy, cz), its bits
        cx = (c >> 2) & 1
        cy = (c >> 1) & 1
        cz = c & 1
        wx = 1.0 - fx
        if cx == 1:
            wx = fx
        wy = 1.0 - fy
        if cy == 1:
            wy = fy
        wz = 1.0 - fz
        if cz == 1:
            wz = fz
        wt = wx * wy * wz
        ix = lx + cx
        iy = ly + cy
        iz = lz + cz
        if wt > 0.0 and ix >= 0 and iy >= 0 and iz >= 0 and ix < rows.shape[0] and iy < rows.shape[1] \
                and iz < rows.shape[2]:
            r = rows[ix, iy, iz]
            if r >= 0:
                acc += wt * sf[r, m]
    fd[v, m] = acc


@wp.kernel
def pt_norm_k(fd:  wp.array2d(dtype=wp.float32),       # in/out
              w:   wp.array(dtype=wp.float32),         # the directions' quadrature weights
              thr: float,
              M:   int):
    # as fodf_on: values below thr x the maximum zeroed, normalized to integrate to 1, times w
    v = wp.tid()
    mx = float(0.0)
    for m in range(M):
        mx = wp.max(mx, fd[v, m])
    cut = thr * mx
    tot = float(0.0)
    for m in range(M):
        x = fd[v, m]
        if x < cut:
            x = 0.0
            fd[v, m] = 0.0
        tot += x * w[m]
    for m in range(M):
        x = float(0.0)
        if tot > 0.0:
            x = fd[v, m] / tot * w[m]
        fd[v, m] = x


@wp.kernel
def pt_flag_k(fd:    wp.array2d(dtype=wp.float32),
              flags: wp.array2d(dtype=wp.uint8)):      # in/out: 1 where fd > 0 at any point
    v, m = wp.tid()
    if fd[v, m] > 0.0:
        flags[v, m] = wp.uint8(1)


@wp.kernel
def pt_state_k(evox: wp.array(dtype=wp.int32),
               edir: wp.array(dtype=wp.int32),
               fd:   wp.array2d(dtype=wp.float32),
               efw:  wp.array2d(dtype=wp.float32),     # in/out
               qw:   float):                           # the point's quadrature weight
    # each state's f w at the point, times qw, into efw (its mean over the voxel's points)
    p = wp.tid()
    efw[p, 0] = efw[p, 0] + qw * fd[evox[p], edir[p]]


# ================================================================== the launch shape
def fused_block(M):
    """Threads per block of the turns at points: one per direction, padded to a whole warp."""
    return ((M + 31) // 32) * 32


def fused_regs(block, regs_per_sm=65536, blocks=2):
    """The register cap that lets ``blocks`` blocks of ``block`` threads share an SM (64K registers
    on every recent NVIDIA GPU; allocated in steps of 8 per thread, and to warps in groups of 4, one
    a sub-partition: 736 threads take 768's registers), or 0 (no cap needed: 255 or more).  symmetric362 (384 threads): 80, measured fastest on an RTX 5080 (Laptop): 5.9 / 5.1 ms
    per forward / backward turn on ISMRM's ILF, against 7.6 / 6.5 uncapped (96 registers) and 6.3
    / 5.3 at 64."""
    cap = (regs_per_sm // (blocks * -(-block // 128) * 128)) // 8 * 8
    return 0 if cap >= 255 else int(cap)


def regs_cap(MP, blocks):
    """fused_regs, or MPAT_GALERKIN_FUSED_REGS=N's cap (0: the compiler's choice)."""
    regs = os.environ.get("MPAT_GALERKIN_FUSED_REGS")
    return fused_regs(MP, blocks=blocks) if regs is None else int(regs or 0)


# ================================================================== the turns at points
def fused_kernels(M, BC):
    """(fwd_fused_k, bwd_fused_k) for M directions, BC channels per thread block: a block per
    (voxel v0 + i, chunk), chunk k turning channels k BC .. k BC + BC - 1 (v0: a slab's first
    voxel; landing l in row l % W of the buffer).  Per channel:
        xn(p)_j = sum_q wq(q) fq(p, q) phi_j(u_q) sum_{l in the cone of p's direction} zq(l, q) (y(l) . phi(u_q))
    -- each part of a voxel's walkers turns by the fODF where it is (fq: f w at Gauss point q;
    zq: 1 / its cone's f w there), projected back onto the quadratics.  Backward, its exact
    transpose:
        h(l)_i = sum_q zq(l, q) phi_i(u_q) sum_{p in the cone of l's direction} wq(q) fq(p, q) (g(p) . phi(u_q))

    With ``use_stop``, a point flagged in ``stopq`` (Nv, Q) is where walkers stop (pyAFQ's
    interpolated stopping): forward, the walkers landed there end in its voxel (added to
    ``ends``) and do not turn; backward, landing there is worth tgrid of its voxel.  With
    ``steer``, each direction's fODF is tilted toward its peak's bend (steer_d), the same in both.

    Laid out for latency: a thread per direction (block fused_block(M)) keeps in its registers
    what is fixed over the voxel -- its landing and state entries, w, its cone's range, its 8
    corner fODF values -- so that the loop over the points reads only the shared tiles the cone
    sums need and the cone indices (uint16).

    The active set: a voxel with nothing to turn (no walkers landed; backward, states worth
    nothing and no stop-point source) writes zeros and returns -- exact (zero in, zero out), and
    most of the domain early in a solve launched from ROIs.  Every shared write is made by every
    thread (a block-wide sync follows it).

    The fODF at each point -- its corners, the threshold, the normalization, each landing's cone
    sum -- is computed once and shared by the BC channels; per channel, each thread keeps its
    landing's walkers (forward) or its state's importance (backward) and its accumulated
    coefficients in registers (20 floats a channel), and the cone sums read a (directions, BC)
    tile.

    The register cap: with BC 1, two blocks share an SM (fused_regs: 80 at 384 threads);
    above, one block an SM (168 at 384 threads) -- a block's threads must fit the SM's 64K
    registers or it cannot launch at all (CUDA error 701), and more channels need more registers;
    MPAT_GALERKIN_FUSED_REGS=N: another cap (0: the compiler's choice)."""
    MP = fused_block(M)
    BC = int(BC)
    regs = regs_cap(MP, 2 if BC == 1 else 1)
    key = ("fused", M, BC, regs)
    if key in _TURNS:
        return _TURNS[key]
    opts = {"cuda_max_registers": regs} if regs > 0 else {}
    matB = wp.types.matrix(shape=(BC, 10), dtype=wp.float32)    # per channel, a row: in registers
    vecB = wp.types.vector(length=BC, dtype=wp.float32)

    # ============================================================== forward
    @wp.kernel(module="unique", **opts)
    def fwd_fused_k(
            # the fODF: its voxels, the sphere's weights and the threshold
            vijk:     wp.array(dtype=wp.vec3i),
            rows:     wp.array3d(dtype=wp.int32),
            sf:       wp.array2d(dtype=wp.float32),
            w:        wp.array(dtype=wp.float32),
            thr:      float,
            # the Gauss points of a voxel, in the order they are visited (by corner set)
            qorder:   wp.array(dtype=wp.int32),       # the t-th point: qorder[t]
            qoff:     wp.array(dtype=wp.vec3i),       # point k's lower corner, from its voxel
            qfrac:    wp.array(dtype=wp.vec3),        # its trilinear fractions
            Q:        int,
            wq:       wp.array(dtype=wp.float32),     # its weight
            phi:      wp.array(dtype=vec10),          # the quadratics there
            # landings, states and cones
            lidx:     wp.array2d(dtype=wp.int32),
            eidxT:    wp.array2d(dtype=wp.int32),
            conep:    wp.array(dtype=wp.int32),
            conei:    wp.array(dtype=wp.uint16),
            conew:    wp.array(dtype=wp.float32),     # each cone entry's turning prior (1: none)
            # the walkers landed (a ring of W rows)
            y:        wp.array2d(dtype=vec10),
            # stopping at points
            stopq:    wp.array2d(dtype=wp.uint8),
            use_stop: int,
            ends:     wp.array2d(dtype=wp.float64),   # out: ends[channel, voxel], the walkers stopped
            xn:       wp.array2d(dtype=vec10),        # out
            # steering
            omega:    wp.array(dtype=wp.vec3),
            kpk:      wp.array2d(dtype=wp.vec3),
            kpu:      wp.array2d(dtype=wp.vec3),
            steer:    int,
            B:        int,                            # channels
            act:      wp.array(dtype=wp.uint8),
            W:        int,
            v0:       int):                           # the slab's first voxel
        vt, ch, m = wp.tid()            # a block per (voxel, chunk); thread m: direction m (m >= M: padding)
        v = vt + v0
        c0 = ch * BC                    # the chunk's first channel

        F = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")
        A = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")
        AC = wp.tile_zeros(shape=(MP, BC), dtype=wp.float32, storage="shared")
        SY = wp.tile_zeros(shape=1, dtype=wp.float32, storage="shared")
        vi = vijk[v]

        # Fixed over the voxel: this thread's direction m, and each channel's walkers landed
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
                    Y[j] = y[l % W, c]
                    nz += wp.length_sq(Y[j])

        # The active set: a voxel no walker of these channels has landed in turns none -- its states get 0
        F[m] = nz
        if wp.tile_sum(F)[0] == 0.0:
            if p >= 0:
                for j in range(wp.static(BC)):
                    c = c0 + j
                    if c < B:
                        xn[p, c] = vec10()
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
            k = qorder[t]

            # A stop point: the walkers landed here end in this voxel
            st = int(0)
            if use_stop != 0:
                st = int(stopq[v, k])
            if st != 0:
                if l >= 0:
                    for j in range(wp.static(BC)):
                        ST[j] = ST[j] + wq[k] * wp.dot(Y[j], phi[k])
                continue

            # The 8 corners
            off = qoff[k]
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
            fr = qfrac[k]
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
                        z += conew[q] * F[int(conei[q])]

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
                        cw = conew[q]
                        for j in range(wp.static(BC)):
                            accs[j] = accs[j] + cw * AC[i, j]
                    for j in range(wp.static(BC)):
                        O[j] = O[j] + (wq[k] * f * accs[j]) * phi[k]

        if p >= 0:
            for j in range(wp.static(BC)):
                c = c0 + j
                if c < B:
                    xn[p, c] = O[j]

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
    def bwd_fused_k(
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
            conew:    wp.array(dtype=wp.float32),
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
            W:        int,
            v0:       int):
        vt, ch, m = wp.tid()
        v = vt + v0
        c0 = ch * BC

        F = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")
        Bt = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")
        BCt = wp.tile_zeros(shape=(MP, BC), dtype=wp.float32, storage="shared")
        SY = wp.tile_zeros(shape=1, dtype=wp.float32, storage="shared")
        vi = vijk[v]

        # Fixed over the voxel: direction m; per channel its importance, tgrid here and liveness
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
                    G[j] = g[p, c]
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
                        h[l % W, c] = vec10()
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
            k = qorder[t]

            # A stop point: landing here, the walker ends here, worth the channel's tgrid of this voxel
            st = int(0)
            if use_stop != 0:
                st = int(stopq[v, k])
            if st != 0:
                if l >= 0:
                    for j in range(wp.static(BC)):
                        O[j] = O[j] + (wq[k] * TV[j]) * phi[k]
                continue

            # The 8 corners
            off = qoff[k]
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
            fr = qfrac[k]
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
                        cw = conew[q]
                        z += cw * F[i]
                        for j in range(wp.static(BC)):
                            accs[j] = accs[j] + cw * BCt[i, j]
                    if z > 0.0:
                        for j in range(wp.static(BC)):
                            O[j] = O[j] + (accs[j] / z) * phi[k]

        if l >= 0:
            for j in range(wp.static(BC)):
                c = c0 + j
                if c < B:
                    h[l % W, c] = LV[j] * O[j]

    _TURNS[key] = (fwd_fused_k, bwd_fused_k)
    return _TURNS[key]
