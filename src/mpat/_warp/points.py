"""The turns at points: each part of a bin's walkers turns by the fODF where it is.

The fODF at a point is the clipped fODF trilinear from the 8 voxel centers around it,
thresholded and normalized as galerkin.point_fodf.  The pt_*_k kernels compute it on the
device, one point at a time for every voxel at once (galerkin.point_fodf, there on the host);
the fused kernels compute it inside the turn, with no tables.
"""
import os

import warp as wp

from .globals import DEAD, vec10
from .helpers import corner_d, f3_d, steer_d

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
               b:    int,                              # the bin (column of efw)
               qw:   float):                           # the point's quadrature weight
    # each state's f w at the point, times qw, into efw[:, b] (the bin's mean)
    p = wp.tid()
    efw[p, b] = efw[p, b] + qw * fd[evox[p], edir[p]]


@wp.kernel
def pt_landing_k(lvox:  wp.array(dtype=wp.int32),
                 ldir:  wp.array(dtype=wp.int32),
                 fd:    wp.array2d(dtype=wp.float32),
                 conep: wp.array(dtype=wp.int32),
                 conei: wp.array(dtype=wp.int32),
                 tab:   wp.array2d(dtype=wp.float32),  # out
                 col:   int):
    # each landing's 1 / (its cone's f w at the point), 0 if none
    l = wp.tid()
    v = lvox[l]
    m = ldir[l]
    z = float(0.0)
    for c in range(conep[m], conep[m + 1]):
        z += fd[v, conei[c]]
    x = float(0.0)
    if z > 0.0:
        x = 1.0 / z
    tab[l, col] = x


# ================================================================== the launch shape
def fused_block(M):
    """Threads per bin of the turns at points: one per direction, padded to a whole warp."""
    return ((M + 31) // 32) * 32


def fused_regs(block, regs_per_sm=65536, blocks=2):
    """The register cap that lets ``blocks`` blocks of ``block`` threads share an SM (64K registers
    on every recent NVIDIA GPU; allocated in steps of 8 per thread), or 0 (no cap needed: 255 or
    more).  symmetric362 (384 threads): 80, measured fastest on an RTX 5080 (Laptop): 5.9 / 5.1 ms
    per forward / backward turn on ISMRM's ILF, against 7.6 / 6.5 uncapped (96 registers) and 6.3
    / 5.3 at 64."""
    cap = (regs_per_sm // (blocks * block)) // 8 * 8
    return 0 if cap >= 255 else int(cap)


def regs_cap(MP, blocks):
    """fused_regs, or MPAT_GALERKIN_FUSED_REGS=N's cap (0: the compiler's choice)."""
    regs = os.environ.get("MPAT_GALERKIN_FUSED_REGS")
    return fused_regs(MP, blocks=blocks) if regs is None else int(regs or 0)


# ================================================================== the turns at points
def fused_point_kernels(M):
    """(fwd_fused_k, bwd_fused_k) for M directions, a thread block per bin:
        xn(p)_j = sum_q wq(q) fq(p, q) phi_j(u_q) sum_{l in the cone of p's direction} zq(l, q) (y(l) . phi(u_q))
    -- each part of a bin's walkers turns by the fODF where it is (fq: f w at Gauss point q;
    zq: 1 / its cone's f w there), projected back onto the quadratics.  Backward, its exact
    transpose:
        h(l)_i = sum_q zq(l, q) phi_i(u_q) sum_{p in the cone of l's direction} wq(q) fq(p, q) (g(p) . phi(u_q))

    With ``use_stop``, a point flagged in ``stopq`` (Nv, kb^3 Q) is where walkers stop (pyAFQ's
    interpolated stopping): forward, the walkers landed there end in its voxel (added to
    ``ends``) and do not turn; backward, landing there is worth tgrid of its voxel.  With
    ``steer``, each direction's fODF is tilted toward its peak's bend (steer_d), the same in both.

    Laid out for latency: a thread per direction (block fused_block(M)) keeps in its registers
    what is fixed over the bin -- its landing and state entries, w, its cone's range, the walkers
    that landed (forward) or the importance of its state (backward), its 8 corner fODF values
    and its accumulated coefficients -- so that the loop over the points reads only the two
    shared tiles the cone sums need (the fODF at the point, and the walkers per landing) and the
    cone indices (uint16).  Shared memory: 2 floats per direction.

    The active set: a bin with nothing to turn (no walkers landed; backward, states worth nothing
    and no stop-point source) writes zeros and returns -- exact (zero in, zero out), and most of
    the domain early in a solve launched from ROIs.  Every shared write is made by every thread
    (a block-wide sync follows it).

    Registers per thread are capped so that two blocks share an SM (fused_regs: 80 at 384
    threads); MPAT_GALERKIN_FUSED_REGS=N sets another cap (0: the compiler's choice)."""
    MP = fused_block(M)
    regs = regs_cap(MP, 2)
    key = ("fused", M, regs)
    if key in _TURNS:
        return _TURNS[key]
    opts = {"cuda_max_registers": regs} if regs > 0 else {}

    # ============================================================== forward
    @wp.kernel(module="unique", **opts)
    def fwd_fused_k(
            # the fODF: its voxels, the sphere's weights and the threshold
            vijk:     wp.array(dtype=wp.vec3i),
            rows:     wp.array3d(dtype=wp.int32),
            sf:       wp.array2d(dtype=wp.float32),
            w:        wp.array(dtype=wp.float32),
            thr:      float,
            # the Gauss points of each bin, in the order they are visited (by corner set)
            qorder:   wp.array(dtype=wp.int32),     # bin s's t-th point: qorder[s Q + t]
            qoff:     wp.array(dtype=wp.vec3i),     # point k's lower corner, from its voxel
            qfrac:    wp.array(dtype=wp.vec3),      # its trilinear fractions
            Q:        int,
            wq:       wp.array(dtype=wp.float32),   # its weight
            phi:      wp.array(dtype=vec10),        # the quadratics there
            # landings, states and cones
            lidx:     wp.array2d(dtype=wp.int32),
            eidxT:    wp.array2d(dtype=wp.int32),
            conep:    wp.array(dtype=wp.int32),
            conei:    wp.array(dtype=wp.uint16),
            # the walkers landed (a ring of W rows)
            y:        wp.array2d(dtype=vec10),
            # stopping at points
            stopq:    wp.array2d(dtype=wp.uint8),
            use_stop: int,
            ends:     wp.array(dtype=wp.float64),   # out: the walkers stopped, per voxel
            # out
            xn:       wp.array2d(dtype=vec10),
            # steering
            omega:    wp.array(dtype=wp.vec3),
            kpk:      wp.array2d(dtype=wp.vec3),
            kpu:      wp.array2d(dtype=wp.vec3),
            steer:    int,
            W:        int):
        v, s, m = wp.tid()              # a block per (voxel v, bin s); thread m: direction m (m >= M: padding)

        F = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")     # the fODF at the point
        A = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")     # per landing: what its cone sums
        SY = wp.tile_zeros(shape=1, dtype=wp.float32, storage="shared")     # a barrier
        vi = vijk[v]

        # Fixed over the bin: this thread's direction m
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
        yv = vec10()
        if l >= 0:
            yv = y[l % W, s]

        # The active set: a bin no walker has landed in (all exactly zero) turns none -- its states get 0
        F[m] = wp.length_sq(yv)
        if wp.tile_sum(F)[0] == 0.0:
            if p >= 0:
                xn[p, s] = vec10()
            return

        out = vec10()
        c0 = float(0.0)
        c1 = float(0.0)
        c2 = float(0.0)
        c3 = float(0.0)
        c4 = float(0.0)
        c5 = float(0.0)
        c6 = float(0.0)
        c7 = float(0.0)
        px = int(-9)
        py = int(-9)
        pz = int(-9)
        stopped = float(0.0)

        # The bin's points, one at a time; this is where the time goes
        for t in range(Q):
            SY[0] = 0.0         # a barrier (Warp syncs after a shared write): the last point's cone sums are done
            k = qorder[s * Q + t]

            # A stop point: the walkers landed here end in this voxel, and do not turn
            st = int(0)
            if use_stop != 0:
                st = int(stopq[v, s * Q + k])
            if st != 0:
                a = float(0.0)
                if l >= 0:
                    a = wq[k] * wp.dot(yv, phi[k])
                A[m] = a
                stopped += wp.tile_sum(A)[0]
                continue

            # The 8 corners around the point, loaded only when they change (points go corner set by corner set)
            off = qoff[s * Q + k]
            if off[0] != px or off[1] != py or off[2] != pz:
                px = off[0]
                py = off[1]
                pz = off[2]
                bx = vi[0] + px
                by = vi[1] + py
                bz = vi[2] + pz
                c0 = corner_d(rows, sf, bx, by, bz, m, M)
                c1 = corner_d(rows, sf, bx, by, bz + 1, m, M)
                c2 = corner_d(rows, sf, bx, by + 1, bz, m, M)
                c3 = corner_d(rows, sf, bx, by + 1, bz + 1, m, M)
                c4 = corner_d(rows, sf, bx + 1, by, bz, m, M)
                c5 = corner_d(rows, sf, bx + 1, by, bz + 1, m, M)
                c6 = corner_d(rows, sf, bx + 1, by + 1, bz, m, M)
                c7 = corner_d(rows, sf, bx + 1, by + 1, bz + 1, m, M)

            # The fODF at the point: trilinear, thresholded, times w
            fr = qfrac[s * Q + k]
            gx = 1.0 - fr[0]
            gy = 1.0 - fr[1]
            gz = 1.0 - fr[2]
            val = (gx * (gy * (gz * c0 + fr[2] * c1) + fr[1] * (gz * c2 + fr[2] * c3))
                   + fr[0] * (gy * (gz * c4 + fr[2] * c5) + fr[1] * (gz * c6 + fr[2] * c7))) * em
            F[m] = val
            cut = thr * wp.tile_max(F)[0]
            x = val
            if x < cut:
                x = 0.0
            fw = x * wm
            A[m] = fw
            tot = wp.tile_sum(A)[0]

            if tot > 0.0:
                # Normalized: f w
                f = fw / tot
                F[m] = f

                # Each landing: its walkers at the point / its cone's f w
                a = float(0.0)
                if l >= 0:
                    z = float(0.0)
                    for q in range(q0, q1):
                        z += F[int(conei[q])]
                    if z > 0.0:
                        a = wp.dot(yv, phi[k]) / z
                A[m] = a

                # Each state: f w x its cone's walkers, projected onto the quadratics
                if p >= 0 and f != 0.0:
                    acc = float(0.0)
                    for q in range(q0, q1):
                        acc += A[int(conei[q])]
                    out = out + (wq[k] * f * acc) * phi[k]

        if p >= 0:
            xn[p, s] = out
        if m == 0 and stopped != 0.0:
            wp.atomic_add(ends, v, wp.float64(stopped))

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
            alive:    wp.array(dtype=wp.uint8),
            # the importance per state
            g:        wp.array2d(dtype=vec10),
            # stopping at points: landing there is worth tgrid of the voxel
            stopq:    wp.array2d(dtype=wp.uint8),
            use_stop: int,
            tgrid:    wp.array3d(dtype=wp.float32),
            # out: the importance of landing (a ring of W rows)
            h:        wp.array2d(dtype=vec10),
            omega:    wp.array(dtype=wp.vec3),
            kpk:      wp.array2d(dtype=wp.vec3),
            kpu:      wp.array2d(dtype=wp.vec3),
            steer:    int,
            W:        int):
        v, s, m = wp.tid()

        F = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")     # the fODF at the point
        B = wp.tile_zeros(shape=MP, dtype=wp.float32, storage="shared")     # per state: what the cones sum
        SY = wp.tile_zeros(shape=1, dtype=wp.float32, storage="shared")
        vi = vijk[v]

        # Fixed over the bin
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
        gv = vec10()
        if p >= 0:
            gv = g[p, s]
        tv0 = float(0.0)
        if use_stop != 0:
            tv0 = tgrid[vi[0], vi[1], vi[2]]

        # The active set: a bin whose states are worth exactly nothing, with no stop-point source
        # (tgrid 0 here), gives its landings 0
        F[m] = wp.length_sq(gv)
        if wp.tile_sum(F)[0] == 0.0 and tv0 == 0.0:
            if l >= 0:
                h[l % W, s] = vec10()
            return

        out = vec10()
        c0 = float(0.0)
        c1 = float(0.0)
        c2 = float(0.0)
        c3 = float(0.0)
        c4 = float(0.0)
        c5 = float(0.0)
        c6 = float(0.0)
        c7 = float(0.0)
        px = int(-9)
        py = int(-9)
        pz = int(-9)
        nq = int(0)                     # a dead voxel: no points, its landings get 0
        if alive[v] != DEAD:
            nq = Q
        tv = float(0.0)
        if use_stop != 0:
            tv = tgrid[vi[0], vi[1], vi[2]]

        for t in range(nq):
            SY[0] = 0.0         # a barrier: the last point's cone sums are done before F and B are rewritten
            k = qorder[s * Q + t]

            # A stop point: landing here, the walker ends here, worth tgrid of this voxel
            st = int(0)
            if use_stop != 0:
                st = int(stopq[v, s * Q + k])
            if st != 0:
                if l >= 0:
                    out = out + (wq[k] * tv) * phi[k]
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
                c0 = corner_d(rows, sf, bx, by, bz, m, M)
                c1 = corner_d(rows, sf, bx, by, bz + 1, m, M)
                c2 = corner_d(rows, sf, bx, by + 1, bz, m, M)
                c3 = corner_d(rows, sf, bx, by + 1, bz + 1, m, M)
                c4 = corner_d(rows, sf, bx + 1, by, bz, m, M)
                c5 = corner_d(rows, sf, bx + 1, by, bz + 1, m, M)
                c6 = corner_d(rows, sf, bx + 1, by + 1, bz, m, M)
                c7 = corner_d(rows, sf, bx + 1, by + 1, bz + 1, m, M)

            # The fODF at the point
            fr = qfrac[s * Q + k]
            gx = 1.0 - fr[0]
            gy = 1.0 - fr[1]
            gz = 1.0 - fr[2]
            val = (gx * (gy * (gz * c0 + fr[2] * c1) + fr[1] * (gz * c2 + fr[2] * c3))
                   + fr[0] * (gy * (gz * c4 + fr[2] * c5) + fr[1] * (gz * c6 + fr[2] * c7))) * em
            F[m] = val
            cut = thr * wp.tile_max(F)[0]
            x = val
            if x < cut:
                x = 0.0
            fw = x * wm
            B[m] = fw
            tot = wp.tile_sum(B)[0]

            if tot > 0.0:
                f = fw / tot
                F[m] = f

                # Each state: wq f w (g . phi)
                b = float(0.0)
                if p >= 0 and f != 0.0:
                    b = wq[k] * f * wp.dot(gv, phi[k])
                B[m] = b

                # Each landing: its cone's, over its cone's f w
                if l >= 0:
                    z = float(0.0)
                    acc = float(0.0)
                    for q in range(q0, q1):
                        i = int(conei[q])
                        z += F[i]
                        acc += B[i]
                    if z > 0.0:
                        out = out + (acc / z) * phi[k]

        if l >= 0:
            h[l % W, s] = out

    _TURNS[key] = (fwd_fused_k, bwd_fused_k)
    return _TURNS[key]
