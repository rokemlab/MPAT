"""Sums over every bin: the walkers' mass, the expected arrivals, the pruning, and pictures of
the solves.

The sums go in nblk strided blocks: thread i0 takes bins i0, i0 + nblk, ... and adds its total
into red with one atomic, in float64 (a solve's mass is summed over hundreds of millions of
bins).  Bin i of the flat order is (state p, sub s) = (i // k3, i % k3), k3 = kb^3.
"""
import warp as wp

from .globals import vec10

wp.set_module_options({"enable_backward": False})


# ================================================================== the landings' ring
@wp.kernel
def ring_zero_k(y:  wp.array2d(dtype=vec10),
                l0: int,
                W:  int):
    # landings l0 .. l0 + n - 1 (thread (t, column)) zeroed in the ring y (row l % W)
    t, c = wp.tid()
    y[(l0 + t) % W, c] = vec10()


# ================================================================== the walkers' mass
@wp.kernel
def accum_k(xn:   wp.array2d(dtype=vec10),       # the walkers after a step
            C:    wp.array2d(dtype=vec10),       # in/out: the walkers summed over the steps
            k3:   int,
            ntot: int,                           # bins: states x k3
            nblk: int,
            slot: int,
            red:  wp.array(dtype=wp.float64)):   # out: red[slot] += sum |walkers| of xn
    # C += xn; red[slot] += sum |walkers| of xn (bin by bin)
    i0 = wp.tid()
    acc = wp.float64(0.0)
    for i in range(i0, ntot, nblk):
        p = i // k3
        s = i - p * k3
        v = xn[p, s]
        C[p, s] = C[p, s] + v
        acc += wp.float64(wp.abs(v[0]))         # coefficient 0: the bin's walkers
    wp.atomic_add(red, slot, acc)


@wp.kernel
def mass_k(xn:   wp.array2d(dtype=vec10),
           k3:   int,
           ntot: int,
           nblk: int,
           slot: int,
           red:  wp.array(dtype=wp.float64)):
    # red[slot] += sum |walkers| of xn (accum_k without the sum over the steps)
    i0 = wp.tid()
    acc = wp.float64(0.0)
    for i in range(i0, ntot, nblk):
        p = i // k3
        s = i - p * k3
        acc += wp.float64(wp.abs(xn[p, s][0]))
    wp.atomic_add(red, slot, acc)


@wp.kernel
def subnormals_k(x:    wp.array2d(dtype=vec10),
                 k3:   int,
                 ntot: int,
                 nblk: int,
                 red:  wp.array(dtype=wp.float64)):
    # red[0] += the nonzero coefficients of x, red[1] += those below the smallest normal float32
    # (a GPU flushes them to zero, a CPU does not: where the two may differ)
    i0 = wp.tid()
    nz = wp.float64(0.0)
    sb = wp.float64(0.0)
    for i in range(i0, ntot, nblk):
        p = i // k3
        s = i - p * k3
        v = x[p, s]
        for j in range(10):
            a = wp.abs(v[j])
            if a > 0.0:
                nz += wp.float64(1.0)
                if a < 1.17549435e-38:          # the smallest normal float32
                    sb += wp.float64(1.0)
    wp.atomic_add(red, 0, nz)
    wp.atomic_add(red, 1, sb)


# ================================================================== the expected arrivals, and pruning
@wp.kernel
def connect_k(x:    wp.array2d(dtype=vec10),     # in/out: the walkers (dropped bins zeroed)
              g:    wp.array2d(dtype=vec10),     # the importance
              k3:   int,
              ntot: int,
              nblk: int,
              thr:  float,                       # 0: drop nothing
              red:  wp.array(dtype=wp.float64)):  # out: kept, |kept|, dropped, |dropped|
    # Per bin c = x . g, the walkers' expected arrivals (orthonormal coefficients: the integral
    # of x g).  |c| < thr (thr > 0): the bin's walkers dropped, red[2] += c, red[3] += |c|;
    # else red[0] += c, red[1] += |c|.
    #
    # The same in NumPy:
    #     c = (x.astype(np.float64) * g).sum(-1)
    #     drop = (thr > 0) & (abs(c) < thr)
    #     x[drop] = 0
    #     red += [c[~drop].sum(), abs(c[~drop]).sum(), c[drop].sum(), abs(c[drop]).sum()]
    i0 = wp.tid()
    kept = wp.float64(0.0)
    kabs = wp.float64(0.0)
    drop = wp.float64(0.0)
    dabs = wp.float64(0.0)
    for i in range(i0, ntot, nblk):
        p = i // k3
        s = i - p * k3
        v = x[p, s]
        c = wp.float64(0.0)
        gv = g[p, s]
        for j in range(10):
            c += wp.float64(v[j]) * wp.float64(gv[j])
        if thr > 0.0 and wp.abs(c) < wp.float64(thr):
            x[p, s] = vec10()
            drop += c
            dabs += wp.abs(c)
        else:
            kept += c
            kabs += wp.abs(c)
    wp.atomic_add(red, 0, kept)
    wp.atomic_add(red, 1, kabs)
    wp.atomic_add(red, 2, drop)
    wp.atomic_add(red, 3, dabs)


@wp.kernel
def norm_accum_k(x:  wp.array2d(dtype=vec10),
                 vn: wp.array2d(dtype=wp.float32)):     # in/out
    # vn += |x| bin by bin (the norm of the coefficients: |integral of x h| <= |x| |h|)
    p, s = wp.tid()
    vn[p, s] = vn[p, s] + wp.length(x[p, s])


@wp.kernel
def bwd_prune_k(g:    wp.array2d(dtype=vec10),         # in/out: the importance (dropped bins zeroed)
                vn:   wp.array2d(dtype=wp.float32),    # a forward's visits, in norm (norm_accum_k)
                k3:   int,
                ntot: int,
                nblk: int,
                thr:  float,
                red:  wp.array(dtype=wp.float64)):     # out: red[0] += what was dropped
    # a bin's importance dropped where |g| vn < thr: no walker of the forward can carry more
    # than that through it
    i0 = wp.tid()
    drop = wp.float64(0.0)
    for i in range(i0, ntot, nblk):
        p = i // k3
        s = i - p * k3
        c = wp.float64(wp.length(g[p, s])) * wp.float64(vn[p, s])
        if c < wp.float64(thr):
            if c > wp.float64(0.0):
                drop += c
            g[p, s] = vec10()
    wp.atomic_add(red, 0, drop)


# ================================================================== pictures of the solves
@wp.kernel
def voxel_sum_k(x:    wp.array2d(dtype=vec10),
                evox: wp.array(dtype=wp.int32),
                w:    wp.array2d(dtype=wp.float32),    # per state (and bin, ib = 1)
                ib:   int,
                out:  wp.array(dtype=wp.float32)):     # out: per voxel
    # out(voxel) += w(p) x(p, sub)[0]: per voxel, the walkers (w = 1) or the fODF-weighted
    # importance (w = f w), over its directions and bins
    p, s = wp.tid()
    v = x[p, s][0] * w[p, s * ib]
    if v != 0.0:
        wp.atomic_add(out, evox[p], v)


@wp.kernel
def rho_voxels_k(rho: wp.array2d(dtype=wp.float32),    # (M, voxels)
                 out: wp.array(dtype=wp.float64)):
    # out(voxel) = the density summed over the directions
    v = wp.tid()
    acc = wp.float64(0.0)
    for m in range(rho.shape[0]):
        acc += wp.float64(rho[m, v])
    out[v] = acc
