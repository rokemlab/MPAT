"""Sums over every state: the walkers' mass, the expected arrivals, the pruning, and pictures of
the solves -- channel by channel (a state array is (states, channels)).

The sums go in nblk strided blocks: thread (i0, c) takes states i0, i0 + nblk, ... of channel c
and adds its total into red with one atomic, in float64 (a solve's mass is summed over hundreds
of millions of states).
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
            C:    wp.array2d(dtype=vec10),       # in/out (add != 0): the walkers summed over the steps
            nblk: int,
            red:  wp.array(dtype=wp.float64),    # out: red[channel] += sum |walkers| of xn
            add:  int):
    # per channel c: red[c] += sum |walkers| of xn (state by state); add: C += xn
    i0, c = wp.tid()
    acc = wp.float64(0.0)
    for p in range(i0, xn.shape[0], nblk):
        v = xn[p, c]
        if add != 0:
            C[p, c] = C[p, c] + v
        acc += wp.float64(wp.abs(v[0]))         # coefficient 0: the state's walkers
    wp.atomic_add(red, c, acc)


@wp.kernel
def subnormals_k(x:    wp.array2d(dtype=vec10),
                 nblk: int,
                 red:  wp.array(dtype=wp.float64)):
    # red[0] += the nonzero coefficients of x, red[1] += those below the smallest normal float32
    # (a GPU flushes them to zero, a CPU does not: where the two may differ)
    i0, c = wp.tid()
    nz = wp.float64(0.0)
    sb = wp.float64(0.0)
    for p in range(i0, x.shape[0], nblk):
        v = x[p, c]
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
def connect_k(x:    wp.array2d(dtype=vec10),     # in/out: the walkers (dropped states zeroed)
              g:    wp.array2d(dtype=vec10),     # the importance
              nblk: int,
              thr:  wp.array(dtype=wp.float32),  # per channel; 0: drop nothing
              red:  wp.array2d(dtype=wp.float64)):  # out: red[channel] = kept, |kept|, dropped, |dropped|
    # Per state a = x . g, the walkers' expected arrivals (orthonormal coefficients: the integral
    # of x g).  |a| < thr (thr > 0): the state's walkers dropped, red[c, 2] += a, red[c, 3] += |a|;
    # else red[c, 0] += a, red[c, 1] += |a|.
    #
    # The same in NumPy, per channel:
    #     a = (x.astype(np.float64) * g).sum(-1)
    #     drop = (thr > 0) & (abs(a) < thr)
    #     x[drop] = 0
    #     red += [a[~drop].sum(), abs(a[~drop]).sum(), a[drop].sum(), abs(a[drop]).sum()]
    i0, c = wp.tid()
    t = thr[c]
    kept = wp.float64(0.0)
    kabs = wp.float64(0.0)
    drop = wp.float64(0.0)
    dabs = wp.float64(0.0)
    for p in range(i0, x.shape[0], nblk):
        v = x[p, c]
        a = wp.float64(0.0)
        gv = g[p, c]
        for j in range(10):
            a += wp.float64(v[j]) * wp.float64(gv[j])
        if t > 0.0 and wp.abs(a) < wp.float64(t):
            x[p, c] = vec10()
            drop += a
            dabs += wp.abs(a)
        else:
            kept += a
            kabs += wp.abs(a)
    wp.atomic_add(red, c, 0, kept)
    wp.atomic_add(red, c, 1, kabs)
    wp.atomic_add(red, c, 2, drop)
    wp.atomic_add(red, c, 3, dabs)


@wp.kernel
def norm_accum_k(x:  wp.array2d(dtype=vec10),
                 vn: wp.array2d(dtype=wp.float32)):     # in/out
    # vn += |x| state by state (the norm of the coefficients: |integral of x h| <= |x| |h|)
    p, c = wp.tid()
    vn[p, c] = vn[p, c] + wp.length(x[p, c])


@wp.kernel
def bwd_prune_k(g:    wp.array2d(dtype=vec10),         # in/out: the importance (dropped states zeroed)
                vn:   wp.array2d(dtype=wp.float32),    # a forward's visits, in norm (norm_accum_k): a column
                nblk: int,                             # per channel, or one for all
                thr:  wp.array(dtype=wp.float32),      # per channel
                red:  wp.array(dtype=wp.float64)):     # out: red[channel] += what was dropped
    # a state's importance dropped where |g| vn < thr: no walker of the forward can carry more
    # than that through it
    i0, c = wp.tid()
    cv = wp.min(c, vn.shape[1] - 1)
    t = wp.float64(thr[c])
    drop = wp.float64(0.0)
    for p in range(i0, g.shape[0], nblk):
        a = wp.float64(wp.length(g[p, c])) * wp.float64(vn[p, cv])
        if a < t:
            if a > wp.float64(0.0):
                drop += a
            g[p, c] = vec10()
    wp.atomic_add(red, c, drop)


# ================================================================== pictures of the solves
@wp.kernel
def voxel_sum_k(x:     wp.array2d(dtype=vec10),
                evox:  wp.array(dtype=wp.int32),
                efw:   wp.array2d(dtype=wp.float32),   # f w per state
                use_w: int,
                out:   wp.array2d(dtype=wp.float32)):  # out[channel, voxel]
    # out(c, voxel) += the walkers of x there, over its directions (use_w 0), or the fODF-weighted
    # importance (use_w 1: times f w)
    p, c = wp.tid()
    v = x[p, c][0]
    if use_w != 0:
        v = v * efw[p, 0]
    if v != 0.0:
        wp.atomic_add(out, c, evox[p], v)


@wp.kernel
def rho_voxels_k(rho:  wp.array3d(dtype=wp.float32),   # (slots, M, voxels)
                 slot: int,
                 out:  wp.array(dtype=wp.float64)):
    # out(voxel) = slot's density summed over the directions
    v = wp.tid()
    acc = wp.float64(0.0)
    for m in range(rho.shape[1]):
        acc += wp.float64(rho[slot, m, v])
    out[v] = acc
