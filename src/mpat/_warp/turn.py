"""The turns in shared memory: at each bin, the walkers that landed heading m' turn into every
direction m of whose cone m' is part, in proportion to the fODF (forward), and the transpose
(backward).

One thread block per bin: the bin's landings (forward) or states (backward) are gathered once
into a dense (M, 10) tile in shared memory -- missing ones read as zero -- then every thread
sums its cones from there, with no lookups.  M must be a compile-time constant (the tile's
shape), so the kernels are made, and cached, per sphere size.
"""
import warp as wp

from .globals import DEAD, vec10

wp.set_module_options({"enable_backward": False})

_TURNS = {}


def turn_kernels(M):
    """(fwd_turn_tiled_k, bwd_turn_tiled_k) for M directions."""
    if M in _TURNS:
        return _TURNS[M]

    # ============================================================== the turn, forward
    @wp.kernel(module="unique")
    def fwd_turn_tiled_k(
            # the walkers landed: yf[landing, sub x 10 + j] (y as floats)
            lidx:  wp.array2d(dtype=wp.int32),      # lidx[voxel, m]: the landing, -1 if none
            yf:    wp.array2d(dtype=wp.float32),
            # the states of each voxel, in turn order
            vptr:  wp.array(dtype=wp.int32),        # voxel v's states: sperm[vptr[v] .. vptr[v + 1]]
            sperm: wp.array(dtype=wp.int32),
            edir:  wp.array(dtype=wp.int32),
            efw:   wp.array2d(dtype=wp.float32),    # f w per state: one column, or per bin (ib = 1)
            ib:    int,
            # the cones: direction m turns from conei[conep[m] .. conep[m + 1]]
            conep: wp.array(dtype=wp.int32),
            conei: wp.array(dtype=wp.int32),
            # out
            xn:    wp.array2d(dtype=vec10)):
        # xn(p) = f(p) w(p) sum over the cone of p's direction of y(voxel, m'): the walkers
        # turning into p's direction (y is already divided by its cone's mass: fwd_shift_k)
        #
        # The same in NumPy:
        #     for each state p in voxel v, bin s:
        #         xn[p, s] = efw[p, s] * sum(y[lidx[v, i], s] for i in cone[edir[p]] if lidx[v, i] >= 0)

        v, s, lane = wp.tid()           # a block per (voxel v, bin s); lane: the thread in it

        # Gather the bin's landings into shared memory, once (-1: zeros)
        ind = wp.tile_load(lidx[v], shape=M)
        Y = wp.tile_load_indexed(yf, ind, shape=(M, 10), offset=(0, s * 10), axis=0, storage="shared")

        # Each thread: its states' cone sums, from the tile
        for t in range(vptr[v] + lane, vptr[v + 1], wp.block_dim()):
            p = sperm[t]
            mp = edir[p]
            acc = vec10()
            for q in range(conep[mp], conep[mp + 1]):
                i = conei[q]
                acc = acc + vec10(Y[i, 0], Y[i, 1], Y[i, 2], Y[i, 3], Y[i, 4], Y[i, 5], Y[i, 6], Y[i, 7], Y[i, 8],
                                  Y[i, 9])
            xn[p, s] = efw[p, s * ib] * acc

    # ============================================================== the turn, backward
    @wp.kernel(module="unique")
    def bwd_turn_tiled_k(
            # the importance per state: gf[state, sub x 10 + j] (g as floats)
            eidxT: wp.array2d(dtype=wp.int32),      # eidxT[voxel, m]: the state, -1 if none
            gf:    wp.array2d(dtype=wp.float32),
            efw:   wp.array2d(dtype=wp.float32),
            ib:    int,
            alive: wp.array(dtype=wp.uint8),
            # the landings of each voxel
            lptr:  wp.array(dtype=wp.int32),        # voxel v's landings: lptr[v] .. lptr[v + 1]
            ldir:  wp.array(dtype=wp.int32),
            lzi:   wp.array2d(dtype=wp.float32),    # 1 / landing l's cone's fODF mass
            # the cones
            conep: wp.array(dtype=wp.int32),
            conei: wp.array(dtype=wp.int32),
            # out
            h:     wp.array2d(dtype=vec10)):        # the importance of landing
        # h(l) = zi(l) sum over the cone of l's direction of f(m') w(m') g(voxel, m'): the
        # forward's turn, transposed
        v, s, lane = wp.tid()

        # Gather the bin's states and their f w into shared memory, once
        ind = wp.tile_load(eidxT[v], shape=M)
        G = wp.tile_load_indexed(gf, ind, shape=(M, 10), offset=(0, s * 10), axis=0, storage="shared")
        Fw = wp.tile_load_indexed(efw, ind, shape=(M, 1), offset=(0, s * ib), axis=0, storage="shared")
        live = alive[v] != DEAD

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
            h[l, s] = out

    _TURNS[M] = (fwd_turn_tiled_k, bwd_turn_tiled_k)
    return _TURNS[M]
