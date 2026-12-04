"""Device functions the kernels share (GPUStreamlines' tracking_helpers.cu)."""
import warp as wp

from .globals import DEAD, NOT_IN_DOMAIN, OUTSIDE_VOLUME

wp.set_module_options({"enable_backward": False})     # no autodiff: half the code to compile


# ================================================================== voxels
@wp.func
def look_d(vid: wp.array3d(dtype=wp.int32),
           v:   wp.vec3i):
    # the domain index of voxel v, or NOT_IN_DOMAIN / OUTSIDE_VOLUME
    if v[0] < 0 or v[1] < 0 or v[2] < 0:
        return OUTSIDE_VOLUME
    if v[0] >= vid.shape[0] or v[1] >= vid.shape[1] or v[2] >= vid.shape[2]:
        return OUTSIDE_VOLUME
    return vid[v[0], v[1], v[2]]


@wp.func
def f3_d(a: wp.vec3i):
    return wp.vec3(float(a[0]), float(a[1]), float(a[2]))


# ================================================================== channels
@wp.func
def arow_d(c:     int,
           alive: wp.array2d(dtype=wp.uint8)):
    # channel c's row of alive: its own, or the one row all share
    return wp.min(c, alive.shape[0] - 1)


# ================================================================== where a piece's walkers go
@wp.func
def fate_d(src:   wp.vec3i,                         # the source voxel (live)
           r:     int,                              # the piece
           cptr:  wp.array(dtype=wp.int32),
           cell:  wp.array(dtype=wp.vec3i),
           vid:   wp.array3d(dtype=wp.int32),
           alive: wp.array2d(dtype=wp.uint8),
           ca:    int):                             # the channel's row of alive (arow_d)
    # (the index of piece r's first cell in a dead voxel, or cptr[r + 1] if none;
    #  the domain index of that voxel -- or of the landing voxel)
    lc = int(NOT_IN_DOMAIN)
    for i in range(cptr[r] + 1, cptr[r + 1]):
        c = look_d(vid, src + cell[i])
        if c < 0:
            return wp.vec2i(i, c)
        if alive[ca, c] == DEAD:
            return wp.vec2i(i, c)
        lc = c
    if lc < 0:                                      # the piece never left its source voxel
        lc = look_d(vid, src)
    return wp.vec2i(cptr[r + 1], lc)


@wp.func
def tval_d(tgrid: wp.array4d(dtype=wp.float32),     # tgrid[channel, voxel]
           c:     int,
           v:     wp.vec3i):
    # what a walker of channel c leaving the white matter into voxel v is worth (0 outside the volume)
    if v[0] < 0 or v[1] < 0 or v[2] < 0:
        return 0.0
    if v[0] >= tgrid.shape[1] or v[1] >= tgrid.shape[2] or v[2] >= tgrid.shape[3]:
        return 0.0
    return tgrid[c, v[0], v[1], v[2]]


# ================================================================== the fODF at a point
@wp.func
def corner_d(rows: wp.array3d(dtype=wp.int32),      # voxel -> its row of sf, -1 if none
             sf:   wp.array2d(dtype=wp.float32),    # the clipped fODF, row by row
             ix:   int,
             iy:   int,
             iz:   int,
             m:    int,
             M:    int):
    # the clipped fODF of voxel (ix, iy, iz) in direction m (0 off the grid, outside the rows, or m >= M)
    val = float(0.0)
    if m < M and ix >= 0 and iy >= 0 and iz >= 0 and ix < rows.shape[0] and iy < rows.shape[1] \
            and iz < rows.shape[2]:
        r = rows[ix, iy, iz]
        if r >= 0:
            val = sf[r, m]
    return val


@wp.func
def steer_d(m:     int,
            M:     int,
            v:     int,
            steer: int,                             # 0: no steering
            omega: wp.array(dtype=wp.vec3),         # the directions
            kpk:   wp.array2d(dtype=wp.vec3),       # each voxel's peaks
            kpu:   wp.array2d(dtype=wp.vec3)):      # and their bends (galerkin.steering_field)
    # curvature steering: the factor exp(omega_m . u) tilting direction m's fODF in voxel v, u the
    # bend of the voxel's peak along m (within 30 degrees); 1 without
    em = float(1.0)
    if steer != 0 and m < M:
        om = omega[m]
        best = float(0.8660254)                     # cos 30 degrees
        u = wp.vec3()
        for j in range(kpk.shape[1]):
            c = wp.abs(wp.dot(om, kpk[v, j]))
            if c > best:
                best = c
                u = kpu[v, j]
        em = wp.exp(wp.dot(om, u))
    return em
