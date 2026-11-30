"""The types and constants every Warp kernel of mpat shares (GPUStreamlines' globals.h)."""
import warp as wp

# ================================================================== types
vec10 = wp.types.vector(length=10, dtype=wp.float32)   # a bin's walkers: 10 Legendre coefficients
mat10 = wp.types.matrix(shape=(10, 10), dtype=wp.float32)

# ================================================================== numbers
SQ3 = wp.constant(1.7320508075688772)
SQ5 = wp.constant(2.23606797749979)
BIAS = wp.constant(64)              # bins added before integer division: it never sees a negative
BIG = wp.constant(1.0e30)

# ================================================================== codes
# what look_d says of a voxel, when it is not a domain index (enum)
NOT_IN_DOMAIN = wp.constant(-1)     # in the volume, not in the white matter
OUTSIDE_VOLUME = wp.constant(-2)

DEAD = wp.constant(wp.uint8(0))     # alive[voxel]: walkers may not be there in this solve
STOPPED = wp.constant(wp.uint8(0))  # act[channel]: the channel no longer moves (mpat.channels)

# what a launch does with its walkers (launch_k's mode; enum)
LAUNCHED = wp.constant(0)           # count them, at the launch voxel
FORWARD = wp.constant(1)            # put them in their landings: the forward's first step
REACH = wp.constant(2)              # add up their importance, at the launch voxel

# ================================================================== launch shapes
TURN_BLOCK = 64                     # threads per voxel (and bin) in the turns in shared memory
FUSED_MAX_DIRS = 1024               # the turns at points: a thread per direction, at most 1024 a CUDA block

DEBUG = False                       # True: the kernels' debug prints (compiled in or out)
