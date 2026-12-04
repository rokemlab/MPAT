"""NVIDIA Warp kernels for mpat.galerkin and mpat.channels (``pip install warp-lang``).

Laid out as GPUStreamlines' cuslines/cuda_c: ``globals`` (types and constants), ``helpers``
(device functions, suffix _d), then the kernels (suffix _k) by what they do -- ``shift`` (a
step's move), ``turn`` (the turns in shared memory), ``points`` (the turns at points),
``reduce`` (sums over every state), ``tally`` (launches, exits, the density).

The walkers in a white-matter voxel heading one direction are a quadratic density there: 10
coefficients on the orthonormal Legendre basis of the unit cube (``vec10``; coefficient 0 is the
walkers' number).

States live on the fODF's support: one entry ``p`` per (voxel, direction) where the fODF is
not zero (``edir``, ``evox``; ``eidx[m, voxel]`` / ``eidxT[voxel, m]``: the entry, -1 if none)
-- a walker leaves a turn only into such a direction -- direction by direction, voxels in
Morton order.  What the turns read (``y``: the walkers just landed, before they turn; ``h``:
the importance of landing) lives on the landings: one entry ``l`` per (voxel, direction) a
walker can land in (``ldir``, ``lvox``; ``lidx[voxel, m]``), voxel by voxel, so that a turn
finds all it needs of a voxel together (in cache).  The shifts take their threads direction by
direction (neighboring threads: neighboring voxels, the same pieces), the turns voxel by voxel
(``lperm``, ``sperm``: those orders).

Channels: every kernel takes many solves at once.  A channel is one solve's walkers (forward)
or importance (backward); every channel moves by the same rules -- the same fODF, pieces, cones
and turns -- and differs only in where its walkers start (``bval``), what ending where is worth
(``tgrid``), which voxels it may be in (``alive``: its exclusions; one row shared by all, or a
row each) and when it stops (``act``).  A state array is (entry, channel) of vec10, so that the
threads of one entry -- the same lookups, pieces and cells -- run side by side; a single solve
is one channel.  ``act[c]`` STOPPED: channel c no longer moves -- forward, its landings are
zero (its walkers dropped, as a solve that stops); backward, its importance is left as it is.

A step's geometry is per direction (mpat.galerkin.geometry): its pieces ``r`` (``gptr[m]`` ..
``gptr[m + 1]``), each the part of a voxel whose walkers visit the same voxels in the same
order: ``cell[cptr[r]]`` .. ``cell[cptr[r + 1] - 1]``, voxel offsets from the source (the
source first, the landing voxel ``land[r]`` last); ``A[r]`` maps a source voxel's coefficients
to the landing voxel's (``AT``: its transpose), ``amass[r]`` to the piece's walkers; per cell
``Wc`` (path length x the importance at landing) and ``Bc`` (path length) for the densities.

``vid``: the domain index of each voxel of the volume (-1 outside it); ``alive``: the domain
voxels walkers may be in for this solve.  A piece whose cells all lie in live voxels moves its
walkers; otherwise they leave the white matter into its first dead voxel (counted there, or,
backward, worth ``tgrid`` there).
"""
from .globals import (DEAD, FORWARD, FUSED_MAX_DIRS, LAUNCHED, NOT_IN_DOMAIN, OUTSIDE_VOLUME, REACH,  # noqa: F401
                      STOPPED, TURN_BLOCK, mat10, vec10)
from .points import (fused_block, fused_kernels, fused_regs, pt_flag_k, pt_interp_k,  # noqa: F401
                     pt_norm_k, pt_state_k)
from .reduce import (accum_k, bwd_prune_k, connect_k, norm_accum_k, rho_voxels_k,  # noqa: F401
                     ring_zero_k, subnormals_k, voxel_sum_k)
from .shift import bwd_shift_k, fwd_shift_k  # noqa: F401
from .tally import density_k, exit_tally_k, launch_k  # noqa: F401
from .turn import turn_kernels  # noqa: F401

from . import points, reduce, shift, tally  # noqa: E402

MODULES = (shift, reduce, points, tally)     # the modules of the fixed kernels (wp.load_module)
