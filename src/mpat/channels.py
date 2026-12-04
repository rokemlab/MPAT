"""The Galerkin solves: many at once on one model, a channel each (the kernels: mpat._warp).

Every solve on a Galerkin model moves its walkers (or, backward, its importance) by the same
steps; solves differ only in where their walkers start, what ending where is worth, the voxels
they may be in (their exclusions) and when they stop.  So B of them share each step: one pass
over the pieces and cells, and in the turns at points one computation of the fODF at each
voxel's points for BC channels at a time.  The results are those of the solves one by one (up
to the order floating-point sums are taken in): each channel stops at the step its own solve
would (``act``), and pairs its backward with its own forward's steps.  A single solve is a
batch of one channel: there is no other stepping code.

    bt = channels.Batch(model, B, avoid=...)       # B channels' buffers
    C, exits, nsteps, infos = bt.forward(bvals)    # the walkers, summed over the steps
    g, infos = bt.backward(bt.grids(tvs), nsteps)  # their importance
    res = channels.bundles(model, specs)           # bundles: every round (avoid set x end kind) a channel
    con = channels.connectome(model, labels)       # every pair of labels as a bundle, from one
                                                   # forward and one backward per label

The movie, the live view and interleaved solves show one forward and its backward at a time:
bundles then solves a pair a batch (the same code, one channel).
"""
import logging
import os
import time

import numpy as np

log = logging.getLogger("mpat")

FUSED_BC = int(os.environ.get("MPAT_CHANNELS_BC", "2"))   # channels per thread block in the turns at points
MEM_SHARE = 0.8         # the channels a batch holds: their buffers in at most this share of the free memory
CAP = 64                # channels in a batch at most
PROFILE_STEPS = (2, 150)  # verbose: the steps timed kernel by kernel (synchronized)
ARRIVAL_SHARES = (0.99, 0.999, 0.9999)     # the steps by which these shares of a solve's arrivals came


class Batch:
    """B channels' buffers on a Galerkin model -- their alive rows (one shared, or one each), the
    states (P, B) and the landings' buffer (W, B) -- and their solves.  ``avoid``: one mask (V,)
    or (X, Y, Z) of voxels no channel may be in, or one per channel; ``launch_dir``: a vector in
    voxel axes, launches only in the directions with a positive component along it."""

    def __init__(self, model, B, avoid=None, bc=None, launch_dir=None):
        self.model, self.B = model, int(B)
        self.wp, self.dev, self.K = model.wp, model.dev, model.K
        self.bc = max(1, min(int(bc or FUSED_BC), self.B))     # (no more per block than there are)
        if avoid is None:
            rows = np.ones((1, model.Nv), np.uint8)
        else:
            rows = np.stack([(~np.asarray(a, bool).ravel()[model.lin]).astype(np.uint8) for a in avoid])
            if len(rows) not in (1, self.B):
                raise ValueError(f"channels: {len(rows)} alive rows for {self.B} channels (1 or as many)")
        wp = self.wp
        self.alive = wp.array(rows, dtype=wp.uint8, device=self.dev)
        self.act_h = np.ones(self.B, np.uint8)
        self.act = wp.array(self.act_h, dtype=wp.uint8, device=self.dev)
        self.launch_dir = tuple(float(v) for v in ((0.0, 0.0, 0.0) if launch_dir is None else launch_dir))
        self.nblk = max(1, model.nblk // self.B)   # (the sums' blocks: the model's, shared by the channels)
        self._ybuf = self._ends = None
        self._none4 = wp.zeros((1, 1, 1, 1), dtype=wp.float32, device=self.dev)
        self._none4d = wp.zeros((1, 1, 1, 1), dtype=wp.float64, device=self.dev)

    # ---------------------------------------------------------- buffers
    @property
    def ybuf(self):
        """The landings' buffer (W, B): the model's ring (W rows, landing l in row l % W, the
        steps slab by slab) or all Lt landings; made when first needed."""
        if self._ybuf is None:
            self._ybuf = self.vec10(self.model.W)
        return self._ybuf

    @property
    def ends(self):
        """Stop "interp": the walkers stopped at points, (B, Nv) float64 (a forward's; else a placeholder)."""
        if self._ends is None:
            m = self.model
            self._ends = self.wp.zeros((self.B, m.Nv) if m.stop else (1, 1), dtype=self.wp.float64, device=self.dev)
        return self._ends

    def vec10(self, n):
        """(n, B) vec10 on the device, zeroed, viewing a float array (n, B x 10) -- its ``f`` -- that
        the tiled turns gather from."""
        wp = self.wp
        f = wp.zeros((n, self.B * 10), dtype=wp.float32, device=self.dev)
        v = wp.array(ptr=f.ptr, dtype=self.K.vec10, shape=(n, self.B), device=self.dev)
        v.f = f
        return v

    def state(self, host=None):
        """A state (P, B) on the device: zeros, or ``host`` ((P, B, 10), or (P, 10) for one channel)."""
        v = self.vec10(self.model.P)
        if host is not None:
            v.f.assign(np.ascontiguousarray(host, np.float32).reshape(self.model.P, self.B * 10))
        return v

    def grids(self, vols):
        """(B, X, Y, Z) float32 on the device from B (V,) or (X, Y, Z) arrays."""
        a = np.stack([np.asarray(v, np.float32).reshape(self.model.shape) for v in vols])
        return self.wp.array(np.ascontiguousarray(a), dtype=self.wp.float32, device=self.dev)

    def set_active(self, on):
        on = np.asarray(on, bool).astype(np.uint8)
        if not np.array_equal(on, self.act_h):
            self.act_h = on
            self.act.assign(on)

    def release(self):
        self._ybuf = self._ends = self.alive = self.act = None

    # ---------------------------------------------------------- kernels (by slab: n; None, all)
    def nch(self):
        return -(-self.B // self.bc)

    def fwd_turn(self, xn, n=None):
        m, K, wp = self.model, self.K, self.wp
        if m.points:
            from .geometry import PMF_THRESHOLD

            v0, v1 = m._vslab(n)
            if v1 <= v0:
                return
            kf, _ = K.fused_kernels(m.dirs.M, self.bc)
            wp.launch_tiled(kf, dim=(v1 - v0, self.nch()),
                            inputs=[m.d_vijk, m.d_rows, m.d_sf, m.d_w, float(PMF_THRESHOLD), m.d_qorder, m.d_qoff,
                                    m.d_qfrac, m.Q, m.d_qw, m.d_phi, m.d_lidx, m.d_eidxT, m.d_conep, m.d_conei_f,
                                    m.d_conew, self.ybuf, m.d_stopq, m.use_stop, self.ends, xn, m.d_omega, m.d_kpk,
                                    m.d_kpu, m.steer, self.B, self.act, m.W, v0],
                            block_dim=m.fused_block, device=self.dev)
            return
        kf, _ = K.turn_kernels(m.dirs.M)            # (all the voxels at once: no slabs without points)
        wp.launch_tiled(kf, dim=(m.Nv, self.B),
                        inputs=[m.d_lidx, self.ybuf.f, m.d_vptr, m.d_sperm, m.d_edir, m.d_efw, m.d_conep, m.d_conei,
                                m.d_conew, xn], block_dim=K.TURN_BLOCK, device=self.dev)

    def bwd_turn(self, g, tgrid, n=None):
        m, K, wp = self.model, self.K, self.wp
        if m.points:
            from .geometry import PMF_THRESHOLD

            v0, v1 = m._vslab(n)
            if v1 <= v0:
                return
            _, kb_ = K.fused_kernels(m.dirs.M, self.bc)
            wp.launch_tiled(kb_, dim=(v1 - v0, self.nch()),
                            inputs=[m.d_vijk, m.d_rows, m.d_sf, m.d_w, float(PMF_THRESHOLD), m.d_qorder, m.d_qoff,
                                    m.d_qfrac, m.Q, m.d_qw, m.d_phi, m.d_lidx, m.d_eidxT, m.d_conep, m.d_conei_f,
                                    m.d_conew, self.alive, g, m.d_stopq, m.use_stop, tgrid, self.ybuf, m.d_omega,
                                    m.d_kpk, m.d_kpu, m.steer, self.B, m.W, v0],
                            block_dim=m.fused_block, device=self.dev)
            return
        _, kb_ = K.turn_kernels(m.dirs.M)
        wp.launch_tiled(kb_, dim=(m.Nv, self.B),
                        inputs=[m.d_eidxT, g.f, m.d_efw, self.alive, m.d_lptr, m.d_ldir, m.d_lzi, m.d_conep,
                                m.d_conei, m.d_conew, self.ybuf], block_dim=K.TURN_BLOCK, device=self.dev)

    def fwd_shift(self, x, n=None):
        m = self.model
        l0, l1 = (0, m.Lt) if n is None else (int(m.lslab[n]), int(m.lslab[n + 1]))
        if l1 > l0:
            self.wp.launch(self.K.fwd_shift_k, dim=(l1 - l0, self.B),
                           inputs=[m.d_lperm[l0:l1], m.d_ldir, m.d_lvox, m.d_lzi, x, m.d_eidx, m.d_vid, self.alive,
                                   m.d_vijk, m.d_gptr, m.d_land, m.d_A, m.d_cptr, m.d_cell, self.act, self.ybuf, m.W],
                           device=self.dev)

    def bwd_shift(self, g, tgrid, n=None):
        m = self.model
        p0, p1 = m._pslab(n)
        if p1 > p0:
            self.wp.launch(self.K.bwd_shift_k, dim=(p1 - p0, self.B),
                           inputs=[m.d_edir[p0:p1], m.d_evox[p0:p1], m.d_vijk, m.d_vid, self.alive, tgrid, m.d_gptr,
                                   m.d_land, m.d_AT, m.d_amass, m.d_cptr, m.d_cell, m.d_lidx, self.ybuf, self.act,
                                   g[p0:p1], m.W], device=self.dev)

    def fwd_core(self, x, prof=None):
        """A step's shifts and turns, in place, slab by slab."""
        NS = self.model.NS
        if NS == 1:
            self.fwd_shift(x)
            self._tick(prof, "shift")
            self.fwd_turn(x)
            self._tick(prof, "turn")
            return
        for n in range(NS + 1):
            if n < NS:
                self.fwd_shift(x, n)
                self._tick(prof, "shift")
            if n:
                self.fwd_turn(x, n - 1)
                self._tick(prof, "turn")

    def bwd_core(self, g, tgrid, prof=None):
        """A backward step's turns and shifts, in place, slab by slab."""
        NS = self.model.NS
        if NS == 1:
            self.bwd_turn(g, tgrid)
            self._tick(prof, "turn")
            self.bwd_shift(g, tgrid)
            self._tick(prof, "shift")
            return
        for n in range(NS + 1):
            if n < NS:
                self.bwd_turn(g, tgrid, n)
                self._tick(prof, "turn")
            if n:
                self.bwd_shift(g, tgrid, n - 1)
                self._tick(prof, "shift")

    def ring_zero(self, n=None):
        """Slab n's landings zeroed in the ring (all of the buffer without slabs)."""
        m = self.model
        if n is None or m.NS == 1:
            self.ybuf.zero_()
            return
        l0, l1 = int(m.lslab[n]), int(m.lslab[n + 1])
        if l1 > l0:
            self.wp.launch(self.K.ring_zero_k, dim=(l1 - l0, self.B), inputs=[self.ybuf, l0, m.W], device=self.dev)

    def launch(self, mode, bval=None, outv=None, n=None):
        """The launches (launch_k), all of them or slab n's faces."""
        m, K = self.model, self.K
        f0, f1 = (0, m.nfaces) if n is None else (int(m.fslab[n]), int(m.fslab[n + 1]))
        if f1 <= f0:
            return
        buf = self.ybuf if mode != K.LAUNCHED else self.wp.zeros((1, 1), dtype=K.vec10, device=self.dev)
        fa = [a[f0:f1] for a in (m.d_fvox, m.d_fgv, m.d_fax, m.d_fsg)]
        self.wp.launch(K.launch_k, dim=(f1 - f0, self.B),
                       inputs=[int(mode), *fa, self.alive, m.d_eidx, m.d_efw, m.d_omega,
                               self._none4 if bval is None else bval, m.d_lidx, m.d_lzi, buf, buf,
                               self._none4d if outv is None else outv, self.wp.vec3(*self.launch_dir), m.W],
                       device=self.dev)

    def launch_turn(self, bv, x):
        """The launches' walkers into their landings and their first turn, into x."""
        for n in [None] if self.model.NS == 1 else range(self.model.NS):
            self.ring_zero(n)
            self.launch(self.K.FORWARD, bval=bv, n=n)
            self.fwd_turn(x, n)

    def exit_tally(self, C, out):
        m = self.model
        self.wp.launch(self.K.exit_tally_k, dim=(m.P, self.B),
                       inputs=[C, m.d_edir, m.d_evox, m.d_vijk, m.d_vid, self.alive, m.d_gptr, m.d_amass, m.d_cptr,
                               m.d_cell, out], device=self.dev)

    def _exits(self, ex):
        """Where the channels' walkers ended, (B, V): leaving the domain (ex) and, with stop "interp",
        stopping at points inside it."""
        m = self.model
        out = ex.numpy().reshape(self.B, -1)
        if m.stop:
            out[:, m.lin] += self.ends.numpy()
        return out

    def picture(self, x, importance=False):
        """A state as volumes (B, X, Y, Z): each channel's walkers per voxel, or (importance) its
        fODF-weighted mean importance per voxel (a probability)."""
        m, wp = self.model, self.wp
        out = wp.zeros((self.B, m.Nv), dtype=wp.float32, device=self.dev)
        wp.launch(self.K.voxel_sum_k, dim=(m.P, self.B), inputs=[x, m.d_evox, m.d_efw, int(bool(importance)), out],
                  device=self.dev)
        vol = np.zeros((self.B,) + tuple(m.shape), np.float32)
        vol[(slice(None),) + tuple(m.ijk.T)] = np.maximum(out.numpy(), 0)
        return vol

    def _tick(self, prof, key):
        # profiling one step: wait for the device, add the time since the last tick to prof[key]
        if prof is not None:
            self.wp.synchronize_device(self.dev)
            now = time.perf_counter()
            if key:
                prof[key] = prof.get(key, 0.0) + now - prof["_t"]
            prof["_t"] = now

    @staticmethod
    def _profile_line(what, prof, step):
        parts = [f"{k} {1e3 * v:.1f} ms" for k, v in prof.items() if k != "_t"]
        log.info("  %s: step %d kernel by kernel (synchronized): %s", what, step, ", ".join(parts))

    def _subnormal_text(self, x):
        """Verbose: how many of a state's nonzero coefficients are subnormal floats (below 1.2e-38)."""
        red = self.wp.zeros(2, dtype=self.wp.float64, device=self.dev)
        self.wp.launch(self.K.subnormals_k, dim=(self.nblk, self.B), inputs=[x, self.nblk, red], device=self.dev)
        nz, sb = red.numpy()
        return (f"; subnormal: {sb / max(nz, 1.0):.1e} of the nonzero coefficients "
                f"({nz / (10.0 * self.model.P * self.B):.0%} nonzero)")

    # ---------------------------------------------------------- solves
    def launched(self):
        """Per channel and voxel next to the white matter: the walkers launched from it.  (B, V)."""
        out = self.wp.zeros((self.B,) + tuple(self.model.shape), dtype=self.wp.float64, device=self.dev)
        self.launch(self.K.LAUNCHED, outv=out)
        return out.numpy().reshape(self.B, -1)

    def forward(self, bvals=None, x0=None, what="forward", keep_sum=True, visits=False, targets=None, conn=None,
                vn=None, each=None):
        """The B forwards, each stepped until its walkers left are below tol of its launched.

        The walkers start launched from the voxels of ``bvals`` (B launch weights, (V,) or (X, Y,
        Z)), or already in the white matter: ``x0``, a state (P, B) on the device (overwritten: the
        walkers are stepped in place).  Returns (C: their walkers summed over the steps, (P, B) on
        the device; exits (B, V): where they ended; nsteps (B,); infos: per channel a dict, None
        for one with no walkers).

        ``keep_sum=False``: C is None and no second state is held: where the walkers leave is
        tallied step by step instead (the same sum, one state less on the device, a kernel more
        per step), and with ``visits`` the walkers per voxel too (info["visits"], (X, Y, Z): the
        same as the picture of C, summed step by step).
        ``targets``: per channel, (label, (V,) weights) pairs whose arrivals (walkers ending there,
        weighted) are logged on each progress line and, at the end, the steps by which
        ARRIVAL_SHARES of them had come (info["arrivals"]).
        ``conn`` (g, until, prune): the walkers' importance (a state (P, B), the backward of where
        they may end, known first): their expected arrivals x . g are tallied each step; until
        "ends": a channel stops when those still to come (in absolute value, state by state) are
        below tol x those expected at the start; prune > 0: a state's walkers are dropped when
        theirs are below prune x those expected.
        ``vn`` (P, B) float32, zeroed: each state's walkers summed over the steps in norm (|x| per
        step), the first state's too (the visits a backward's pruning is bounded by).
        ``each(n, x, C, left, took)``: called after the first state (n = 1) and after every step
        (n: the steps so far, the launch's first; x: the walkers, C: their sum so far; left (B,):
        each channel's walkers still in the white matter, of those launched; took (B,): the
        channels that took this step); the solve's movie frames are then its to record."""
        m, wp, K, dev, cfg = self.model, self.wp, self.K, self.dev, self.model.cfg
        from .galerkin import _Progress, _secs

        t0 = time.perf_counter()
        B, nblk, P = self.B, self.nblk, self.model.P
        self.ends.zero_()                           # (stop "interp": the first turn's stops count too)
        ex = wp.zeros((B,) + tuple(m.shape), dtype=wp.float64, device=dev)
        self.set_active(np.ones(B, bool))
        if x0 is None:
            x = self.state()                        # in place: the shift reads it into the landings first
            self.launch_turn(self.grids(bvals), x)  # the launches' first step, then their first turn
        else:
            x = x0
        C = self.state() if keep_sum else None
        vis = wp.zeros((B, m.Nv), dtype=wp.float32, device=dev) if visits and not keep_sum else None
        red = wp.zeros(B, dtype=wp.float64, device=dev)
        targets = None if not targets else [[(lab, np.asarray(tv, np.float64).ravel()) for lab, tv in ts
                                             if np.any(tv)] for ts in targets]
        hist = [[] for _ in range(B)]
        imp = None
        if conn is not None:
            imp = dict(g=conn[0], until=conn[1], prune=float(conn[2]),
                       cred=wp.zeros((B, 4), dtype=wp.float64, device=dev),
                       thr=wp.zeros(B, dtype=wp.float32, device=dev))
        by_ends = imp is not None and imp["until"] == "ends"

        def connect():      # cred = each channel's arrivals expected of x (kept, |kept|, dropped, |dropped|)
            imp["cred"].zero_()
            wp.launch(K.connect_k, dim=(nblk, B), inputs=[x, imp["g"], nblk, imp["thr"], imp["cred"]], device=dev)

        def sums():         # red = x's walkers; C += x, or x's walkers leaving into ex (and per voxel into vis)
            if vn is not None:
                wp.launch(K.norm_accum_k, dim=(P, B), inputs=[x, vn], device=dev)
            wp.launch(K.accum_k, dim=(nblk, B), inputs=[x, C if keep_sum else x, nblk, red, int(keep_sum)],
                      device=dev)
            if not keep_sum:
                self.exit_tally(x, ex)
                if vis is not None:
                    wp.launch(K.voxel_sum_k, dim=(P, B), inputs=[x, m.d_evox, m.d_efw, 0, vis], device=dev)

        def step(prof=None):
            self._tick(prof, None)
            red.zero_()
            self.fwd_core(x, prof)
            if imp is not None:
                connect()
                self._tick(prof, "importance")
            sums()
            self._tick(prof, "sum")

        sums()
        m1 = red.numpy().copy()
        on = m1 > 0
        if imp is not None:
            connect()                               # (thr 0: nothing dropped)
            cr = imp["cred"].numpy()
            imp.update(expected=cr[:, 0].copy(), to_come=cr[:, 0].copy(), to_come_abs=cr[:, 1].copy(),
                       dropped=np.zeros(B), dropped_abs=np.zeros(B))
            imp["thr"].assign((imp["prune"] * np.abs(imp["expected"])).astype(np.float32))
        nsteps = np.ones(B, np.int64)
        left = np.where(on, 1.0, 0.0)               # what each channel's stopping reads
        mass = left.copy()                          # its walkers left, of those launched
        many = f"{B} channels, {int(on.sum())} with walkers: " if B > 1 else ""
        if on.any():
            log.info("  %s: %s%.4g walkers in the white matter after their first step (%s)%s; stepping %suntil fewer "
                     "than %g of %s%s", what, many, float(m1.sum()), _secs(time.perf_counter() - t0),
                     f", {float(imp['expected'].sum()):.4g} arrivals expected" if imp is not None else "",
                     "each " if B > 1 else "", cfg.tol,
                     "those are to come" if by_ends else "its walkers are left" if B > 1 else "them are left",
                     f", dropping a state's walkers below {imp['prune']:g} of the expected arrivals"
                     if imp is not None and imp["prune"] else "")
        movie = m.movie if each is None else None
        if movie is not None:
            movie.begin("forward", what)
            movie.add(1, self.picture(x)[0])
        if each is not None:
            each(1, x, C, left, np.ones(B, bool))
        self.set_active(on)
        graphs = {0: None, 1: None}
        cur = [x]                                   # (the state, for the progress lines; let go with x)

        def extra(step_):
            txt = ""
            if targets:
                arr = self._arrived(ex, C, targets)
                for c in range(B):
                    hist[c].append((step_, arr[c]))
                txt += "; arrived " + (", ".join(f"{lab} {a:.4g}" for (lab, _), a in zip(targets[0], arr[0]))
                                       if B == 1 else f"{sum(sum(a) for a in arr):.4g} in the channels' targets")
            if imp is not None:
                e = np.maximum(np.abs(imp["expected"]), 1e-300)
                txt += (f"; walkers left {mass.max():.1e}" if by_ends else
                        f"; arrivals to come {(imp['to_come_abs'] / e).max():.1e} of those expected")
                if imp["prune"]:
                    txt += f", dropped {(imp['dropped_abs'] / e).max():.1e} of them"
            if B > 1:
                txt += f"; {int(on.sum())} of {B} channels still stepping"
            if m.verbose:
                txt += self._subnormal_text(cur[0])
            return txt

        prog = _Progress(what, m.log_every, tol=cfg.tol,
                         label=("arrivals to come {:.1e} of those expected" if by_ends else
                                "walkers left {:.1e} of those launched") if B == 1 else
                         "the slowest's walkers left {:.1e} of those launched")
        n = 1
        converged = np.ones(B, bool)
        while on.any():
            if n >= cfg.max_steps:
                converged[on] = False
                nsteps[on] = n
                break
            if m.verbose and n in PROFILE_STEPS:    # the time per kernel: early (few voxels active) and later
                prof = {}
                step(prof)
                self._profile_line(what, prof, n + 1)
            else:
                m._replay(graphs, 0, step)
            n += 1
            r = red.numpy()
            mass[on] = r[on] / m1[on]
            left[on] = mass[on]
            if imp is not None:
                cr = imp["cred"].numpy()
                imp["to_come"], imp["to_come_abs"] = cr[:, 0].copy(), cr[:, 1].copy()
                imp["dropped"] += cr[:, 2]
                imp["dropped_abs"] += cr[:, 3]
                if by_ends:
                    left[on] = (cr[:, 1] / np.where(imp["expected"] != 0, np.abs(imp["expected"]), 1.0))[on]
            if not np.all(np.isfinite(left[on])):
                raise RuntimeError(f"{what}: the walkers' mass is not finite (step {n})")
            took = on
            done = on & (left < cfg.tol)
            nsteps[done] = n
            on = on & ~done
            prog.step(n, float(left[took].max()), extra)
            if each is not None:
                each(n, x, C, left, took)
            if movie is not None and movie.want(n):
                movie.add(n, self.picture(x)[0], f", walkers left {left[0]:.1e}")
            self.set_active(on)
        if movie is not None:
            movie.end()
        x = None                                    # (the walkers: their sum C holds what is left to tally)
        del cur[:]
        if keep_sum:
            self.exit_tally(C, ex)
        exits = self._exits(ex)
        vols = None
        if vis is not None:
            vols = np.zeros((B,) + tuple(m.shape), np.float32)
            vols[(slice(None),) + tuple(m.ijk.T)] = np.maximum(vis.numpy(), 0)
        sec = time.perf_counter() - t0
        infos = []
        for c in range(B):
            if not m1[c] > 0 and exits[c].sum() <= 0:
                infos.append(None)
                continue
            info = dict(steps=int(nsteps[c]), converged=bool(converged[c]), launched_mass=float(m1[c]),
                        remaining=float(left[c]), seconds=round(sec, 2), ms_per_step=round(1e3 * sec / n, 2),
                        batched=B)
            if targets and targets[c]:
                final = [float(exits[c] @ tv) for _, tv in targets[c]]
                _log_arrivals(what, targets[c], [h for h in hist[c] if h[0] < nsteps[c]] + [(int(nsteps[c]), final)],
                              final, int(nsteps[c]), info)
            if imp is not None:
                e = abs(imp["expected"][c]) or 1.0
                info["importance"] = dict(until=imp["until"], prune=imp["prune"],
                                          expected_arrivals=float(imp["expected"][c]),
                                          to_come=float(imp["to_come"][c]), to_come_abs=float(imp["to_come_abs"][c]),
                                          dropped=float(imp["dropped"][c]), dropped_abs=float(imp["dropped_abs"][c]),
                                          walkers_left=float(mass[c]))
                log.info("  %s: of the %.4g arrivals expected, %.1e still to come at the last step%s", what,
                         imp["expected"][c], imp["to_come_abs"][c] / e,
                         f", {imp['dropped_abs'][c] / e:.1e} dropped with their walkers "
                         f"({imp['dropped'][c] / e:.1e} signed)" if imp["prune"] else "")
            if vols is not None:
                info["visits"] = vols[c]
            infos.append(info)
        if not any(i is not None for i in infos):
            log.info("  %s: no walkers launched", what)
            return C, exits, nsteps, infos
        log.info("  %s: %s%d steps in %s (%.1f ms/step%s); %s walkers left the white matter", what,
                 f"{B} channels, " if B > 1 else "", n, _secs(sec), 1e3 * sec / n,
                 f": {1e3 * sec / n / B:.2f} per channel" if B > 1 else "",
                 np.array2string(exits.sum(1), precision=3, separator=", ") if B > 1 else f"{exits.sum():.3g}")
        if not converged.all():
            log.warning("%s: %d channel(s) still had walkers in the white matter after %d steps (%.1e of them at "
                        "most; --galerkin-max-steps); they may circulate where they rarely leave", what,
                        int((~converged).sum()), n, float(left[~converged].max()))
        return C, exits, nsteps, infos

    def _arrived(self, ex, C, targets):
        """Per channel, the walkers that have ended so far in each of its targets: where they left
        (ex, and the points they stopped at) or, given C (their sum over the steps so far), where
        C's leave in their next step."""
        sc = ex
        if C is not None:
            sc = self.wp.clone(ex)
            self.exit_tally(C, sc)
        out = self._exits(sc)
        return [[float(out[c] @ tv) for _, tv in targets[c]] for c in range(self.B)]

    def backward(self, tgrid, nsteps, what="backward", checkpoints=None, prune=None, preview=None):
        """The B backwards: channel c's importance of each state -- what a walker there is worth at
        the end (tgrid[c]: per voxel it may leave into; ``grids``) within nsteps[c] steps: its
        forward's transpose.  ``checkpoints`` {step: fn(g)}: fn called with the importance after
        that many steps (every channel at that many, or at its own nsteps if fewer).  ``prune``
        (vn, share, expected): each step drops a state's importance where |g| x vn (vn (P, B) or
        (P, 1): a forward's visits there, summed over its steps in norm) is below share x
        expected[c] (that forward's arrivals here); what it was worth to that forward is at most
        the sum of those products (info["prune"]).  ``preview`` (g -> volume): the bundle so far
        from the importance at a step, drawn below it in the movie.  Returns (g: (P, B) on the
        device; infos: a dict per channel)."""
        m, wp, K, dev = self.model, self.wp, self.K, self.dev
        from .galerkin import _Progress, _secs

        t0 = time.perf_counter()
        B = self.B
        nsteps = np.asarray(nsteps, np.int64).reshape(B)
        N = int(nsteps.max()) if B else 0
        g = self.state()                            # in place: the turn reads it into the landings first
        graphs = {0: None, 1: None}
        pr = None
        if prune is not None:
            vn, share, expected = prune
            expected = np.broadcast_to(np.asarray(expected, np.float64), (B,))
            pr = (vn, wp.array((float(share) * expected).astype(np.float32), dtype=wp.float32, device=dev),
                  wp.zeros(B, dtype=wp.float64, device=dev))
        log.info("  %s: %s%s steps (%sas many as %s forward took)%s", what, f"{B} channels, " if B > 1 else "",
                 f"{int(nsteps.min())} to {N}" if B > 1 and nsteps.min() < N else N, "each " if B > 1 else "",
                 "its" if B > 1 else "the", f", dropping a state's importance below {float(prune[1]):g} of the "
                 f"arrivals" if pr else "")

        def step(prof=None):
            self._tick(prof, None)
            self.bwd_core(g, tgrid, prof)
            if pr is not None:
                wp.launch(K.bwd_prune_k, dim=(self.nblk, B), inputs=[g, pr[0], self.nblk, pr[1], pr[2]], device=dev)
                self._tick(prof, "prune")

        prog = _Progress(what, m.log_every, total=N)
        movie = m.movie
        if movie is not None:
            movie.begin("backward", what, total=N)
        for it in range(N):
            self.set_active(it < nsteps)
            if m.verbose and it + 1 in PROFILE_STEPS:
                prof = {}
                step(prof)
                self._profile_line(what, prof, it + 1)
            else:
                m._replay(graphs, 0, step)
            if checkpoints and it + 1 in checkpoints:
                checkpoints[it + 1](g)
            if it % 16 == 15 or m.verbose:
                wp.synchronize_device(dev)          # so that the progress lines tell the truth
                prog.step(it + 1, extra=(lambda _n: self._subnormal_text(g)) if m.verbose else None)
            if movie is not None and (movie.want(it + 1) or (preview is not None and it + 1 == N)):
                rows = [("backward", self.picture(g, True)[0])]     # (the last step too: the bundle itself)
                if preview is not None:
                    rows.append(("sofar", preview(g)))
                movie.add_rows(it + 1, rows)
        wp.synchronize_device(dev)
        if movie is not None:
            movie.end()
        sec = time.perf_counter() - t0
        infos = [dict(steps=int(nsteps[c]), seconds=round(sec, 2), ms_per_step=round(1e3 * sec / max(N, 1), 2),
                      batched=B) for c in range(B)]
        if pr is not None:
            dropped = pr[2].numpy()
            for c in range(B):
                infos[c]["prune"] = dict(share=float(prune[1]), expected_arrivals=float(expected[c]),
                                         dropped_bound=float(dropped[c]))
                log.info("  %s: importance dropped worth at most %.1e of the %.4g arrivals", what,
                         dropped[c] / max(abs(float(expected[c])), 1e-300), float(expected[c]))
        log.info("  %s: %s%d steps in %s (%.1f ms/step%s)", what, f"{B} channels, " if B > 1 else "", N, _secs(sec),
                 1e3 * sec / max(N, 1), f": {1e3 * sec / max(N, 1) / B:.2f} per channel" if B > 1 else "")
        return g, infos

    def pair(self, bvals, tgrid, what="pair", targets=None, each=None):
        """The forwards and their backwards together, a step of each in turn: the same solves as
        forward, then backward with as many steps as each forward took (a step of the backward per
        step of the forward, for the channels that took it).  ``each(n, x, C, g, left)``: after
        every step of both (the bundle so far can be made there: finish on C and g).  Returns
        (forward's result; g; the backwards' infos)."""
        m = self.model
        t0 = time.perf_counter()
        g = self.state()
        graphs = {0: None, 1: None}

        def bstep():
            self.bwd_core(g, tgrid)

        def both(n, x, C, left, took):
            self.set_active(took)
            m._replay(graphs, 0, bstep)
            if each is not None:
                each(n, x, C, g, left)

        fw = self.forward(bvals, what=what, targets=targets, each=both)
        self.wp.synchronize_device(self.dev)
        sec = time.perf_counter() - t0
        return fw, g, [dict(steps=int(s), interleaved=True, seconds=round(sec, 2), batched=self.B) for s in fw[2]]

    def finish(self, g, tgrid, C=None, pairs=None, rho=None, vox=None, launches=True):
        """After the backwards: per channel, its launched walkers' worth per launch voxel (B, V)
        (``launches``; else None); and given ``pairs`` (pf, pb, slot, sign, vslot, vsign: int /
        float arrays, one entry per (forward, backward) pair), the pairs' densities: forward channel
        pf of C under backward channel pb's importance, times sign, into rho[slot] ((R, M, Nv)
        float32 on the device) and/or vox = (dens (R', Nv) float32, cur (R', Nv) vec3) at vslot,
        times vsign too."""
        m, wp, K, dev = self.model, self.wp, self.K, self.dev
        reach = wp.zeros((self.B,) + tuple(m.shape), dtype=wp.float64, device=dev) if launches else None
        dens = None
        if pairs is not None and len(pairs[0]):
            pf, pb, slot, sign, vslot, vsign = pairs

            def put(a, dt):
                return wp.array(np.ascontiguousarray(a), dtype=dt, device=dev)

            q = [put(np.asarray(pf, np.int32), wp.int32), put(np.asarray(pb, np.int32), wp.int32),
                 put(np.asarray(slot, np.int32), wp.int32), put(np.asarray(sign, np.float32), wp.float32)]
            qv = [put(np.asarray(vslot, np.int32), wp.int32), put(np.asarray(vsign, np.float32), wp.float32)]
            none3 = wp.zeros((1, 1, 1), dtype=wp.float32, device=dev)
            none2 = wp.zeros((1, 1), dtype=wp.float32, device=dev)
            nonev = wp.zeros((1, 1), dtype=wp.vec3, device=dev)
            NQ = len(pf)

            def dens(n):
                p0, p1 = m._pslab(n)
                if p1 <= p0:
                    return
                wp.launch(K.density_k, dim=(p1 - p0, NQ),
                          inputs=[m.d_edir[p0:p1], m.d_evox[p0:p1], m.d_vijk, m.d_vid, self.alive, tgrid, m.d_gptr,
                                  m.d_land, m.d_cptr, m.d_cell, m.d_Wc, m.d_Bc, m.d_lidx, C[p0:p1], self.ybuf, *q,
                                  m.d_omega, int(rho is not None), none3 if rho is None else rho,
                                  int(vox is not None), *qv, none2 if vox is None else vox[0],
                                  nonev if vox is None else vox[1], m.W], device=dev)
        # slab by slab: turn n, its launches' worth, then slab n - 1's density
        for n in [None] if m.NS == 1 else range(m.NS + 1):
            if n is None or n < m.NS:
                self.bwd_turn(g, tgrid, n)
                if launches:
                    self.launch(K.REACH, outv=reach, n=n)
            if dens is not None and (n is None or n):
                dens(None if n is None else n - 1)
        return reach.numpy().reshape(self.B, -1) if launches else None


def _log_arrivals(what, targets, hist, final, nsteps, info):
    """Per target: the step (of those logged) from which on each of ARRIVAL_SHARES of its final
    arrivals had come (the coefficients are signed: the tally can overshoot before it settles)."""
    rows = []
    logged = [n for n, _ in hist]
    every = f"~{np.diff(logged).mean():.0f}" if len(logged) > 1 else "?"
    for i, (label, _) in enumerate(targets):
        fin = final[i]
        by = []
        for q in ARRIVAL_SHARES:                # the logged step from which on they stay at the share
            below = [j for j, (_, a) in enumerate(hist) if not a[i] >= q * fin]
            by.append(hist[below[-1] + 1][0] if below and below[-1] + 1 < len(hist) else
                      (hist[0][0] if not below else nsteps))
        rows.append(dict(target=label, arrived=fin, steps_by_share=dict(zip(map(str, ARRIVAL_SHARES), by)),
                         logged_at=logged))
        log.info("  %s: %.4g arrived in %s; %s of them by step %s (of %d; logged every %s steps)", what, fin,
                 label, "/".join(f"{100 * q:g}%" for q in ARRIVAL_SHARES), "/".join(str(b) for b in by), nsteps,
                 every)
    info["arrivals"] = rows


# -------------------------------------------------------------------- memory
def channel_bytes(model):
    """Device bytes a channel needs at the peak: forward, its walkers, their sum and its share of
    the landings' buffer (the model's ring: W rows); backward, the sum (kept for the densities),
    the importance and the buffer -- the same; and its volumes (where its walkers end, its launch
    and its worth)."""
    return 40.0 * (2.0 * model.P + model.W) + 16.0 * model.V + (8.0 * model.Nv if model.stop else 0.0)


def budget(model):
    """Device bytes a batch may take: MEM_SHARE of the free memory (on the CPU: no limit)."""
    from .galerkin import _settled_free

    return MEM_SHARE * _settled_free(model.dev) if model.dev.is_cuda else float("inf")


# -------------------------------------------------------------------- bundles
def _plan(model, spec):
    """A bundle's solves: its rounds (avoid set x end kind) with their launch voxels, worth, sign
    and avoid mask.  ``spec``: name; include, a list of masks; exclude, start, end: masks or None;
    optionally ``launch`` (a mask: walkers launched only from the end voxels in it) and
    ``launch_dir`` (a vector in voxel axes: only in the directions along it)."""
    from itertools import combinations

    from .solve import _endpoint_kinds

    V = model.V

    def flat(a):
        return None if a is None else np.asarray(a, bool).ravel()

    exc = flat(spec.get("exclude"))
    exc = np.zeros(V, bool) if exc is None else exc
    inc = [flat(a) for a in spec.get("include", ())]
    a_valid = model.valid & ~exc
    kinds, coup, rule = _endpoint_kinds(a_valid, flat(spec.get("start")), flat(spec.get("end")))
    nK = len(kinds)
    only = flat(spec.get("launch"))
    ld = spec.get("launch_dir")
    ld = (0.0, 0.0, 0.0) if ld is None else tuple(float(v) for v in ld)
    if only is not None or any(ld):
        rule += "; launched " + ("only from the launch ROI" if only is not None else "") + \
            (("," if only is not None else "") + " in directions along ({:.2f}, {:.2f}, {:.2f})".format(*ld)
             if any(ld) else "")
    launch_ok = [k if only is None else k & only for k in kinds]
    subsets = [T for r in range(len(inc) + 1) for T in combinations(range(len(inc)), r)]
    rounds = []
    for T in subsets:
        avoid = exc.copy()
        for i in T:
            avoid |= inc[i]
        kb = np.stack([k & ~avoid for k in kinds])
        for k in range(nK):
            kl = kb[k] & launch_ok[k]               # the end voxels walkers are launched from
            if not kl.any():
                continue
            tv = (coup[k][:, None] * kb).sum(0)     # what ending in each voxel is worth
            rounds.append(dict(T=T, k=k, sign=(-1.0) ** len(T), avoid=avoid, kl=kl, tv=tv))
    return dict(name=spec["name"], exc=exc, a_valid=a_valid, nK=nK, rule=rule, subsets=subsets, rounds=rounds,
                n_inc=len(inc), only=only, launch_dir=ld,
                kind_sizes=[int((k & ~exc).sum()) for k in launch_ok])


def density_bytes(model):
    """Device bytes a bundle's density takes while its group is solved (bundles): an (directions,
    voxels) array, and with model.flowlines its current and density per voxel."""
    return 4.0 * model.dirs.M * model.Nv + (16.0 * model.Nv if model.flowlines else 0.0)


def plan_groups(model, rounds, max_batch=None, max_bundles=None):
    """bundles' groups for bundles of ``rounds`` rounds each, in order: [(their indices, channels a
    batch)].  A group takes bundles while their densities and its channels (at most ``max_batch``,
    default CAP, and no more than its rounds) fit in budget(model) -- at least one bundle -- and,
    with ``max_bundles``, no more than that many bundles."""
    per, dens_bytes, room = channel_bytes(model), density_bytes(model), budget(model)
    cap = int(max_batch or CAP)
    groups, b = [], 0
    while b < len(rounds):
        grp, n = [], 0
        while b < len(rounds):
            k = int(rounds[b])
            if grp and (n + k > cap or (len(grp) + 1) * dens_bytes + min(cap, n + k) * per > room
                        or (max_bundles and len(grp) >= max_bundles)):
                break
            grp.append(b)
            n += k
            b += 1
        nch = max(1, min(cap, n, int((room - len(grp) * dens_bytes) // per) if np.isfinite(room) else cap))
        groups.append((grp, nch))
    return groups


def bundles(model, specs, max_batch=None, bc=None):
    """Each of ``specs``' bundles (a TransportResult each, in order), with as many bundles' solves
    batched as fit: every round of a bundle (avoid set x end kind) is a channel, a batch's
    forwards are stepped together and then its backwards.  Bundles go in groups whose densities
    (one (directions, voxels) array each, on the device until the group is done) and channels fit
    in budget(model); ``max_batch``: channels in a batch at most (default CAP).  A group's rounds
    are its batches (a bundle's may be in several).  With model.flowlines each bundle's current
    is in model.flows[name] (Galerkin._flow's).

    With model.movie, model.live_view or model.interleave, one bundle and one round a batch (they
    show a forward and its backward at a time): the movie records each solve, and interleaved,
    each forward and its backward go a step of each in turn, the bundle so far drawn in the live
    view and the movie (three rows a frame: the walkers, the importance, the bundle so far)."""
    if not specs:
        return []
    one = model.interleave or model.movie is not None or model.live_view is not None
    plans = [_plan(model, s) for s in specs]
    out = [None] * len(specs)
    model.flows, model.flow = {}, None
    for ld in dict.fromkeys(p["launch_dir"] for p in plans):        # (a launch direction is a batch's)
        idx = [i for i, p in enumerate(plans) if p["launch_dir"] == ld]
        groups = plan_groups(model, [len(plans[i]["rounds"]) for i in idx], max_batch=1 if one else max_batch)
        if len(specs) > 1:
            log.info("channels: %d bundles in %d group(s) (rounds: %s; at most %d channels a batch)", len(idx),
                     len(groups), ", ".join(str(len(plans[i]["rounds"])) for i in idx), max(n for _, n in groups))
        for grp, nch in groups:
            _bundle_batch(model, [plans[idx[b]] for b in grp], [idx[b] for b in grp], out, bc, nch, ld)
    return out


def _so_far(model, bt, tmp, rho, C, g, tg, pairs, part, good):
    """The bundle so far, mid-solve: finish on the forwards' walkers summed so far (C) and their
    backwards' importance so far (g), added to the finished rounds' density (rho, untouched) in a
    copy (tmp: a one-item list holding it).  Returns (the density per voxel of the batch's first
    bundle, (X, Y, Z) float32 >= 0; its expected streamlines: ``good``, the finished rounds', and
    these rounds' so far)."""
    wp = model.wp
    if tmp[0] is None:
        tmp[0] = wp.empty_like(rho)
    wp.copy(tmp[0], rho)
    reach = bt.finish(g, tg, C=C, pairs=pairs, rho=tmp[0])
    i = part[0][0]
    vox = wp.zeros(model.Nv, dtype=wp.float64, device=model.dev)
    wp.launch(model.K.rho_voxels_k, dim=model.Nv, inputs=[tmp[0], i, vox], device=model.dev)
    vol = np.zeros(model.V, np.float32)
    vol[model.lin] = np.clip(vox.numpy(), 0, None)
    expected = float(good[i].sum() + sum(r["sign"] * (r["kl"] * reach[c]).sum()
                                         for c, (j, r) in enumerate(part) if j == i))
    return vol.reshape(model.shape), expected


def _bundle_batch(model, plans, idx, out, bc, nch, launch_dir):
    from .galerkin import TransportResult, _LiveSolve, _settled_free, visitation_odf

    wp, dev, dirs = model.wp, model.dev, model.dirs
    V, M, t0 = model.V, dirs.M, time.time()
    chans = [(i, r) for i, p in enumerate(plans) for r in p["rounds"] if r["tv"].any()]
    names = ", ".join(p["name"] for p in plans)
    # each bundle's launched walkers (its exclusions, its launch ROI)
    lb = Batch(model, len(plans), avoid=[p["exc"] for p in plans], bc=bc, launch_dir=launch_dir)
    launched = lb.launched()
    lb.release()
    for i, p in enumerate(plans):
        if p["only"] is not None:
            launched[i] = launched[i] * p["only"]
        log.info("%s: %s; %d include ROI(s) -> %d avoid set(s) x %d end kind(s): %d round(s) (a forward and a "
                 "backward each) on %s%s", p["name"], p["rule"], p["n_inc"], len(p["subsets"]), p["nK"],
                 sum(1 for j, _ in chans if j == i), dev,
                 f" ({_settled_free(dev) / 1e9:.1f} of {float(dev.total_memory) / 1e9:.1f} GB free)"
                 if dev.is_cuda else "")
    rho = wp.zeros((len(plans), M, model.Nv), dtype=wp.float32, device=dev)
    # flowlines: the bundle's current, every round's (with its sign), each pointed from the smaller
    # end to the other: the rounds launched from the other end flow the other way
    flow = [int(np.argmin(p["kind_sizes"])) if model.flowlines and p["nK"] == 2 else None for p in plans]
    cur = None
    if any(f is not None for f in flow):
        dens_v = wp.zeros((len(plans), model.Nv), dtype=wp.float32, device=dev)
        cur = wp.zeros((len(plans), model.Nv), dtype=wp.vec3, device=dev)
    ends = [np.zeros(V) for _ in plans]
    good = [np.zeros(V) for _ in plans]
    check = [[] for _ in plans]
    solves = [[] for _ in plans]
    flow_ends = [None] * len(plans)
    movie, view = model.movie, model.live_view
    sol = _LiveSolve(plans[0]["name"], len(chans), model.cfg.tol) if view is not None else None
    tmp = [None]                                    # (the bundle so far: a copy of the density)
    for a0 in range(0, len(chans), nch):            # the group's rounds, nch channels a batch
        part = chans[a0:a0 + nch]
        B = len(part)
        if B == 1:
            i, r = part[0]
            label = (f"[{a0 + 1}/{len(chans)}] {plans[i]['name']}"
                     + (f" avoiding include {', '.join(str(t + 1) for t in r['T'])}" if r["T"] else "")
                     + f", end kind {r['k'] + 1}/{plans[i]['nK']}")
            fwd, bwd, both = label + " forward", label + " backward", label + " forward and backward together"
        else:
            tag = f" ({a0 // nch + 1} of {-(-len(chans) // nch)})" if len(chans) > nch else ""
            fwd, bwd, both = (f"{names}: {B} {w} together{tag}" for w in ("forwards", "backwards", "pairs"))
        bt = Batch(model, B, avoid=[r["avoid"] for _, r in part], bc=bc, launch_dir=launch_dir)
        try:
            kls = [r["kl"] for _, r in part]
            tg = bt.grids([r["tv"] for _, r in part])
            targets = [[("partner ROIs", r["tv"])] for _, r in part]
            ar = np.arange(B)
            fsign = np.array([1.0 if flow[i] is None or r["k"] == flow[i] else -1.0 for i, r in part])
            pairs = (ar, ar, [i for i, _ in part], [r["sign"] for _, r in part], [i for i, _ in part], fsign)

            def so_far(C, g, bt=bt, tg=tg, pairs=pairs, part=part):
                return _so_far(model, bt, tmp, rho, C, g, tg, pairs, part, good)

            if model.interleave:
                def each(n, x, C, g, left, bt=bt, a0=a0, so_far=so_far):
                    if sol is not None:
                        sol.at(a0, n, float(left.max()), lambda: so_far(C, g))
                        view.update(sol)
                    if movie is not None and (n == 1 or movie.want(n)):
                        movie.add_rows(n, [("forward", bt.picture(x)[0]), ("backward", bt.picture(g, True)[0]),
                                           ("sofar", so_far(C, g)[0])], f", walkers left {float(left.max()):.1e}")

                if movie is not None:
                    movie.begin("interleaved", both)
                (C, exits, nst, inf_f), g, inf_b = bt.pair(kls, tg, both, targets, each)
                if movie is not None:
                    if inf_f[0] is not None:
                        movie.tail = [("visits", bt.picture(C)[0]), ("backward", bt.picture(g, True)[0])]
                    movie.end()
            else:
                C, exits, nst, inf_f = bt.forward(kls, what=fwd, targets=targets)
                # the movie's bottom row: the bundle so far, from all of the forward's walkers (held
                # anyway, for the density) and the importance at each step: exact, and the bundle
                # itself at the last step
                g, inf_b = bt.backward(tg, nst, what=bwd, preview=None if movie is None else
                                       (lambda g_, C=C, so_far=so_far: so_far(C, g_)[0]))
            reach = bt.finish(g, tg, C=C, pairs=pairs, rho=rho, vox=None if cur is None else (dens_v, cur))
            del g, C, tg
        finally:
            bt.release()
        for c, (i, r) in enumerate(part):
            if inf_f[c] is None:
                continue
            from_k = r["kl"] * reach[c]             # walkers launched in kind k that end in a partner ...
            into = r["tv"] * exits[c]               # ... counted where they end
            ends[i] += r["sign"] * (from_k + into)
            good[i] += r["sign"] * from_k
            a, bb = from_k.sum(), into.sum()
            check[i].append(abs(a - bb) / max(abs(a), abs(bb), 1e-300))
            solves[i].append(dict(avoid=[t + 1 for t in r["T"]], kind=r["k"] + 1, forward=inf_f[c],
                                  backward=inf_b[c]))
            if flow[i] is not None and r["k"] == flow[i] and not r["T"]:
                flow_ends[i] = (r["tv"], r["kl"])
    rho_all = rho.numpy()
    cur_h = None if cur is None else cur.numpy().astype(np.float64)
    rho = tmp[0] = None
    sec = round(time.time() - t0, 1)
    for i, p in enumerate(plans):
        rho_h = rho_all[i].T
        dens = rho_h.sum(1, dtype=np.float64)
        expected = float(good[i].sum())
        density = np.zeros(V, np.float32)
        density[model.lin] = np.clip(dens, 0, None)
        fl = None
        if flow[i] is not None and flow_ends[i] is not None:
            fl = model._flow(cur_h[i], density, *flow_ends[i], p["name"])
            if p["rule"].startswith("one end in start, the other in end"):
                fl["toward"] = ("end", "start")[flow[i]]
        odf_ijk, odf_coef = visitation_odf(dirs, model.ijk, rho_h, dens)
        seed = np.divide(good[i], launched[i], out=np.zeros(V), where=launched[i] > 0)
        info = dict(model="fixed-step walkers, Lagrange-Galerkin (mpat.galerkin): a quadratic density per voxel "
                          "and direction", config=model.cfg.key(), endpoint_rule=p["rule"],
                    step_mm=model.smm, white_matter_voxels=model.Nv,
                    expected_bundle_streamlines=expected, launched_walkers=float((launched[i] * p["a_valid"]).sum()),
                    endpoint_mass_check=float(ends[i].sum() / max(2 * expected, 1e-300)),
                    transport_identity=float(max(check[i]) if check[i] else 0.0),
                    n_solves=int(2 * len(solves[i])), n_columns=p["nK"],
                    sweeps=int(sum(s["forward"]["steps"] + s["backward"]["steps"] for s in solves[i])),
                    solves=solves[i], tolerance=model.cfg.tol,
                    negative_mass_before_clip=dict(density=float(-dens[dens < 0].sum()),
                                                   endpoints=float(-ends[i][ends[i] < 0].sum())),
                    seconds=sec, batched_with=[q["name"] for q in plans if q is not p])
        if model.interleave:
            info["interleaved"] = True
        if fl is not None and "toward" in fl:
            info["current_toward"] = fl["toward"]
        log.info("%s: %.3g expected walkers in the bundle (of %.3g launched); endpoint check %.4f, transport identity "
                 "%.1e; %d steps in %.0fs", p["name"], expected, info["launched_walkers"],
                 info["endpoint_mass_check"], info["transport_identity"], info["sweeps"], sec)
        shape = model.shape
        if sol is not None:
            sol.finish(density.reshape(shape), expected)
            view.update(sol)
        out[idx[i]] = TransportResult(p["name"], density.reshape(shape),
                                      np.clip(ends[i], 0, None).astype(np.float32).reshape(shape),
                                      np.clip(seed, 0, 1).astype(np.float32).reshape(shape), odf_ijk, odf_coef, info)
        model.flows[p["name"]] = fl


# -------------------------------------------------------------------- connectomes
def _names(ids, idx):
    """Channels idx's labels, for the logs."""
    v = [ids[i] for i in idx]
    if len(v) == 1:
        return f"label {v[0]}"
    if v == list(range(v[0], v[0] + len(v))):
        return f"labels {v[0]}-{v[-1]}"
    return "labels " + ", ".join(map(str, v)) if len(v) <= 6 else f"{len(v)} labels"


def connectome(model, labels, densities=False, what="connectome", max_batch=None, bc=None):
    """Every pair of labels as a bundle -- start: the valid end voxels labelled i, end: those
    labelled j, nothing excluded -- from one forward and one backward per label instead of two of
    each per pair.  A pair's bundle launches from each end and weighs its walkers by the backward
    of the other within the forward's steps; the forward from i does not depend on j, nor the
    backward of j on i, so the backward of j stepped once serves every i: at each forward's step
    count (a checkpoint) the importance then is the pair's.  The result is each pair's bundle as
    bundles gives it (up to the order of floating-point sums).  The labels' forwards go in
    batches of n channels, and after each batch the backwards of all the labels in batches of n
    (n: as many as fit in budget(model), at most ``max_batch``, default CAP; with R <= n, one
    batch of each).

    ``labels``: (X, Y, Z) ints, 0 none.  Returns a dict: labels (R,); expected (R, R): each pair's
    expected walkers in the bundle (both ends' launches, as expected_bundle_streamlines; 0 on the
    diagonal); launched_to (R, R): [i, j] the walkers launched from i that end in j (by the
    backward of j; expected = launched_to + its transpose); arrivals (R, R): the same counted where
    the forward's walkers end (= launched_to up to tol: the transport identity, check); steps (R,);
    with ``densities``, density {(i, j): (X, Y, Z) float32} (path length of the pair's walkers per
    voxel, i < j) and flow {(i, j): the dict mpat.flowlines takes (Galerkin._flow), the current
    from the smaller end}."""
    wp, dev = model.wp, model.dev
    t0 = time.time()
    lab = np.asarray(labels).reshape(model.shape)
    ids = [int(v) for v in np.unique(lab) if v > 0]
    flat = lab.ravel()
    rois = [model.valid & (flat == v) for v in ids]
    keep = [i for i, r in enumerate(rois) if r.any()]
    if len(keep) < len(ids):
        log.warning("%s: labels with no valid end voxel left out: %s", what, [ids[i] for i in range(len(ids))
                                                                             if i not in keep])
    ids, rois = [ids[i] for i in keep], [rois[i] for i in keep]
    R = len(ids)
    if R < 2:
        raise ValueError(f"{what}: fewer than 2 labels with valid end voxels")
    V = model.V
    launched_to = np.zeros((R, R))
    arrivals = np.zeros((R, R))
    steps = np.zeros(R, np.int64)
    dens_pairs, cur_pairs = {}, {}
    # channels a batch: a forward batch's sums (C) and a backward batch fit together, and with
    # densities, the pairs' of the two (16 bytes a voxel each)
    room, per = budget(model), channel_bytes(model)
    n = min(R, int(max_batch or CAP))
    while n > 1 and n * per + (n * n * 16.0 * model.Nv if densities else 0.0) > room:
        n -= 1
    chunks = [list(range(a, min(R, a + n))) for a in range(0, R, n)]
    log.info("%s: %d labels, %d a batch: %d forward batch(es), after each %d backward batch(es)", what, R, n,
             len(chunks), len(chunks))
    for F in chunks:
        fw = Batch(model, len(F), bc=bc)
        try:
            C, exits, nst, _ = fw.forward([rois[i] for i in F], what=f"{what}: forwards from {_names(ids, F)}")
        finally:
            fw.release()
        for a, i in enumerate(F):
            steps[i] = nst[a]
            arrivals[i] = [float(exits[a] @ r) for r in rois]
        N = int(steps[F].max())
        for G in chunks:
            bw = Batch(model, len(G), bc=bc)
            tg = bw.grids([rois[j] for j in G])
            qmap = {}
            NQ = sum(1 for i in F for j in G if i != j)
            dv = cv = None
            if densities and NQ:
                dv = wp.zeros((NQ, model.Nv), dtype=wp.float32, device=dev)
                cv = wp.zeros((NQ, model.Nv), dtype=wp.vec3, device=dev)

            def at(s, F=F, G=G, C=C, tg=tg, bw=bw, dv=dv, cv=cv, qmap=qmap):
                def fn(g):          # the forwards of F that took s steps, with the importance after s
                    which = [a for a, i in enumerate(F) if steps[i] == s]
                    pf, pb, vs = [], [], []
                    for a in which:
                        for b, j in enumerate(G):
                            if j != F[a]:
                                qmap[(F[a], j)] = len(qmap)
                                pf.append(a)
                                pb.append(b)
                                vs.append(qmap[(F[a], j)])
                    dn = dv is not None and len(pf) > 0
                    reach = bw.finish(g, tg, C=C,
                                      pairs=(pf, pb, np.zeros(len(pf)), np.ones(len(pf)), vs, np.ones(len(pf)))
                                      if dn else None, vox=(dv, cv) if dn else None)
                    for a in which:
                        for b, j in enumerate(G):
                            launched_to[F[a], j] = float(reach[b] @ rois[F[a]])
                return fn

            try:
                bw.backward(tg, np.full(len(G), N), what=f"{what}: backwards to {_names(ids, G)}",
                            checkpoints={int(s): at(int(s)) for s in np.unique(steps[F])})
            finally:
                bw.release()
            if dv is not None:
                d_h, c_h = dv.numpy(), cv.numpy().astype(np.float64)
                for (i, j), q in qmap.items():
                    dens_pairs[(i, j)] = d_h[q]
                    cur_pairs[(i, j)] = c_h[q]
            del tg, dv, cv
        del C
    np.fill_diagonal(launched_to, 0.0)
    np.fill_diagonal(arrivals, 0.0)
    expected = launched_to + launched_to.T
    check = np.abs(launched_to - arrivals) / np.maximum(np.maximum(np.abs(launched_to), np.abs(arrivals)), 1e-300)
    big = launched_to > model.cfg.tol * max(float(launched_to.max()), 1e-300)     # (below: the solves' own noise)
    out = dict(labels=np.array(ids), expected=expected, launched_to=launched_to, arrivals=arrivals, steps=steps,
               transport_identity=float(check[big].max(initial=0.0)), seconds=round(time.time() - t0, 1))
    if densities:
        out["density"], out["flow"] = {}, {}
        for i in range(R):
            for j in range(i + 1, R):
                dn = np.zeros(V, np.float32)
                dn[model.lin] = np.clip(dens_pairs[(i, j)] + dens_pairs[(j, i)], 0, None)
                out["density"][(ids[i], ids[j])] = dn.reshape(model.shape)
                a, b = (i, j) if rois[i].sum() <= rois[j].sum() else (j, i)     # from the smaller end
                J = cur_pairs[(a, b)] - cur_pairs[(b, a)]
                out["flow"][(ids[i], ids[j])] = model._flow(J, dn, rois[b], rois[a], f"{ids[i]}-{ids[j]}")
    log.info("%s: %d labels, %d pairs with walkers between them; transport identity %.1e; %.0fs", what, R,
             int((np.triu(expected, 1) > 0).sum()), out["transport_identity"], out["seconds"])
    return out
