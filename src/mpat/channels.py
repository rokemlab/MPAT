"""Many Galerkin solves at once on one model: channels (mpat._warp.channels).

Every solve on a Galerkin model moves its walkers (or, backward, its importance) by the same
steps; solves differ only in where their walkers start, what ending where is worth, the voxels
they may be in (their exclusions) and when they stop.  So B of them can share each step: one
pass over the pieces and cells, and in the turns at points one computation of the fODF at each
bin's points for BC channels at a time.  The results are those of the solves one by one (up to
the order floating-point sums are taken in): each channel stops at the step its own solve would
(``act``), and pairs its backward with its own forward's steps.

    res = channels.bundles(model, specs)           # as [model.bundle(s) for s in specs]
    con = channels.connectome(model, labels)       # every pair of labels as a bundle, from one
                                                   # forward and one backward per label

Not with interleaved solves, the movie or the live view (one solve at a time by nature), nor
with seeded bundles.
"""
import logging
import os
import time

import numpy as np

log = logging.getLogger("mpat")

FUSED_BC = int(os.environ.get("MPAT_CHANNELS_BC", "2"))   # channels per thread block in the turns at points
MEM_SHARE = 0.8         # the channels a batch holds: their buffers in at most this share of the free memory
CAP = 64                # channels in a batch at most


def _kc(model):
    """The channel kernels, loaded once per device."""
    from ._warp import channels as KC

    loaded = getattr(_kc, "on", set())
    if str(model.dev) not in loaded:
        model.wp.load_module(KC, device=model.dev)
        _kc.on = loaded | {str(model.dev)}
    return KC


class Batch:
    """B channels' buffers on a Galerkin model: their alive rows (one shared, or one each), the
    states (P, kb^3 B) and the landings' buffer (Lt, kb^3 B), channel fastest."""

    def __init__(self, model, B, avoid=None, bc=None):
        self.model, self.B = model, int(B)
        self.wp, self.dev = model.wp, model.dev
        self.KC = _kc(model)
        self.bc = max(1, min(int(bc or FUSED_BC), self.B))     # (no more per block than there are)
        if avoid is None:
            rows = np.ones((1, model.Nv), np.uint8)
        else:
            rows = np.stack([(~np.asarray(a, bool).ravel()[model.lin]).astype(np.uint8) for a in avoid])
            if len(rows) not in (1, self.B):
                raise ValueError(f"channels: {len(rows)} alive rows for {self.B} channels (1 or as many)")
        self.alive = self.wp.array(rows, dtype=self.wp.uint8, device=self.dev)
        self.act_h = np.ones(self.B, np.uint8)
        self.act = self.wp.array(self.act_h, dtype=self.wp.uint8, device=self.dev)
        self._ybuf = None

    @property
    def ybuf(self):
        """The landings' buffer (W, kb^3 B): the model's ring (W rows, landing l in row l % W, the
        steps slab by slab) or all Lt landings; made when first needed."""
        if self._ybuf is None:
            self._ybuf = self.vec10(self.model.W)
        return self._ybuf

    def vec10(self, n):
        """(n, kb^3 B) vec10 on the device, zeroed, viewing a float array -- its ``f`` -- (the tiled turns)."""
        wp, m = self.wp, self.model
        f = wp.zeros((n, m.k3 * self.B * 10), dtype=wp.float32, device=self.dev)
        v = wp.array(ptr=f.ptr, dtype=m.K.vec10, shape=(n, m.k3 * self.B), device=self.dev)
        v.f = f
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
        self._ybuf = self.alive = self.act = None

    # ---------------------------------------------------------- kernels (by slab: n; None, all)
    def nch(self):
        return -(-self.B // self.bc)

    def fwd_turn(self, xn, ends, n=None):
        m, KC, wp = self.model, self.KC, self.wp
        if m.points:
            from .geometry import PMF_THRESHOLD

            v0, v1 = m._vslab(n)
            if v1 <= v0:
                return
            kf, _ = KC.fused_channel_kernels(m.dirs.M, self.bc)
            wp.launch_tiled(kf, dim=(v1 - v0, m.k3 * self.nch()),
                            inputs=[m.d_vijk, m.d_rows, m.d_sf, m.d_w, float(PMF_THRESHOLD), m.d_qorder, m.d_qoff,
                                    m.d_qfrac, m.Q, m.d_qw, m.d_phi, m.d_lidx, m.d_eidxT, m.d_conep, m.d_conei_f,
                                    self.ybuf, m.d_stopq, m.use_stop, ends, xn, m.d_omega, m.d_kpk, m.d_kpu, m.steer,
                                    self.B, self.nch(), self.act, m.W, v0],
                            block_dim=m.fused_block, device=self.dev)
            return
        if n is not None:
            raise RuntimeError("channels: the tiled turns go over all the voxels at once (no slabs)")
        kf, _ = KC.turn_kernels_c(m.dirs.M)
        wp.launch_tiled(kf, dim=(m.Nv, m.k3 * self.B),
                        inputs=[m.d_lidx, self.ybuf.f, m.d_vptr, m.d_sperm, m.d_edir, m.d_efw, m.ib, m.d_conep,
                                m.d_conei, self.B, xn], block_dim=m.K.TURN_BLOCK, device=self.dev)

    def bwd_turn(self, g, tgrid, n=None):
        m, KC, wp = self.model, self.KC, self.wp
        if m.points:
            from .geometry import PMF_THRESHOLD

            v0, v1 = m._vslab(n)
            if v1 <= v0:
                return
            _, kb_ = KC.fused_channel_kernels(m.dirs.M, self.bc)
            wp.launch_tiled(kb_, dim=(v1 - v0, m.k3 * self.nch()),
                            inputs=[m.d_vijk, m.d_rows, m.d_sf, m.d_w, float(PMF_THRESHOLD), m.d_qorder, m.d_qoff,
                                    m.d_qfrac, m.Q, m.d_qw, m.d_phi, m.d_lidx, m.d_eidxT, m.d_conep, m.d_conei_f,
                                    self.alive, g, m.d_stopq, m.use_stop, tgrid, self.ybuf, m.d_omega, m.d_kpk,
                                    m.d_kpu, m.steer, self.B, self.nch(), m.W, v0],
                            block_dim=m.fused_block, device=self.dev)
            return
        if n is not None:
            raise RuntimeError("channels: the tiled turns go over all the voxels at once (no slabs)")
        _, kb_ = KC.turn_kernels_c(m.dirs.M)
        wp.launch_tiled(kb_, dim=(m.Nv, m.k3 * self.B),
                        inputs=[m.d_eidxT, g.f, m.d_efw, m.ib, self.alive, m.d_lptr, m.d_ldir, m.d_lzi, m.d_conep,
                                m.d_conei, self.B, self.ybuf], block_dim=m.K.TURN_BLOCK, device=self.dev)

    def fwd_shift(self, x, n=None):
        m = self.model
        l0, l1 = (0, m.Lt) if n is None else (int(m.lslab[n]), int(m.lslab[n + 1]))
        if l1 > l0:
            self.wp.launch(self.KC.fwd_shift_c_k, dim=(l1 - l0, m.k3 * self.B),
                           inputs=[m.d_lperm[l0:l1], m.d_ldir, m.d_lvox, m.d_lzi, m.ib, x, m.d_eidx, m.d_vid,
                                   self.alive, m.d_vijk, m.d_gptr, m.d_land, m.d_A, m.d_cptr, m.d_cell, m.kb, self.B,
                                   self.act, self.ybuf, m.W], device=self.dev)

    def bwd_shift(self, g, tgrid, n=None):
        m = self.model
        p0, p1 = m._pslab(n)
        if p1 > p0:
            self.wp.launch(self.KC.bwd_shift_c_k, dim=(p1 - p0, m.k3 * self.B),
                           inputs=[m.d_edir[p0:p1], m.d_evox[p0:p1], m.d_vijk, m.d_vid, self.alive, tgrid, m.d_gptr,
                                   m.d_land, m.d_AT, m.d_amass, m.d_cptr, m.d_cell, m.kb, m.d_lidx, self.ybuf, self.B,
                                   self.act, g[p0:p1], m.W], device=self.dev)

    def fwd_core(self, x, ends):
        """A step's shifts and turns, in place, slab by slab (Galerkin._fwd_core)."""
        NS = self.model.NS
        if NS == 1:
            self.fwd_shift(x)
            self.fwd_turn(x, ends)
            return
        for n in range(NS + 1):
            if n < NS:
                self.fwd_shift(x, n)
            if n:
                self.fwd_turn(x, ends, n - 1)

    def bwd_core(self, g, tgrid):
        """A backward step's turns and shifts, in place, slab by slab (Galerkin._bwd_core)."""
        NS = self.model.NS
        if NS == 1:
            self.bwd_turn(g, tgrid)
            self.bwd_shift(g, tgrid)
            return
        for n in range(NS + 1):
            if n < NS:
                self.bwd_turn(g, tgrid, n)
            if n:
                self.bwd_shift(g, tgrid, n - 1)

    def ring_zero(self, n=None):
        m = self.model
        if n is None or m.NS == 1:
            self.ybuf.zero_()
            return
        l0, l1 = int(m.lslab[n]), int(m.lslab[n + 1])
        if l1 > l0:
            self.wp.launch(m.K.ring_zero_k, dim=(l1 - l0, self.ybuf.shape[1]), inputs=[self.ybuf, l0, m.W],
                           device=self.dev)

    def launch(self, mode, bval=None, outv=None, n=None):
        m = self.model
        f0, f1 = (0, m.nfaces) if n is None else (int(m.fslab[n]), int(m.fslab[n + 1]))
        if f1 <= f0:
            return
        buf = self.ybuf if mode != self.KC.LAUNCHED else self.wp.zeros((1, 1), dtype=m.K.vec10, device=self.dev)
        fa = [a[f0:f1] for a in (m.d_fvox, m.d_fgv, m.d_fax, m.d_fsg, m.d_fb0, m.d_fu, m.d_fv)]
        self.wp.launch(self.KC.launch_c_k, dim=(f1 - f0, int(m.d_gpts.shape[0]), self.B),
                       inputs=[int(mode), *fa, m.d_gpts, self.alive, m.d_eidx, m.d_efw, m.ib, m.d_omega, m.kb,
                               self._none4 if bval is None else bval, m.d_lidx, m.d_lzi, buf, self.B, buf,
                               self._none4d if outv is None else outv, self.wp.vec3(*m.launch_dir), m.W],
                       device=self.dev)

    def launch_turn(self, bv, x, ends):
        """The launches' walkers into their landings and their first turn (Galerkin._launch_turn)."""
        for n in [None] if self.model.NS == 1 else range(self.model.NS):
            self.ring_zero(n)
            self.launch(self.KC.FORWARD, bval=bv, n=n)
            self.fwd_turn(x, ends, n)

    @property
    def _none4(self):
        return self.wp.zeros((1, 1, 1, 1), dtype=self.wp.float32, device=self.dev)

    @property
    def _none4d(self):
        return self.wp.zeros((1, 1, 1, 1), dtype=self.wp.float64, device=self.dev)

    def exit_tally(self, C, out):
        m = self.model
        self.wp.launch(self.KC.exit_tally_c_k, dim=(m.P, m.k3 * self.B),
                       inputs=[C, m.d_edir, m.d_evox, m.d_vijk, m.d_vid, self.alive, m.d_gptr, m.d_amass, m.d_cptr,
                               m.d_cell, m.kb, self.B, out], device=self.dev)

    # ---------------------------------------------------------- solves
    def forward(self, bvals, what="forward"):
        """The B forwards (bvals: B launch weights, (V,) or (X, Y, Z)), each stepped until its
        walkers left are below tol of its launched, as Galerkin.forward.  Returns (C: their
        walkers summed over the steps, (P, kb^3 B) on the device; exits (B, V): where they
        ended; nsteps (B,); infos: per channel a dict, None for one with no walkers)."""
        m, wp, KC, dev, cfg = self.model, self.wp, self.KC, self.dev, self.model.cfg
        from .galerkin import _Progress, _secs

        t0 = time.perf_counter()
        B = self.B
        bv = self.grids(bvals)
        x = self.vec10(m.P)
        C = self.vec10(m.P)
        ex = wp.zeros((B,) + tuple(m.shape), dtype=wp.float64, device=dev)
        ends = wp.zeros((B, m.Nv) if m.stop else (1, 1), dtype=wp.float64, device=dev)
        red = wp.zeros(B, dtype=wp.float64, device=dev)
        self.set_active(np.ones(B, bool))
        self.launch_turn(bv, x, ends)
        nblk = max(1, m.nblk // B)                 # (the sums' blocks: the model's, shared by the channels)
        wp.launch(KC.accum_c_k, dim=(nblk, B), inputs=[x, C, m.k3, B, nblk, red, 1], device=dev)
        m1 = red.numpy().copy()
        on = m1 > 0
        nsteps = np.ones(B, np.int64)
        left = np.where(on, 1.0, 0.0)
        log.info("  %s: %d channels, %d with walkers (%.4g in the white matter after their first step, %s); stepping "
                 "each until fewer than %g of its walkers are left", what, B, int(on.sum()), float(m1.sum()),
                 _secs(time.perf_counter() - t0), cfg.tol)
        self.set_active(on)
        graphs = {0: None, 1: None}

        def step():
            self.fwd_core(x, ends)
            red.zero_()
            wp.launch(KC.accum_c_k, dim=(nblk, B), inputs=[x, C, m.k3, B, nblk, red, 1], device=dev)

        prog = _Progress(what, m.log_every, tol=cfg.tol, label="the slowest's walkers left {:.1e} of those launched")
        n = 1
        converged = np.ones(B, bool)
        while on.any():
            if n >= cfg.max_steps:
                converged[on] = False
                nsteps[on] = n
                break
            m._replay(graphs, 0, step)
            n += 1
            r = red.numpy()
            left[on] = r[on] / m1[on]
            if not np.all(np.isfinite(left[on])):
                raise RuntimeError(f"{what}: the walkers' mass is not finite (step {n})")
            done = on & (left < cfg.tol)
            nsteps[done] = n
            on = on & ~done
            prog.step(n, float(left[on].max()) if on.any() else 0.0,
                      lambda _n: f"; {int(on.sum())} of {B} channels still stepping")
            self.set_active(on)
        x = None                                   # (the walkers: their sum C holds what is left to tally)
        self.exit_tally(C, ex)
        exits = ex.numpy().reshape(B, -1)
        if m.stop:
            exits[:, m.lin] += ends.numpy()
        sec = time.perf_counter() - t0
        infos = []
        for c in range(B):
            if not m1[c] > 0 and exits[c].sum() <= 0:
                infos.append(None)
                continue
            infos.append(dict(steps=int(nsteps[c]), converged=bool(converged[c]), launched_mass=float(m1[c]),
                              remaining=float(left[c]), seconds=round(sec, 2), batched=B))
        log.info("  %s: %d channels, %d steps in %s (%.1f ms/step: %.2f per channel); %s walkers left the white "
                 "matter", what, B, n, _secs(sec), 1e3 * sec / n, 1e3 * sec / n / B,
                 np.array2string(exits.sum(1), precision=3, separator=", "))
        if not converged.all():
            log.warning("%s: %d channels still had walkers in the white matter after %d steps (--galerkin-max-steps)",
                        what, int((~converged).sum()), n)
        return C, exits, nsteps, infos

    def backward(self, tgrid, nsteps, what="backward", checkpoints=None):
        """The B backwards: channel c's importance (tgrid[c]: what leaving into each voxel is
        worth) within nsteps[c] steps, as Galerkin.backward.  ``checkpoints`` {step: fn(g)}: fn
        called with the importance after that many steps (every channel at that many, or at its
        own nsteps if fewer).  Returns g (P, kb^3 B) on the device."""
        m, wp, dev = self.model, self.wp, self.dev
        from .galerkin import _Progress, _secs

        t0 = time.perf_counter()
        B = self.B
        nsteps = np.asarray(nsteps, np.int64)
        N = int(nsteps.max()) if len(nsteps) else 0
        g = self.vec10(m.P)
        graphs = {0: None, 1: None}
        log.info("  %s: %d channels, %d to %d steps (each as many as its forward took)", what, B, int(nsteps.min()), N)

        def step():
            self.bwd_core(g, tgrid)

        prog = _Progress(what, m.log_every, total=N)
        for it in range(N):
            self.set_active(it < nsteps)
            m._replay(graphs, 0, step)
            if checkpoints and it + 1 in checkpoints:
                checkpoints[it + 1](g)
            if it % 16 == 15:
                wp.synchronize_device(dev)
                prog.step(it + 1)
        wp.synchronize_device(dev)
        sec = time.perf_counter() - t0
        log.info("  %s: %d channels, %d steps in %s (%.1f ms/step: %.2f per channel)", what, B, N, _secs(sec),
                 1e3 * sec / max(N, 1), 1e3 * sec / max(N, 1) / B)
        return g

    def finish(self, g, tgrid, C=None, BF=0, pairs=None, rho=None, vox=None):
        """After the backwards: per channel, its launched walkers' worth per launch voxel (B, V) --
        Galerkin._finish's ``reach``; and given ``pairs`` (pf, pb, slot, sign, vslot, vsign: int /
        float arrays, one entry per (forward, backward) pair), the pairs' densities: forward channel
        pf of C (BF channels) under backward channel pb's importance, times sign, into rho[slot]
        ((R, M, Nv) float32 on the device) and/or vox = (dens (R', Nv) float32, cur (R', Nv) vec3)
        at vslot, times vsign too."""
        m, wp, KC, dev = self.model, self.wp, self.KC, self.dev
        reach = wp.zeros((self.B,) + tuple(m.shape), dtype=wp.float64, device=dev)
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
                wp.launch(KC.density_c_k, dim=(p1 - p0, m.k3 * NQ),
                          inputs=[m.d_edir[p0:p1], m.d_evox[p0:p1], m.d_vijk, m.d_vid, self.alive, tgrid, m.d_gptr,
                                  m.d_land, m.d_cptr, m.d_cell, m.d_Wc, m.d_Bc, m.kb, m.d_lidx, C[p0:p1], int(BF),
                                  self.ybuf, self.B, *q, m.d_omega, int(rho is not None), none3 if rho is None else rho,
                                  int(vox is not None), *qv, none2 if vox is None else vox[0],
                                  nonev if vox is None else vox[1], m.W], device=dev)
        # slab by slab (Galerkin._finish_core): turn n, its launches' worth, then slab n - 1's density
        if m.NS == 1:
            self.bwd_turn(g, tgrid)
            self.launch(KC.REACH, outv=reach)
            if dens is not None:
                dens(None)
        else:
            for n in range(m.NS + 1):
                if n < m.NS:
                    self.bwd_turn(g, tgrid, n)
                    self.launch(KC.REACH, outv=reach, n=n)
                if n and dens is not None:
                    dens(n - 1)
        return reach.numpy().reshape(self.B, -1)


# -------------------------------------------------------------------- memory
def channel_bytes(model):
    """Device bytes a channel needs at the peak: forward, its walkers, their sum and its share of
    the landings' buffer (the model's ring: W rows); backward, the sum (kept for the densities),
    the importance and the buffer -- the same; and its volumes (where its walkers end, its launch
    and its worth)."""
    return 40.0 * model.k3 * (2.0 * model.P + model.W) + 16.0 * model.V + (8.0 * model.Nv if model.stop else 0.0)


def budget(model):
    """Device bytes a batch may take: MEM_SHARE of the free memory (on the CPU: no limit)."""
    from .galerkin import _settled_free

    return MEM_SHARE * _settled_free(model.dev) if model.dev.is_cuda else float("inf")


def max_channels(model, extra=0.0, cap=CAP):
    """How many channels fit in budget(model) less ``extra`` bytes: at least 1, at most ``cap``."""
    room = budget(model) - extra
    return max(1, min(int(cap), int(room // channel_bytes(model)) if np.isfinite(room) else int(cap)))


# -------------------------------------------------------------------- bundles
def _plan(model, spec):
    """A bundle's solves as Galerkin._bundle makes them: its rounds (avoid set x end kind) with
    their launch voxels, worth, sign and avoid mask."""
    from itertools import combinations

    from .solve import _endpoint_kinds

    V = model.V

    def flat(a):
        return None if a is None else np.asarray(a, bool).ravel()

    if spec.get("launch") is not None or spec.get("launch_dir") is not None:
        raise ValueError(f"{spec['name']}: launch / launch_dir: one bundle at a time (Galerkin.bundle)")
    exc = flat(spec.get("exclude"))
    exc = np.zeros(V, bool) if exc is None else exc
    inc = [flat(a) for a in spec.get("include", ())]
    a_valid = model.valid & ~exc
    kinds, coup, rule = _endpoint_kinds(a_valid, flat(spec.get("start")), flat(spec.get("end")))
    nK = len(kinds)
    subsets = [T for r in range(len(inc) + 1) for T in combinations(range(len(inc)), r)]
    rounds = []
    for T in subsets:
        avoid = exc.copy()
        for i in T:
            avoid |= inc[i]
        kb = np.stack([k & ~avoid for k in kinds])
        for k in range(nK):
            kl = kb[k]
            if not kl.any():
                continue
            tv = (coup[k][:, None] * kb).sum(0)
            rounds.append(dict(T=T, k=k, sign=(-1.0) ** len(T), avoid=avoid, kl=kl, tv=tv))
    return dict(name=spec["name"], exc=exc, a_valid=a_valid, nK=nK, rule=rule, subsets=subsets, rounds=rounds,
                n_inc=len(inc), kind_sizes=[int((k & ~exc).sum()) for k in kinds])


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
    """Each of ``specs``' bundles, as model.bundle(spec) would give it (a TransportResult each,
    in order), with as many bundles' solves batched as fit: every round of a bundle (avoid set x
    end kind) is a channel, a batch's forwards are stepped together and then its backwards.
    Bundles go in groups whose densities (one (directions, voxels) array each, on the device
    until the group is done) and channels fit in budget(model); ``max_batch``: channels in a
    batch at most (default CAP).  A group's rounds are its batches (a bundle's may be in several).
    With model.flowlines each bundle's current is in model.flows[name] (Galerkin.flow's); the
    movie, the live view and interleaving are not honoured (model.bundle)."""
    if model.interleave or model.movie is not None or model.live_view is not None:
        raise ValueError("channels.bundles: not with interleaved solves, the movie or the live view")
    if not specs:
        return []
    plans = [_plan(model, s) for s in specs]
    out = [None] * len(specs)
    groups = plan_groups(model, [len(p["rounds"]) for p in plans], max_batch=max_batch)
    log.info("channels: %d bundles in %d group(s) (rounds: %s; at most %d channels a batch)", len(specs),
             len(groups), ", ".join(str(len(p["rounds"])) for p in plans), max(n for _, n in groups))
    model.flows = {}
    for grp, nch in groups:
        _bundle_batch(model, [plans[b] for b in grp], grp, out, bc, nch)
    return out


def _bundle_batch(model, plans, idx, out, bc, nch):
    from .galerkin import TransportResult, visitation_odf

    wp, dev, dirs = model.wp, model.dev, model.dirs
    V, M, t0 = model.V, dirs.M, time.time()
    chans = [(i, r) for i, p in enumerate(plans) for r in p["rounds"] if r["tv"].any()]
    names = ", ".join(p["name"] for p in plans)
    # each bundle's launched walkers (Galerkin.launched, its exclusions)
    lb = Batch(model, len(plans), avoid=[p["exc"] for p in plans], bc=bc)
    lw = wp.zeros((len(plans),) + tuple(model.shape), dtype=wp.float64, device=dev)
    lb.launch(lb.KC.LAUNCHED, outv=lw)
    launched = lw.numpy().reshape(len(plans), -1)
    lb.release()
    del lw
    for p in plans:
        log.info("%s: %s; %d include ROI(s) -> %d avoid set(s) x %d end kind(s): %d round(s) batched", p["name"],
                 p["rule"], p["n_inc"], len(p["subsets"]), p["nK"], len(p["rounds"]))
    rho = wp.zeros((len(plans), M, model.Nv), dtype=wp.float32, device=dev)
    # flowlines: the current from the smaller end (Galerkin._bundle's flow_k)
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
    for a0 in range(0, len(chans), nch):            # the group's rounds, nch channels a batch
        part = chans[a0:a0 + nch]
        B = len(part)
        tag = f" ({a0 // nch + 1} of {-(-len(chans) // nch)})" if len(chans) > nch else ""
        bt = Batch(model, B, avoid=[r["avoid"] for _, r in part], bc=bc)
        try:
            C, exits, nst, inf_f = bt.forward([r["kl"] for _, r in part], what=f"{names}: {B} forwards together{tag}")
            tg = bt.grids([r["tv"] for _, r in part])
            g = bt.backward(tg, nst, what=f"{names}: {B} backwards together{tag}")
            ar = np.arange(B)
            fsign = np.array([1.0 if flow[i] is None or r["k"] == flow[i] else -1.0 for i, r in part])
            reach = bt.finish(g, tg, C=C, BF=B, pairs=(ar, ar, [i for i, _ in part], [r["sign"] for _, r in part],
                                                       [i for i, _ in part], fsign),
                              rho=rho, vox=None if cur is None else (dens_v, cur))
            del g, C, tg
        finally:
            bt.release()
        for c, (i, r) in enumerate(part):
            if inf_f[c] is None:
                continue
            from_k = r["kl"] * reach[c]
            into = r["tv"] * exits[c]
            ends[i] += r["sign"] * (from_k + into)
            good[i] += r["sign"] * from_k
            a, bb = from_k.sum(), into.sum()
            check[i].append(abs(a - bb) / max(abs(a), abs(bb), 1e-300))
            solves[i].append(dict(avoid=[t + 1 for t in r["T"]], kind=r["k"] + 1, forward=inf_f[c],
                                  backward=dict(steps=int(nst[c]), batched=B)))
            if flow[i] is not None and r["k"] == flow[i] and not r["T"]:
                flow_ends[i] = (r["tv"], r["kl"])
    rho_all = rho.numpy()
    cur_h = None if cur is None else cur.numpy().astype(np.float64)
    del rho
    sec = round(time.time() - t0, 1)
    for i, p in enumerate(plans):
        rho_h = rho_all[i].T
        dens = rho_h.sum(1, dtype=np.float64)
        expected = float(good[i].sum())
        density = np.zeros(V, np.float32)
        density[model.lin] = np.clip(dens, 0, None)
        model.flow = None
        if flow[i] is not None and flow_ends[i] is not None:
            model.flow = model._flow(cur_h[i], density, *flow_ends[i], p["name"])
            if p["rule"].startswith("one end in start, the other in end"):
                model.flow["toward"] = ("end", "start")[flow[i]]
        odf_ijk, odf_coef = visitation_odf(dirs, model.ijk, rho_h, dens)
        seed = np.divide(good[i], launched[i], out=np.zeros(V), where=launched[i] > 0)
        info = dict(model=f"fixed-step walkers, Lagrange-Galerkin (mpat.galerkin): quadratic densities in "
                          f"{model.kb}^3 bins per voxel", config=model.cfg.key(), endpoint_rule=p["rule"],
                    step_mm=model.smm, bins_per_voxel_side=model.kb, white_matter_voxels=model.Nv,
                    expected_bundle_streamlines=expected, launched_walkers=float((launched[i] * p["a_valid"]).sum()),
                    endpoint_mass_check=float(ends[i].sum() / max(2 * expected, 1e-300)),
                    transport_identity=float(max(check[i]) if check[i] else 0.0),
                    n_solves=int(2 * len(solves[i])), n_columns=p["nK"],
                    sweeps=int(sum(s["forward"]["steps"] + s["backward"]["steps"] for s in solves[i])),
                    solves=solves[i], tolerance=model.cfg.tol,
                    negative_mass_before_clip=dict(density=float(-dens[dens < 0].sum()),
                                                   endpoints=float(-ends[i][ends[i] < 0].sum())),
                    seconds=sec, batched_with=[q["name"] for q in plans if q is not p])
        if model.flow is not None and "toward" in model.flow:
            info["current_toward"] = model.flow["toward"]
        log.info("%s: %.3g expected walkers in the bundle (of %.3g launched); endpoint check %.4f, transport identity "
                 "%.1e (batched)", p["name"], expected, info["launched_walkers"], info["endpoint_mass_check"],
                 info["transport_identity"])
        shape = model.shape
        out[idx[i]] = TransportResult(p["name"], density.reshape(shape),
                                      np.clip(ends[i], 0, None).astype(np.float32).reshape(shape),
                                      np.clip(seed, 0, 1).astype(np.float32).reshape(shape), odf_ijk, odf_coef, info)
        model.flows[p["name"]] = model.flow
    model.flow = None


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
    Galerkin.bundle gives it (up to the order of floating-point sums).  The labels' forwards go in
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
                    reach = bw.finish(g, tg, C=C, BF=len(F),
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
