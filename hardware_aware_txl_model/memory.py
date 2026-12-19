"""
memory.py -- the TXL array: rows of D cells that store one prototype each, searched in parallel.

Fidelity levels (`level`)
  "ideal"      (alias "L1"): elements exactly at their targets (clipped to the programmable range), nominal cells,
               ideal matchline sum.  This is the ideal TXL.
  "device"     (alias "L2"): RRAM write-and-verify with the compact model (programming error, pulses, energy, time),
               the Eq. (1) read fluctuation at every search, and the configured variability.
  "hardware"   (alias "L3"): "device" + per-cell CMOS mismatch + matchline readout noise (per sub-array) and an
               optional b-bit readout.  This is the hardware-aware TXL used for all application results.

Layout.  A row of D features occupies ceil(D/32) sub-arrays of 32 columns; each partial score is read out and
summed digitally.  Rows are allocated dynamically (rows_max is the capacity of the logical array).

Programming.  Windows are written as edge centres (c_lo, c_hi) in volts.  The edge laws of the cell map them to
element targets R_M1 = R1_for(c_lo), R_M2 = R2_for(c_hi), limited to the programmable range (envelopes.py).
Only elements whose target moves by more than the verify tolerance are rewritten.  A resistance-lowering update
cannot go below the access-device floor: such a request is clipped to the floor and counted.

Score of row r: S_r(x) = sum_i A_ri g_ri(x_i) (+ readout terms), in matches.
Every search, write and digital operation is logged in `self.budget` (counts, energy, time).
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .cell import CellCard
from .matchline import MatchlineCard, noise_terms
from . import rram_model as RM
from .program import WriteRule, write_verify
from .variability import VariabilityCfg, sample_devices, sample_stuck, apply_drift, quantise
from .energy import EnergyModel
from . import envelopes as ENV

# idealised programming (envelope.simulate_writes = False) is billed at the mean S1 cost per element
_E3_COST = dict(fresh=dict(pulses=32.8, device_J=4.25e-6), update=dict(pulses=20.0, device_J=0.70e-6))


@dataclass
class Budget:
    searches: int = 0                 # queries searched
    row_searches: int = 0             # rows x queries
    tile_searches: int = 0            # physical (row-tile x column-tile) searches
    writes: int = 0                   # elements written (verify + >= 0 pulses)
    writes_fresh: int = 0
    writes_update: int = 0
    writes_refresh: int = 0
    pulses: int = 0
    E_device_J: float = 0.0           # cell-level write energy (RRAM model, upper bound)
    E_write_J: float = 0.0            # incl. programming driver if enabled in the energy model
    t_write_s: float = 0.0            # sum over write events (sequential programming)
    E_search_J: float = 0.0
    E_readout_J: float = 0.0
    E_digital_J: float = 0.0          # tile combination, argmax, zones, statistics registers (45 nm table)
    t_search_s: float = 0.0
    write_fail: int = 0               # elements outside the verify window after write-verify
    clipped_targets: int = 0          # targets outside the programmable range of the envelope
    floor_clipped: int = 0            # downward updates limited by the R-decrease floor
    rows_allocated: int = 0           # allocation events (rows ever programmed fresh)
    rows_freed: int = 0
    ops: dict = field(default_factory=dict)   # digital operation counts by kind

    def to_dict(self):
        return {k: (dict(v) if isinstance(v, dict) else v) for k, v in self.__dict__.items()}

    def per_query(self):
        """Energy (J) and time (s) per searched query, split by term."""
        n = max(self.searches, 1)
        return dict(search_J=self.E_search_J / n, readout_J=self.E_readout_J / n, digital_J=self.E_digital_J / n,
                    write_J=self.E_write_J / n, write_device_J=self.E_device_J / n,
                    total_J=(self.E_search_J + self.E_readout_J + self.E_digital_J + self.E_write_J) / n,
                    search_s=self.t_search_s / n, write_s=self.t_write_s / n, writes=self.writes / n,
                    pulses=self.pulses / n)


class TXLArray:
    def __init__(self, D: int, level: str = "L3", rows_max: int = 48, cell: Optional[CellCard] = None,
                 mline: Optional[MatchlineCard] = None, device: Optional[RM.RRAMParams] = None,
                 rule: Optional[WriteRule] = None, var: Optional[VariabilityCfg] = None,
                 r_range=(20e3, 600e3), r_form: float = 20e3, w_min: float = 0.05, u_search: float = 0.3,
                 query_period_s: float = 0.1, readout: str = "analog", adc_bits: int = 6,
                 energy: Optional[EnergyModel] = None, seed: int = 0, timing: str = "T2", envelope="E1",
                 rng: Optional[np.random.Generator] = None):
        level = {"ideal": "L1", "device": "L2", "hardware": "L3"}.get(level, level)
        assert level in ("L1", "L2", "L3"), level
        self.D, self.level, self.rows_max = D, level, rows_max
        self.cell = cell or CellCard.load(timing)
        self.ml = mline or MatchlineCard.load(timing)
        self.p = device or RM.RRAMParams.from_va(1, 50)
        self.var = var or VariabilityCfg()
        self.env = ENV.get(envelope) if envelope is not None else None
        if self.env is not None:
            self.r_min, self.r_max = self.env.r_min, self.env.r_max
            self.rule = rule or WriteRule(v_pren=self.env.v_pren, width_us=self.env.width_us)
            self.r_floor = self.env.r_floor_down
            # the envelope defines the formed state of the hardware it describes
            if tuple(self.var.r_form_range) != tuple(self.env.r_form_range):
                self.var = replace(self.var, r_form_range=tuple(self.env.r_form_range))
        else:
            self.r_min, self.r_max = r_range
            self.rule = rule or WriteRule(v_pren=6.0)
            self.r_floor = 0.0
        if self.var.guard_band and rule is None and self.rule.tol_verify is None:   # S1g: +/-1 % verify window
            self.rule = replace(self.rule, tol_verify=0.01)
        self.r_form = r_form
        self.w_min = w_min
        self.u_search = u_search
        self.query_period_s = query_period_s
        self.readout_mode = readout
        self.adc_bits = adc_bits
        self.energy = energy or EnergyModel(timing=timing, adc_bits=adc_bits)
        self.rng = rng if rng is not None else np.random.default_rng(seed)
        self.t = 0.0
        self.n_ct = int(np.ceil(D / self.ml.tile_cols))          # column tiles in series
        self.n_rt = int(np.ceil(rows_max / self.ml.tile_rows))   # row tiles in parallel
        shp = (rows_max, D)
        self.active = np.zeros(rows_max, bool)
        self.labels = np.full(rows_max, -1, int)
        self.kind = np.zeros(rows_max, int)       # free tag for applications (e.g. 0 class, 1 candidate, 2 negative)
        self.lo_t = np.zeros(shp); self.hi_t = np.zeros(shp)
        self.zd1 = self.rng.standard_normal(shp); self.zd2 = self.rng.standard_normal(shp)
        # device-to-device parameters (published S1 spread and/or emulated) and stuck devices
        self.p1 = sample_devices(self.p, shp, self.var, self.rng)
        self.p2 = sample_devices(self.p, shp, self.var, self.rng)
        if self.var.r_form_range:
            self.R1 = np.array(np.broadcast_to(self.p1.Rinit, shp), float)
            self.R2 = np.array(np.broadcast_to(self.p2.Rinit, shp), float)
        else:   # legacy: formed state r_form times the (emulated) D2D multiplier of the formed state
            self.R1 = r_form * np.asarray(self.p1.Rinit) / self.p.Rinit * np.ones(shp)
            self.R2 = r_form * np.asarray(self.p2.Rinit) / self.p.Rinit * np.ones(shp)
        self.R1t = self.R1.copy(); self.R2t = self.R2.copy()
        self.z1 = np.zeros(shp); self.z2 = np.zeros(shp)
        self.tp1 = np.zeros(shp); self.tp2 = np.zeros(shp)
        self.stuck1 = sample_stuck(shp, self.var, self.rng); self.stuck2 = sample_stuck(shp, self.var, self.rng)
        if self.var.stuck_mode == "hrs":   # stuck devices pinned at a fixed high-resistance state instead of the formed one
            self.R1 = np.where(self.stuck1, self.var.r_stuck_hrs, self.R1)
            self.R2 = np.where(self.stuck2, self.var.r_stuck_hrs, self.R2)
        # static CMOS mismatch z-scores (scaled by the card at use) and row offsets per column tile
        self.zlo, self.zhi, self.zA = self.rng.standard_normal((3,) + shp)
        self.zrow = self.rng.standard_normal((rows_max, self.n_ct))
        self.budget = Budget()
        self.row_log = [(0, 0.0, 0)]             # (searches, t, active rows) after every allocation change
        lo_min, lo_max = self.cell.range_lo(self.r_min, self.r_max)
        hi_min, hi_max = self.cell.range_hi(self.r_min, self.r_max)
        self.edges = dict(lo=(lo_min, lo_max), hi=(hi_min, hi_max))

    # ------------------------------------------------------------------ geometry / constraints
    @property
    def n_rows(self):
        return int(self.active.sum())

    @property
    def n_free(self):
        return int(self.rows_max - self.active.sum())

    def feasible_edges(self):
        lo, hi = self.edges["lo"], self.edges["hi"]
        return dict(c_lo=lo, c_hi=hi, narrow_window_region=(max(lo[0], hi[0]), min(lo[1], hi[1])),
                    narrowest_window_V=hi[0] - lo[1])

    def clip_edges(self, lo, hi):
        """Project requested edge centres onto the programmable set, keeping hi - lo >= w_min."""
        lo = np.clip(lo, *self.edges["lo"]); hi = np.clip(hi, *self.edges["hi"])
        hi = np.clip(np.maximum(hi, lo + self.w_min), *self.edges["hi"])
        lo = np.clip(np.minimum(lo, hi - self.w_min), *self.edges["lo"])
        return lo, hi

    def realised_edges(self, rows=None):
        """Edge centres the programmed (ideal) targets realise, (lo, hi) per cell."""
        rows = np.nonzero(self.active)[0] if rows is None else np.atleast_1d(rows)
        return self.cell.centre_lo(self.R1t[rows]), self.cell.centre_hi(self.R2t[rows])

    # ------------------------------------------------------------------ programming
    def _targets(self, lo, hi):
        R1 = self.cell.R1_for(lo); R2 = self.cell.R2_for(hi)
        n_clip = int(np.sum((R1 < self.r_min * 0.999) | (R1 > self.r_max * 1.001))
                     + np.sum((R2 < self.r_min * 0.999) | (R2 > self.r_max * 1.001)))
        R1, R2 = np.clip(R1, self.r_min, self.r_max), np.clip(R2, self.r_min, self.r_max)
        if self.var.levels:                                # emulated multi-level cell: N targets in ln R
            R1, R2 = quantise(R1, self.var, self.r_min, self.r_max), quantise(R2, self.var, self.r_min, self.r_max)
        return R1, R2, n_clip

    def _psub(self, pe, rows, cols=None):
        kw = {}
        for k, v in pe.__dict__.items():
            if isinstance(v, np.ndarray) and v.shape == (self.rows_max, self.D):
                kw[k] = v[rows] if cols is None else v[rows, cols]
        return pe.with_(**kw) if kw else pe

    def _write(self, el, rows, cols, Rt, kind="update"):
        """Write-verify element el (1/2) of cells (rows, cols) to targets Rt; log the cost."""
        if len(rows) == 0:
            return
        R = getattr(self, f"R{el}"); z = getattr(self, f"z{el}"); tp = getattr(self, f"tp{el}")
        stuck = getattr(self, f"stuck{el}")[rows, cols]
        b = self.budget
        b.writes += len(rows)
        setattr(b, f"writes_{kind}", getattr(b, f"writes_{kind}") + len(rows))
        if self.level == "L1":
            R[rows, cols] = Rt
            return
        if self.env is not None and not self.env.simulate_writes:          # idealised programming
            newR = Rt * np.exp(self.env.sigma_prog * self.rng.standard_normal(len(rows)))
            c = _E3_COST["fresh" if kind == "fresh" else "update"]
            pulses = c["pulses"] * len(rows); dev = c["device_J"] * len(rows)
            R[rows, cols] = np.where(stuck, R[rows, cols], newR); z[rows, cols] = 0.0; tp[rows, cols] = self.t
            b.pulses += int(round(pulses)); b.E_device_J += dev
            b.E_write_J += float(self.energy.write_J(dev, pulses))
            b.t_write_s += pulses * self.rule.t_step
            b.write_fail += int(stuck.sum())
            return
        pe = getattr(self, f"p{el}")
        groups = [(np.ones(len(rows), bool), self.rule)]
        if self.env is not None and np.isfinite(self.env.r_wide):
            wide = Rt > self.env.r_wide
            groups = [(~wide, self.rule), (wide, replace(self.rule, width_us=self.env.width_wide_us))]
        for m, rule in groups:
            if not m.any():
                continue
            rr, cc = rows[m], cols[m]
            res = write_verify(R[rr, cc], Rt[m], self._psub(pe, rr, cc), rule, rng=self.rng, z0=z[rr, cc])
            st = stuck[m]
            R[rr, cc] = np.where(st, R[rr, cc], res.R); z[rr, cc] = res.z; tp[rr, cc] = self.t
            P = float(res.pulses.sum()); dev = float(res.energy_J.sum())
            b.pulses += int(P); b.E_device_J += dev
            b.E_write_J += float(self.energy.write_J(dev, P, pulse_s=(rule.width_us + 2 * rule.edge_us) * 1e-6))
            b.t_write_s += float(res.time_s.sum())
            b.write_fail += int((~res.ok | st).sum())

    def program(self, idx, lo, hi, fresh=False, rel_tol=None):
        """Program rows idx to edge centres (lo, hi) (shape (len(idx), D)).  Selective writes: elements whose
        target moves by less than rel_tol (default: the verify tolerance) are not written.  Downward updates
        respect the R-decrease floor of the envelope."""
        idx = np.atleast_1d(idx)
        lo, hi = self.clip_edges(np.atleast_2d(lo), np.atleast_2d(hi))
        R1t, R2t, ncl = self._targets(lo, hi)
        self.budget.clipped_targets += ncl
        tol = self.rule.tol if rel_tol is None else rel_tol
        for el, Rt_new in ((1, R1t), (2, R2t)):
            Rt_old = getattr(self, f"R{el}t")[idx]
            if not fresh and self.r_floor > 0:
                down = Rt_new < Rt_old * (1 - tol)
                bad = down & (Rt_new < self.r_floor)
                self.budget.floor_clipped += int(bad.sum())
                Rt_new = np.where(bad, np.where(Rt_old > self.r_floor, self.r_floor, Rt_old), Rt_new)
            ch = np.ones_like(Rt_new, bool) if fresh else (np.abs(Rt_new / Rt_old - 1) > tol)
            rr, cc = np.nonzero(ch)
            self._write(el, idx[rr], cc, Rt_new[rr, cc], kind="fresh" if fresh else "update")
            getattr(self, f"R{el}t")[idx] = np.where(ch, Rt_new, Rt_old)
        lo_r, hi_r = self.realised_edges(idx)
        self.lo_t[idx] = lo_r; self.hi_t[idx] = hi_r

    def add_rows(self, lo, hi, labels, kind=0):
        lo = np.atleast_2d(lo); k = lo.shape[0]
        free = np.nonzero(~self.active)[0]
        if len(free) < k:
            raise RuntimeError(f"TXL array full ({self.rows_max} rows)")
        idx = free[:k]
        self.active[idx] = True; self.labels[idx] = np.asarray(labels, int); self.kind[idx] = kind
        self.program(idx, lo, hi, fresh=True)
        self.budget.rows_allocated += k
        self.row_log.append((self.budget.searches, self.t, self.n_rows))
        return idx

    def free_rows(self, idx):
        """Release rows (no write now; the next allocation re-programs them from their current state)."""
        idx = np.atleast_1d(idx)
        self.active[idx] = False
        self.labels[idx] = -1
        self.budget.rows_freed += len(idx)
        self.row_log.append((self.budget.searches, self.t, self.n_rows))

    def refresh(self, idx=None):
        """Re-verify (and re-write if outside the verify window) every element of rows idx (health check)."""
        idx = np.nonzero(self.active)[0] if idx is None else np.atleast_1d(idx)
        if self.level == "L1" or len(idx) == 0:
            return 0
        n0 = self.budget.pulses
        for el in (1, 2):
            R = getattr(self, f"R{el}"); tp = getattr(self, f"tp{el}")
            zd = getattr(self, f"zd{el}")
            Rnow = apply_drift(R[idx], self.t - tp[idx], self.var, self.rng, z_drift=zd[idx])
            R[idx] = Rnow; tp[idx] = self.t
            rr, cc = np.meshgrid(idx, np.arange(self.D), indexing="ij")
            self._write(el, rr.ravel(), cc.ravel(), getattr(self, f"R{el}t")[idx].ravel(), kind="refresh")
        return self.budget.pulses - n0

    # ------------------------------------------------------------------ search
    def _effective_R(self, rows):
        """Resistance seen by a search now: drift since programming (emulated) + Eq. (1) read fluctuation SD
        (with the per-device Eq. (1) parameters when the S1 spread is enabled)."""
        out = []
        for el in (1, 2):
            R = getattr(self, f"R{el}")[rows]
            tp = getattr(self, f"tp{el}")[rows]; zd = getattr(self, f"zd{el}")[rows]
            Rd = apply_drift(R, self.t - tp, self.var, self.rng, z_drift=zd)
            sd = RM.stationary_sd(Rd, self.u_search, self._psub(getattr(self, f"p{el}"), rows))
            out.append((np.maximum(Rd, 1.0), sd))
        return out

    def _tile_sum(self, g):
        """(m, rows, D) cell currents -> (m, rows, n_ct) partial scores per column tile."""
        m, r, D = g.shape
        pad = self.n_ct * self.ml.tile_cols - D
        if pad:
            g = np.concatenate([g, np.zeros((m, r, pad))], axis=2)
        return g.reshape(m, r, self.n_ct, self.ml.tile_cols).sum(-1)

    def search(self, V, chunk=128, return_N=False, return_tiles=False):
        """V: (n, D) query voltages -> scores S (n, n_active_rows) in units of matches (rows in active order)."""
        V = np.atleast_2d(np.asarray(V, float))
        rows = np.nonzero(self.active)[0]
        n = V.shape[0]
        T = np.empty((n, len(rows), self.n_ct))
        c = self.cell
        if self.level == "L1":
            R1, R2 = self.R1t[rows], self.R2t[rows]
            lo, hi = c.centre_lo(R1), c.centre_hi(R2); slo, shi = c.width_lo(R1), c.width_hi(R2)
            for a in range(0, n, chunk):
                v = V[a:a + chunk, None, :]
                T[a:a + chunk] = self._tile_sum(c.g_from_edges(v, lo[None], hi[None], slo[None], shi[None], 1.0))
        else:
            (R1, sd1), (R2, sd2) = self._effective_R(rows)
            R1t, R2t = self.R1t[rows], self.R2t[rows]
            if self.level == "L3":
                sdl = c._sdlo(np.clip(np.log(R1), c.sd_lo_V["lnR"][0], c.sd_lo_V["lnR"][-1]))
                sdh = c._sdhi(np.clip(np.log(R2), c.sd_hi_V["lnR"][0], c.sd_hi_V["lnR"][-1]))
                dlo = sdl * self.zlo[rows]; dhi = sdh * self.zhi[rows]
                A = np.maximum(1 + c.sd_A * (c.rho_A_hi * self.zhi[rows] + np.sqrt(1 - c.rho_A_hi ** 2) * self.zA[rows]), 0.05)
            else:
                dlo = dhi = 0.0; A = 1.0
            for a in range(0, n, chunk):
                m = min(chunk, n - a)
                r1 = np.maximum(R1[None] + sd1[None] * self.rng.standard_normal((m,) + R1.shape), 1.0)
                r2 = np.maximum(R2[None] + sd2[None] * self.rng.standard_normal((m,) + R2.shape), 1.0)
                lo = c.centre_lo(r1) + dlo; hi = c.centre_hi(r2) + dhi
                g = c.g_from_edges(V[a:a + m, None, :], lo, hi, c.width_lo(r1), c.width_hi(r2), A)
                T[a:a + m] = self._tile_sum(g)
            if self.level == "L3":
                # readout terms per physical tile; effective programmed-state spread per row
                sRe = np.sqrt(np.mean(np.log(np.r_["1", R1 / R1t, R2 / R2t]) ** 2, axis=1))
                com, ind, radd = noise_terms(self.ml, sRe)
                rt = rows // self.ml.tile_rows                     # row tile of each row
                T += radd[None, :, None] * self.zrow[rows][None]
                C = self.rng.standard_normal((n, self.n_rt, self.n_ct))
                T += com[None, :, None] * C[:, rt, :] + ind[None, :, None] * self.rng.standard_normal(T.shape)
                if self.readout_mode == "adc":
                    fs = self.ml.adc_full_scale
                    lsb = fs / (2 ** self.adc_bits - 1)
                    T = np.round(np.clip(T, 0, fs) / lsb) * lsb
        out = T.sum(-1)
        # ---- cost
        b = self.budget
        b.searches += n; b.row_searches += n * len(rows)
        b.tile_searches += n * self.n_ct * int(np.ceil(max(len(rows), 1) / self.ml.tile_rows))
        b.E_search_J += n * self.energy.search_J(len(rows), self.D)
        b.E_readout_J += n * self.energy.readout_J(len(rows), self.D)
        b.t_search_s += n * self.energy.search_s(self.D)
        if self.n_ct > 1:
            self.charge_digital(add16=n * len(rows) * (self.n_ct - 1))
        self.t += n * self.query_period_s
        if return_tiles:
            return out, T
        return (out, out / self.D) if return_N else out

    @contextmanager
    def offline(self):
        """Evaluation without side effects: searches inside this block (e.g. held-out test sets) are not added to
        the budget and do not advance the array clock (they would not happen on the deployed device)."""
        b, t, log = copy.deepcopy(self.budget), self.t, list(self.row_log)
        try:
            yield self
        finally:
            self.budget, self.t, self.row_log = b, t, log

    def charge_digital(self, **ops):
        """Log digital operations (45 nm operation energies, energy.DIGITAL_PJ) on the budget."""
        b = self.budget
        for k, v in ops.items():
            b.ops[k] = b.ops.get(k, 0) + int(v)
        b.E_digital_J += self.energy.digital_J(**ops)

    def predict(self, V):
        S = self.search(V)
        rows = np.nonzero(self.active)[0]
        best = S.argmax(1)
        self.charge_digital(cmp16=S.shape[0] * max(S.shape[1] - 1, 0))
        return self.labels[rows][best], S

    def state_error(self):
        """rms ln(R / R_target) of programmed elements (active rows)."""
        rows = np.nonzero(self.active)[0]
        e = np.r_[np.log(self.R1[rows] / self.R1t[rows]).ravel(), np.log(self.R2[rows] / self.R2t[rows]).ravel()]
        return float(np.sqrt(np.mean(e ** 2))) if e.size else 0.0
