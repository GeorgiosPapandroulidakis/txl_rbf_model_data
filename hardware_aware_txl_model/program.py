"""
program.py -- write-and-verify programming of TXL elements, vectorised over many elements.

Controller (adaptive incremental-step pulse programming, bipolar):
  * pulses of 50 us with 1 us edges, starting at v_start = 2.0 V, +0.1 V per pulse in the same polarity,
    restart at v_start on a polarity change, at most 5 V and 150 pulses;
  * approach control: when the remaining gap is less than twice the last change, the next amplitude is chosen to
    cover about 60 % of the gap (the change per pulse grows by K_V = 1.45x per +0.1 V);
  * verify read at 0.2 V after every pulse through the access device, R_read = a R_used + b (read calibration
    a = 1.0406, b = 249 ohm); stop when R_read is inside +/- tol_verify of the target (default +/- 2 %);
  * stall rule: give up when the last 8 pulses at 5 V moved the read by less than a quarter of the tolerance
    (target unreachable, e.g. below the access-device floor).
The device voltage of every pulse comes from the access-device model (access.py), so resistance-lowering writes
saturate as in the circuit.

Noise: the Eq. (1) uncertainty of the RRAM model is advanced through every pulse, verify read and idle gap, so
the controller decides on noisy reads.  The programmed ideal state therefore differs from the target: this is the
cycle-to-cycle programming error, produced by the device model itself and not an assumed number.

Energy (WriteResult.energy_J): cell-level energy, driver amplitude x device current over every pulse plus the
verify reads.  The programming-driver overhead can be added in energy.EnergyModel.write_J.
Time per step: plateau + 2 edges + 195 ns verify = 52.2 us for 50 us pulses.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

from .rram_model import RRAMParams, pulse, advance_residual, current, stationary_sd
from .access import AccessParams, device_voltage, pulse_energy

K_V = 1.45            # growth of the state change per +0.1 V step (nominal R-increase ramp)


@dataclass
class WriteRule:
    controller: str = "C1"                  # "C1" (approach control, default) or "C0" (hold the amplitude near the target)
    v_read: float = 0.2
    t_verify: float = 2e-6                  # verify read plateau used for the noise process
    read_a: float = 1.0406269981981024      # read calibration at 0.2 V
    read_b: float = 248.50239076348635
    v_pren: float = 5.0
    width_us: float = 50.0
    edge_us: float = 1.0
    v_start: float = 2.0
    v_step: float = 0.1
    v_max: float = 5.0
    n_max: int = 150
    n_stall: int = 8
    tol: float = 0.02                       # specification window (+/-)
    tol_verify: Optional[float] = None      # verify window; None = tol (S1g guard band: 0.01)
    t_verify_hw: float = 195e-9             # hardware verify read 
    t_rest_sim: float = 5.24e-6             # verify + settling part of the simulated cycle (56.24 us - 51 us)
    noise_method: int = 2                   # Eq. (1) Method 0/1/2
    substeps: int = 4                       # integration substeps per us (8 = authors' replay)

    @property
    def t_step(self) -> float:
        """Hardware time per pulse + verify: plateau + 2 edges + verify (52.2 us for 50 us pulses)."""
        return (self.width_us + 2 * self.edge_us) * 1e-6 + self.t_verify_hw

    @property
    def tol_v(self) -> float:
        return self.tol if self.tol_verify is None else self.tol_verify

    def to_dict(self):
        return asdict(self)


@dataclass
class WriteResult:
    R: np.ndarray            # ideal state after programming (ohm)
    z: np.ndarray            # uncertainty residual after programming (ohm)
    r_read: np.ndarray       # last verify read (ohm)
    ok: np.ndarray           # inside the verify window at the last verify read
    unreachable: np.ndarray  # aborted by the stall rule (drive saturated / boundary reached)
    pulses: np.ndarray
    energy_J: np.ndarray     # cell-level energy (pulses + verify reads)
    time_s: np.ndarray
    target: np.ndarray       # RS target (ohm)
    ok_later: Optional[np.ndarray] = None   # read 0.1 s later still inside the +/- tol specification

    def summary(self):
        n = self.pulses
        d = dict(n=int(n.size), ok=float(self.ok.mean()), unreachable=float(self.unreachable.mean()),
                 pulses_mean=float(n.mean()), pulses_sd=float(n.std()),
                 pulses_p95=float(np.percentile(n, 95)) if n.size else 0.0,
                 energy_mean_J=float(self.energy_J.mean()), time_mean_s=float(self.time_s.mean()),
                 rel_err_rms=float(np.sqrt(np.mean(((self.R - self.target) / self.target)[self.ok] ** 2)))
                 if self.ok.any() else float("nan"))
        if self.ok_later is not None:
            d["ok_later"] = float(self.ok_later.mean())
        return d


def write_verify(R0, R_target, p: RRAMParams, rule: WriteRule = WriteRule(), rng=None, z0=None,
                 access: AccessParams = AccessParams(), record: bool = False, later_read_s: float = 0.1):
    """Program every element from R0 to R_target (arrays, ohm). p may carry per-element (D2D) parameters.

    Returns a WriteResult (and the per-pulse history if record=True).  `ok_later` reproduces the bench's
    "later read in +/-2 %" column: a read `later_read_s` after programming, with the residual relaxed to its
    stationary distribution (Method 2) or redrawn (Method 1)."""
    rng = rng or np.random.default_rng()
    R = np.array(R0, float, copy=True)
    Rt = np.broadcast_to(np.asarray(R_target, float), R.shape).copy()
    z = np.zeros_like(R) if z0 is None else np.array(z0, float, copy=True)
    nm = rule.noise_method
    c1 = rule.controller.upper() == "C1"
    target = rule.read_a * Rt + rule.read_b
    tv = rule.tol_v
    lo, hi = target * (1 - tv), target * (1 + tv)
    t_pulse = (rule.width_us + rule.edge_us) * 1e-6

    def read(R, z):
        return rule.read_a * np.maximum(R + z, 1.0) + rule.read_b

    # initial verify read (counted: one read per event, as in the bench)
    z = advance_residual(z, R, rule.v_read, rule.t_verify, p, rng, nm) if nm else z
    r_read = read(R, z)
    E = rule.v_read * np.abs(current(R, rule.v_read, p)) * rule.t_verify * np.ones(R.shape)
    amp = np.full(R.shape, rule.v_start)
    last_pol = np.zeros(R.shape); last_d = np.zeros(R.shape)
    n_at_max = np.zeros(R.shape, int)
    hist_r = np.zeros((rule.n_max + 1,) + R.shape)   # reads after each pulse (for the C1 stall rule)
    stall0 = np.zeros(R.shape, int)                  # C0 stall counter
    n = np.zeros(R.shape, int)
    done = (r_read >= lo) & (r_read <= hi)
    unreach = np.zeros(R.shape, bool)
    hist = [] if record else None
    for it in range(rule.n_max):
        act = ~(done | unreach)
        if not act.any():
            break
        pol = np.where(r_read < lo, 1.0, -1.0)
        gap = np.abs(target - r_read)
        newpol = pol != last_pol
        near = (last_d > 0) & (gap < 2.0 * last_d)
        if c1:
            with np.errstate(divide="ignore", invalid="ignore"):
                k = np.round(np.log(np.maximum(0.6 * gap, 1e-12) / np.where(last_d > 0, last_d, 1.0)) / np.log(K_V))
            k = np.clip(np.nan_to_num(k), -5, 1)
            amp_near = np.clip(amp + rule.v_step * k, rule.v_start, rule.v_max)
        else:
            amp_near = amp                                       # C0: hold
        amp_new = np.where(newpol, rule.v_start,
                           np.where(near, amp_near, np.minimum(amp + rule.v_step, rule.v_max)))
        amp = np.where(act, np.round(amp_new, 6), amp)
        n_at_max = np.where(act & newpol, 0, n_at_max)
        stall0 = np.where(act & newpol, 0, stall0)
        # --- pulse on the active elements only
        pa = _subset_params(p, act)
        Ra = R[act]
        vdev = device_voltage(amp[act], pol[act], Ra, pa, rule.v_pren, access)
        Rn = pulse(Ra, vdev, rule.width_us, pa, edge_us=rule.edge_us, substeps=rule.substeps)
        E[act] += pulse_energy(amp[act], vdev, np.sqrt(Ra * Rn), rule.width_us * 1e-6, rule.edge_us * 1e-6, pa)
        E[act] += rule.v_read * np.abs(current(Rn, rule.v_read, pa)) * rule.t_verify
        if nm:
            za = advance_residual(z[act], Rn, np.abs(vdev), t_pulse, pa, rng, nm)
            za = advance_residual(za, Rn, rule.v_read, rule.t_rest_sim, pa, rng, nm)
            z[act] = za
        R[act] = Rn
        r_new = read(R, z)
        d = np.abs(r_new - r_read)
        last_d = np.where(act, d, last_d)
        at_max = act & (amp >= rule.v_max - 1e-9)
        n_at_max = np.where(act, np.where(at_max, n_at_max + 1, 0), n_at_max)
        hist_r[it + 1] = np.where(act, r_new, hist_r[it])
        if c1:
            ref = hist_r[max(it + 1 - (rule.n_stall - 1), 0)]
            stalled = (n_at_max >= rule.n_stall) & (np.abs(r_new - ref) < 0.25 * tv * target)
        else:
            stall0 = np.where(act, np.where(at_max & (d < 1e-4 * r_read), stall0 + 1, 0), stall0)
            stalled = stall0 >= rule.n_stall
        r_read = np.where(act, r_new, r_read)
        last_pol = np.where(act, pol, last_pol)
        n += act
        done |= act & (r_read >= lo) & (r_read <= hi)
        unreach |= act & ~done & stalled
        if record:
            hist.append(dict(it=it + 1, R=R.copy(), r_read=r_read.copy(), amp=amp.copy(), pol=pol.copy(),
                             act=act.copy()))
    # read later (bench: 0.1 s after programming), judged against the +/- tol specification
    if nm == 2:
        zl = advance_residual(z, R, rule.v_read, later_read_s, p, rng, 2)    # ~ stationary (tau = 20 ms)
    elif nm == 1:
        zl = stationary_sd(R, rule.v_read, p, 1) * rng.standard_normal(R.shape)
    else:
        zl = np.zeros_like(R)
    r_later = read(R, zl)
    ok_later = done & (np.abs(r_later / target - 1) <= rule.tol)
    res = WriteResult(R=R, z=z, r_read=r_read, ok=done, unreachable=unreach, pulses=n, energy_J=E,
                      time_s=n * rule.t_step + rule.t_verify_hw, target=Rt, ok_later=ok_later)
    return (res, hist) if record else res


def _subset_params(p: RRAMParams, mask):
    """Restrict array-valued (per-element) parameters to the active elements."""
    kw = {}
    for k, v in p.__dict__.items():
        if isinstance(v, np.ndarray) and v.shape == mask.shape:
            kw[k] = v[mask]
    return p.with_(**kw) if kw else p
