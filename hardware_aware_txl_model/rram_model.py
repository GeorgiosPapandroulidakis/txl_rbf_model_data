"""
rram_model.py -- compact switching and uncertainty model of the RRAM element (vectorised over devices).

Python implementation of the published extended memristive switching-uncertainty model
    G. Huang, B. D. Rowlinson, A. Serb, S. Wang, T. Prodromakis, "An Extended Memristive Switching Uncertainty
    Model", IEEE Trans. Electron Devices 73(7), 2026, doi:10.1109/TED.2026.3692142
(Pt/TiOx/Pt devices; Eqs. 1 and 3-5 and Algorithm 1 of the paper).  Parameters are read from the authors'
Verilog-A files in data/rram_va (one file per device and pulse-width calibration).  The same Verilog-A model is
used in the SPICE simulations of the TXL cell, so the Python model and the circuit simulations share one device.

Model content
  Eq. (5)  I-V:          I = a sinh(b v) / R                         (separate a, b for each polarity)
  Eq. (3)  switching:    dR/dt = g(v) (R_b - R)^2,  g(v) = A (e^{|v|/t} - 1), active only for |v| > v_th = 0.5 V
  Eq. (4)  boundary:     R_b(v, tau) = r_a e^{r_b |v|} (ln(1 + tau) + r_c)  (tau: time above threshold, us)
  Eq. (1)  uncertainty:  sigma(R, |v|), the SD of the resistance fluctuation; the residual z follows a tethered
                         random walk (an Ornstein-Uhlenbeck process, Method 2 of the paper, tau = 20 ms)
State conventions: R is the ideal state (ohm), z the uncertainty residual (ohm); the circuit sees
R_used = max(R_min, R + z).  A positive device voltage raises R.

Not contained in the published model (added at application level in variability.py, labelled as emulated):
device-to-device spread of the switching law, retention drift, stuck devices.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import Optional

import numpy as np

VA_DIR = Path(__file__).resolve().parent / "data" / "rram_va"

_KEYS = ["Ap", "tp", "An", "tn", "rp_a", "rp_b", "rp_c", "rn_a", "rn_b", "rn_c", "ap", "bp", "an", "bn",
         "sigma_A", "sigma_a", "sigma_B", "sigma_C", "sigma_c", "sigma_RS0", "Rinit", "write_threshold",
         "pw_for_correction", "interval_for_correction", "tau_tether", "noise_step", "min_resistance"]


@dataclass
class RRAMParams:
    """Parameter set of one device and pulse-width calibration (Table V of the paper). Fields may be scalars or arrays
    (per-device values broadcast over elements)."""
    name: str
    Ap: float; tp: float; An: float; tn: float
    rp_a: float; rp_b: float; rp_c: float
    rn_a: float; rn_b: float; rn_c: float
    ap: float; bp: float; an: float; bn: float
    sigma_A: float; sigma_a: float; sigma_B: float; sigma_C: float; sigma_c: float; sigma_RS0: float
    Rinit: float = 20e3
    write_threshold: float = 0.5
    pw_for_correction: float = 50e-6
    interval_for_correction: float = 10e-3
    tau_tether: float = 20e-3
    noise_step: float = 5e-6
    min_resistance: float = 1.0
    sigma_d: float = 0.0          # per-device offset of log10(sigma) (published D2D of Eq. 1, scenario S1; 0 = DUT1)

    @classmethod
    def from_va(cls, dut: int = 1, width_us: int = 50, va_dir: Optional[Path] = None) -> "RRAMParams":
        f = Path(va_dir or VA_DIR) / f"Pt_TiOx_Pt_DUT{dut}_{width_us}us.va"
        src = f.read_text()
        d = {k: float(v) for k, v in re.findall(r"parameter real (\w+) = ([-+.\deE]+)", src)}
        return cls(name=f"RRAM model, DUT{dut}, {width_us} us calibration", **{k: d[k] for k in _KEYS if k in d})

    def to_dict(self):
        d = asdict(self)
        return {k: (np.asarray(v).tolist() if not isinstance(v, str) else v) for k, v in d.items()}

    def with_(self, **kw) -> "RRAMParams":
        return replace(self, **kw)


# ---------------------------------------------------------------------------------------------- Eq. (5)
def current(R, v, p: RRAMParams):
    """Terminal current (A) for device voltage v (V) and resistance R (ohm), Eq. (5)."""
    R = np.maximum(np.asarray(R, float), p.min_resistance)
    v = np.asarray(v, float)
    return np.where(v > 0, p.ap * np.sinh(p.bp * v), p.an * np.sinh(p.bn * v)) / R


def read_resistance(R_used, v_read, p: RRAMParams):
    """Chord resistance v/I seen by a read at v_read (device only, no access device)."""
    return np.asarray(v_read) / current(R_used, v_read, p)


# ---------------------------------------------------------------------------------------------- Eq. (1)
def sigma(R, u, p: RRAMParams):
    """Intrinsic uncertainty sigma (ohm): SD of adjacent resistance differences at state R and |v| = u.
    Exactly as device_sigma() in the authors' VA (log is base 10 in Verilog-A), plus the optional per-device
    offset sigma_d of log10(sigma) used by the variability scenarios S1/S2 (0 for the nominal device)."""
    R = np.asarray(R, float)
    u = np.asarray(u, float)
    out = np.zeros(np.broadcast(R, u).shape)
    RS0 = np.asarray(p.sigma_RS0, float)
    ok = R > RS0
    log_r = np.log10(np.where(ok, R, 2 * RS0))
    x = p.sigma_c * (log_r - np.log10(RS0))
    ok &= x > 0
    with np.errstate(over="ignore", divide="ignore"):
        se = np.where(ok, 1.0 / np.where(x > 0, x, 1.0), 0.0)
        ok &= se < 700
        log_s = (p.sigma_A * np.exp(u / p.sigma_a) + p.sigma_B * log_r - p.sigma_C * np.exp(np.minimum(se, 700))
                 + p.sigma_d)
        ok &= log_s > -300
        out = np.where(ok, 10.0 ** np.minimum(log_s, 300), 0.0)
    return out


def advance_residual(z, R, u, dt, p: RRAMParams, rng, method: int = 2):
    """Advance the uncertainty residual z over an interval dt (s) at |v| = u.

    Method 2 (tethered random walk, the authors' default):  the VA update
        z <- z - dt z / tau + sigma sqrt(dt / dt_char) xi      per noise_step
    is linear, so over an interval of length dt it is an Ornstein-Uhlenbeck process with the exact update
        z <- z e^{-dt/tau} + sigma sqrt(tau / (2 dt_char) (1 - e^{-2 dt/tau})) xi .
    Method 1: independent residual of SD sigma/sqrt(2) (redrawn).  Method 0: z = 0."""
    if method == 0:
        return np.zeros_like(np.asarray(z, float))
    s = sigma(R, u, p)
    xi = rng.standard_normal(np.shape(s))
    if method == 1:
        return s * xi / np.sqrt(2.0)
    tau = p.tau_tether
    dt_char = p.pw_for_correction + p.interval_for_correction
    a = np.exp(-np.asarray(dt) / tau)
    return z * a + s * np.sqrt(tau / (2 * dt_char) * (1 - a * a)) * xi


def stationary_sd(R, u, p: RRAMParams, method: int = 2):
    """Stationary SD of the residual (ohm)."""
    s = sigma(R, u, p)
    if method == 1:
        return s / np.sqrt(2)
    if method == 2:
        return s * np.sqrt(p.tau_tether / (2 * (p.pw_for_correction + p.interval_for_correction)))
    return 0 * s


# ---------------------------------------------------------------------------------------------- Eqs. (3)-(4)
def pulse(R, v, width_us, p: RRAMParams, edge_us: float = 1.0, substeps: int = 8, mid: bool = False):
    """Apply one trapezoidal device-voltage pulse (linear edges `edge_us`, plateau `width_us`, peak v) to the
    ideal state R.  Vectorised over devices: R, v and any parameter of p may be arrays of the same shape.
    Numerics follow the authors' replay: 8x finer steps on the edges, semi-implicit update of Eq. (3).
    Returns the new ideal state (and, with mid=True, also the state at the middle of the plateau)."""
    R = np.array(R, float, copy=True)
    v = np.broadcast_to(np.asarray(v, float), R.shape)
    u = np.abs(v)
    pos = v > 0
    vth = p.write_threshold
    active = u > vth
    if not np.any(active):
        return (R, R.copy()) if mid else R
    width_us = float(width_us)
    n_edge = int(round(edge_us))
    segs = []          # (t_start_us, t_end_us, kind) kind: 0 rise, 1 plateau, 2 fall
    segs.append((0.0, edge_us, 0)); segs.append((edge_us, edge_us + width_us, 1))
    segs.append((edge_us + width_us, 2 * edge_us + width_us, 2))
    # parameters (broadcast)
    Ap, tp, An, tn = (np.broadcast_to(np.asarray(getattr(p, k), float), R.shape) for k in ("Ap", "tp", "An", "tn"))
    rpa, rpb, rpc = (np.broadcast_to(np.asarray(getattr(p, k), float), R.shape) for k in ("rp_a", "rp_b", "rp_c"))
    rna, rnb, rnc = (np.broadcast_to(np.asarray(getattr(p, k), float), R.shape) for k in ("rn_a", "rn_b", "rn_c"))
    uu = np.where(active, u, 1.0)
    t_cross = edge_us * vth / uu          # time (us) when the rising edge crosses vth
    t_mid = edge_us + width_us / 2
    R_mid = None
    for (t0, t1, kind) in segs:
        n = max(1, int(round((t1 - t0) * substeps * (8 if kind != 1 else 1))))
        dt = (t1 - t0) / n
        for m in range(n):
            tl = t0 + (m + 0.5) * dt
            if kind == 0:
                ux = u * (tl / edge_us)
            elif kind == 1:
                ux = u
            else:
                ux = u * ((2 * edge_us + width_us - tl) / edge_us)
            on = active & (ux > vth)
            if not np.any(on):
                continue
            el = np.maximum(tl - t_cross, 0.0)
            lg = np.log1p(el)
            rb_p = rpa * np.exp(rpb * ux) * (lg + rpc)
            rb_n = rna * np.exp(rnb * ux) * (lg + rnc)
            g_p = Ap * np.expm1(ux / tp)
            g_n = An * np.expm1(ux / tn)
            rb = np.where(pos, rb_p, rb_n)
            g = np.where(pos, g_p, g_n)
            act = on & np.where(pos, R < rb, (R > rb) & (rb > 0))
            df = rb - R
            h = dt * 1e-6
            step = g * df * df * h / (1 + g * df * h)
            R = np.where(act, R + step, R)
            if mid and R_mid is None and kind == 1 and tl + 0.5 * dt >= t_mid - 1e-9:
                R_mid = R.copy()
    if mid:
        return R, (R_mid if R_mid is not None else R.copy())
    return R


def boundary(v, tau_us, p: RRAMParams):
    """Eq. (4) boundary for a pulse of amplitude v after tau_us microseconds above threshold."""
    u = np.abs(v)
    lg = np.log1p(tau_us)
    return np.where(np.asarray(v) > 0, p.rp_a * np.exp(p.rp_b * u) * (lg + p.rp_c),
                    p.rn_a * np.exp(p.rn_b * u) * (lg + p.rn_c))


# ---------------------------------------------------------------------------------------------- Fig. 7 replay
def fig7_program(dut: int) -> np.ndarray:
    levels = .25 + .5 * np.arange(10)
    amps = np.r_[levels, -levels] if dut == 1 else np.column_stack((levels, -levels)).ravel()
    return np.repeat(amps, 200)


def fig7_replay(p: RRAMParams, dut: int, width_us: int, substeps: int = 8, method: int = 0, rng=None,
                gap_s: float = 10e-3):
    """Deterministic (method 0) or noisy (method 1/2) replay of the authors' Fig. 7 pulse train.
    Returns (ideal state, used state) at each write midpoint."""
    rng = rng or np.random.default_rng(0)
    volts = fig7_program(dut)
    R = np.array(p.Rinit, float)
    z = np.array(0.0)
    ideal = np.empty(len(volts)); used = np.empty(len(volts))
    for k, v in enumerate(volts):
        R_new, R_half = pulse(R, v, width_us, p, substeps=substeps, mid=True)
        ideal[k] = R_half
        # residual at the midpoint: the gap at 0 V, then half of the pulse at |v|
        if method:
            z = advance_residual(z, R, 0.0, gap_s, p, rng, method)
            z = advance_residual(z, R_half, abs(v), width_us / 2 * 1e-6, p, rng, method)
        used[k] = max(p.min_resistance, R_half + float(z))
        R = R_new
    return ideal, used
