"""
variability.py -- device variability and non-idealities added on top of the compact RRAM model.

Published spread (used by default, scenario S1):
  * formed state of every element ~ U(10, 30) kOhm;
  * device-to-device spread of the Eq. (1) uncertainty law: offset of log10(sigma) ~ U(+/-0.0725),
    sigma_A x U(0.862, 1.138), RS0 ~ U(330.9, 758.0) ohm.
Emulated extensions (assumptions, off by default, used only for sensitivity studies):
  D2D     log-normal multipliers on the switching gains (Ap, An), the boundary prefactors (rp_a, rn_a), the formed
          state and the I-V prefactors (S2 adds 0.3 on Ap, An and 0.1 on rp_a, rn_a)
  DRIFT   retention: ln R of each element performs a slow random walk, SD = k_d log10(1 + t / t0)
  STUCK   a fraction p_stuck of elements does not switch (pinned at the formed state or at a high state)
  LEVELS  quantisation of the targets to N levels in ln R (multi-level programming resolution)
Scenarios: S0 nominal device; S1 published variability (default of the hardware-aware model); S2 S1 + assumed
switching-law D2D; S1g S1 with a +/-1 % verify guard band.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .rram_model import RRAMParams

D2D_KEYS_RATE = ("Ap", "An")
D2D_KEYS_BOUND = ("rp_a", "rn_a")
D2D_KEYS_IV = ("ap", "an")


@dataclass
class VariabilityCfg:
    s_d2d_rate: float = 0.0       # SD of ln multiplier on Ap, An
    s_d2d_bound: float = 0.0      # SD of ln multiplier on rp_a, rn_a
    s_d2d_form: float = 0.0       # SD of ln multiplier on Rinit (formed state)
    s_d2d_iv: float = 0.0         # SD of ln multiplier on ap, an (read map)
    k_drift: float = 0.0          # SD growth of ln R per decade of time (1/decade)
    t0_drift: float = 1.0         # s
    mu_drift: float = 0.0         # mean ln R shift per decade (signed)
    p_stuck: float = 0.0
    stuck_mode: str = "formed"    # "formed" or "hrs"
    r_stuck_hrs: float = 1e6
    levels: int = 0               # 0 = continuous
    r_form_range: tuple = ()      # (lo, hi): formed state ~ U(lo, hi) per element (overrides s_d2d_form); () = off
    eq1_d2d: bool = False         # published D2D of the Eq. (1) uncertainty surface (S1)
    guard_band: bool = False      # S1g marker (the verify window itself is set on the WriteRule)
    label: str = "emulated"

    def to_dict(self):
        return asdict(self)

    # ---------------------------------------------------------------- variability scenarios
    @classmethod
    def S0(cls, **kw):
        return cls(label="S0 nominal (published model)", **kw)

    @classmethod
    def S1(cls, **kw):
        return cls(r_form_range=(10e3, 30e3), eq1_d2d=True, label="S1 published variability", **kw)

    @classmethod
    def S2(cls, **kw):
        return cls(r_form_range=(10e3, 30e3), eq1_d2d=True, s_d2d_rate=0.3, s_d2d_bound=0.1,
                   label="S2 published + assumed switching-law D2D", **kw)

    @classmethod
    def S1g(cls, **kw):
        return cls(r_form_range=(10e3, 30e3), eq1_d2d=True, guard_band=True,
                   label="S1g published variability, +/-1 % verify guard band", **kw)

    @classmethod
    def d2d(cls, s, **kw):
        """Convenience: one spread value for rate, boundary, formed state and I-V."""
        return cls(s_d2d_rate=s, s_d2d_bound=s, s_d2d_form=s, s_d2d_iv=0.5 * s, **kw)


def sample_devices(p: RRAMParams, shape, cfg: VariabilityCfg, rng) -> RRAMParams:
    """Per-device parameter arrays (shape) with the configured D2D spread."""
    kw = {}

    def mult(s):
        return np.exp(s * rng.standard_normal(shape)) if s > 0 else np.ones(shape)

    for k in D2D_KEYS_RATE:
        kw[k] = getattr(p, k) * mult(cfg.s_d2d_rate)
    for k in D2D_KEYS_BOUND:
        kw[k] = getattr(p, k) * mult(cfg.s_d2d_bound)
    for k in D2D_KEYS_IV:
        kw[k] = getattr(p, k) * mult(cfg.s_d2d_iv)
    if cfg.r_form_range:
        kw["Rinit"] = rng.uniform(cfg.r_form_range[0], cfg.r_form_range[1], shape)
    else:
        kw["Rinit"] = p.Rinit * mult(cfg.s_d2d_form)
    if cfg.eq1_d2d:
        kw["sigma_d"] = rng.uniform(-0.0725, 0.0725, shape)
        kw["sigma_A"] = p.sigma_A * rng.uniform(0.862, 1.138, shape)
        kw["sigma_RS0"] = rng.uniform(330.9, 758.0, shape)
    return p.with_(**kw)


def sample_stuck(shape, cfg: VariabilityCfg, rng):
    return rng.random(shape) < cfg.p_stuck if cfg.p_stuck > 0 else np.zeros(shape, bool)


def drift_sd(t, cfg: VariabilityCfg):
    """SD of the ln R relaxation after time t (s) since programming."""
    return cfg.k_drift * np.log10(1 + np.asarray(t, float) / cfg.t0_drift)


def apply_drift(R_prog, t, cfg: VariabilityCfg, rng, z_drift=None):
    """State after time t since programming. z_drift (standard normal, per device) can be fixed so that
    the same device drifts consistently over time (random walk in log-time realised by one draw per device
    plus incremental noise is approximated by a fixed per-device direction)."""
    if cfg.k_drift == 0 and cfg.mu_drift == 0:
        return np.asarray(R_prog, float)
    z = rng.standard_normal(np.shape(R_prog)) if z_drift is None else z_drift
    dec = np.log10(1 + np.asarray(t, float) / cfg.t0_drift)
    return np.asarray(R_prog) * np.exp(cfg.mu_drift * dec + cfg.k_drift * dec * z)


def k_drift_for(sigma_R, t, t0=1.0):
    """k_drift that gives an ln R spread sigma_R after time t (s)."""
    return sigma_R / np.log10(1 + t / t0)


def quantise(R, cfg: VariabilityCfg, r_min, r_max):
    if not cfg.levels:
        return R
    g = np.linspace(np.log(r_min), np.log(r_max), cfg.levels)
    x = np.log(np.clip(R, r_min, r_max))
    return np.exp(g[np.abs(x[..., None] - g).argmin(-1)])
