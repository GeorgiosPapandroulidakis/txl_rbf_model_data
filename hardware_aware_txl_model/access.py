"""
access.py -- programming access path of one TXL element: the RRAM in series with its access nMOS.

During a write the device does not see the full driver amplitude: the access nMOS drops part of it, and for a
resistance-lowering (negative) write it acts as a source follower whose output saturates near
V_gate - V_T(body).  This sets a floor (about 70 kOhm at a 5 V gate, about 48 kOhm at 6 V) below which an element
cannot be moved downwards.  The series circuit is solved with
  * the device current of Eq. (5) of the RRAM model (rram_model.current), and
  * a square-law nMOS with body effect:  I = k (V_ov V_ds - V_ds^2 / 2) (linear) or k/2 V_ov^2 (saturation),
    V_T = V_T0 + gamma (sqrt(phi + V_SB) - sqrt(phi)).
(k, V_T0, gamma, phi) were fitted to 1,152 SPICE write pulses of the cell (both polarities, gate at 5 V and 6 V):
device-voltage error 25 mV r.m.s.; pulse energy within -5 / +14 % of the SPICE source energy.

Write +  (R up):   TE = amp, BE = 0;  nMOS drain = internal node, source = 0, gate = PREN.
Write -  (R down): TE = 0,  BE = amp; nMOS drain = BE, source = internal node, gate = PREN.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

from .rram_model import RRAMParams, current


@dataclass
class AccessParams:
    k: float = 8.36564303e-04       # A/V^2
    vt0: float = 0.426199381         # V
    gamma: float = 0.904040699       # V^0.5
    phi: float = 1.2                 # V (fit hit its upper bound; effective value)
    source: str = "fit to 1152 SPICE write pulses of the cell, rms 25 mV"

    def to_dict(self):
        return asdict(self)


def _nmos(vg, vs, vd, a: AccessParams):
    vt = a.vt0 + a.gamma * (np.sqrt(a.phi + np.maximum(vs, 0)) - np.sqrt(a.phi))
    vov = np.maximum(vg - vs - vt, 0.0)
    vds = np.maximum(vd - vs, 0.0)
    return np.where(vds < vov, a.k * (vov * vds - vds ** 2 / 2), a.k / 2 * vov ** 2)


def device_voltage(amp, pol, R, p: RRAMParams, v_pren: float = 5.0, a: AccessParams = AccessParams(), iters=40):
    """Device voltage (signed) for driver amplitude amp (>0), polarity pol (+1 R-up / -1 R-down) and state R.
    Vectorised bisection on the internal node BEUR (both residuals are monotone in BEUR)."""
    amp = np.asarray(amp, float)
    pol = np.asarray(pol, float)
    R = np.asarray(R, float)
    shape = np.broadcast(amp, pol, R).shape
    amp = np.broadcast_to(amp, shape); pol = np.broadcast_to(pol, shape); R = np.broadcast_to(R, shape)
    lo = np.zeros(shape); hi = amp.copy()
    for _ in range(iters):
        x = 0.5 * (lo + hi)
        # positive write: f(x) = I_dev(amp - x) - I_nmos(drain = x)    decreasing in x
        fp = current(R, amp - x, p) - _nmos(v_pren, 0.0, x, a)
        # negative write: f(x) = |I_dev(-x)| - I_nmos(source = x, drain = amp)   increasing in x
        fn = np.abs(current(R, -x, p)) - _nmos(v_pren, x, amp, a)
        go_up = np.where(pol > 0, fp > 0, fn < 0)
        lo = np.where(go_up, x, lo); hi = np.where(go_up, hi, x)
    x = 0.5 * (lo + hi)
    return np.where(pol > 0, amp - x, -x)


def pulse_energy(amp, v_dev, R, width_s, edge_s, p: RRAMParams):
    """Energy drawn from the driver for one pulse (J): amp * |I_dev| over plateau + one edge (trapezoid)."""
    return np.abs(amp * current(R, v_dev, p)) * (width_s + edge_s)
