"""
dac.py -- per-column mapping of features to TXL input voltages.

Each column (feature) i is driven by one DAC shared by all rows (the input line runs across every row), so the
mapping is a per-column affine map with quantisation:

    V_i = clip( v_c + g_i (f_i - m_i) + o_i ,  v_lo, v_hi ),   quantised to `bits` over [v_lo, v_hi]

  m_i  median of feature i on the registration data
  g_i  gain: the robust spread (q .. 1-q quantiles) of feature i is mapped onto span_V volts
  v_c  centre voltage, set to the middle of the region where both window edges of a cell can be placed
  o_i  digital offset register (input re-centring without writes)
The map is fitted once and then frozen; only the offsets o_i may move on-line.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ColumnDAC:
    v_c: float = 1.30            # centre voltage (V)
    span_V: float = 0.40         # volts spanned by the q..1-q feature range
    q: float = 0.05
    v_lo: float = 0.70           # DAC output range (V)
    v_hi: float = 2.00
    bits: int = 8
    m: np.ndarray = None
    g: np.ndarray = None
    o: np.ndarray = None

    @classmethod
    def for_array(cls, arr, span_V=0.40, **kw):
        """Centre the map on the narrow-window region of a TXLArray's envelope."""
        r = arr.feasible_edges()["narrow_window_region"]
        return cls(v_c=float(np.mean(r)), span_V=span_V, **kw)

    def fit(self, F):
        F = np.asarray(F, float)
        self.m = np.median(F, 0)
        lo, hi = np.quantile(F, self.q, 0), np.quantile(F, 1 - self.q, 0)
        self.g = self.span_V / np.maximum(hi - lo, 1e-9)
        self.o = np.zeros(F.shape[1])
        return self

    @property
    def lsb(self):
        return (self.v_hi - self.v_lo) / (2 ** self.bits - 1)

    def __call__(self, F, offset=True, extra=None):
        """extra: additional per-column offset in volts (the re-centring register of the head).  It is added
        BEFORE clipping and quantisation, as a digital offset register in front of the DAC would be."""
        V = self.v_c + self.g * (np.asarray(F, float) - self.m) + (self.o if offset else 0.0)
        if extra is not None:
            V = V + extra
        V = np.clip(V, self.v_lo, self.v_hi)
        return self.v_lo + np.round((V - self.v_lo) / self.lsb) * self.lsb

    def volts_per_unit(self):
        """dV/df per column (to convert feature-space spreads into volts)."""
        return self.g

    def state(self):
        return dict(v_c=self.v_c, span_V=self.span_V, q=self.q, v_lo=self.v_lo, v_hi=self.v_hi, bits=self.bits)
