"""
cell.py -- TXL cell (9T4R): window response, edge laws and CMOS mismatch, calibrated on SPICE.

The cell is two source-degenerated RRAM-CMOS inverters.  R_M1 sets the lower switching threshold, R_M2 the upper
one, and the cell drives current into the matchline only when the input lies between them.  Its normalised
current (1 = nominal peak of a wide window) is a product of two logistic edges:

    g(x) = A * S((x - c_lo) / s_lo) * S((c_hi - x) / s_hi),     S(z) = 1 / (1 + e^-z)

    c_lo = Phi_lo(R_M1),  s_lo = Sig_lo(R_M1)    lower edge: position and steepness, set by R_M1 only
    c_hi = Phi_hi(R_M2),  s_hi = Sig_hi(R_M2)    upper edge: set by R_M2 only

Phi and Sig ("edge laws") are monotone (PCHIP) interpolants in ln R of double-sigmoid fits to a dense SPICE DC
sweep of the cell (31 resistance values from 5 kOhm to 1 MOhm per element; data/cell_card_T2.json).  The product
form reproduces the collapse of the peak current when the two edges approach (windows narrower than ~50 mV).

CMOS mismatch (static, per cell): d_lo ~ N(0, sd_lo(R_M1)), d_hi ~ N(0, sd_hi(R_M2)), A ~ N(1, sd_A) with
corr(A, d_hi) = rho_A_hi, all from a SPICE Monte Carlo of the cell with local transistor mismatch.  The RRAM state
spread enters only through R_M1 and R_M2 (rram_model.py), never twice.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from ._paths import DATA as CAL


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


@dataclass
class CellCard:
    bias: str
    lnR: np.ndarray            # grid (ln ohm)
    c_lo: np.ndarray           # sigmoid centre of the rising edge vs R_M1 (V)
    c_hi: np.ndarray           # sigmoid centre of the falling edge vs R_M2 (V)
    s_lo: np.ndarray           # edge width (V)
    s_hi: np.ndarray
    th_lo_half: np.ndarray     # half-peak crossing (SPICE definition), for reporting
    th_hi_half: np.ndarray
    i_peak_A: float            # nominal peak current of a wide window
    # CMOS mismatch model
    sd_lo_V: dict = field(default_factory=dict)   # {"lnR": [...], "sd": [...]}
    sd_hi_V: dict = field(default_factory=dict)
    sd_A: float = 0.13
    rho_A_hi: float = -0.25
    source: str = ""

    # ---------------------------------------------------------------- interpolants
    def _ip(self, y):
        return PchipInterpolator(self.lnR, y, extrapolate=True)

    def __post_init__(self):
        self.lnR = np.asarray(self.lnR, float)
        for k in ("c_lo", "c_hi", "s_lo", "s_hi", "th_lo_half", "th_hi_half"):
            setattr(self, k, np.asarray(getattr(self, k), float))
        self._f = {k: self._ip(getattr(self, k)) for k in ("c_lo", "c_hi", "s_lo", "s_hi", "th_lo_half", "th_hi_half")}
        # inverses (centres decrease with R)
        self._inv_lo = PchipInterpolator(self.c_lo[::-1], self.lnR[::-1], extrapolate=True)
        self._inv_hi = PchipInterpolator(self.c_hi[::-1], self.lnR[::-1], extrapolate=True)
        self._sdlo = PchipInterpolator(np.asarray(self.sd_lo_V["lnR"]), np.asarray(self.sd_lo_V["sd"]), extrapolate=False) if self.sd_lo_V else None
        self._sdhi = PchipInterpolator(np.asarray(self.sd_hi_V["lnR"]), np.asarray(self.sd_hi_V["sd"]), extrapolate=False) if self.sd_hi_V else None

    def _clipR(self, R):
        return np.clip(np.log(np.asarray(R, float)), self.lnR[0], self.lnR[-1])

    def centre_lo(self, R1):
        return self._f["c_lo"](self._clipR(R1))

    def centre_hi(self, R2):
        return self._f["c_hi"](self._clipR(R2))

    def width_lo(self, R1):
        return self._f["s_lo"](self._clipR(R1))

    def width_hi(self, R2):
        return self._f["s_hi"](self._clipR(R2))

    def R1_for(self, c_lo):
        """R_M1 that puts the rising-edge centre at c_lo (clipped to the characterised range)."""
        return np.exp(np.clip(self._inv_lo(np.asarray(c_lo, float)), self.lnR[0], self.lnR[-1]))

    def R2_for(self, c_hi):
        return np.exp(np.clip(self._inv_hi(np.asarray(c_hi, float)), self.lnR[0], self.lnR[-1]))

    def range_lo(self, r_min, r_max):
        return float(self.centre_lo(r_max)), float(self.centre_lo(r_min))

    def range_hi(self, r_min, r_max):
        return float(self.centre_hi(r_max)), float(self.centre_hi(r_min))

    # ---------------------------------------------------------------- response
    def g(self, x, R1, R2, d_lo=0.0, d_hi=0.0, A=1.0):
        """Normalised cell current (1 = nominal peak of a wide window). Broadcasts."""
        clo = self.centre_lo(R1) + d_lo
        chi = self.centre_hi(R2) + d_hi
        return A * sig((x - clo) / self.width_lo(R1)) * sig((chi - x) / self.width_hi(R2))

    def g_from_edges(self, x, c_lo, c_hi, s_lo, s_hi, A=1.0):
        return A * sig((x - c_lo) / s_lo) * sig((c_hi - x) / s_hi)

    # ---------------------------------------------------------------- mismatch
    def sample_mismatch(self, R1, R2, rng, scale=1.0):
        R1 = np.asarray(R1, float); R2 = np.asarray(R2, float)
        shp = np.broadcast(R1, R2).shape
        sdl = self._sdlo(np.clip(np.log(R1), self.sd_lo_V["lnR"][0], self.sd_lo_V["lnR"][-1])) if self._sdlo else 0.014
        sdh = self._sdhi(np.clip(np.log(R2), self.sd_hi_V["lnR"][0], self.sd_hi_V["lnR"][-1])) if self._sdhi else 0.022
        z1, z2, z3 = rng.standard_normal((3,) + shp)
        d_lo = scale * sdl * z1
        d_hi = scale * sdh * z2
        A = 1 + scale * self.sd_A * (self.rho_A_hi * z2 + np.sqrt(1 - self.rho_A_hi ** 2) * z3)
        return d_lo, d_hi, np.maximum(A, 0.05)

    # ---------------------------------------------------------------- io
    def to_dict(self):
        d = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items() if not k.startswith("_")}
        return d

    def save(self, path=None):
        path = Path(path or CAL / f"cell_card_{self.bias}.json")
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path

    @classmethod
    def load(cls, bias="T1", path=None):
        d = json.loads(Path(path or CAL / f"cell_card_{bias}.json").read_text())
        return cls(**d)


# ------------------------------------------------------------------------------------------------- fitting
def fit_curve(x, i):
    """Fit I(x) = Ipk S((x-a)/s1) S((b-x)/s2) to one DC curve. Returns dict(a, b, s1, s2, ipk, rms_rel)."""
    from scipy.optimize import least_squares
    i = np.abs(np.asarray(i, float))
    k = int(np.argmax(i)); ipk = i[k]
    y = i / ipk

    def half(xs, ys):
        s = np.nonzero(np.diff(np.sign(ys - 0.5)))[0]
        if not len(s):
            return np.nan
        j = s[0]
        return xs[j] + (0.5 - ys[j]) * (xs[j + 1] - xs[j]) / (ys[j + 1] - ys[j])

    a0 = half(x[:k + 1], y[:k + 1]); b0 = half(x[k:], y[k:])
    if not np.isfinite(a0):
        a0 = x[0]
    if not np.isfinite(b0):
        b0 = x[-1]

    def res(th):
        a, b, s1, s2, A = th
        return A * sig((x - a) / s1) * sig((b - x) / s2) - y

    r = least_squares(res, [a0, b0, 0.03, 0.03, 1.0], bounds=([x[0] - 1, x[0] - 1, 3e-3, 3e-3, 0.2], [x[-1] + 1, x[-1] + 1, 0.3, 0.3, 3]))
    a, b, s1, s2, A = r.x
    return dict(a=a, b=b, s1=s1, s2=s2, ipk=ipk * A, rms_rel=float(np.sqrt(np.mean(r.fun ** 2))), th_lo_half=a0, th_hi_half=b0)


def mismatch_tables(mc_csv):
    """Per-state CMOS mismatch (cmos=1, sigma_R=0) -> sd of TH_LO vs R_M1 and TH_HI vs R_M2, sd_A, rho."""
    import pandas as pd
    d = pd.read_csv(mc_csv)
    c = d[(d.cmos == 1) & (d.sigma_R == 0)].copy()
    # state names "<R1k>M<R2k>"
    c["R1"] = c.state.str.split("M").str[0].astype(float) * 1e3
    c["R2"] = c.state.str.split("M").str[1].astype(float) * 1e3
    lo = c.groupby("R1").th_lo.std()
    hi = c.groupby("R2").th_hi.std()
    rel = c.groupby("state").i_peak_uA.transform(lambda s: s / s.mean() - 1)
    dhi = c.th_hi - c.groupby("state").th_hi.transform("mean")
    return dict(sd_lo_V=dict(lnR=np.log(lo.index.values).tolist(), sd=lo.values.tolist()),
                sd_hi_V=dict(lnR=np.log(hi.index.values).tolist(), sd=hi.values.tolist()),
                sd_A=float(rel.std()), rho_A_hi=float(np.corrcoef(rel, dhi)[0, 1]))
