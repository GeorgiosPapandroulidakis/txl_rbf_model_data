"""analytical.py -- the analytical TXL: the first-order framework of the manuscript, as a reference model.

The manuscript describes how the TXL works with a first-order analytical model of the 9T4R cell (square-law
transistors, a constant switching current I_s, identical inverter stages):

    threshold law        V_TH(R_M) = V_TH0 + I_s (R_B - k_r R_M) / (1 + k_r)                      (Eq. 1)
                         k_r = sqrt(beta_p / beta_n),  V_TH0 = (V_tn + k_r (V_DD - |V_tp|)) / (1 + k_r)
    encoding             R_M1 = R_B/k_r - A (mu - sigma - V_TH0),  R_M2 = R_B/k_r - A (mu + sigma - V_TH0)
                         A = (1 + k_r) / (I_s k_r)                                                (Eqs. 5-6)
    window (analytical)  g(x) = S((x - c_lo)/s) * S((c_hi - x)/s),  c_lo = V_TH(R_M1) = mu - sigma,
                         c_hi = V_TH(R_M2) = mu + sigma,  s = sigma / k,  A = 1                   (Eq. 14)
    row score            S_m = sum_i g_{m,i}(x_i)   (KCL sum, in units of the full-match cell current)

The hardware-aware model (cell.py, memory.py) evaluates the SAME window equation, g = A S((x-c_lo)/s_lo) S((c_hi-x)/s_hi)
(cell.CellCard.g_from_edges), with edge laws c_lo = Phi_lo(R_M1), c_hi = Phi_hi(R_M2) and edge widths fitted to SPICE
simulations, plus the programmable range, write-and-verify with the RRAM model, CMOS mismatch and matchline readout
noise.  Setting Phi_lo = Phi_hi = V_TH, s_lo = s_hi = sigma/k, A = 1 and removing the non-idealities gives back this
module (see tests/test_basic.py::test_analytical_is_special_case).

Model versions (manuscript Table 4):
    analytical TXL      this module
    ideal TXL           TXLArray(level="ideal")     SPICE-fitted edge laws, programmable range, exact states
    + RRAM device       TXLArray(level="device")    write-and-verify error, read fluctuation, device variability
    hardware-aware TXL  TXLArray(level="hardware")  + CMOS mismatch and matchline readout noise

Parameter sets.  HW_ANALYTICAL is the parameter set of the draft's analytical model used for the MNIST/application
example (V_t = 0.45 V, R_B = 10 kOhm), which places the windows in the input range of the array; HW_SYMBOL is the
first-order set with the R_B = 200 kOhm of the circuit description (V_t = 1.5 V).  Both are illustrative first-order
constants, not fits to the 9T4R cell: with HW_SYMBOL the equal-resistance states of the SPICE symbol example would give
a zero-width window, because the first-order law has no offset between the two inverter stages (the SPICE cell has
0.43-0.60 V).  k = 2 is the edge-steepness factor of the draft model (peak g(mu) = S(k)^2 = 0.776).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional

import numpy as np

HW_ANALYTICAL: Dict[str, float] = dict(V_DD=3.3, V_tn=0.45, V_tp=0.45, beta_n=1.0, beta_p=0.6, I_s=3e-5,
                                       R_B=10e3, R_min=1e3, R_max=1e6)
HW_SYMBOL: Dict[str, float] = dict(V_DD=3.3, V_tn=1.5, V_tp=1.5, beta_n=1.0, beta_p=0.6, I_s=3e-5,
                                   R_B=200e3, R_min=1e3, R_max=1e6)
K_EDGE = 2.0


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, float)))


def derive(hw: Dict[str, float] = HW_ANALYTICAL):
    """(k_r, V_TH0, A) of a parameter set."""
    k_r = float(np.sqrt(hw["beta_p"] / hw["beta_n"]))
    v_th0 = float((hw["V_tn"] + k_r * (hw["V_DD"] - hw["V_tp"])) / (1.0 + k_r))
    a = float((1.0 + k_r) / (hw["I_s"] * k_r))
    return k_r, v_th0, a


def v_th(R, hw: Dict[str, float] = HW_ANALYTICAL):
    """Threshold of one inverter stage for RRAM resistance R (Eq. 1)."""
    k_r, v_th0, _ = derive(hw)
    return v_th0 + hw["I_s"] * (hw["R_B"] - k_r * np.asarray(R, float)) / (1.0 + k_r)


def encode(mu, sigma, hw: Dict[str, float] = HW_ANALYTICAL):
    """(R_M1, R_M2) that place the window edges at mu - sigma and mu + sigma (Eqs. 5-6), clipped to [R_min, R_max]."""
    k_r, v_th0, a = derive(hw)
    base = hw["R_B"] / k_r
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    r1 = np.clip(base - a * (mu - sigma - v_th0), hw["R_min"], hw["R_max"])
    r2 = np.clip(base - a * (mu + sigma - v_th0), hw["R_min"], hw["R_max"])
    return r1, r2


def decode(R1, R2, hw: Dict[str, float] = HW_ANALYTICAL):
    """(mu, sigma) of the window realised by (R_M1, R_M2): mu = (V_hi + V_lo)/2, sigma = (V_hi - V_lo)/2."""
    lo, hi = v_th(R1, hw), v_th(R2, hw)
    return 0.5 * (hi + lo), 0.5 * (hi - lo)


def window(x, mu, sigma, k: float = K_EDGE):
    """Analytical window (Eq. 14): S(k/sigma (x - mu + sigma)) * S(k/sigma (mu + sigma - x))."""
    sigma = np.maximum(np.asarray(sigma, float), 1e-9)
    mu = np.asarray(mu, float)
    x = np.asarray(x, float)
    return _sig(k / sigma * (x - (mu - sigma))) * _sig(k / sigma * ((mu + sigma) - x))


class AnalyticalCell:
    """One cell of the analytical TXL; same methods as api.Cell."""

    def __init__(self, hw: Optional[Dict[str, float]] = None, k: float = K_EDGE):
        self.hw, self.k = dict(hw or HW_ANALYTICAL), k

    def response(self, v_in, r_m1, r_m2):
        mu, sigma = decode(r_m1, r_m2, self.hw)
        return window(v_in, mu, sigma, self.k)

    def edges(self, r_m1, r_m2):
        return v_th(r_m1, self.hw), v_th(r_m2, self.hw)

    def resistances(self, v_lo, v_hi):
        return encode(0.5 * (np.asarray(v_hi) + np.asarray(v_lo)), 0.5 * (np.asarray(v_hi) - np.asarray(v_lo)), self.hw)


@dataclass
class AnalyticalBudget:
    searches: int = 0
    row_searches: int = 0
    writes: int = 0
    clipped_targets: int = 0
    E_search_J: float = 0.0

    def to_dict(self):
        return asdict(self)


class AnalyticalTXLArray:
    """Array of the analytical TXL with the core interface of memory.TXLArray (add_rows, search, predict).

    Windows are programmed exactly through Eqs. 5-6 (resistances clipped to [R_min, R_max]); the row score is the
    sum of the analytical windows in units of the full-match cell current.  No write-and-verify, mismatch or noise.
    Search energy is billed as for the hardware-aware model (e_cell_search_pJ per occupied cell and search)."""

    def __init__(self, D: int, rows_max: int = 48, hw: Optional[Dict[str, float]] = None, k: float = K_EDGE,
                 e_cell_search_pJ: float = 0.45):
        self.D, self.rows_max, self.k = D, rows_max, k
        self.hw = dict(hw or HW_ANALYTICAL)
        self.e_cell = e_cell_search_pJ
        self.R1 = np.full((rows_max, D), np.nan)
        self.R2 = np.full((rows_max, D), np.nan)
        self.labels = np.full(rows_max, -1)
        self.active = np.zeros(rows_max, bool)
        self.budget = AnalyticalBudget()

    @property
    def n_rows(self):
        return int(self.active.sum())

    def add_rows(self, lo, hi, labels):
        """Write rows whose windows are [lo, hi] (volts, shape (n, D)); returns the row indices."""
        lo, hi = np.atleast_2d(lo).astype(float), np.atleast_2d(hi).astype(float)
        free = np.nonzero(~self.active)[0]
        if len(free) < len(lo):
            raise RuntimeError("not enough free rows")
        idx = free[:len(lo)]
        mu, sigma = 0.5 * (hi + lo), 0.5 * (hi - lo)
        k_r, v_th0, a = derive(self.hw)
        raw1 = self.hw["R_B"] / k_r - a * (mu - sigma - v_th0)
        raw2 = self.hw["R_B"] / k_r - a * (mu + sigma - v_th0)
        self.budget.clipped_targets += int(np.sum((raw1 < self.hw["R_min"]) | (raw1 > self.hw["R_max"]))
                                           + np.sum((raw2 < self.hw["R_min"]) | (raw2 > self.hw["R_max"])))
        self.R1[idx], self.R2[idx] = encode(mu, sigma, self.hw)
        self.labels[idx] = np.asarray(labels).ravel()[:len(idx)]
        self.active[idx] = True
        self.budget.writes += 2 * self.D * len(idx)
        return idx

    def realised_edges(self, rows=None):
        rows = np.nonzero(self.active)[0] if rows is None else np.atleast_1d(rows)
        return v_th(self.R1[rows], self.hw), v_th(self.R2[rows], self.hw)

    def search(self, V):
        """Row scores (queries x active rows) for input voltages V (queries x D)."""
        V = np.atleast_2d(np.asarray(V, float))
        rows = np.nonzero(self.active)[0]
        mu, sigma = decode(self.R1[rows], self.R2[rows], self.hw)
        S = window(V[:, None, :], mu[None], sigma[None], self.k).sum(-1)
        self.budget.searches += len(V)
        self.budget.row_searches += len(V) * len(rows)
        self.budget.E_search_J += len(V) * len(rows) * self.D * self.e_cell * 1e-12
        return S

    def predict(self, V):
        rows = np.nonzero(self.active)[0]
        return self.labels[rows][self.search(V).argmax(1)]
