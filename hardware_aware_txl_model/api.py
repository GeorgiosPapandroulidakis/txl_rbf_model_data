"""Thin, documented entry points of the TXL model."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .cell import CellCard
from .memory import TXLArray
from .variability import VariabilityCfg
from .dac import ColumnDAC
from .head import TXLHead, HeadCfg
from .zones import RELIABLE, UNRELIABLE, OOD


class Cell:
    """One TXL cell (9T4R). g(V) = S((V - c_lo)/s_lo) * S((c_hi - V)/s_hi); c_lo set by R_M1, c_hi by R_M2.
    The edge laws c_lo(R_M1), c_hi(R_M2) and the edge widths are fitted to SPICE DC sweeps of the cell."""

    def __init__(self, card: str = "T2"):
        self.card = CellCard.load(card)

    def response(self, v_in, r_m1, r_m2):
        """Normalised cell current (1 = full match) for input voltage(s) v_in (V) and resistances (ohm)."""
        return self.card.g(np.asarray(v_in, float), r_m1, r_m2)

    def edges(self, r_m1, r_m2):
        """(lower, upper) window edge in volts for the programmed resistances."""
        return self.card.centre_lo(r_m1), self.card.centre_hi(r_m2)

    def resistances(self, v_lo, v_hi):
        """Resistances (R_M1, R_M2) that place the window edges at v_lo, v_hi (inverse edge laws)."""
        return self.card.R1_for(v_lo), self.card.R2_for(v_hi)


def make_array(D: int, rows_max: int = 48, hardware_aware: bool = True, seed: int = 0) -> TXLArray:
    """A TXL array with rows of D cells (sub-arrays of 32 columns are read out and summed digitally).
    hardware_aware=True: RRAM write-and-verify with cycle-to-cycle and device-to-device variability, CMOS
    mismatch of the cell edges and matchline readout noise (calibrated on SPICE Monte Carlo).
    hardware_aware=False: ideal TXL with the same window shape and programmable range."""
    level = "hardware" if hardware_aware else "ideal"
    var = VariabilityCfg.S1() if hardware_aware else None
    kw = dict(var=var) if var is not None else {}
    return TXLArray(D=D, level=level, rows_max=rows_max, timing="T2", envelope="E1", seed=seed, **kw)


class TXLClassifier:
    """Prototype classifier on a TXL array.

    register(F, y, calibrate=(Fc, yc)):  one or more rows per class (write-and-verify), zone references from
                                          calibration data (30 % / 5 % quantiles of the winner score)
    predict(F):                           dict(pred, S, margin, zone): one matchline score ranks and zones
    step(F, idx, oracle):                 prequential step with on-line adaptation (labels for a budget of the
                                          queries with the smallest runner-up margin)
    add_class(F, label):                  register a new class in free rows; existing rows are not changed
    Features F must be scaled to [0, 1]; a per-column DAC maps them to input voltages."""

    def __init__(self, D: int, rows_max: int = 48, hardware_aware: bool = True, seed: int = 0,
                 adapt: bool = False, label_budget: float = 0.05, **cfg):
        self.arr = make_array(D, rows_max, hardware_aware, seed)
        base = dict(kappa=1.0, n_sub=2)
        if adapt:
            base.update(adapt=True, pseudo=False, label_budget=label_budget, min_batch=1, adapt_width=True,
                        new_borrow_width=True, recal_refs=True)
        base.update(cfg)
        self.cfg = HeadCfg(**base)
        self._seed = seed
        self.head: Optional[TXLHead] = None

    def register(self, F, y, calibrate=None):
        cal = calibrate[0] if calibrate is not None else F
        dac = ColumnDAC.for_array(self.arr).fit(cal)
        self.head = TXLHead(self.arr, dac, self.cfg, seed=self._seed)
        self.head.register(F, y, calibrate=calibrate)
        return self

    def predict(self, F):
        o = self.head.evaluate(F)
        return dict(pred=o["pred"], S=o["S"], margin=o["margin"], zone=o["zone"])

    def step(self, F, idx=None, oracle=None):
        return self.head.step(F, idx, oracle)

    def add_class(self, F, label):
        return self.head.add_class(F, label)

    def budget(self):
        """Energy and time bookkeeping (search energy = 0.45 pJ per occupied cell and search)."""
        return self.arr.budget
