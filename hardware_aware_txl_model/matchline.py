"""
matchline.py -- matchline (ML) score, readout noise, sense amplifier and sub-array combination.

Score of row r for query x, in units of "matches" (1 = one cell at its nominal peak current):

    S_r(x) = sum_i A_ri g_ri(x_i)  +  o_r  +  e_r(x)

  A_ri g_ri  cell currents (cell.py, CMOS mismatch included)
  o_r        static per-row offset (sense-amplifier / ML-path mismatch)
  e_r(x)     per-search readout noise: a part common to all rows of a search and an independent part per row
The matchline voltage is linear in S (about 50.9 mV per match in the SPICE array).  The noise terms
(data/matchline_card_T2.json) are calibrated on SPICE Monte Carlo of a 5-row array, tabulated against the
spread of the programmed states sigma_R and interpolated.

Readout: "analog" (continuous score), "adc" (b-bit readout per 32-column sub-array, summed digitally) or
"none" (ideal).  Inputs wider than one sub-array (32 columns) are split over several sub-arrays; each partial score
is read out and the partial scores are added digitally, so readout noise and quantisation add per sub-array.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from ._paths import DATA as CAL


@dataclass
class MatchlineCard:
    bias: str = "T2"
    slope_V: float = 0.0509            # V per match (symbol-array MC)
    # readout noise terms (matches) vs effective programmed-state spread sigma_R (ln R), calibrated on the
    # SPICE array Monte Carlo. They add to the cell-mismatch noise that the cell
    # model produces itself.  common: shared by all rows of a search (cancels in argmax, not in SA decisions);
    # indep: per row and search; row_add: static per-row offset beyond the cell-level offset.
    sR_grid: tuple = (0.0, 0.015, 0.1, 0.3)
    sigma_common: tuple = (0.40, 0.41, 0.55, 1.00)
    sigma_indep: tuple = (0.80, 0.79, 1.00, 1.46)
    sigma_row_add: tuple = (0.0, 0.0, 0.0, 0.71)
    tile_cols: int = 32
    tile_rows: int = 48
    adc_bits: int = 6
    adc_full_scale: float = 32.0       # matches per tile
    t_search_ns: float = 24.0
    source: str = ""

    def to_dict(self):
        return asdict(self)

    def save(self, path=None):
        path = Path(path or CAL / f"matchline_card_{self.bias}.json")
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path

    @classmethod
    def load(cls, bias="T2", path=None):
        return cls(**json.loads(Path(path or CAL / f"matchline_card_{bias}.json").read_text()))


def noise_terms(card: MatchlineCard, sigma_R_eff):
    """(common, indep, row_add) in matches for an effective programmed-state spread (interpolated, clipped)."""
    g = np.asarray(card.sR_grid, float)
    x = np.clip(np.asarray(sigma_R_eff, float), g[0], g[-1])
    return tuple(np.interp(x, g, np.asarray(v, float)) for v in (card.sigma_common, card.sigma_indep, card.sigma_row_add))


def row_offsets(n_rows, card: MatchlineCard, rng, sigma_R_eff=0.0):
    return noise_terms(card, sigma_R_eff)[2] * rng.standard_normal(n_rows)


def readout(S_ideal, card: MatchlineCard, rng, offsets=None, mode="analog", n_tiles=1, sigma_R_eff=0.0):
    """Add the static row offset and per-search readout noise to ideal scores S_ideal (n_queries, rows).
    The cell-level mismatch is already inside S_ideal (cell.py).
    mode: "analog" (no quantisation), "adc" (b-bit per tile, digital sum), "none" (ideal)."""
    if mode == "none":
        return S_ideal
    S = np.array(S_ideal, float, copy=True)
    if offsets is not None:
        S = S + offsets
    com, ind, _ = noise_terms(card, sigma_R_eff)
    # readout noise per tile adds in quadrature (tiles are read independently)
    shp = S.shape
    S = S + np.sqrt(n_tiles) * (com * rng.standard_normal(shp[:-1] + (1,)) + ind * rng.standard_normal(shp))
    if mode == "adc":
        lsb = card.adc_full_scale / (2 ** card.adc_bits - 1)
        S = np.round(S / lsb) * lsb       # quantisation of the summed score (per-tile rounding ~ same LSB)
    return S


def sa_decision(S, tau):
    """Sense-amplifier decision: 1 when the score exceeds tau (matches)."""
    return S > tau
