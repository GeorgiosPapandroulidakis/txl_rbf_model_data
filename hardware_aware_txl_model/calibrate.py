"""calibrate.py -- build the cell card of the hardware-aware model from measured (or simulated) cell data.

The cell layer of the model (cell.py) is set by one card: edge laws c_lo = Phi_lo(R_M1), c_hi = Phi_hi(R_M2), edge
widths s_lo = Sigma_lo(R_M1), s_hi = Sigma_hi(R_M2) (tables against ln R), the nominal peak current, and the CMOS
mismatch model (edge spreads against ln R, peak spread, correlation).  This module fits all of them:

    load_sweeps          read DC sweeps (matchline current against input voltage, one curve per programmed state)
    fit_sweeps           fit every curve with cell.fit_curve: I = Ipk S((x - a)/s1) S((b - x)/s2)
    build_cell_card      tabulate the fitted edges against ln R of the element that controls them -> CellCard
    validate_cell_card   predict every measured curve with the card: peak and r.m.s. error per state
    mismatch_from_cells  CMOS mismatch from many cells per state, after removing programming error and die offsets
    calibrate_cell       all of the above, writing the card, a report and the validation table

Input formats (CSV or pandas DataFrame)

  Sweeps, long format, one row per point:
      R_M1_ohm, R_M2_ohm   resistances of the two elements, read back after programming and converted to true
                           resistance with the read map of the chip (MODEL_FITTING_GUIDE.md, principle 3)
      vin_V, i_ml_A        input voltage and matchline current
      role (optional)      "both", "lo", "hi", "validation": which edge laws a curve feeds.  Without it, curves
                           with R_M1 = R_M2 feed both edge laws and the others are used for validation only.
  Cells (mismatch), one row per cell:
      state                "<R1 in kOhm>M<R2 in kOhm>", e.g. "100M300" (or columns R_M1_ohm, R_M2_ohm)
      th_lo, th_hi         lower and upper edge of the cell (V), e.g. from fit_curve or half-peak crossings
      i_peak_uA            peak current (any unit; only relative values are used)
      R_M1_read_ohm, R_M2_read_ohm (optional)   read-back resistances, to remove the programming error
      f1, f2 (optional)    read-back / nominal resistance ratios, as in the SPICE Monte Carlo table (data/28)
      die (optional)       die identifier, to remove die-level offsets (per-die trimming)

The SPICE data shipped in data/ are in these formats: calibrate_cell("data/01_cell_spice_dc_sweeps_T2.csv",
"data/28_cell_monte_carlo_per_cell.csv") rebuilds the shipped T2 card (tests/test_calibrate.py,
examples/ex06_cell_calibration.py).  python -m txl_model.calibrate --help for the command line.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from .cell import CellCard, fit_curve

FrameLike = Union[str, Path, pd.DataFrame]
SWEEP_COLUMNS = ("R_M1_ohm", "R_M2_ohm", "vin_V", "i_ml_A")


def _frame(x: FrameLike) -> pd.DataFrame:
    return x.copy() if isinstance(x, pd.DataFrame) else pd.read_csv(x)


# ------------------------------------------------------------------------------------------------ sweeps
def load_sweeps(sweeps: FrameLike, rel_tol: float = 1e-3):
    """Group a long-format sweep table into curves: list of dict(R1, R2, role, x, i), in file order."""
    d = _frame(sweeps)
    miss = [c for c in SWEEP_COLUMNS if c not in d.columns]
    if miss:
        raise ValueError(f"sweep table lacks columns {miss}; expected {SWEEP_COLUMNS} (+ optional 'role')")
    keys = ["R_M1_ohm", "R_M2_ohm"] + (["role"] if "role" in d.columns else [])
    curves = []
    for k, g in d.groupby(keys, sort=False):
        g = g.sort_values("vin_V")
        r1, r2 = float(k[0]), float(k[1])
        role = k[2] if "role" in d.columns else ("both" if abs(r1 - r2) <= rel_tol * max(r1, r2) else "validation")
        curves.append(dict(R1=r1, R2=r2, role=str(role), x=g.vin_V.to_numpy(float), i=g.i_ml_A.to_numpy(float)))
    return curves


def fit_sweeps(curves) -> pd.DataFrame:
    """Fit every curve with cell.fit_curve; one row per curve."""
    rows = []
    for c in curves:
        f = fit_curve(c["x"], c["i"])
        rows.append(dict(R_M1_ohm=c["R1"], R_M2_ohm=c["R2"], role=c["role"], c_lo=f["a"], c_hi=f["b"],
                         s_lo=f["s1"], s_hi=f["s2"], th_lo_half=f["th_lo_half"], th_hi_half=f["th_hi_half"],
                         i_peak_A=f["ipk"], fit_rms_rel=f["rms_rel"]))
    return pd.DataFrame(rows)


def _edge_table(fits, rcol, cols):
    """Mean of the fitted quantities per resistance of the controlling element, sorted by R."""
    t = fits.groupby(rcol)[list(cols)].mean().sort_index()
    return t.index.to_numpy(float), t


def _monotone(y, name, mode, report):
    """Edge centres must fall with R (the inverse laws used for programming need it)."""
    if np.all(np.diff(y) < 0):
        return y
    msg = f"{name} is not strictly decreasing in R ({int(np.sum(np.diff(y) >= 0))} steps)"
    if mode == "error":
        raise ValueError(msg)
    from sklearn.isotonic import IsotonicRegression
    yy = IsotonicRegression(increasing=False).fit_transform(np.arange(len(y)), y)
    yy = yy - 1e-9 * np.arange(len(yy))        # break ties so the inverse is defined
    report.setdefault("warnings", []).append(msg + "; replaced by its isotonic (decreasing) fit")
    return yy


def build_cell_card(fits: pd.DataFrame, bias: str = "measured", mismatch: Optional[dict] = None,
                    peak_rows=None, r_peak_max: float = 400e3, monotone: str = "isotonic", source: str = ""):
    """Tabulate the fitted edges against ln R and return (CellCard, report).

    Lower edge and its width come from curves with role "both" or "lo", tabulated against R_M1; the upper edge from
    "both" or "hi", against R_M2.  If the two sets have different resistance grids, both are interpolated (PCHIP in
    ln R) onto the union of the grids inside their common range.  The nominal peak current is the median peak of
    `peak_rows` (default: curves with role "both" and R_M1, R_M2 <= r_peak_max, i.e. wide windows of the operating
    range).  `mismatch` is the dict returned by mismatch_from_cells (or cell.mismatch_tables); without it the card
    keeps the defaults of CellCard and the report says so."""
    report = {}
    lo_f = fits[fits.role.isin(["both", "lo"])]
    hi_f = fits[fits.role.isin(["both", "hi"])]
    if len(lo_f) < 4 or len(hi_f) < 4:
        raise ValueError("need at least 4 curves for each edge law (role 'both', 'lo' or 'hi')")
    R_lo, t_lo = _edge_table(lo_f, "R_M1_ohm", ("c_lo", "s_lo", "th_lo_half"))
    R_hi, t_hi = _edge_table(hi_f, "R_M2_ohm", ("c_hi", "s_hi", "th_hi_half"))
    if len(R_lo) == len(R_hi) and np.allclose(R_lo, R_hi, rtol=1e-6):
        grid = R_lo
        lo = {k: t_lo[k].to_numpy(float) for k in t_lo}
        hi = {k: t_hi[k].to_numpy(float) for k in t_hi}
    else:
        a, b = max(R_lo[0], R_hi[0]), min(R_lo[-1], R_hi[-1])
        grid = np.unique(np.concatenate([R_lo, R_hi]))
        grid = grid[(grid >= a) & (grid <= b)]
        lo = {k: PchipInterpolator(np.log(R_lo), t_lo[k].to_numpy(float))(np.log(grid)) for k in t_lo}
        hi = {k: PchipInterpolator(np.log(R_hi), t_hi[k].to_numpy(float))(np.log(grid)) for k in t_hi}
        report["grid"] = f"edge laws interpolated onto {len(grid)} points, {a:.4g}-{b:.4g} ohm (common range)"
    lo["c_lo"] = _monotone(lo["c_lo"], "c_lo", monotone, report)
    hi["c_hi"] = _monotone(hi["c_hi"], "c_hi", monotone, report)
    if peak_rows is None:
        peak_rows = (fits.role == "both") & (fits.R_M1_ohm <= r_peak_max) & (fits.R_M2_ohm <= r_peak_max)
        if not np.any(peak_rows):
            peak_rows = fits.role.isin(["both", "lo", "hi"])
    i_peak = float(np.median(fits.loc[peak_rows, "i_peak_A"]))
    mm = dict(mismatch or {})
    if not mm:
        report.setdefault("warnings", []).append("no mismatch data: the card keeps the CellCard defaults "
                                                 "(sd_A 0.13, rho -0.25; edge spreads 14 / 22 mV)")
    card = CellCard(bias=bias, lnR=np.log(grid), c_lo=lo["c_lo"], c_hi=hi["c_hi"], s_lo=lo["s_lo"], s_hi=hi["s_hi"],
                    th_lo_half=lo["th_lo_half"], th_hi_half=hi["th_hi_half"], i_peak_A=i_peak, source=source,
                    **{k: v for k, v in mm.items() if k in ("sd_lo_V", "sd_hi_V", "sd_A", "rho_A_hi")})
    report.update(n_curves_lo=int(len(lo_f)), n_curves_hi=int(len(hi_f)), n_peak=int(np.sum(peak_rows)),
                  R_range_ohm=[float(grid[0]), float(grid[-1])], i_peak_A=i_peak,
                  c_lo_V=[float(lo["c_lo"].min()), float(lo["c_lo"].max())],
                  c_hi_V=[float(hi["c_hi"].min()), float(hi["c_hi"].max())],
                  s_lo_mV=[float(1e3 * lo["s_lo"].min()), float(1e3 * lo["s_lo"].max())],
                  s_hi_mV=[float(1e3 * hi["s_hi"].min()), float(1e3 * hi["s_hi"].max())],
                  fit_rms_rel_median=float(fits.fit_rms_rel.median()))
    return card, report


def validate_cell_card(card: CellCard, curves) -> pd.DataFrame:
    """Predict every curve with the card (no mismatch). Errors are in units of the nominal peak (card.i_peak_A)."""
    rows = []
    for c in curves:
        y = np.abs(c["i"]) / card.i_peak_A
        g = card.g(c["x"], c["R1"], c["R2"])
        rows.append(dict(R_M1_ohm=c["R1"], R_M2_ohm=c["R2"], role=c["role"], peak_meas=float(y.max()),
                         peak_model=float(g.max()), rms_err=float(np.sqrt(np.mean((g - y) ** 2))),
                         max_abs_err=float(np.abs(g - y).max())))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ mismatch
def _nominal_R(d):
    if "R_M1_ohm" in d.columns and "R_M2_ohm" in d.columns:
        return d.R_M1_ohm.to_numpy(float), d.R_M2_ohm.to_numpy(float)
    p = d.state.astype(str).str.split("M", expand=True)
    return p[0].astype(float).to_numpy() * 1e3, p[1].astype(float).to_numpy() * 1e3


def mismatch_from_cells(cells: FrameLike, card: Optional[CellCard] = None, correct_programming: bool = True,
                        remove_die_mean: bool = True, min_cells: int = 10):
    """CMOS mismatch of the cell from many cells per state -> (dict for CellCard, per-state table).

    Measured edge spreads also contain the programming error and the read fluctuation of the RRAM elements, which
    the model adds separately (device layer).  With `correct_programming` and read-back resistances (columns
    R_M1_read_ohm / R_M2_read_ohm, or ratios f1 / f2), each edge is moved back to the nominal state through the edge
    laws of `card`:  th_lo -= Phi_lo(R1_read) - Phi_lo(R1_nominal), and the same for th_hi.  With a `die` column the
    die-level offset of each die (mean residual over its cells) is removed (per-die trimming).
    Returns sd_lo_V / sd_hi_V (SD against ln R of the controlling element, pooled over states that share it), sd_A
    (relative SD of the peak) and rho_A_hi (correlation of the relative peak with the upper-edge shift), as
    cell.mismatch_tables does for the SPICE table."""
    d = _frame(cells)
    for c in ("th_lo", "th_hi", "i_peak_uA"):
        if c not in d.columns:
            raise ValueError(f"cell table lacks column {c!r}")
    d = d.dropna(subset=["th_lo", "th_hi", "i_peak_uA"]).reset_index(drop=True)
    R1n, R2n = _nominal_R(d)
    d["R1"], d["R2"] = R1n, R2n
    d["state_key"] = [f"{a:.6g}|{b:.6g}" for a, b in zip(R1n, R2n)]
    corrected = False
    if correct_programming:
        if "R_M1_read_ohm" in d.columns:
            r1, r2 = d.R_M1_read_ohm.to_numpy(float), d.R_M2_read_ohm.to_numpy(float)
        elif "f1" in d.columns:
            r1, r2 = R1n * d.f1.to_numpy(float), R2n * d.f2.to_numpy(float)
        else:
            r1 = r2 = None
        if r1 is not None:
            if card is None:
                raise ValueError("correct_programming needs the card (edge laws) to move the edges back")
            d["th_lo"] = d.th_lo - (card.centre_lo(r1) - card.centre_lo(R1n))
            d["th_hi"] = d.th_hi - (card.centre_hi(r2) - card.centre_hi(R2n))
            corrected = True
    if remove_die_mean and "die" in d.columns:
        for c in ("th_lo", "th_hi"):
            res = d[c] - d.groupby("state_key")[c].transform("mean")
            d[c] = d[c] - res.groupby(d.die).transform("mean")
    n = d.groupby("state_key").th_lo.transform("size")
    d = d[n >= min_cells]
    lo = d.groupby("R1").th_lo.std()
    hi = d.groupby("R2").th_hi.std()
    rel = d.groupby("state_key").i_peak_uA.transform(lambda s: s / s.mean() - 1)
    dhi = d.th_hi - d.groupby("state_key").th_hi.transform("mean")
    mm = dict(sd_lo_V=dict(lnR=np.log(lo.index.to_numpy(float)).tolist(), sd=lo.to_numpy(float).tolist()),
              sd_hi_V=dict(lnR=np.log(hi.index.to_numpy(float)).tolist(), sd=hi.to_numpy(float).tolist()),
              sd_A=float(rel.std()), rho_A_hi=float(np.corrcoef(rel, dhi)[0, 1]))
    per_state = d.groupby(["R1", "R2"]).agg(n=("th_lo", "size"), th_lo_mean=("th_lo", "mean"),
                                            th_lo_sd_mV=("th_lo", lambda s: 1e3 * s.std()),
                                            th_hi_mean=("th_hi", "mean"),
                                            th_hi_sd_mV=("th_hi", lambda s: 1e3 * s.std())).reset_index()
    per_state.attrs["programming_corrected"] = corrected
    return mm, per_state


# ------------------------------------------------------------------------------------------------ all steps
def calibrate_cell(sweeps: FrameLike, cells: Optional[FrameLike] = None, bias: str = "measured", source: str = "",
                   out_dir: Optional[Union[str, Path]] = None, cell_filter: Optional[dict] = None, **build_kw):
    """Fit the cell card from sweeps (and the mismatch from a cell table), validate it, and optionally write
    cell_card_<bias>.json, cell_validation_<bias>.csv and calibration_report_<bias>.json to out_dir.

    cell_filter selects rows of the cell table by column value, e.g. {"cmos": 1, "sigma_R": 0.0} for the CMOS-only
    runs of the SPICE Monte Carlo.  The edge laws needed for the programming correction come from a first card built
    without mismatch.  Returns (card, report, validation table)."""
    curves = load_sweeps(sweeps)
    fits = fit_sweeps(curves)
    card0, rep = build_cell_card(fits, bias=bias, source=source, **build_kw)
    mm, per_state = None, None
    if cells is not None:
        c = _frame(cells)
        for k, v in (cell_filter or {}).items():
            c = c[np.isclose(c[k], v)] if np.issubdtype(c[k].dtype, np.number) else c[c[k] == v]
        mm, per_state = mismatch_from_cells(c, card=card0)
        rep.pop("warnings", None)
    card, rep = build_cell_card(fits, bias=bias, mismatch=mm, source=source, **build_kw)
    val = validate_cell_card(card, curves)
    rep["validation"] = dict(
        n_states=int(len(val)), rms_err_median=float(val.rms_err.median()), rms_err_max=float(val.rms_err.max()),
        max_abs_err_max=float(val.max_abs_err.max()),
        held_out=dict(n=int((val.role == "validation").sum()),
                      rms_err_median=float(val.rms_err[val.role == "validation"].median())
                      if (val.role == "validation").any() else None))
    if per_state is not None:
        rep["mismatch"] = dict(programming_corrected=bool(per_state.attrs["programming_corrected"]),
                               n_cells=int(per_state.n.sum()), n_states=int(len(per_state)),
                               edge_sd_lo_mV=[float(per_state.th_lo_sd_mV.min()), float(per_state.th_lo_sd_mV.max())],
                               edge_sd_hi_mV=[float(per_state.th_hi_sd_mV.min()), float(per_state.th_hi_sd_mV.max())],
                               sd_A=mm["sd_A"], rho_A_hi=mm["rho_A_hi"])
    if out_dir is not None:
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        card.save(out / f"cell_card_{bias}.json")
        val.to_csv(out / f"cell_validation_{bias}.csv", index=False)
        (out / f"calibration_report_{bias}.json").write_text(json.dumps(rep, indent=1))
    for w in rep.get("warnings", []):
        warnings.warn(w)
    return card, rep, val


def compare_cards(a: CellCard, b: CellCard, R=None) -> dict:
    """Largest differences between two cards over a resistance range (default: the common grid range)."""
    if R is None:
        lo, hi = max(a.lnR[0], b.lnR[0]), min(a.lnR[-1], b.lnR[-1])
        R = np.exp(np.linspace(lo, hi, 200))
    out = {f"max_abs_{k}_mV": float(1e3 * np.abs(getattr(a, f)(R) - getattr(b, f)(R)).max())
           for k, f in (("c_lo", "centre_lo"), ("c_hi", "centre_hi"), ("s_lo", "width_lo"), ("s_hi", "width_hi"))}
    out["i_peak_rel"] = float(a.i_peak_A / b.i_peak_A - 1)
    return out


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m txl_model.calibrate",
                                 description="Fit the TXL cell card from DC sweeps (and mismatch from a cell table).")
    ap.add_argument("sweeps", help="CSV: R_M1_ohm, R_M2_ohm, vin_V, i_ml_A [, role]")
    ap.add_argument("--cells", help="CSV: state, th_lo, th_hi, i_peak_uA [, R_M1_read_ohm, R_M2_read_ohm | f1, f2] [, die]")
    ap.add_argument("--filter", nargs="*", default=[], help="cell-table filters col=value, e.g. cmos=1 sigma_R=0")
    ap.add_argument("--bias", default="measured")
    ap.add_argument("--source", default="")
    ap.add_argument("--out", default="calibration_out")
    a = ap.parse_args(argv)
    flt = {}
    for kv in a.filter:
        k, v = kv.split("=", 1)
        try:
            flt[k] = float(v)
        except ValueError:
            flt[k] = v
    card, rep, _ = calibrate_cell(a.sweeps, a.cells, bias=a.bias, source=a.source, out_dir=a.out, cell_filter=flt)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    _main()
