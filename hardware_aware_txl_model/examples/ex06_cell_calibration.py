"""Example 6 -- calibrating the cell card from data."""
import sys, json, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from txl_model import calibrate as K
from txl_model.cell import CellCard

DATA = ROOT / "data"
FIG = ROOT / "docs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
out = {}
shipped = CellCard.load("T2")

# ---------------------------------------------------------------- (a) rebuild the shipped card from the SPICE data
card_a, rep_a, val_a = K.calibrate_cell(DATA / "01_cell_spice_dc_sweeps_T2.csv", DATA / "28_cell_monte_carlo_per_cell.csv",
                                        bias="T2_rebuilt", cell_filter={"cmos": 1, "sigma_R": 0.0})
out["rebuild_shipped_card"] = dict(difference_to_shipped=K.compare_cards(card_a, shipped),
                                   validation=rep_a["validation"], mismatch=rep_a["mismatch"])

# ---------------------------------------------------------------- (b) synthetic measured chip
true = CellCard(bias="synthetic_chip", lnR=shipped.lnR, c_lo=shipped.c_lo + 0.04, c_hi=shipped.c_hi - 0.03,
                s_lo=shipped.s_lo * 1.3, s_hi=shipped.s_hi * 1.3, th_lo_half=shipped.th_lo_half,
                th_hi_half=shipped.th_hi_half, i_peak_A=0.8e-6)
rng = np.random.default_rng(0)
x = np.arange(0.4, 2.6, 0.002)
rows = []
for role, Rs in (("lo", np.geomspace(20e3, 700e3, 18)), ("hi", np.geomspace(25e3, 650e3, 15)),
                 ("validation", np.geomspace(40e3, 500e3, 8))):
    for k, R in enumerate(Rs):
        r1, r2 = {"lo": (R, 8e3), "hi": (1e6, R), "validation": (R, R * (1.5 + k / 4))}[role]
        i = true.i_peak_A * true.g(x, r1, r2) * (1 + 0.005 * rng.standard_normal(x.size))
        rows.append(pd.DataFrame(dict(R_M1_ohm=r1, R_M2_ohm=r2, vin_V=x, i_ml_A=i, role=role)))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")              # no cell table here: the mismatch keeps the defaults
    card_b, rep_b, val_b = K.calibrate_cell(pd.concat(rows), bias="synthetic_chip")
R = np.geomspace(30e3, 600e3, 100)
out["synthetic_chip"] = dict(
    recovered_vs_true=K.compare_cards(card_b, true, R), shipped_vs_true=K.compare_cards(shipped, true, R),
    held_out_rms_err_median=rep_b["validation"]["held_out"]["rms_err_median"], grid=rep_b.get("grid"))

# ---------------------------------------------------------------- (c) mismatch with programming error
mc = pd.read_csv(DATA / "28_cell_monte_carlo_per_cell.csv")
ref, _ = K.mismatch_from_cells(mc[(mc.cmos == 1) & (mc.sigma_R == 0)], shipped)
sr = [0.015, 0.05, 0.1, 0.2, 0.3, 0.5]
tab = []
for s in sr:
    sub = mc[(mc.cmos == 1) & np.isclose(mc.sigma_R, s)]
    raw, _ = K.mismatch_from_cells(sub, shipped, correct_programming=False)
    cor, _ = K.mismatch_from_cells(sub, shipped)
    tab.append(dict(sigma_R=s, raw_lo_mV=1e3 * np.mean(raw["sd_lo_V"]["sd"]), raw_hi_mV=1e3 * np.mean(raw["sd_hi_V"]["sd"]),
                    corrected_lo_mV=1e3 * np.mean(cor["sd_lo_V"]["sd"]), corrected_hi_mV=1e3 * np.mean(cor["sd_hi_V"]["sd"])))
out["mismatch_programming_correction"] = dict(
    cmos_only_lo_mV=1e3 * np.mean(ref["sd_lo_V"]["sd"]), cmos_only_hi_mV=1e3 * np.mean(ref["sd_hi_V"]["sd"]), by_sigma_R=tab)

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
AXA, AXB = ax[0], ax[1]          # (a) rebuilt card, (b) synthetic chip
AXB.plot(R / 1e3, true.centre_lo(R), color="#1f77b4", lw=3, alpha=.35, label="synthetic chip (truth)")
AXB.plot(R / 1e3, true.centre_hi(R), color="#d62728", lw=3, alpha=.35)
AXB.plot(R / 1e3, card_b.centre_lo(R), color="#1f77b4", ls="--", label="recovered by calibrate_cell")
AXB.plot(R / 1e3, card_b.centre_hi(R), color="#d62728", ls="--")
AXB.plot(R / 1e3, shipped.centre_lo(R), color="#7f7f7f", lw=.8, label="shipped SPICE card")
AXB.plot(R / 1e3, shipped.centre_hi(R), color="#7f7f7f", lw=.8)
AXB.set_xscale("log"); AXB.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
AXB.set_xticks([30, 100, 300, 600]); AXB.set_xticklabels(["30", "100", "300", "600"])
AXB.set_xlabel("RRAM resistance (kΩ)"); AXB.set_ylabel("edge centre (V)"); AXB.legend(fontsize=7)
AXB.set_title("(b) edge laws of a synthetic chip", fontsize=10)
v = val_a
AXA.scatter(v.R_M2_ohm / v.R_M1_ohm, 100 * v.rms_err, s=8, c=np.where(v.role == "both", "#1f77b4", "#ff7f0e"))
AXA.set_xscale("log"); AXA.set_xlabel("R_M2 / R_M1 of the swept state"); AXA.set_ylabel("r.m.s. error (% of peak)")
AXA.set_title("(a) rebuilt card vs 109 SPICE states\n(blue: fitted, orange: held out)", fontsize=10)
t = pd.DataFrame(tab)
for c, col, lab in (("lo", "#1f77b4", "lower edge"), ("hi", "#d62728", "upper edge")):
    ax[2].plot(t.sigma_R, t[f"raw_{c}_mV"], "o--", color=col, ms=3, label=f"{lab}, raw")
    ax[2].plot(t.sigma_R, t[f"corrected_{c}_mV"], "o-", color=col, ms=3, label=f"{lab}, corrected")
    ax[2].axhline(out["mismatch_programming_correction"][f"cmos_only_{c}_mV"], color=col, lw=.6, ls=":")
ax[2].set_xlabel("programmed-state spread σ_R (ln R)"); ax[2].set_ylabel("edge spread (mV)")
ax[2].set_title("(c) mismatch: programming correction\n(dotted: CMOS-only reference)", fontsize=10); ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "ex06_cell_calibration.png", dpi=150)
print(json.dumps(out, indent=1, default=float))
