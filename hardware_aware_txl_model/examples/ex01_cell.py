"""Example 1 -- the TXL cell: window response, edge laws, model vs SPICE, CMOS mismatch."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from txl_model.cell import CellCard

card = CellCard.load("T2")
FIG = ROOT / "docs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
out = {}

# (a) programming a window: choose edges, get resistances, check the response
lo, hi = 1.20, 1.40
r1, r2 = card.R1_for(lo), card.R2_for(hi)
x = np.linspace(0.9, 1.7, 801)
g = card.g(x, r1, r2)
out["window_1.20_1.40"] = dict(R_M1_kohm=float(r1 / 1e3), R_M2_kohm=float(r2 / 1e3), peak=float(g.max()),
                               s_lo_mV=float(1e3 * card.width_lo(r1)), s_hi_mV=float(1e3 * card.width_hi(r2)))

# (b) model vs SPICE DC sweeps for four states
sw = pd.read_csv(ROOT / "data" / "01_cell_spice_dc_sweeps_T2.csv")
states = [(30e3, 600e3), (100e3, 300e3), (300e3, 300e3), (50e3, 100e3)]
states = [min(set(zip(sw.R_M1_ohm, sw.R_M2_ohm)), key=lambda p: abs(np.log(p[0] / a)) + abs(np.log(p[1] / b))) for a, b in states]

# (c) CMOS mismatch: 200 cells programmed to the same state
rng = np.random.default_rng(0)
dlo, dhi, A = card.sample_mismatch(np.full(200, r1), np.full(200, r2), rng)
out["mismatch_sd_mV"] = dict(lower=float(1e3 * dlo.std()), upper=float(1e3 * dhi.std()), peak_sd=float(A.std()))

fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
ax[0].plot(x, g, color="#1f5fbf", lw=2, label="TXL cell")
ax[0].plot(x, np.exp(-0.5 * ((x - 1.3) / 0.1) ** 2), color="#f2a600", lw=1.5, label="Gaussian, σ = 0.1 V")
ax[0].axvspan(lo, hi, color="0.92"); ax[0].set_title(f"(a) window 1.20–1.40 V:\nR_M1 = {r1/1e3:.0f} kΩ, R_M2 = {r2/1e3:.0f} kΩ", fontsize=9)
ax[0].set_xlabel("input voltage (V)"); ax[0].set_ylabel("normalised cell current g"); ax[0].legend(fontsize=7)
R = np.logspace(np.log10(5e3), 6, 200)
ax[1].semilogx(R / 1e3, card.centre_lo(R), color="#1f5fbf", label="lower edge c_lo(R_M1)")
ax[1].semilogx(R / 1e3, card.centre_hi(R), color="#f47230", label="upper edge c_hi(R_M2)")
ax[1].axvspan(30, 600, color="#eef4fc"); ax[1].set_xlabel("resistance (kΩ)"); ax[1].set_ylabel("edge position (V)")
ax[1].set_title("(b) edge laws (shaded: programmable range)", fontsize=9); ax[1].legend(fontsize=7)
for k, (a, b) in enumerate(states):
    d = sw[(sw.R_M1_ohm == a) & (sw.R_M2_ohm == b)]
    c = plt.cm.tab10(k)
    ax[2].plot(d.vin_V, d.i_ml_A / card.i_peak_A, color=c, lw=3, alpha=0.35)
    ax[2].plot(d.vin_V, card.g(d.vin_V.values, a, b), "--", color=c, lw=1, label=f"{a/1e3:.0f} k / {b/1e3:.0f} k")
ax[2].set_xlim(0.6, 2.2); ax[2].set_xlabel("input voltage (V)"); ax[2].set_ylabel("current / nominal peak")
ax[2].set_title("(c) SPICE (thick) vs model (dashed)", fontsize=9); ax[2].legend(fontsize=7, title="R_M1 / R_M2", title_fontsize=7)
for i in range(40):
    ax[3].plot(x, card.g(x, r1, r2, dlo[i], dhi[i], A[i]), color="#1f5fbf", lw=0.5, alpha=0.5)
ax[3].plot(x, g, color="k", lw=1.5, label="nominal")
ax[3].set_title(f"(d) 40 cells, same state, CMOS mismatch\nedge SD {out['mismatch_sd_mV']['lower']:.0f} / {out['mismatch_sd_mV']['upper']:.0f} mV", fontsize=9)
ax[3].set_xlabel("input voltage (V)"); ax[3].legend(fontsize=7)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "ex01_cell.png", dpi=130)
print(json.dumps(out, indent=1))
