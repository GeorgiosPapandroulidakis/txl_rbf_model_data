"""Example 5 -- from the analytical TXL to the hardware-aware TXL."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from txl_model.cell import CellCard
from txl_model.memory import TXLArray
from txl_model.variability import VariabilityCfg
from txl_model import analytical as AN

FIG = ROOT / "docs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
card = CellCard.load("T2")
out = {}

# ---------------------------------------------------------------- (a) edge laws
R = np.geomspace(30e3, 600e3, 200)
lo_fit, hi_fit = card.centre_lo(R), card.centre_hi(R)
v_an = AN.v_th(R)
kr = AN.derive()[0]
slope_an = -AN.HW_ANALYTICAL["I_s"] * kr / (1 + kr)                       # V per ohm, constant
i_eff = lambda c: -np.gradient(c, R) * (1 + kr) / kr                       # effective I_s of the fitted laws
out["edge_laws"] = dict(
    analytical_slope_mV_per_kohm=1e6 * slope_an,
    analytical_V_TH_at_30k_600k=[float(v_an[0]), float(v_an[-1])],
    fitted_lower_edge_at_30k_600k=[float(lo_fit[0]), float(lo_fit[-1])],
    fitted_upper_edge_at_30k_600k=[float(hi_fit[0]), float(hi_fit[-1])],
    fitted_upper_minus_lower_at_equal_R_V=[float((hi_fit - lo_fit).min()), float((hi_fit - lo_fit).max())],
    effective_I_s_uA_lower_edge_30k_600k=[float(1e6 * i_eff(lo_fit)[1]), float(1e6 * i_eff(lo_fit)[-2])],
    effective_I_s_uA_upper_edge_30k_600k=[float(1e6 * i_eff(hi_fit)[1]), float(1e6 * i_eff(hi_fit)[-2])],
    analytical_I_s_uA=1e6 * AN.HW_ANALYTICAL["I_s"])

# ---------------------------------------------------------------- (b) one window 1.20-1.40 V
v_lo, v_hi = 1.20, 1.40
x = np.linspace(1.0, 1.6, 601)
r1_an, r2_an = AN.encode((v_lo + v_hi) / 2, (v_hi - v_lo) / 2)
r1_fit, r2_fit = card.R1_for(v_lo), card.R2_for(v_hi)
g_an = AN.window(x, (v_lo + v_hi) / 2, (v_hi - v_lo) / 2)
g_ideal = card.g(x, r1_fit, r2_fit)
rng = np.random.default_rng(0)
dlo, dhi, A = card.sample_mismatch(np.full(200, r1_fit), np.full(200, r2_fit), rng)
g_hw = np.array([card.g(x, r1_fit, r2_fit, d_lo=a, d_hi=b, A=c) for a, b, c in zip(dlo, dhi, A)])
out["one_window"] = dict(
    resistances_analytical_kohm=[float(r1_an / 1e3), float(r2_an / 1e3)],
    resistances_spice_fitted_kohm=[float(r1_fit / 1e3), float(r2_fit / 1e3)],
    peak_analytical=float(g_an.max()), peak_ideal=float(g_ideal.max()),
    edge_width_analytical_mV=1e3 * (v_hi - v_lo) / 2 / AN.K_EDGE,
    edge_width_fitted_mV=[float(1e3 * card.width_lo(r1_fit)), float(1e3 * card.width_hi(r2_fit))],
    hardware_edge_sd_mV=[float(1e3 * dlo.std()), float(1e3 * dhi.std())], hardware_peak_sd=float(A.std()))

# ---------------------------------------------------------------- (c) a 32-cell row at the four model versions
D, rows = 32, 8
bits = np.random.default_rng(0).integers(0, 2, (rows, D))
mu = np.where(bits == 1, 1.42, 1.20); half = 0.10
arrays = {"analytical": AN.AnalyticalTXLArray(D=D, rows_max=rows)}
for level in ("ideal", "device", "hardware"):
    kw = {"var": VariabilityCfg.S1()} if level != "ideal" else {}
    arrays[level] = TXLArray(D=D, level=level, rows_max=rows, seed=3, **kw)
for a in arrays.values():
    a.add_rows(mu - half, mu + half, labels=np.arange(rows))
ks = np.arange(0, D + 1, 4); reps = 100
flip = np.random.default_rng(1)
res = {}
for name, a in arrays.items():
    m, s = [], []
    for k in ks:
        V = np.repeat(mu[:1], reps, 0)
        for q in range(reps):
            j = flip.choice(D, k, replace=False)
            V[q, j] = np.where(bits[0, j] == 1, 1.20, 1.42)
        S0 = a.search(V)[:, 0]
        m.append(float(S0.mean())); s.append(float(S0.std()))
    res[name] = dict(mean=m, sd=s)
out["row_score"] = dict(k_outside=ks.tolist(), **{n: dict(score_full_match=r["mean"][0], score_all_outside=r["mean"][-1],
                                                          sd_full_match=r["sd"][0]) for n, r in res.items()})
out["row_score"]["note"] = "analytical full-match score = D * S(k)^2 (peak of the analytical window 0.776 for k = 2)"

# ---------------------------------------------------------------- figure
col = dict(analytical="#7f7f7f", ideal="#1f77b4", device="#2ca02c", hardware="#d62728")
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].plot(R / 1e3, v_an, color=col["analytical"], ls="--", label="analytical V_TH(R) (Eq. 1)")
ax[0].plot(R / 1e3, lo_fit, color=col["ideal"], label="SPICE-fitted lower edge Φ_lo(R_M1)")
ax[0].plot(R / 1e3, hi_fit, color=col["hardware"], label="SPICE-fitted upper edge Φ_hi(R_M2)")
ax[0].set_xscale("log"); ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax[0].set_xticks([30, 100, 300, 600]); ax[0].set_xticklabels(["30", "100", "300", "600"]); ax[0].set_xlabel("RRAM resistance (kΩ)"); ax[0].set_ylabel("edge (V)"); ax[0].set_ylim(0.5, 2.2)
ax[0].set_title("(a) edge laws", fontsize=10); ax[0].legend(fontsize=7)
ax[1].plot(x, g_an, color=col["analytical"], ls="--", label=f"analytical (k = {AN.K_EDGE:g})")
ax[1].plot(x, g_ideal, color=col["ideal"], label="ideal (SPICE-fitted)")
ax[1].fill_between(x, np.percentile(g_hw, 5, 0), np.percentile(g_hw, 95, 0), color=col["hardware"], alpha=0.25,
                   label="hardware-aware, 5-95 % of 200 cells")
ax[1].set_xlabel("input voltage (V)"); ax[1].set_ylabel("g (normalised)"); ax[1].set_title("(b) one cell, window 1.20-1.40 V", fontsize=10)
ax[1].legend(fontsize=7)
for n, r in res.items():
    ax[2].errorbar(ks, r["mean"], yerr=r["sd"], color=col[n], label=n, capsize=2, lw=1)
ax[2].set_xlabel("cells outside their window"); ax[2].set_ylabel("row score (matches)"); ax[2].set_title("(c) 32-cell row", fontsize=10)
ax[2].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "ex05_model_versions.png", dpi=150)
print(json.dumps(out, indent=1))
