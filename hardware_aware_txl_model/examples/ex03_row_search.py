"""Example 3 -- one TXL row and the array search."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from txl_model.memory import TXLArray
from txl_model.variability import VariabilityCfg

FIG = ROOT / "docs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
D, rows = 32, 8
rng = np.random.default_rng(0)
bits = rng.integers(0, 2, (rows, D))                 # binary prototypes
mu = np.where(bits == 1, 1.42, 1.20)                 # window centres: '1' -> 1.42 V, '0' -> 1.20 V
half = 0.10
out = {}
arrays = {}
for level in ("ideal", "device", "hardware"):
    var = VariabilityCfg.S1() if level != "ideal" else None
    a = TXLArray(D=D, level=level, rows_max=rows, seed=3, **({"var": var} if var else {}))
    a.add_rows(mu - half, mu + half, labels=np.arange(rows))
    arrays[level] = a
    b = a.budget
    out[f"program_{level}"] = dict(element_writes=b.writes, pulses=b.pulses, write_energy_uJ=1e6 * b.E_device_J,
                                   state_error_rms_lnR=a.state_error())

# queries: row 0 with k pixels flipped (1.20 <-> 1.42 V), i.e. k cells outside their window
ks = np.arange(0, D + 1, 2)
reps = 200
res = {}
for level, a in arrays.items():
    m, s, sd_row = [], [], []
    for k in ks:
        V = np.repeat(mu[0][None], reps, 0)
        for r in range(reps):
            idx = np.random.default_rng(r).choice(D, k, replace=False)
            V[r, idx] = np.where(bits[0, idx] == 1, 1.20, 1.42)
        S = a.search(V)                      # (reps, rows): every search adds fresh read and readout noise
        m.append(S[:, 0].mean()); s.append(S[:, 0].std())
    res[level] = (np.array(m), np.array(s))
    out[f"score_{level}"] = dict(k0_mean=float(m[0]), k0_sd=float(s[0]), k32_mean=float(m[-1]))

# one query against all rows (ranking)
q = mu[0][None]
for level, a in arrays.items():
    S = a.search(np.repeat(q, 50, 0))
    out[f"ranking_{level}"] = dict(own_row=float(S[:, 0].mean()), best_other_row=float(np.sort(S.mean(0))[-2]),
                                   hamming_to_nearest_other=int(np.sort((bits[1:] != bits[0]).sum(1))[0]),
                                   own_row_wins=float((S.argmax(1) == 0).mean()))
out["search_energy_per_query_pJ"] = 1e12 * arrays["hardware"].energy.search_J(rows, D)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
cols = {"ideal": "#2a9d8f", "device": "#9b5de5", "hardware": "#1f5fbf"}
for level, (m, s) in res.items():
    ax[0].errorbar(D - ks, m, yerr=2 * s, color=cols[level], marker="o", ms=3, capsize=2, label=level)
ax[0].plot([0, D], [0, D], ":", color="0.5"); ax[0].set_xlabel("cells inside their window (of 32)")
ax[0].set_ylabel("row score S (matches), ± 2 SD"); ax[0].legend(fontsize=8); ax[0].set_title("(a) score is a match count", fontsize=9)
ax[1].plot(D - ks, res["hardware"][1], "o-", color=cols["hardware"], label="hardware-aware")
ax[1].plot(D - ks, res["device"][1], "o-", color=cols["device"], label="device only")
ax[1].set_xlabel("cells inside their window"); ax[1].set_ylabel("SD of the score over 200 searches")
ax[1].set_title("(b) search-to-search noise (matches)", fontsize=9); ax[1].legend(fontsize=8)
a = arrays["hardware"]
lo, hi = a.realised_edges([0])
ax[2].vlines(np.arange(D), lo[0], hi[0], color=cols["hardware"], lw=3, alpha=0.6, label="programmed window (realised)")
ax[2].plot(np.arange(D), mu[0] - half, "k_", ms=6, label="requested edges"); ax[2].plot(np.arange(D), mu[0] + half, "k_", ms=6)
ax[2].set_xlabel("cell (column)"); ax[2].set_ylabel("input voltage (V)"); ax[2].legend(fontsize=7)
ax[2].set_title("(c) row 0: requested vs realised windows", fontsize=9)
for x in ax:
    x.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "ex03_row_search.png", dpi=130)
print(json.dumps(out, indent=1, default=float))
