"""Example 2 -- programming RRAM elements by write-and-verify with the compact RRAM model."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from txl_model import rram_model as RM
from txl_model.program import WriteRule, write_verify
from txl_model.access import device_voltage
from txl_model.variability import VariabilityCfg, sample_devices

FIG = ROOT / "docs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
p = RM.RRAMParams.from_va(1, 50)
rng = np.random.default_rng(1)
out = {}

# (a) single pulses: state change against amplitude (from 20 kOhm, R-up)
amps = np.arange(1.0, 5.01, 0.25)
R_after = RM.pulse(np.full(amps.shape, 20e3), amps, 50, p)
out["single_pulse_from_20k"] = {f"{a:.2f} V": float(r / 1e3) for a, r in zip(amps[::4], R_after[::4])}

# (b) write-and-verify of 300 elements with the published variability (S1) to three targets
n = 100
targets = np.repeat([50e3, 100e3, 300e3], n)
pe = sample_devices(p, targets.shape, VariabilityCfg.S1(), rng)
R0 = np.asarray(pe.Rinit, float)
rule = WriteRule(v_pren=6.0)
res, hist = write_verify(R0, targets, pe, rule, rng=rng, record=True)
for t in (50e3, 100e3, 300e3):
    m = targets == t
    e = np.log(res.R[m] / t)
    out[f"target_{t/1e3:.0f}k"] = dict(success=float(res.ok[m].mean()), pulses_mean=float(res.pulses[m].mean()),
                                       pulses_range=[int(res.pulses[m].min()), int(res.pulses[m].max())],
                                       energy_uJ_mean=float(1e6 * res.energy_J[m].mean()),
                                       time_ms_mean=float(1e3 * res.time_s[m].mean()), lnR_error_sd=float(e.std()))

# (c) downward update below the access floor: 300 kOhm -> 40 kOhm at a 5 V gate
Rd = np.full(50, 300e3)
pd_ = sample_devices(p, Rd.shape, VariabilityCfg.S1(), rng)
rd = write_verify(Rd, np.full(50, 40e3), pd_, WriteRule(v_pren=5.0), rng=rng)
out["down_300k_to_40k_gate5V"] = dict(success=float(rd.ok.mean()), unreachable=float(rd.unreachable.mean()),
                                      final_median_kohm=float(np.median(rd.R) / 1e3))
vdev = device_voltage(5.0, -1, np.array([300e3, 100e3, 60e3]), p, v_pren=5.0)
out["device_voltage_for_-5V_drive"] = dict(zip(["300k", "100k", "60k"], map(float, vdev)))

# (d) Eq. (1): stationary SD of the residual at the verify and search voltages
Rg = np.logspace(4, 6, 50)
sd_v = RM.stationary_sd(Rg, 0.2, p) / Rg; sd_s = RM.stationary_sd(Rg, 0.3, p) / Rg
out["read_fluct_rel_sd_at_100k"] = dict(verify_0p2V=float(np.interp(1e5, Rg, sd_v)), search_0p3V=float(np.interp(1e5, Rg, sd_s)))

fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
ax[0].semilogy(amps, R_after / 1e3, "o-", color="#1f5fbf"); ax[0].axhline(20, color="0.5", ls=":")
ax[0].set_xlabel("pulse amplitude on the device (V), 50 µs"); ax[0].set_ylabel("R after one pulse (kΩ)")
ax[0].set_title("(a) one pulse from 20 kΩ (no effect below 0.5 V\nthreshold, exponential rate above)", fontsize=9)
for j in (0, n, 2 * n):
    tr = [h["r_read"][j] for h in hist if h["act"][j]]
    ax[1].semilogy(np.arange(1, len(tr) + 1), np.array(tr) / 1e3, "o-", ms=2)
ax[1].set_xlabel("pulse"); ax[1].set_ylabel("verify read (kΩ)"); ax[1].set_title("(b) write-and-verify trajectories", fontsize=9)
for k, t in enumerate((50e3, 100e3, 300e3)):
    m = targets == t
    ax[2].hist(res.pulses[m], bins=np.arange(0, 80, 2), alpha=0.6, label=f"{t/1e3:.0f} kΩ")
ax[2].set_xlabel("pulses to reach the ±2 % window"); ax[2].set_ylabel("elements"); ax[2].legend(fontsize=7)
ax[2].set_title("(c) 100 elements per target, published\nvariability (formed state 10–30 kΩ)", fontsize=9)
ax[3].semilogx(Rg / 1e3, 100 * sd_v, label="verify read, 0.2 V"); ax[3].semilogx(Rg / 1e3, 100 * sd_s, label="search, 0.3 V")
ax[3].set_xlabel("state (kΩ)"); ax[3].set_ylabel("read fluctuation SD (% of R)"); ax[3].legend(fontsize=7)
ax[3].set_title("(d) Eq. (1) uncertainty (stationary)", fontsize=9)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "ex02_rram_programming.png", dpi=130)
print(json.dumps(out, indent=1))
