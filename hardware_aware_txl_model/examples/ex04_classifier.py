"""Example 4 -- the TXL classifier: registration, one-score zones, on-line adaptation with a label budget and a
new class, on a synthetic drifting stream (64 features, 5 classes)."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from txl_model import TXLClassifier, RELIABLE, UNRELIABLE, OOD

FIG = ROOT / "docs" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
D, K = 64, 5
rng = np.random.default_rng(7)
P = rng.uniform(0.25, 0.75, (K + 1, D))                   # class prototypes (class 5 appears later)
drift = rng.normal(0, 1, D); drift *= 0.15 / np.sqrt(np.mean(drift ** 2))   # r.m.s. drift 0.15 per feature
SD = 0.05


def sample(c, n, t):
    """n samples of class c at drift fraction t in [0, 1]."""
    return np.clip(P[c] + t * drift + rng.normal(0, SD, (n, D)), 0, 1)


# support (20 shots) and calibration data at the source
Fs = np.vstack([sample(c, 20, 0) for c in range(K)]); ys = np.repeat(np.arange(K), 20)
Fc = np.vstack([sample(c, 30, 0) for c in range(K)]); yc = np.repeat(np.arange(K), 30)
# stream
seg = [("source", 600, lambda i: 0.0, K), ("drift", 1200, lambda i: i / 1200, K), ("new class", 600, lambda i: 1.0, K + 1)]
F, y, segid = [], [], []
for s, (name, n, tfun, nc) in enumerate(seg):
    for i in range(n):
        c = rng.integers(nc); F.append(sample(c, 1, tfun(i))[0]); y.append(c); segid.append(s)
F, y, segid = np.array(F), np.array(y), np.array(segid)
shots_new = sample(K, 10, 1.0)
# held-out set at the end of the stream (drifted, all six classes)
Fh = np.vstack([sample(c, 100, 1.0) for c in range(K + 1)]); yh = np.repeat(np.arange(K + 1), 100)
Fu = np.clip(rng.uniform(0.25, 0.75, (300, D)) + drift, 0, 1)   # unknown inputs (no class), drifted

res, out = {}, {}
for name, adapt in (("frozen", False), ("adapted", True)):
    clf = TXLClassifier(D=D, rows_max=24, hardware_aware=True, seed=0, adapt=adapt, label_budget=0.05,
                        kappa=1.5, n_sub=1)
    clf.register(Fs, ys, calibrate=(Fc, yc))
    if name == "frozen":
        o0 = clf.predict(np.vstack([sample(c, 100, 0) for c in range(K)]))
        out["zones_source"] = {z: float(np.mean(o0["zone"] == v)) for z, v in (("reliable", RELIABLE), ("unreliable", UNRELIABLE), ("ood", OOD))}
        out["tau"] = {int(c): dict(ido=round(t["ido"], 2), ood=round(t["ood"], 2), median=round(t["median"], 2)) for c, t in clf.head.zc.tau.items()}
    pred, zone = np.empty(len(y), int), np.empty(len(y), int)
    for a in range(0, len(y), 20):
        if a == 2 * 600 + 600:                                # start of the new-class segment
            clf.add_class(shots_new, K)
        idx = np.arange(a, min(a + 20, len(y)))
        o = clf.step(F[idx], idx, oracle=lambda j: y[j])
        pred[idx], zone[idx] = o["pred"], o["zone"]
    oh = clf.predict(Fh); ou = clf.predict(Fu)
    res[name] = dict(pred=pred, zone=zone)
    b = clf.budget()
    out[name] = dict(prequential_acc_by_segment=[float(np.mean(pred[segid == s] == y[segid == s])) for s in range(3)],
                     heldout_acc_end=float(np.mean(oh["pred"] == yh)),
                     heldout_new_class_recall=float(np.mean(oh["pred"][yh == K] == K)),
                     unknown_rejected_ood=float(np.mean(ou["zone"] == OOD)),
                     labels=int(clf.head.log["oracle_labels"]), element_writes=int(b.writes),
                     rows_used=int(clf.arr.n_rows), search_energy_nJ_per_query=1e9 * b.E_search_J / max(b.searches, 1),
                     write_energy_uJ_per_query=1e6 * b.E_device_J / max(b.searches, 1))

fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
w = 100
for name, col in (("frozen", "0.4"), ("adapted", "#1f5fbf")):
    c = (res[name]["pred"] == y).astype(float)
    ax[0].plot(np.convolve(c, np.ones(w) / w, "valid") * 100, color=col, label=name)
for s in (600, 1800):
    ax[0].axvline(s, color="0.6", ls=":")
ax[0].text(250, 30, "source", fontsize=8); ax[0].text(1000, 30, "drift", fontsize=8); ax[0].text(1900, 30, "new class", fontsize=8)
ax[0].set_ylim(20, 102); ax[0].set_xlabel("query"); ax[0].set_ylabel(f"rolling accuracy ({w} queries, %)"); ax[0].legend(fontsize=8)
ax[0].set_title("(a) prequential accuracy on the stream", fontsize=9)
for k, name in enumerate(("frozen", "adapted")):
    z = res[name]["zone"]
    fr = [[np.mean(z[segid == s] == v) for v in (RELIABLE, UNRELIABLE, OOD)] for s in range(3)]
    left = np.zeros(3)
    for j, (lab, col) in enumerate((("RELIABLE", "#2a9d8f"), ("UNRELIABLE", "#f2a600"), ("OOD", "#d62828"))):
        v = np.array([f[j] for f in fr]) * 100
        ax[1].barh(np.arange(3) + 0.38 * k, v, 0.35, left=left, color=col, label=lab if k == 0 else None, alpha=1 if k else 0.55)
        left += v
ax[1].set_yticks(np.arange(3) + 0.19); ax[1].set_yticklabels([s[0] for s in seg]); ax[1].set_xlabel("queries (%)")
ax[1].legend(fontsize=7, loc="lower right"); ax[1].set_title("(b) zones per segment (pale: frozen, solid: adapted)", fontsize=9)
names = ["held-out acc.\n(drifted)", "new-class\nrecall", "unknowns\nrejected"]
for k, (name, col) in enumerate((("frozen", "0.6"), ("adapted", "#1f5fbf"))):
    v = [out[name]["heldout_acc_end"], out[name]["heldout_new_class_recall"], out[name]["unknown_rejected_ood"]]
    ax[2].bar(np.arange(3) + 0.38 * k, np.array(v) * 100, 0.36, color=col, label=name)
ax[2].set_xticks(np.arange(3) + 0.19); ax[2].set_xticklabels(names, fontsize=8); ax[2].set_ylabel("%"); ax[2].legend(fontsize=8)
ax[2].set_title("(c) end of stream", fontsize=9)
for x in ax:
    x.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG / "ex04_classifier.png", dpi=130)
print(json.dumps(out, indent=1, default=float))
