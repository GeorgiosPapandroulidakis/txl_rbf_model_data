"""
head.py -- the TXL classifier controller: registration, single-score zoning and gradient-free on-line adaptation.

Data path
    features f in [0, 1] --ColumnDAC--> voltages V (per-column map, shared by all rows)
    --> TXL array search --> S (queries x rows), in matches
    winner row r* = argmax S ; class = label(r*) ; zone from S* = S_r* (zones.py) ; margin = S* - best other class

A "group" is one stored prototype (one row).  A class may own several groups (sub-prototypes, a spare copy).

Mechanisms (each can be switched on in HeadCfg)
  registration  window centre = class (or k-means sub-cluster) mean in volts; half-width from shrunk statistics
                sd^2 = (M2 + n0 sigma0^2) / (n - 1 + n0);  half = kappa sd + guard + w_floor / 2
  labels        label_budget: the true label of the queries with the smallest runner-up margin is requested
                (token bucket, label_budget per query on average)
  update        count-weighted running mean and spread of the group of the true class, count cap n_max
                (forgetting); optional unlabelled (pseudo-label) updates gated by margin and score
  lazy writes   a group is rewritten only when one of its edges moved by more than lazy_delta, and then only the
                elements whose target moved by more than the verify tolerance
  spare rows    updates go to a spare copy of a source row; the source row stays as an anchor
  new classes   add_class(F, label) writes new rows; with new_borrow_width they start from the median window width
                of the adapted rows; OOD queries can also be clustered and promoted (discover)
  references    with recal_refs the zone references of a class are re-estimated from its labelled scores
  re-centring   (recentre) digital DAC offset that follows the input mean, no writes
  refresh       (canary) stored means are searched periodically; a row whose score fell is re-verified
Counters are kept in self.log; energy and time in self.arr.budget.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

import numpy as np

from .zones import ZoneCalibrator, QuantileTracker, RELIABLE, UNRELIABLE, OOD

NEG = -100          # label of negative ("known-unknown") groups


@dataclass
class HeadCfg:
    # ---- windows
    kappa: float = 1.5
    n0: float = 2.0                 # prior strength (pseudo-counts)
    sigma0_V: float = 0.06          # prior SD per column (V); replaced by set_prior() when available
    guard_V: float = 0.015          # guard band added to the half-width (V)
    w_floor: float = 0.05           # minimum window width (V)
    n_sub: int = 1                  # k-means sub-prototypes per class
    n_reads: int = 1                # searches averaged per query (readout-noise mitigation, costs n_reads x search)
    min_per_sub: int = 8
    # ---- adaptation
    recentre: bool = False          # digital input re-centring
    recentre_beta: float = 0.05
    adapt: bool = False             # running-statistics updates
    gate: bool = True
    gate_margin: float = 1.0        # matches
    gate_q: float = 0.0             # running quantile of S* that a query must exceed (0 = no score gate)
    gate_zone: bool = False         # require zone != OOD (too strict under drift)
    n_max: float = 20.0             # count cap (forgetting)
    min_batch: int = 2
    adapt_width: bool = False
    pseudo: bool = True             # unlabelled (pseudo-label) updates
    label_budget: float = 0.0       # M3a: fraction of queries whose true label may be requested (active labels)
    label_select: str = "uncertain" # which queries: "uncertain" (smallest runner-up margin) | "random"
    lazy: bool = True               # lazy, selective writes
    lazy_delta: float = 0.02        # V
    spare: bool = True              # spare-row adaptation
    discover: bool = False          # new classes from the OOD buffer
    vigilance_V: float = 0.06       # rms distance (V per column) to join a candidate cluster
    n_promote: int = 8
    n_labels: int = 3
    buffer_max: int = 200
    negatives: bool = False         # negative rows
    rollback: bool = False          # guard / rollback on a replay reservoir
    reservoir: int = 60
    rollback_drop: float = 0.05
    canary: bool = False            # periodic health check and refresh
    canary_every: int = 500
    canary_drop: float = 3.0        # matches
    recal_refs: bool = False        # re-estimate the zone references of a class from its labelled scores
    new_borrow_width: bool = False  # a class added on-line starts from the median window width of the adapted rows

    def to_dict(self):
        return asdict(self)


class TXLHead:
    def __init__(self, arr, dac, cfg: Optional[HeadCfg] = None, zones: Optional[ZoneCalibrator] = None, seed=0):
        self.arr, self.dac, self.cfg = arr, dac, cfg or HeadCfg()
        self.zc = zones or ZoneCalibrator()
        self.rng = np.random.default_rng(seed)
        self.D = arr.D
        self.sigma0 = np.full(self.D, self.cfg.sigma0_V)
        self.groups = []                 # list of dict
        self.offset = np.zeros(self.D)   # re-centring offset (volts)
        self.src_mean = None
        self.qt = None
        self.spare_of = {}               # source gid -> spare gid
        self.buffer = []                 # candidate clusters: dict(c=centroid V, X=[V], idx=[stream idx])
        self.reservoir = None            # replay reservoir (V, y)
        self.canary_S0 = {}
        self.n_seen = 0
        self.log = dict(updates=0, write_events=0, oracle_labels=0, new_classes=0, new_subprotos=0, negatives=0,
                        rollbacks=0, refreshes=0, alloc_denied=0, gated=0, ood_buffered=0, discarded_clusters=0,
                        spare_rows=0, events=[])

    # ================================================================================== windows
    def set_prior(self, sigma0_V):
        self.sigma0 = np.broadcast_to(np.asarray(sigma0_V, float), (self.D,)).copy()

    def _half(self, n, m2):
        c = self.cfg
        sd = np.sqrt((m2 + c.n0 * self.sigma0 ** 2) / (np.maximum(n - 1, 0) + c.n0))
        return c.kappa * sd + c.guard_V + c.w_floor / 2

    def _edges(self, g):
        half = self._half(g["n"], g["m2"]) if (self.cfg.adapt_width or g.get("half") is None) else g["half"]
        return g["mu"] - half, g["mu"] + half

    def volts(self, F):
        return self.dac(F, extra=-self.offset)          # offset applied in the DAC code (clipped, quantised)

    # ================================================================================== groups
    def _new_group(self, label, V, kind="src", n=None, mu=None, m2=None, half=None):
        if self.arr.n_free < 1:
            self.log["alloc_denied"] += 1
            return None
        if V is not None:
            n, mu = len(V), V.mean(0)
            m2 = ((V - mu) ** 2).sum(0)
        g = dict(label=int(label), kind=kind, n=float(n), mu=np.array(mu, float), m2=np.array(m2, float),
                 half=None)
        g["half"] = self._half(g["n"], g["m2"]) if half is None else np.array(half, float)
        g["half0"] = g["half"].copy()
        lo, hi = self._edges(g)
        row = self.arr.add_rows(lo[None], hi[None], [label], kind={"src": 0, "spare": 1, "new": 2, "neg": 3}[kind])[0]
        g.update(row=int(row), lo_w=lo, hi_w=hi, mu0=g["mu"].copy())
        self.groups.append(g)
        return len(self.groups) - 1

    def _register_class(self, Vc, c, kind):
        """One group per class, or n_sub k-means sub-prototypes when there are >= min_per_sub shots each."""
        k = self.cfg.n_sub if len(Vc) >= self.cfg.n_sub * self.cfg.min_per_sub else 1
        if k == 1:
            return [self._new_group(c, Vc, kind=kind)]
        from sklearn.cluster import KMeans
        a = KMeans(n_clusters=k, n_init=4, random_state=0).fit_predict(Vc)
        return [self._new_group(c, Vc[a == j], kind=kind) for j in range(k) if (a == j).sum() >= 2]

    def register(self, F, y, calibrate=None):
        """K-shot registration.  calibrate=(F_cal, y_cal) sets the zone references; otherwise the support set
        itself is used (biased high for few shots; stated in the notebooks)."""
        V = self.dac(F)
        for c in np.unique(y):
            self._register_class(V[y == c], c, "src")
        self.src_mean = V.mean(0)
        if self.cfg.rollback:
            k = min(self.cfg.reservoir, len(V))
            sel = self.rng.choice(len(V), k, replace=False)
            self.reservoir = (V[sel], np.asarray(y)[sel])
        Fc, yc = calibrate if calibrate is not None else (F, y)
        self.calibrate(Fc, yc)
        if self.cfg.canary:
            self._canary_reference()
        return self

    def calibrate(self, F, y):
        with self.arr.offline():
            o = self.predict(F, account=False)
        self.zc.fit(o["pred"], y, o["S"], o["margin"])
        self.qt = QuantileTracker(self.cfg.gate_q, float(np.median(o["S"])))
        return self

    def add_class(self, F, label):
        """Explicit K-shot registration of a new class during the stream (oracle shots given)."""
        gids = [g for g in self._register_class(self.volts(F), label, "new") if g is not None]
        if self.cfg.new_borrow_width and gids:              # the new class arrives under the same (drifted)
            old = [G for G in self.groups if G["kind"] in ("src", "spare")]   # conditions as the adapted rows
            hm = np.median(np.stack([self._edges(G)[1] - G["mu"] for G in old]), 0)
            c = self.cfg
            for g in gids:
                G = self.groups[g]
                sd = np.maximum((hm - c.guard_V - c.w_floor / 2) / c.kappa, 1e-4)
                G["m2"] = np.maximum(sd ** 2 * (max(G["n"] - 1, 0) + c.n0) - c.n0 * self.sigma0 ** 2, 0.0)
                G["half"] = self._half(G["n"], G["m2"]); G["half0"] = G["half"].copy()
                lo, hi = self._edges(G)
                self.arr.program([G["row"]], lo[None], hi[None]); G["lo_w"], G["hi_w"] = lo, hi
        gid = gids[0] if gids else None
        if gid is not None:
            self.zc.add_class(int(label))
            self.log["new_classes"] += 1
            self.log["events"].append(("add_class", self.n_seen, int(label)))
        return gid

    # ================================================================================== inference
    def _group_view(self):
        rows = np.nonzero(self.arr.active)[0]
        pos = {r: i for i, r in enumerate(rows)}
        gi = np.array([pos[g["row"]] for g in self.groups])
        lab = np.array([g["label"] for g in self.groups])
        return gi, lab

    def predict(self, F, account=True, V=None):
        """Search and zone a batch.  Returns dict(pred, S, margin, zone, ood_score, group, V)."""
        V = self.volts(F) if V is None else V
        S_rows = self.arr.search(V)
        for _ in range(self.cfg.n_reads - 1):
            S_rows = S_rows + self.arr.search(V)
        S_rows = S_rows / self.cfg.n_reads
        gi, lab = self._group_view()
        S = S_rows[:, gi]                                    # (n, groups)
        win = S.argmax(1)
        best = S[np.arange(len(S)), win]
        wl = lab[win]
        other = np.where(lab[None, :] == wl[:, None], -np.inf, S)
        second = other.max(1) if S.shape[1] > 1 else np.zeros(len(S))
        second = np.where(np.isfinite(second), second, 0.0)
        margin = best - second
        pred = wl.copy()
        zone = self.zc.zones(pred, best, margin) if self.zc.tau else np.full(len(S), RELIABLE)
        zone = np.where(pred == NEG, OOD, zone)
        ood = self.zc.ood_score(pred, best, margin) if self.zc.tau else -best
        ood = np.where(pred == NEG, np.maximum(ood, 0) + 1e3, ood)
        if account:
            self.arr.charge_digital(cmp16=len(S) * (max(S.shape[1] - 1, 0) + 2))
        return dict(pred=pred, S=best, margin=margin, zone=zone, ood_score=ood, group=win, V=V, Sg=S)

    def evaluate(self, F):
        """Held-out evaluation without side effects (not counted, clock not advanced)."""
        with self.arr.offline():
            return self.predict(F, account=False)

    # ================================================================================== on-line step
    def step(self, F, idx=None, oracle: Optional[Callable] = None):
        """Prequential step on a batch: predict first, then (optionally) adapt.  idx: stream indices of the batch
        (for the oracle); oracle(idx_array) -> labels (NEG for 'not a class of interest')."""
        c = self.cfg
        if c.recentre:                                       # re-centring (uses the current batch, before the search)
            m = self.dac(F).mean(0)
            self.offset = (1 - c.recentre_beta) * self.offset + c.recentre_beta * (m - self.src_mean)
            self.arr.charge_digital(add16=2 * self.D, mul16=self.D)
        o = self.predict(F)
        if getattr(self, "on_predict", None) is not None:   # optional analysis hook
            self.on_predict(self, o)
        self.n_seen += len(F)
        if c.adapt:
            self._adapt(o, self._query_labels(o, idx, oracle))
        if c.discover:
            self._discover(o, idx, oracle)
        if c.canary and self.n_seen // c.canary_every != (self.n_seen - len(F)) // c.canary_every:
            self._canary_check()
        return o

    # ---------------------------------------------------------------------------------- labels, updates, writes
    def _query_labels(self, o, idx, oracle):
        """M3a: request the true label of a few queries (token bucket: label_budget per query on average).
        Returns an array of labels, -1 where no label was requested."""
        c = self.cfg
        lab = np.full(len(o["pred"]), -1)
        if c.label_budget <= 0 or oracle is None or idx is None:
            return lab
        self.tokens = getattr(self, "tokens", 0.0) + c.label_budget * len(lab)
        k = int(self.tokens)
        if k < 1:
            return lab
        if c.label_select == "uncertain":
            cand = np.argsort(o["margin"])[:k]                  # least confident ranking (runner-up margin)
        else:
            cand = self.rng.choice(len(lab), min(k, len(lab)), replace=False)
        if len(cand):
            lab[cand] = np.asarray(oracle(np.asarray(idx)[cand]))
            self.tokens -= len(cand)
            self.log["oracle_labels"] += len(cand)
        return lab

    def _adapt(self, o, lab=None):
        c = self.cfg
        lab = np.full(len(o["pred"]), -1) if lab is None else lab
        has = lab >= 0                                        # labelled (M3a); NEG (-100) labels are skipped
        grp = o["group"].copy()
        if has.any():
            labs = np.array([g["label"] for g in self.groups])
            for i in np.nonzero(has)[0]:
                cand = np.nonzero(labs == lab[i])[0]
                if len(cand) == 0:
                    has[i] = False
                    continue
                grp[i] = cand[np.argmax(o["Sg"][i, cand])]
        ok = (o["pred"] != NEG) & c.pseudo
        if c.gate:
            if c.gate_zone:
                ok &= o["zone"] != OOD
            if c.gate_q > 0:
                thr = self.qt.q
                self.qt.update(o["S"][ok])
                ok &= o["S"] >= thr
            ok &= o["margin"] >= c.gate_margin
        ok = (ok & (lab < 0)) | has                           # a labelled query always updates its true class
        if c.recal_refs and has.any():                        # references follow the labelled scores of each class
            if not hasattr(self, "ref_scores"):
                self.ref_scores = {}
            labs_g = np.array([g["label"] for g in self.groups])
            for i in np.nonzero(has)[0]:
                cand = np.nonzero(labs_g == lab[i])[0]
                if len(cand):
                    L = self.ref_scores.setdefault(int(lab[i]), [])
                    L.append(float(o["Sg"][i, cand].max())); del L[:-40]
                    if len(L) >= 10:
                        self.zc.tau[int(lab[i])] = self.zc._from_scores(np.asarray(L))
        self.log["gated"] += int(ok.sum())
        touched = []
        for gw in np.unique(grp[ok]):
            Vb = o["V"][ok & (grp == gw)]
            if len(Vb) < c.min_batch:
                continue
            g = gw
            if c.spare and self.groups[gw]["kind"] == "src":
                g = self._spare(gw)
                if g is None:
                    continue
            G = self.groups[g]
            b = len(Vb); mb = Vb.mean(0); m2b = ((Vb - mb) ** 2).sum(0)
            n1 = G["n"] + b; d = mb - G["mu"]
            mu1 = G["mu"] + d * b / n1
            m21 = G["m2"] + m2b + d ** 2 * G["n"] * b / n1
            if n1 > c.n_max:                                  # forgetting: rescale the sufficient statistics
                m21 *= c.n_max / n1; n1 = c.n_max
            G["prev"] = dict(n=G["n"], mu=G["mu"].copy(), m2=G["m2"].copy())
            G["n"], G["mu"], G["m2"] = n1, mu1, m21
            self.arr.charge_digital(add16=4 * self.D * b, mul16=3 * self.D)
            self.log["updates"] += 1
            touched.append(g)
        self._write_groups(touched)

    def _spare(self, gsrc):
        if gsrc in self.spare_of:
            return self.spare_of[gsrc]
        G = self.groups[gsrc]
        g = self._new_group(G["label"], None, kind="spare", n=G["n"], mu=G["mu"], m2=G["m2"], half=G["half"])
        if g is not None:
            self.spare_of[gsrc] = g
            self.log["spare_rows"] += 1
            self.log["events"].append(("spare", self.n_seen, G["label"]))
        return g

    def _write_groups(self, gids, force=False):
        c = self.cfg
        todo = []
        for g in set(gids):
            G = self.groups[g]
            lo, hi = self._edges(G)
            move = max(np.abs(lo - G["lo_w"]).max(), np.abs(hi - G["hi_w"]).max())
            if force or not c.lazy or move > c.lazy_delta:
                todo.append((g, lo, hi))
        if not todo:
            return
        acc0 = self._reservoir_acc() if c.rollback else None
        for g, lo, hi in todo:
            G = self.groups[g]
            G["lo_prev"], G["hi_prev"] = G["lo_w"], G["hi_w"]
            self.arr.program([G["row"]], lo[None], hi[None])
            G["lo_w"], G["hi_w"] = lo, hi
        self.log["write_events"] += 1
        if c.rollback:
            acc1 = self._reservoir_acc()
            if acc1 < acc0 - c.rollback_drop:                  # rollback: restore the previous windows / statistics
                for g, _, _ in todo:
                    G = self.groups[g]
                    if "prev" in G:
                        G["n"], G["mu"], G["m2"] = G["prev"]["n"], G["prev"]["mu"], G["prev"]["m2"]
                    self.arr.program([G["row"]], G["lo_prev"][None], G["hi_prev"][None])
                    G["lo_w"], G["hi_w"] = G["lo_prev"], G["hi_prev"]
                self.log["rollbacks"] += 1
                self.log["events"].append(("rollback", self.n_seen, float(acc0 - acc1)))

    def _reservoir_acc(self):
        if self.reservoir is None:
            return 1.0
        Vr, yr = self.reservoir
        o = self.predict(None, V=Vr - 0 * self.offset)       # real searches on the device (counted)
        return float(np.mean(o["pred"] == yr))

    # ---------------------------------------------------------------------------------- discovery
    def _discover(self, o, idx, oracle):
        c = self.cfg
        sel = np.nonzero(o["zone"] == OOD)[0]
        for i in sel:
            v = o["V"][i]
            self.log["ood_buffered"] += 1
            if self.buffer:
                C = np.stack([b["c"] for b in self.buffer])
                d = np.sqrt(np.mean((C - v) ** 2, 1))
                j = int(d.argmin())
                if d[j] < c.vigilance_V:
                    b = self.buffer[j]
                    b["X"].append(v); b["idx"].append(None if idx is None else int(idx[i]))
                    b["c"] = b["c"] + (v - b["c"]) / len(b["X"])
                    if len(b["X"]) >= c.n_promote:
                        self._promote(j, oracle)
                    continue
            self.buffer.append(dict(c=v.copy(), X=[v], idx=[None if idx is None else int(idx[i])]))
            if len(self.buffer) > c.buffer_max:                 # forget the oldest small cluster
                k = int(np.argmin([len(b["X"]) for b in self.buffer]))
                self.buffer.pop(k)
        self.arr.charge_digital(add16=len(sel) * 2 * self.D * max(len(self.buffer), 1))

    def _promote(self, j, oracle):
        c = self.cfg
        b = self.buffer.pop(j)
        X = np.stack(b["X"])
        lab = None
        if oracle is not None and all(i is not None for i in b["idx"]):
            ask = self.rng.choice(len(b["idx"]), min(c.n_labels, len(b["idx"])), replace=False)
            labs = np.asarray(oracle(np.array([b["idx"][k] for k in ask])))
            self.log["oracle_labels"] += len(ask)
            vals, cnt = np.unique(labs, return_counts=True)
            lab = int(vals[cnt.argmax()])
        if lab is None:
            self.log["discarded_clusters"] += 1
            return
        known = {g["label"] for g in self.groups}
        if lab == NEG:
            if c.negatives and self._new_group(NEG, X, kind="neg") is not None:
                self.log["negatives"] += 1
                self.log["events"].append(("negative", self.n_seen, NEG))
            else:
                self.log["discarded_clusters"] += 1
            return
        g = self._new_group(lab, X, kind="new")
        if g is None:
            return
        if lab in known:
            self.log["new_subprotos"] += 1
            self.log["events"].append(("subproto", self.n_seen, lab))
        else:
            self.zc.add_class(lab)
            self.log["new_classes"] += 1
            self.log["events"].append(("new_class", self.n_seen, lab))

    # ---------------------------------------------------------------------------------- health check
    def _canary_reference(self):
        V = np.stack([g["mu"] for g in self.groups])
        with self.arr.offline():
            S = self.arr.search(V)
        gi, _ = self._group_view()
        self.canary_S0 = {k: float(S[k, gi[k]]) for k in range(len(self.groups))}

    def _canary_check(self):
        ks = [k for k in self.canary_S0 if k < len(self.groups)]
        if not ks:
            return
        V = np.stack([self.groups[k]["mu0"] for k in ks])
        S = self.arr.search(V)                                  # real searches (counted)
        gi, _ = self._group_view()
        bad = [k for n, k in enumerate(ks) if S[n, gi[k]] < self.canary_S0[k] - self.cfg.canary_drop]
        if bad:
            self.arr.refresh([self.groups[k]["row"] for k in bad])
            self.log["refreshes"] += len(bad)
            self.log["events"].append(("refresh", self.n_seen, len(bad)))

    # ================================================================================== reporting
    def counters(self):
        b = self.arr.budget
        d = {k: v for k, v in self.log.items() if k != "events"}
        d.update(rows_used=self.arr.n_rows, rows_max=self.arr.rows_max, writes=b.writes, pulses=b.pulses,
                 E_write_J=b.E_write_J, searches=b.searches)
        return d

    def clone(self):
        return copy.deepcopy(self)
