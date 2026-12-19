"""
zones.py -- one matchline score for ranking and for the reliability zone, and open-set metrics.

    S_r(x)   matchline score of row r (matches)
    ranking: r* = argmax_r S_r ; class = label of r*
    zoning:  S* = S_r* compared with two references of the predicted class c
             RELIABLE    S* >= tau_IDO,c
             UNRELIABLE  tau_OOD,c <= S* < tau_IDO,c
             OOD         S* <  tau_OOD,c
Because S* is a matchline voltage, tau_IDO,c and tau_OOD,c are sense-amplifier reference levels: the zone needs
no digital distance computation.  The references are empirical quantiles (30 % and 5 %) of S* over correctly
classified calibration samples of class c (split-conformal): 95 % of genuine class-c inputs are accepted by
construction.  A class with too few calibration samples borrows the median references of the other classes.
QuantileTracker follows a quantile on-line with one up/down register.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

RELIABLE, UNRELIABLE, OOD = 2, 1, 0
ZONE_NAMES = {RELIABLE: "RELIABLE", UNRELIABLE: "UNRELIABLE", OOD: "OOD"}


class QuantileTracker:
    """On-line quantile estimate with a single up/down register (hardware-friendly):
    q <- q + eta (p - 1[s < q]) for every observed score s."""

    def __init__(self, p: float, init: float, eta: float = 0.05):
        self.p, self.q, self.eta = p, float(init), eta

    def update(self, s):
        for v in np.atleast_1d(s):
            self.q += self.eta * (self.p - float(v < self.q))
        return self.q


@dataclass
class ZoneCalibrator:
    p_ido: float = 0.30          # tau_IDO,c = 30 % quantile of genuine scores (70 % of genuine inputs RELIABLE)
    p_ood: float = 0.05          # tau_OOD,c = 5 % quantile (95 % of genuine inputs accepted)
    beta_margin: float = 0.0     # weight of the digital runner-up margin (0 = analogue score only)
    min_gap: float = 4.0         # design rule (matches) between the genuine median and tau_OOD
    min_cal: int = 5             # fewer correct calibration samples -> borrow the median of the other classes
    tau: Dict[int, dict] = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    # -------------------------------------------------------------------------------- score
    def score(self, S_best, margin=None):
        """Acceptance score (higher = more in-distribution)."""
        S_best = np.asarray(S_best, float)
        if self.beta_margin and margin is not None:
            return S_best + self.beta_margin * np.asarray(margin, float)
        return S_best

    # -------------------------------------------------------------------------------- calibration
    def fit(self, pred, y, S_best, margin=None):
        """pred / y: predicted and true labels on a calibration split; S_best: winner score (matches)."""
        s = self.score(S_best, margin)
        ok = np.asarray(pred) == np.asarray(y)
        self.tau, self.warnings = {}, []
        for c in np.unique(y):
            sel = ok & (np.asarray(y) == c)
            if sel.sum() >= self.min_cal:
                self.tau[int(c)] = self._from_scores(s[sel])
        for c in np.unique(y):
            if int(c) not in self.tau:
                self.add_class(int(c))
        return self

    def _from_scores(self, sc):
        med = float(np.median(sc))
        t = dict(ido=float(np.quantile(sc, self.p_ido)), ood=float(np.quantile(sc, self.p_ood)), median=med,
                 n=int(len(sc)))
        t["gap_matches"] = med - t["ood"]
        if t["gap_matches"] < self.min_gap:
            t["gap_rule_violated"] = True
        return t

    def add_class(self, c, scores=None, from_classes=None):
        """A new (few-shot) class: own quantiles if enough scores, otherwise the median references of the others."""
        if scores is not None and len(scores) >= self.min_cal:
            self.tau[int(c)] = self._from_scores(np.asarray(scores, float))
            return
        pool = [self.tau[k] for k in (from_classes or list(self.tau)) if k in self.tau and k != c]
        if not pool:
            return
        self.tau[int(c)] = dict(ido=float(np.median([t["ido"] for t in pool])),
                                ood=float(np.median([t["ood"] for t in pool])),
                                median=float(np.median([t["median"] for t in pool])), n=0, borrowed=True)

    # -------------------------------------------------------------------------------- zoning
    def thresholds(self, pred):
        pred = np.asarray(pred)
        default = dict(ido=np.inf, ood=np.inf)
        ti = np.array([self.tau.get(int(c), default)["ido"] for c in pred])
        to = np.array([self.tau.get(int(c), default)["ood"] for c in pred])
        return ti, to

    def zones(self, pred, S_best, margin=None):
        s = self.score(S_best, margin)
        ti, to = self.thresholds(pred)
        return np.where(s >= ti, RELIABLE, np.where(s >= to, UNRELIABLE, OOD))

    def ood_score(self, pred, S_best, margin=None):
        """Class-normalised OOD score (higher = more OOD): tau_OOD,c - s, in matches."""
        s = self.score(S_best, margin)
        _, to = self.thresholds(pred)
        to = np.where(np.isfinite(to), to, 0.0)
        return to - s

    def summary(self):
        return {int(c): {k: v for k, v in t.items()} for c, t in self.tau.items()}


# ------------------------------------------------------------------------------------------------ metrics
def auroc(score_id, score_ood):
    """AUROC with OOD as the positive class (higher score = more OOD).  Mann-Whitney U, ties counted 1/2."""
    a, b = np.asarray(score_id, float), np.asarray(score_ood, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    allv = np.r_[a, b]
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); ranks[order] = np.arange(1, len(allv) + 1)
    # average ranks for ties
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / cnt)[inv]
    u = ranks[len(a):].sum() - len(b) * (len(b) + 1) / 2
    return float(u / (len(a) * len(b)))


def fpr_at_tpr(score_id, score_ood, tpr=0.95):
    """Fraction of unknowns accepted when `tpr` of known inputs are accepted (lower is better)."""
    if len(score_id) == 0 or len(score_ood) == 0:
        return float("nan")
    thr = np.quantile(score_id, tpr)
    return float(np.mean(np.asarray(score_ood) <= thr))


def risk_coverage(correct, confidence):
    """Selective-classification curve: coverage vs risk (error among accepted) when accepting the most confident
    first; returns (coverage, risk, AURC)."""
    correct = np.asarray(correct, float); conf = np.asarray(confidence, float)
    if len(correct) == 0:
        return np.array([]), np.array([]), float("nan")
    o = np.argsort(-conf)
    err = 1 - correct[o]
    k = np.arange(1, len(o) + 1)
    risk = np.cumsum(err) / k
    cov = k / len(o)
    return cov, risk, float(np.mean(risk))
