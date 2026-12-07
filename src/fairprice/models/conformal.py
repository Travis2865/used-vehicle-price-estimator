"""Split-conformal prediction intervals on the log-price scale.

All methods share one recipe: compute a conformity score s_i on a held-out
calibration set (never used for fitting), take the finite-sample quantile

    q_hat = the ceil((n+1)(1-alpha))-th smallest score,

and invert it. If calibration and test listings are exchangeable,
P(y_test in C(x_test)) >= 1 - alpha  (Vovk et al., 2005; Lei et al., 2018).

Methods
  * ``absolute``   s = |y - f(x)|                 -> f(x) +/- q
  * ``normalized`` s = |y - f(x)| / sigma(x)       -> f(x) +/- q * sigma(x)
  * ``cqr``        s = max(lo(x) - y, y - hi(x))   -> [lo - q, hi + q]   (Romano et al., 2019)
  * ``mondrian``   CQR with a separate q per bin of predicted price (group-conditional coverage)
Because intervals are built on log(price), they become multiplicative in dollars:
[exp(lo), exp(hi)], i.e. wider in dollars for expensive cars, as they should be.
"""
from __future__ import annotations

import math

import numpy as np


def conformal_q(scores: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(s[k - 1])


class AbsoluteConformal:
    name = "absolute"

    def fit(self, y, f):
        self.scores = np.abs(np.asarray(y) - np.asarray(f))
        return self

    def interval(self, f, alpha, **_):
        q = conformal_q(self.scores, alpha)
        return f - q, f + q


class NormalizedConformal:
    name = "normalized"

    def fit(self, y, f, sigma):
        self.scores = np.abs(np.asarray(y) - np.asarray(f)) / np.maximum(sigma, 1e-3)
        return self

    def interval(self, f, alpha, sigma=None, **_):
        q = conformal_q(self.scores, alpha)
        s = np.maximum(sigma, 1e-3)
        return f - q * s, f + q * s


class CQR:
    name = "cqr"

    def fit(self, y, lo, hi):
        y = np.asarray(y)
        self.scores = np.maximum(lo - y, y - hi)
        return self

    def interval(self, f=None, alpha=None, lo=None, hi=None, **_):
        q = conformal_q(self.scores, alpha)
        return lo - q, hi + q


class MondrianCQR:
    """CQR with one calibration quantile per bin of the *predicted* log price."""
    name = "mondrian"

    def __init__(self, n_bins: int = 5):
        self.n_bins = n_bins

    def _bin(self, f):
        return np.clip(np.searchsorted(self.edges, f, side="right"), 0, self.n_bins - 1)

    def fit(self, y, lo, hi, f):
        y = np.asarray(y)
        self.edges = np.quantile(f, np.linspace(0, 1, self.n_bins + 1)[1:-1])
        b = self._bin(f)
        s = np.maximum(lo - y, y - hi)
        self.scores = {k: s[b == k] for k in range(self.n_bins)}
        return self

    def interval(self, f=None, alpha=None, lo=None, hi=None, **_):
        b = self._bin(f)
        qs = np.array([conformal_q(self.scores[k], alpha) for k in range(self.n_bins)])
        q = qs[b]
        return lo - q, hi + q


# ------------------------------------------------------------------ evaluation
def interval_metrics(y_log, lo_log, hi_log, alpha: float) -> dict:
    """Coverage, width in dollars and relative to the point, and the interval (Winkler) score."""
    y, lo, hi = np.exp(y_log), np.exp(lo_log), np.exp(hi_log)
    cover = (y >= lo) & (y <= hi)
    width = hi - lo
    mid = np.sqrt(lo * hi)
    winkler = width + (2 / alpha) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    return {"coverage": float(cover.mean()), "mean_width": float(width.mean()),
            "median_width": float(np.median(width)), "median_rel_width": float(np.median(width / mid)),
            "winkler": float(winkler.mean())}


def group_coverage(y_log, lo_log, hi_log, groups) -> dict:
    cover = (y_log >= lo_log) & (y_log <= hi_log)
    out = {}
    for g in np.unique(groups):
        m = groups == g
        out[str(g)] = {"coverage": float(cover[m].mean()), "n": int(m.sum()),
                       "median_rel_width": float(np.median((np.exp(hi_log[m]) - np.exp(lo_log[m])) /
                                                           np.exp((hi_log[m] + lo_log[m]) / 2)))}
    return out


def verdict(price, lo, hi) -> np.ndarray:
    """'under' if listed below the fair band, 'over' if above, else 'fair'."""
    price = np.asarray(price)
    return np.where(price < lo, "under", np.where(price > hi, "over", "fair"))
