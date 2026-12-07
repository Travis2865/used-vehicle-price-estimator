"""Point-accuracy metrics and a paired bootstrap for model comparisons."""
from __future__ import annotations

import numpy as np


def point_metrics(y_log, f_log) -> dict:
    y, p = np.exp(y_log), np.exp(f_log)
    ae = np.abs(y - p)
    ape = ae / y
    res = y_log - f_log
    ss_res = float(np.sum(res ** 2))
    ss_tot = float(np.sum((y_log - y_log.mean()) ** 2))
    return {"mae": float(ae.mean()), "median_ae": float(np.median(ae)), "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "mape": float(ape.mean() * 100), "median_ape": float(np.median(ape) * 100),
            "within_10pct": float((ape <= 0.10).mean() * 100), "r2_log": 1 - ss_res / ss_tot,
            "rmse_log": float(np.sqrt(np.mean(res ** 2)))}


def paired_bootstrap(y_log, f_a, f_b, reps: int = 1000, seed: int = 0) -> dict:
    """Bootstrap CI for MAE(b) - MAE(a) and the relative change. Negative = b is better."""
    rng = np.random.default_rng(seed)
    y = np.exp(y_log)
    ea, eb = np.abs(y - np.exp(f_a)), np.abs(y - np.exp(f_b))
    n = len(y)
    diffs, rels = np.empty(reps), np.empty(reps)
    for r in range(reps):
        idx = rng.integers(0, n, n)
        ma, mb = ea[idx].mean(), eb[idx].mean()
        diffs[r], rels[r] = mb - ma, (mb - ma) / ma * 100
    return {"mae_diff": float(eb.mean() - ea.mean()), "mae_diff_ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
            "rel_change_pct": float((eb.mean() - ea.mean()) / ea.mean() * 100),
            "rel_change_ci": [float(np.percentile(rels, 2.5)), float(np.percentile(rels, 97.5))],
            "p_b_not_better": float(np.mean(diffs >= 0))}
