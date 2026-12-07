"""Which inputs matter: grouped permutation importance, grouped SHAP, per-listing reasons."""
from __future__ import annotations

import numpy as np
import pandas as pd


def grouped_permutation_importance(model, X: pd.DataFrame, y_log: np.ndarray, groups: dict[str, list[str]],
                                   reps: int = 3, seed: int = 0) -> pd.DataFrame:
    """Shuffle all columns of a group together (rows permuted jointly) and measure the MAE increase
    in dollars. Works with any backend; treats correlated columns of one modality as one unit."""
    rng = np.random.default_rng(seed)
    y = np.exp(y_log)
    base = np.abs(y - np.exp(model.predict(X))).mean()
    rows = []
    for g, cols in groups.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        incs = []
        for _ in range(reps):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].to_numpy()[perm]
            incs.append(np.abs(y - np.exp(model.predict(Xp))).mean() - base)
        rows.append({"group": g, "mae_increase": float(np.mean(incs)), "mae_increase_sd": float(np.std(incs)),
                     "n_features": len(cols)})
    out = pd.DataFrame(rows).sort_values("mae_increase", ascending=False)
    out["base_mae"] = base
    return out


def grouped_shap(model, X: pd.DataFrame, groups: dict[str, list[str]]) -> pd.DataFrame | None:
    """Mean |sum of SHAP values within group| (log-price units). LightGBM only."""
    C = model.contributions(X)
    if C is None:
        return None
    C = pd.DataFrame(C[:, :-1], columns=model.columns)
    rows = []
    for g, cols in groups.items():
        cols = [c for c in cols if c in C.columns]
        if cols:
            rows.append({"group": g, "mean_abs_shap": float(C[cols].sum(1).abs().mean())})
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False)


def row_reasons(model, X1: pd.DataFrame, groups: dict[str, list[str]], labels: dict[str, str]) -> list[dict]:
    """Per-group contribution for one listing, as a % price effect relative to the average car.
    LightGBM: exact TreeSHAP sums per group. Fallback: occlusion (set group to missing)."""
    C = model.contributions(X1)
    out = []
    if C is not None:
        c = pd.Series(C[0, :-1], index=model.columns)
        for g, cols in groups.items():
            cols = [k for k in cols if k in c.index]
            if cols:
                v = float(c[cols].sum())
                out.append({"group": g, "label": labels.get(g, g), "log_effect": v, "pct": (np.exp(v) - 1) * 100})
    else:
        f0 = float(model.predict(X1)[0])
        for g, cols in groups.items():
            cols = [k for k in cols if k in X1.columns]
            if not cols:
                continue
            Xo = X1.copy()
            Xo[cols] = np.nan
            v = f0 - float(model.predict(Xo)[0])
            out.append({"group": g, "label": labels.get(g, g), "log_effect": v, "pct": (np.exp(v) - 1) * 100})
    return sorted(out, key=lambda d: -abs(d["log_effect"]))
