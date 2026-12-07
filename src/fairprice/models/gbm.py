"""Gradient-boosted trees with one interface for two backends.

* LightGBM (Ke et al., 2017): used for all real results. Native categorical splits,
  early stopping on the validation split, SHAP contributions via ``pred_contrib``.
* scikit-learn HistGradientBoosting: fallback when LightGBM is not installed (used by
  the offline smoke test). Categories are capped at 254 per column for this backend.
"""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd

from ..config import LOG


def has_lightgbm() -> bool:
    try:
        import lightgbm  # noqa: F401
        return True
    except Exception:
        return False


def resolve_backend(cfg_gbm: dict) -> str:
    b = cfg_gbm.get("backend", "auto")
    if b == "auto":
        return "lightgbm" if has_lightgbm() else "sklearn"
    return b


class GBM:
    def __init__(self, cfg_gbm: dict, objective: str = "l2", alpha: float | None = None, seed: int = 42):
        self.cfg, self.objective, self.alpha, self.seed = cfg_gbm, objective, alpha, seed
        self.backend = resolve_backend(cfg_gbm)
        self.model = None
        self.best_iter = None
        self.columns: list[str] = []
        self.cat_cols: list[str] = []

    def fit(self, X: pd.DataFrame, y, X_val: pd.DataFrame, y_val, cat_cols: list[str]) -> "GBM":
        keep = [col for col in X.columns if X[col].notna().any()]   # all-missing columns carry no signal
        self.dropped = [col for col in X.columns if col not in keep]
        X, X_val = X[keep], X_val[keep]
        self.columns, self.cat_cols = keep, [c for c in cat_cols if c in keep]
        c = self.cfg
        if self.backend == "lightgbm":
            import lightgbm as lgb
            params = dict(objective="regression" if self.objective == "l2" else "quantile",
                          learning_rate=c["learning_rate"], num_leaves=c["num_leaves"],
                          min_data_in_leaf=c["min_data_in_leaf"], feature_fraction=c["feature_fraction"],
                          bagging_fraction=c["bagging_fraction"], bagging_freq=c["bagging_freq"],
                          lambda_l2=c["lambda_l2"], cat_smooth=10, cat_l2=10, max_cat_to_onehot=8,
                          min_data_per_group=50, verbose=-1, seed=self.seed, deterministic=False,
                          metric="l2" if self.objective == "l2" else "quantile")
            if self.objective == "quantile":
                params["alpha"] = self.alpha
            dtr = lgb.Dataset(X, np.asarray(y), categorical_feature=self.cat_cols, free_raw_data=False)
            dva = lgb.Dataset(X_val, np.asarray(y_val), categorical_feature=self.cat_cols, reference=dtr)
            self.model = lgb.train(params, dtr, num_boost_round=c["max_rounds"], valid_sets=[dva],
                                   callbacks=[lgb.early_stopping(c["early_stopping"], verbose=False)])
            self.best_iter = int(self.model.best_iteration or self.model.current_iteration())
        else:
            from sklearn.ensemble import HistGradientBoostingRegressor
            kw = dict(learning_rate=c["learning_rate"], max_iter=c["max_rounds"], max_leaf_nodes=c["num_leaves"],
                      min_samples_leaf=c["min_data_in_leaf"], l2_regularization=c["lambda_l2"],
                      categorical_features=[col in self.cat_cols for col in self.columns],
                      early_stopping=True, n_iter_no_change=c["early_stopping"], random_state=self.seed)
            if self.objective == "quantile":
                kw.update(loss="quantile", quantile=self.alpha)
            self.model = HistGradientBoostingRegressor(**kw)
            if "X_val" in inspect.signature(self.model.fit).parameters:
                self.model.fit(X, np.asarray(y), X_val=X_val, y_val=np.asarray(y_val))
            else:
                self.model.set_params(validation_fraction=0.1)
                self.model.fit(X, np.asarray(y))
            self.best_iter = int(self.model.n_iter_)
        LOG.info("    GBM[%s,%s%s] trained: %d features, %d rounds", self.backend, self.objective,
                 f"@{self.alpha}" if self.alpha else "", len(self.columns), self.best_iter)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns]
        if self.backend == "lightgbm":
            return self.model.predict(X, num_iteration=self.best_iter)
        return self.model.predict(X)

    def contributions(self, X: pd.DataFrame) -> np.ndarray | None:
        """Per-feature SHAP values (n, p) + bias column, LightGBM only."""
        if self.backend != "lightgbm":
            return None
        return self.model.predict(X[self.columns], num_iteration=self.best_iter, pred_contrib=True)


def winsorize_cat_for_backend(max_categories: int, backend: str) -> int:
    return min(max_categories, 254) if backend == "sklearn" else max_categories
