"""Reference models: hierarchical median by make/model/year, and a hedonic ridge regression."""
from __future__ import annotations

import numpy as np
import pandas as pd


class MedianMMY:
    """Median log-price of (make, model, year); backs off to (make, model), (make), global
    when a cell has fewer than ``min_count`` training listings. This is the 'blue book' baseline
    named in the proposal: a lookup table with no knowledge of mileage, damage or photos."""

    LEVELS = [["make_name", "model_name", "year"], ["make_name", "model_name"], ["make_name"]]

    def __init__(self, min_count: int = 5):
        self.min_count = min_count
        self.tables: list[pd.DataFrame] = []
        self.global_ = 0.0

    def fit(self, df: pd.DataFrame, y_log: np.ndarray) -> "MedianMMY":
        d = df[["make_name", "model_name", "year"]].copy()
        d["y"] = y_log
        self.global_ = float(np.median(y_log))
        self.tables = []
        for keys in self.LEVELS:
            g = d.groupby(keys, observed=True)["y"].agg(["median", "size"])
            self.tables.append(g[g["size"] >= self.min_count]["median"].rename("m").reset_index())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        d = df[["make_name", "model_name", "year"]].copy().reset_index(drop=True)
        pred = pd.Series(np.nan, index=d.index)
        for keys, tab in zip(self.LEVELS, self.tables):
            m = d[keys].merge(tab, on=keys, how="left")["m"]
            pred = pred.fillna(m)
        return pred.fillna(self.global_).to_numpy()


class HedonicRidge:
    """Log-linear hedonic price model: one-hot make, make|model, year, body, title status,
    plus log-mileage and age. The classic econometric baseline (Rosen, 1974)."""

    def __init__(self, alpha: float = 3.0):
        self.alpha = alpha

    def _frame(self, df):
        X = pd.DataFrame({
            "make": df["make_name"].astype("string").fillna("NA"),
            "mm": (df["make_name"].astype("string") + "|" + df["model_name"].astype("string")).fillna("NA"),
            "year": df["year"].astype("Int64").astype("string").fillna("NA"),
            "body": df["body_type"].astype("string").fillna("NA"),
            "title": df["title_status"].astype("string").fillna("NA"),
        })
        num = pd.DataFrame({"logm": np.log1p(df["mileage"].fillna(df["mileage"].median())),
                            "age": df["age_years"].fillna(5.0),
                            "acc": df["has_accidents"].fillna(0), "frame": df["frame_damaged"].fillna(0)})
        return X, num

    def fit(self, df: pd.DataFrame, y_log: np.ndarray) -> "HedonicRidge":
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from scipy import sparse
        X, num = self._frame(df)
        self.ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=10).fit(X)
        self.sc = StandardScaler().fit(num)
        M = sparse.hstack([self.ohe.transform(X), sparse.csr_matrix(self.sc.transform(num))]).tocsr()
        self.model = Ridge(alpha=self.alpha).fit(M, y_log)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        from scipy import sparse
        X, num = self._frame(df)
        M = sparse.hstack([self.ohe.transform(X), sparse.csr_matrix(self.sc.transform(num))]).tocsr()
        return self.model.predict(M)
