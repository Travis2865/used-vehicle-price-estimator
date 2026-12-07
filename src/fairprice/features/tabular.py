"""Feature groups, feature sets for the ablation ladder, and the train-fitted encoder."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..data.text_clean import TEXT_FLAG_COLS
from .image_embed import ZS_COLS

CAT_COLS = ["make_name", "model_name", "trim_name", "body_type", "fuel_type", "transmission",
            "wheel_system", "engine_type", "listing_color", "title_status"]

BASE_GROUPS: dict[str, list[str]] = {
    "core": ["make_name", "model_name", "year", "mileage"],
    "derived": ["age_years", "log_mileage", "miles_per_year"],
    "specs": ["trim_name", "body_type", "fuel_type", "transmission", "wheel_system", "engine_type", "horsepower",
              "engine_displacement", "torque_lbft", "city_fuel_economy", "highway_fuel_economy",
              "maximum_seating", "fuel_tank_gal", "length_in", "width_in", "height_in", "wheelbase_in"],
    "history": ["title_status", "has_accidents", "frame_damaged", "owner_count", "fleet", "isCab", "is_cpo"],
    "color": ["listing_color"],
    "options": ["n_options"],               # + opt_* dummies added by the builder
    "market": ["latitude", "longitude", "franchise_dealer", "seller_rating"],
    "text_flags": list(TEXT_FLAG_COLS),
    "text_emb": [],                          # txt_pc_*
    "image_emb": [],                         # img_pc_*
    "image_zs": list(ZS_COLS) + ["has_photo"],
}
GROUP_LABELS = {"core": "Make / model / year / mileage", "derived": "Age & usage", "specs": "Trim & specs",
                "history": "Title, accidents, owners", "color": "Color", "options": "Options & packages",
                "market": "Location & dealer", "text_flags": "Description keywords",
                "text_emb": "Description (embedding)", "image_emb": "Photo (embedding)",
                "image_zs": "Photo (zero-shot condition)"}

TAB = ["core", "derived", "specs", "history", "color", "options", "market"]
TEXT = ["text_flags", "text_emb"]
IMAGE = ["image_emb", "image_zs"]
FEATURE_SETS: dict[str, list[str]] = {
    "core": ["core"],
    "tabular": TAB,
    "tabular+kw": TAB + ["text_flags"],
    "tabular+text": TAB + TEXT,
    "tabular+image": TAB + IMAGE,
    "full": TAB + TEXT + IMAGE,
    "full-history": [g for g in TAB if g != "history"] + TEXT + IMAGE,
    "core+text+image": ["core"] + TEXT + IMAGE,
    "text_only": TEXT,
    "image_only": IMAGE,
}
SET_LABELS = {"core": "GBM: make, model, year, mileage", "tabular": "GBM: all tabular",
              "tabular+kw": "+ description keywords", "tabular+text": "+ description embedding",
              "tabular+image": "+ photo features", "full": "Full multimodal",
              "full-history": "Full minus title/accident fields", "core+text+image": "Core + text + photo",
              "text_only": "Description only", "image_only": "Photo only"}


def _slug(s: str) -> str:
    return "opt_" + re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40]


class FeatureBuilder:
    """Learns category vocabularies and the top options on TRAIN rows only."""

    def __init__(self, max_categories: int = 2000, min_count: int = 15, top_options: int = 40,
                 text_dims: int = 0, image_dims: int = 0):
        self.max_categories, self.min_count, self.top_options = max_categories, min_count, top_options
        self.text_dims, self.image_dims = text_dims, image_dims
        self.vocab: dict[str, dict[str, int]] = {}
        self.options: list[str] = []

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        for c in CAT_COLS:
            vc = df[c].astype("string").value_counts()
            vc = vc[vc >= self.min_count].head(self.max_categories)
            self.vocab[c] = {k: i for i, k in enumerate(vc.index.tolist())}
        opts = df["major_options"].fillna("").astype(str).str.split("|").explode()
        opts = opts[opts.str.len() > 0].value_counts()
        self.options = opts.head(self.top_options).index.tolist()
        return self

    def groups(self) -> dict[str, list[str]]:
        g = {k: list(v) for k, v in BASE_GROUPS.items()}
        g["options"] += [_slug(o) for o in self.options]
        g["text_emb"] = [f"txt_pc_{i}" for i in range(self.text_dims)]
        g["image_emb"] = [f"img_pc_{i}" for i in range(self.image_dims)]
        return g

    def columns(self, feature_set: str | list[str]) -> list[str]:
        names = FEATURE_SETS[feature_set] if isinstance(feature_set, str) else feature_set
        g = self.groups()
        cols = []
        for n in names:
            cols += g[n]
        return list(dict.fromkeys(cols))

    def cat_columns(self, cols: list[str]) -> list[str]:
        return [c for c in cols if c in CAT_COLS]

    def transform(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        out = {}
        opt_lookup = {_slug(o): o for o in self.options}
        opt_sets = None
        for c in cols:
            if c in CAT_COLS:
                out[c] = df[c].astype("string").map(self.vocab[c]).astype("float32")  # unknown -> NaN
            elif c in opt_lookup:
                if opt_sets is None:
                    opt_sets = df["major_options"].fillna("").astype(str).map(lambda s: set(s.split("|")))
                o = opt_lookup[c]
                out[c] = opt_sets.map(lambda s, o=o: 1.0 if o in s else 0.0).astype("float32")
            elif c in df:
                out[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
            else:
                out[c] = pd.Series(np.nan, index=df.index, dtype="float32")
        return pd.DataFrame(out, index=df.index)


class EmbeddingReducer:
    """PCA fit on training rows that actually have the modality; others -> NaN."""

    def __init__(self, n_components: int, prefix: str, seed: int = 42):
        self.n, self.prefix, self.seed = n_components, prefix, seed
        self.pca = None

    def fit(self, E: np.ndarray) -> "EmbeddingReducer":
        from sklearn.decomposition import PCA
        n = int(min(self.n, E.shape[1], max(2, E.shape[0] - 1)))
        self.n = n
        self.pca = PCA(n_components=n, random_state=self.seed).fit(E)
        return self

    def transform(self, E: np.ndarray, present: np.ndarray | None = None) -> pd.DataFrame:
        Z = self.pca.transform(E).astype("float32")
        if present is not None:
            Z[~present] = np.nan
        return pd.DataFrame(Z, columns=[f"{self.prefix}_{i}" for i in range(self.n)])

    @property
    def explained(self) -> float:
        return float(self.pca.explained_variance_ratio_.sum()) if self.pca is not None else float("nan")
