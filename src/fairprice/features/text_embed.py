"""Description embeddings.

* ``tfidf``: TF-IDF (1-2 grams) + truncated SVD to 256 dims, fit on training rows only.
* any ``sentence-transformers/...`` model: mean-pooled transformer sentence embedding
  (Reimers & Gurevych, 2019), L2-normalised.
Embeddings are cached as data/processed/text_emb__<slug>.npy (row-aligned with listings).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import LOG, P, torch_device


def slug(name: str) -> str:
    return name.split("/")[-1].replace(".", "-")


class TfidfEncoder:
    name = "tfidf"

    def __init__(self, n_components: int = 256, seed: int = 42):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(max_features=60000, ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                   strip_accents="unicode", lowercase=True)
        self.svd = TruncatedSVD(n_components=n_components, random_state=seed)

    def fit(self, texts):
        X = self.vec.fit_transform(texts)
        k = min(self.svd.n_components, X.shape[1] - 1, X.shape[0] - 1)
        self.svd.n_components = max(2, k)
        self.svd.fit(X)
        return self

    def encode(self, texts) -> np.ndarray:
        Z = self.svd.transform(self.vec.transform(texts)).astype("float32")
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)


class STEncoder:
    def __init__(self, name: str, device: str | None = None, batch_size: int = 256):
        from sentence_transformers import SentenceTransformer
        self.name = name
        self.device = device or torch_device()
        self.batch_size = batch_size
        self.model = SentenceTransformer(name, device=self.device)

    def fit(self, texts):
        return self

    def encode(self, texts) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 2000, convert_to_numpy=True).astype("float32")

    def __getstate__(self):  # don't pickle the torch model; reload by name
        return {"name": self.name, "device": None, "batch_size": self.batch_size}

    def __setstate__(self, st):
        self.__init__(st["name"], st["device"], st["batch_size"])


def make_encoder(name: str, cfg: dict):
    if name == "tfidf":
        return TfidfEncoder(seed=cfg["data"]["seed"])
    return STEncoder(name, batch_size=cfg["text"]["batch_size"])


def compute_text_embeddings(df: pd.DataFrame, cfg: dict) -> dict:
    """Embed description_clean with every encoder in config; returns {name: status}."""
    import joblib
    texts = df["description_clean"].fillna("").astype(str).tolist()
    train_mask = (df["split"] == "train").to_numpy()
    names = list(dict.fromkeys([cfg["text"]["encoder"]] + list(cfg["text"]["compare_encoders"])))
    status = {}
    for name in names:
        out = P(cfg, "processed_dir", f"text_emb__{slug(name)}.npy")
        if out.exists():
            status[name] = "cached"
            continue
        try:
            enc = make_encoder(name, cfg)
            LOG.info("Text encoder %s: fitting/encoding %d descriptions ...", name, len(texts))
            enc.fit([t for t, m in zip(texts, train_mask) if m])
            Z = enc.encode(texts)
            np.save(out, Z)
            if name == "tfidf":
                joblib.dump(enc, P(cfg, "artifacts_dir", "tfidf_encoder.joblib"))
            status[name] = f"ok dim={Z.shape[1]}"
        except Exception as e:  # noqa: BLE001
            LOG.warning("Text encoder %s unavailable (%s: %s) - skipped.", name, type(e).__name__, e)
            status[name] = f"failed: {type(e).__name__}"
    return status


def load_text_embedding(cfg: dict, name: str) -> np.ndarray | None:
    p = P(cfg, "processed_dir", f"text_emb__{slug(name)}.npy")
    return np.load(p) if p.exists() else None
