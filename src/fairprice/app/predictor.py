"""Turns one listing (form fields + photos + description) into a fair-price range.

The exact same feature code as training is reused: add_derived() for age/usage,
flags_for_text() for leakage-safe description keywords, the trained PCA reducers
for text/photo embeddings, and the FeatureBuilder fitted on the training split.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..config import LOG, P
from ..data.prepare import add_derived
from ..data.text_clean import KW_LABELS, flags_for_text
from ..features.image_embed import MAX_AGG, ZS_COLS, ZS_LABELS
from ..models.conformal import verdict
from ..models.explain import row_reasons

STATE_CENTROIDS = {  # approximate geographic centres (lat, lon)
    "AL": (32.8, -86.8), "AK": (64.7, -152.0), "AZ": (34.3, -111.7), "AR": (34.9, -92.4), "CA": (37.2, -119.5),
    "CO": (39.0, -105.5), "CT": (41.6, -72.7), "DE": (39.0, -75.5), "DC": (38.9, -77.0), "FL": (28.6, -82.4),
    "GA": (32.7, -83.4), "HI": (20.8, -156.3), "ID": (44.4, -114.6), "IL": (40.0, -89.2), "IN": (39.9, -86.3),
    "IA": (42.1, -93.5), "KS": (38.5, -98.4), "KY": (37.5, -85.3), "LA": (31.1, -92.0), "ME": (45.4, -69.2),
    "MD": (39.0, -76.8), "MA": (42.3, -71.8), "MI": (44.3, -85.4), "MN": (46.3, -94.3), "MS": (32.7, -89.7),
    "MO": (38.4, -92.5), "MT": (47.0, -109.6), "NE": (41.5, -99.8), "NV": (39.3, -116.6), "NH": (43.7, -71.6),
    "NJ": (40.2, -74.7), "NM": (34.4, -106.1), "NY": (42.9, -75.5), "NC": (35.6, -79.4), "ND": (47.5, -100.5),
    "OH": (40.3, -82.8), "OK": (35.6, -97.5), "OR": (43.9, -120.6), "PA": (40.9, -77.8), "RI": (41.7, -71.5),
    "SC": (33.9, -80.9), "SD": (44.4, -100.2), "TN": (35.9, -86.4), "TX": (31.5, -99.3), "UT": (39.3, -111.7),
    "VT": (44.1, -72.7), "VA": (37.5, -78.9), "WA": (47.4, -120.5), "WV": (38.6, -80.6), "WI": (44.6, -89.9),
    "WY": (43.0, -107.6),
}

NUMERIC_FIELDS = ["year", "mileage", "horsepower", "engine_displacement", "torque_lbft", "city_fuel_economy",
                  "highway_fuel_economy", "maximum_seating", "fuel_tank_gal", "owner_count", "seller_rating",
                  "length_in", "width_in", "height_in", "wheelbase_in"]
FLAG_FIELDS = ["has_accidents", "frame_damaged", "fleet", "isCab", "is_cpo", "franchise_dealer"]
CAT_FIELDS = ["make_name", "model_name", "trim_name", "body_type", "fuel_type", "transmission", "wheel_system",
              "engine_type", "listing_color", "title_status"]


def _num(v):
    try:
        if v is None or (isinstance(v, str) and not v.strip()):
            return np.nan
        return float(str(v).replace(",", "").replace("$", ""))
    except ValueError:
        return np.nan


def _flag(v):
    if v in (True, "true", "yes", "1", 1):
        return 1.0
    if v in (False, "false", "no", "0", 0):
        return 0.0
    return np.nan


class Predictor:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.path = P(cfg, "artifacts_dir", "model_bundle.joblib")
        self.ready = self.path.exists()
        self._text = None
        self._image = None
        self._image_failed = False
        self.b = joblib.load(self.path) if self.ready else None
        if self.ready:
            LOG.info("Loaded model bundle %s (app method: %s)", self.path, self.b["app_method"])
        self.market_factor = float(cfg["app"].get("market_factor", 1.0))
        self.examples = self._load_examples()

    # ----------------------------------------------------------- meta / examples
    def meta(self) -> dict:
        if not self.ready:
            return {"ready": False, "market_factor": self.market_factor}
        b = self.b
        return {"ready": True, "dropdown": b["dropdown"], "categories": b["categories"], "options": b["options"],
                "card": b["card"], "year_range": b["year_range"], "reference_date": b["reference_date"],
                "market_factor": self.market_factor, "market_factor_source": self.cfg["app"].get("market_factor_source", ""),
                "states": sorted(STATE_CENTROIDS), "verdict_alpha": b["verdict_alpha"],
                "n_examples": len(self.examples), "photo_model": b.get("image_encoder"),
                "photo_in_model": b.get("img_reducer") is not None,
                "text_model": b.get("text_encoder")}

    def _load_examples(self) -> list[dict]:
        try:
            from ..config import load_df, load_json
            res = load_json(P(self.cfg, "results_dir", "results.json"))
            ids = [c["listing_id"] for c in res.get("cases", [])]
            df = load_df(P(self.cfg, "processed_dir", "listings"))
            df["listing_id"] = df["listing_id"].astype(str)
            sub = df[df["listing_id"].isin(ids)]
            out = []
            for _, r in sub.iterrows():
                ex = {k: (None if pd.isna(r.get(k)) else (r.get(k).item() if hasattr(r.get(k), "item") else r.get(k)))
                      for k in CAT_FIELDS + NUMERIC_FIELDS + FLAG_FIELDS + ["latitude", "longitude"]}
                opts, desc = r.get("major_options"), r.get("description")
                ex["options"] = [] if pd.isna(opts) else [o for o in str(opts).split("|") if o]
                ex["description"] = "" if pd.isna(desc) else str(desc)
                ex["asking_price"] = float(r["price"])
                ex["listing_id"] = r["listing_id"]
                ex["has_photo"] = (P(self.cfg, "image_dir", f"{r['listing_id']}.jpg")).exists()
                out.append(ex)
            return out
        except Exception as e:  # noqa: BLE001
            LOG.info("No example listings available (%s)", e)
            return []

    # ------------------------------------------------------------- encoders
    def _text_pcs(self, clean: str) -> np.ndarray:
        n = self.b["txt_reducer"].n
        if not clean:
            return np.full(n, np.nan)
        try:
            if self._text is None:
                name = self.b["text_encoder"]
                if name == "tfidf":
                    self._text = joblib.load(P(self.cfg, "artifacts_dir", "tfidf_encoder.joblib"))
                else:
                    from ..features.text_embed import STEncoder
                    self._text = STEncoder(name, batch_size=8)
            E = self._text.encode([clean])
            return self.b["txt_reducer"].transform(E).to_numpy()[0]
        except Exception as e:  # noqa: BLE001
            LOG.warning("Text encoder unavailable in app (%s); description embedding skipped.", e)
            return np.full(n, np.nan)

    def _photo_feats(self, images: list) -> tuple[np.ndarray | None, dict, list[dict], str | None]:
        red, name = self.b.get("img_reducer"), self.b.get("image_encoder")
        if not images:
            return None, {}, [], None
        if self._image is None and not self._image_failed:
            try:
                from ..features.image_embed import ImageEncoder
                self._image = ImageEncoder(name or "openai/clip-vit-base-patch32")
            except Exception as e:  # noqa: BLE001
                LOG.warning("Image encoder unavailable in app (%s)", e)
                self._image_failed = True
        if self._image is None:
            return None, {}, [], "Photo model not available on this machine (install torch + transformers)."
        E = self._image.embed_pil(images)
        zs = self._image.zero_shot(E)
        per = zs.round(3).to_dict("records")
        ext = np.ones(len(E), bool)
        if zs.notna().all().all():
            ext = (zs["img_zs_interior"] < 0.5).to_numpy() & (zs["img_zs_not_a_car"] < 0.5).to_numpy()
            if not ext.any():
                ext[:] = True
        agg = {c: float(zs.loc[ext, c].max() if c in MAX_AGG else zs.loc[ext, c].mean()) for c in ZS_COLS}
        pcs = None
        if red is not None and self._image.name == name:
            m = E[ext].mean(0, keepdims=True)
            m = m / (np.linalg.norm(m) + 1e-8)
            pcs = red.transform(m).to_numpy()[0]
        note = None if pcs is not None else "Photo embedding not used by the price model (trained without photos)."
        return pcs, agg, per, note

    # --------------------------------------------------------------- predict
    def _row(self, L: dict, year_shift: float = 0.0) -> pd.DataFrame:
        r = {c: (str(L.get(c)).strip() if L.get(c) not in (None, "") else None) for c in CAT_FIELDS}
        if r["listing_color"]:
            r["listing_color"] = r["listing_color"].upper()
        r["title_status"] = r["title_status"] or "clean"
        for c in NUMERIC_FIELDS:
            r[c] = _num(L.get(c))
        for c in FLAG_FIELDS:
            r[c] = _flag(L.get(c))
        r["year"] = r["year"] - year_shift
        st = (L.get("state") or "").upper()
        lat, lon = _num(L.get("latitude")), _num(L.get("longitude"))
        if np.isnan(lat) or np.isnan(lon):
            lat, lon = STATE_CENTROIDS.get(st, self.b.get("default_latlon", (np.nan, np.nan)))
        r["latitude"], r["longitude"] = lat, lon
        opts = L.get("options") or []
        if isinstance(opts, str):
            opts = [o.strip() for o in opts.split(",") if o.strip()]
        r["major_options"] = "|".join(opts)
        r["n_options"] = float(len(opts))
        r["listed_date"] = pd.Timestamp(self.b["reference_date"])
        df = pd.DataFrame([r])
        for c in CAT_FIELDS + ["major_options"]:
            df[c] = df[c].astype("string")
        return add_derived(df, self.b["reference_date"])

    def _intervals(self, X: pd.DataFrame, alpha: float):
        b = self.b
        f = b["point"].predict(X)
        meth = b["app_method"]
        cal = b["conformal"]
        if meth == "absolute":
            lo, hi = cal["absolute"].interval(f, alpha)
        elif meth == "normalized":
            s = np.maximum(b["sigma_model"].predict(X), 0.02)
            lo, hi = cal["normalized"].interval(f, alpha, sigma=s)
        else:
            a = alpha if alpha in b["quantile"] else min(b["quantile"], key=lambda k: abs(k - alpha))
            lo_m, hi_m = b["quantile"][a]
            ql, qh = lo_m.predict(X), hi_m.predict(X)
            lo, hi = cal[meth][a].interval(f=f, alpha=a, lo=np.minimum(ql, qh), hi=np.maximum(ql, qh))
        return float(f[0]), float(lo[0]), float(hi[0])

    def predict(self, L: dict, images: list | None = None) -> dict:
        if not self.ready:
            raise RuntimeError("No trained model found. Run `python run_all.py` (or `--smoke` for a demo model).")
        b, fb = self.b, self.b["fb"]
        warnings = []
        if not L.get("make_name") or not L.get("model_name"):
            raise ValueError("Make and model are required.")
        if np.isnan(_num(L.get("year"))) or np.isnan(_num(L.get("mileage"))):
            raise ValueError("Year and mileage are required.")
        for c in ("make_name", "model_name", "trim_name"):
            v = L.get(c)
            if v and v not in fb.vocab.get(c, {}):
                warnings.append(f"“{v}” was rare or unseen in training, so the {c.split('_')[0]} has no learned effect.")
        no_loc = (L.get("state") or "").upper() not in STATE_CENTROIDS and (
            np.isnan(_num(L.get("latitude"))) or np.isnan(_num(L.get("longitude"))))
        if no_loc and "default_latlon" in b:
            warnings.append("No state given, so a typical U.S. location was assumed. Choose the state for a better estimate.")
        y0, y1 = b["year_range"]
        year = _num(L.get("year"))
        flags = flags_for_text(L.get("description") or "", b["text_max_chars"])
        txt = self._text_pcs(flags.pop("description_clean"))
        pcs, zs, per_photo, photo_note = self._photo_feats(images or [])
        if photo_note:
            warnings.append(photo_note)

        ref = pd.Timestamp(b["reference_date"])
        now = dt.date.today()
        shift = (now.year + (now.timetuple().tm_yday - 1) / 365.25) - (ref.year + (ref.dayofyear - 1) / 365.25)
        out = {}
        for mode, ys in (("market_2020", 0.0), ("today", shift)):
            row = self._row(L, ys)
            for k, v in flags.items():
                row[k] = v
            for i, v in enumerate(txt):
                row[f"txt_pc_{i}"] = v
            if pcs is not None:
                for i, v in enumerate(pcs):
                    row[f"img_pc_{i}"] = v
            for c in ZS_COLS:
                row[c] = zs.get(c, np.nan)
            row["has_photo"] = 1.0 if pcs is not None else 0.0
            X = fb.transform(row, fb.columns("full"))
            f, lo80, hi80 = self._intervals(X, b["verdict_alpha"])
            _, lo90, hi90 = self._intervals(X, 0.1)
            k = self.market_factor if mode == "today" else 1.0
            out[mode] = {"price": np.exp(f) * k, "lo80": np.exp(lo80) * k, "hi80": np.exp(hi80) * k,
                         "lo90": np.exp(lo90) * k, "hi90": np.exp(hi90) * k,
                         "effective_year": float(row["year"].iloc[0]), "age_years": float(row["age_years"].iloc[0])}
            if mode == "market_2020":
                reasons = row_reasons(b["point"], X, b["groups"], b["group_labels"])
                base = float(np.exp(b["baseline"].predict(row)[0]))
        if year > y1:
            warnings.append(f"Model year {int(year)} is newer than the training data ({y0}-{y1}); "
                            "use the today's-market view, which treats the car by its current age.")
        ask = _num(L.get("asking_price"))
        res = {"estimate": out, "baseline_median_mmy": base,
               "reasons": [r for r in reasons if abs(r["pct"]) >= 0.5][:7],
               "photo": {"scores": {ZS_LABELS[c]: v for c, v in zs.items()}, "per_photo": per_photo,
                         "used_in_price": pcs is not None},
               "text_flags": [KW_LABELS[k] for k, v in flags.items() if k in KW_LABELS and v == 1.0],
               "warnings": warnings, "method": b["app_method"], "card": b["card"],
               "market_factor": self.market_factor}
        if not np.isnan(ask):
            res["asking_price"] = ask
            for mode, e in out.items():
                e["verdict"] = str(verdict([ask], [e["lo80"]], [e["hi80"]])[0])
                e["ask_vs_fair_pct"] = (ask / e["price"] - 1) * 100
        return res

    def photo_path(self, listing_id: str) -> Path | None:
        p = P(self.cfg, "image_dir", f"{listing_id}.jpg")
        return p if p.exists() else None
