"""Stream the 10 GB Kaggle CSV, parse messy columns, filter, sample, split.

Output: data/processed/listings.(parquet|pkl) in a clean schema plus
data/processed/prepare_stats.json (the data funnel used in the report).
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import LOG, P, save_df, save_json
from .text_clean import add_text_features, leakage_stats

RAW_USECOLS = [
    "listing_id", "vin", "price", "is_new", "make_name", "model_name", "trim_name", "year", "mileage",
    "body_type", "fuel_type", "transmission", "wheel_system", "engine_type", "engine_displacement",
    "horsepower", "torque", "city_fuel_economy", "highway_fuel_economy", "maximum_seating",
    "fuel_tank_volume", "length", "width", "height", "wheelbase", "listing_color", "exterior_color",
    "salvage", "theft_title", "has_accidents", "frame_damaged", "owner_count", "fleet", "isCab",
    "is_cpo", "is_oemcpo", "is_certified", "major_options", "description", "main_picture_url",
    "latitude", "longitude", "franchise_dealer", "seller_rating", "listed_date",
]
# NOT used as features on purpose: savings_amount (derived from price), daysonmarket
# (a consequence of the price), sp_id/sp_name (dealer identity).

CAT_CLEAN = ["make_name", "model_name", "trim_name", "body_type", "fuel_type", "transmission",
             "wheel_system", "engine_type", "listing_color"]

_NUM = r"([-+]?\d*\.?\d+)"
_OPT = re.compile(r"'([^']+)'|\"([^\"]+)\"")


def _to_num(s: pd.Series) -> pd.Series:
    """'35.1 in' -> 35.1 ; '--' -> NaN ; '5 seats' -> 5 ; '12,995' -> 12995."""
    s = s.astype("string").str.replace(",", "", regex=False)
    return pd.to_numeric(s.str.extract(_NUM, expand=False), errors="coerce").astype("float64")


def _to_bool(s: pd.Series) -> pd.Series:
    m = {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0, "1.0": 1.0, "0.0": 0.0}
    return s.astype("string").str.strip().str.lower().map(m).astype("float32")


def _parse_options(s: pd.Series) -> pd.Series:
    def f(x):
        if not isinstance(x, str) or not x.strip():
            return ""
        opts = [a or b for a, b in _OPT.findall(x)]
        return "|".join(o.strip() for o in opts if o.strip())
    return s.map(f)


def _norm_cat(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    s = s.mask(s.isin(["", "--", "nan", "None", "UNKNOWN", "Unknown"]))
    return s


def parse_raw(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Raw Kaggle strings -> clean typed columns (no filtering)."""
    d = pd.DataFrame(index=raw.index)
    d["listing_id"] = raw["listing_id"].astype("string")
    d["vin"] = raw.get("vin", pd.Series(pd.NA, index=raw.index)).astype("string")
    d["price"] = _to_num(raw["price"]).astype("float64")
    for c in CAT_CLEAN:
        d[c] = _norm_cat(raw[c]) if c in raw else pd.Series(pd.NA, index=raw.index, dtype="string")
    d["listing_color"] = d["listing_color"].str.upper()
    d["year"] = _to_num(raw["year"])
    d["mileage"] = _to_num(raw["mileage"])
    d["horsepower"] = _to_num(raw["horsepower"])
    d["engine_displacement"] = _to_num(raw["engine_displacement"])
    d["torque_lbft"] = _to_num(raw["torque"])
    d["city_fuel_economy"] = _to_num(raw["city_fuel_economy"])
    d["highway_fuel_economy"] = _to_num(raw["highway_fuel_economy"])
    d["maximum_seating"] = _to_num(raw["maximum_seating"])
    d["fuel_tank_gal"] = _to_num(raw["fuel_tank_volume"])
    for src, dst in [("length", "length_in"), ("width", "width_in"), ("height", "height_in"), ("wheelbase", "wheelbase_in")]:
        d[dst] = _to_num(raw[src])
    salvage, theft = _to_bool(raw["salvage"]), _to_bool(raw["theft_title"])
    ts = pd.Series("unknown", index=raw.index, dtype="object")
    ts[(salvage == 0) & (theft == 0)] = "clean"
    ts[theft == 1] = "theft_recovered"
    ts[salvage == 1] = "salvage"
    d["title_status"] = ts.astype("string")
    for c in ["has_accidents", "frame_damaged", "fleet", "isCab", "franchise_dealer"]:
        d[c] = _to_bool(raw[c])
    cpo = pd.concat([_to_bool(raw[c]) for c in ["is_cpo", "is_oemcpo", "is_certified"] if c in raw], axis=1)
    d["is_cpo"] = cpo.max(axis=1).fillna(0.0).astype("float32")
    d["owner_count"] = _to_num(raw["owner_count"])
    d["seller_rating"] = _to_num(raw["seller_rating"])
    d["latitude"] = _to_num(raw["latitude"])
    d["longitude"] = _to_num(raw["longitude"])
    d["major_options"] = _parse_options(raw["major_options"]).astype("string")
    d["n_options"] = d["major_options"].map(lambda s: 0 if not s else s.count("|") + 1).astype("float32")
    d["description"] = raw["description"].astype("string")
    d["main_picture_url"] = _norm_cat(raw["main_picture_url"])
    d["exterior_color_raw"] = raw.get("exterior_color", pd.Series(pd.NA, index=raw.index)).astype("string")
    d["listed_date"] = pd.to_datetime(raw["listed_date"], errors="coerce")
    d["is_new"] = _to_bool(raw["is_new"])
    for c in d.columns:  # nullable Int64/Float64 -> plain float64 (NaN), so numpy ops behave everywhere
        if str(d[c].dtype) in ("Int64", "Float64", "Int32", "Float32"):
            d[c] = d[c].astype("float64")
    return d


def add_derived(d: pd.DataFrame, reference_date: str = "2020-09-15") -> pd.DataFrame:
    """Vehicle age, log mileage, miles per year. Shared by training and the web app."""
    ref = pd.Timestamp(reference_date)
    listed = d["listed_date"] if "listed_date" in d else pd.Series(pd.NaT, index=d.index)
    listed = pd.to_datetime(listed, errors="coerce").fillna(ref)
    listed_frac = listed.dt.year + (listed.dt.day_of_year - 1) / 365.25
    # model years go on sale roughly 9 months before the calendar year starts
    d["age_years"] = (listed_frac - (d["year"] - 0.25)).clip(lower=0.25).astype("float32")
    d["log_mileage"] = np.log1p(d["mileage"].clip(lower=0)).astype("float32")
    d["miles_per_year"] = (d["mileage"] / d["age_years"]).astype("float32")
    return d


def _filter(d: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    c = cfg["data"]
    m = d["price"].between(c["min_price"], c["max_price"])
    m &= d["year"] >= c["min_year"]
    m &= d["mileage"].notna() & (d["mileage"] <= c["max_mileage"]) & (d["mileage"] >= 0)
    m &= d["make_name"].notna() & d["model_name"].notna()
    if c.get("used_only", True):
        m &= (d["is_new"] != 1.0)
    return d[m]


def find_csv(cfg: dict) -> Path:
    raw_dir = P(cfg, "raw_dir")
    csv = raw_dir / cfg["data"]["csv_name"]
    if csv.exists():
        return csv
    hits = list(raw_dir.rglob(cfg["data"]["csv_name"]))
    if hits:
        return hits[0]
    for z in raw_dir.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if n.endswith(cfg["data"]["csv_name"])]
            if names:
                LOG.info("Extracting %s from %s (one-time, ~10 GB) ...", names[0], z.name)
                zf.extract(names[0], raw_dir)
                return raw_dir / names[0]
    raise FileNotFoundError(
        f"Could not find {cfg['data']['csv_name']} in {raw_dir}. Run `python run_all.py --stage download` "
        "or download the dataset zip from https://www.kaggle.com/datasets/ananaymital/us-used-cars-dataset "
        f"and put it in {raw_dir}.")


def prepare(cfg: dict) -> pd.DataFrame:
    csv = find_csv(cfg)
    c = cfg["data"]
    keep_thr = int(c["keep_fraction"] * 1_000_000)
    funnel = {"rows_read": 0, "rows_hash_kept": 0, "rows_used_and_valid": 0}
    leak_parts = []
    parts = []
    reader = pd.read_csv(csv, usecols=lambda col: col in RAW_USECOLS, dtype=str, chunksize=c["chunksize"],
                         on_bad_lines="skip", engine="c", encoding_errors="replace")
    for i, raw in enumerate(reader):
        funnel["rows_read"] += len(raw)
        if keep_thr < 1_000_000:
            h = pd.util.hash_pandas_object(raw["listing_id"].fillna(""), index=False).to_numpy() % 1_000_000
            raw = raw[h < keep_thr]
        funnel["rows_hash_kept"] += len(raw)
        d = _filter(parse_raw(raw, cfg), cfg)
        funnel["rows_used_and_valid"] += len(d)
        if len(d):
            leak_parts.append(d["description"].sample(min(len(d), 2000), random_state=i))
            parts.append(d)
        LOG.info("  chunk %d: read %s rows total, kept %s valid used listings",
                 i, f"{funnel['rows_read']:,}", f"{funnel['rows_used_and_valid']:,}")
    df = pd.concat(parts, ignore_index=True)
    has_vin = df["vin"].notna()
    df = pd.concat([df[has_vin].drop_duplicates("vin"), df[~has_vin]], ignore_index=True)
    df = df.drop_duplicates("listing_id")
    funnel["after_dedupe"] = len(df)
    n = min(c["n_listings"], len(df))
    df = df.sample(n=n, random_state=c["seed"]).reset_index(drop=True)
    funnel["final_sample"] = n

    df = add_derived(df, c["reference_date"])
    df = add_text_features(df, cfg["text"]["max_chars"])

    rng = np.random.default_rng(c["seed"])
    s = cfg["splits"]
    u = rng.random(len(df))
    edges = np.cumsum([s["train"], s["val"], s["cal"]])
    df["split"] = np.select([u < edges[0], u < edges[1], u < edges[2]], ["train", "val", "cal"], "test")

    stats = {"funnel": funnel, "leakage": leakage_stats(pd.concat(leak_parts)) if leak_parts else {},
             "split_sizes": df["split"].value_counts().to_dict(),
             "price": df["price"].describe().to_dict(),
             "n_makes": int(df["make_name"].nunique()), "n_models": int(df["model_name"].nunique()),
             "n_trims": int(df["trim_name"].nunique()),
             "share_with_photo_url": float(df["main_picture_url"].notna().mean()),
             "share_with_description": float(df["has_description"].mean()),
             "share_salvage": float((df["title_status"] == "salvage").mean()),
             "share_accident": float(df["has_accidents"].eq(1).mean()),
             "share_frame_damaged": float(df["frame_damaged"].eq(1).mean()),
             "year_range": [int(df["year"].min()), int(df["year"].max())],
             "listed_date_range": [str(df["listed_date"].min()), str(df["listed_date"].max())]}
    out = save_df(df, P(cfg, "processed_dir", "listings"))
    save_json(stats, P(cfg, "processed_dir", "prepare_stats.json"))
    LOG.info("Saved %s listings -> %s", f"{len(df):,}", out)
    return df
