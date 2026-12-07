"""Listing-description cleaning, price-leakage removal, and interpretable keyword flags.

Dealer descriptions often contain the asking price ("Only $18,995!"). If an
embedding sees that, the model can read the answer instead of learning it, so
we remove dollar amounts and price-like numbers *before* any text model sees the
description. ``leakage_stats`` measures how common this is, for the report.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

MARKER = re.compile(r"\[!@@.*?@@!\]")
URL = re.compile(r"https?://\S+|www\.\S+", re.I)
EMAIL = re.compile(r"\S+@\S+\.\S+")
PHONE = re.compile(r"\(?\b\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}\b")
# Known limitation (kept so the code reproduces results/results.json): the trailing \b misses amounts glued to
# the next word ("$11450Call"). Dropping that \b after the digits fixes it; re-run from `prepare` if you do.
MONEY = re.compile(r"\$\s*\d[\d,]*(?:\.\d+)?\s*[kK]?\b|\b\d[\d,]*(?:\.\d+)?\s*(?:dollars|usd)\b", re.I)
THOUSANDS = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b")      # 18,995  or 45,000
K_NUM = re.compile(r"\b\d{1,3}(?:\.\d)?\s?[kK]\b")                # 45k miles / 18.9k
BIG_NUM = re.compile(r"\b\d{5,7}\b")                               # 18995 / 104000
FOUR_DIGIT = re.compile(r"\b\d{4}\b")
WS = re.compile(r"\s+")


def _keep_years(m: re.Match) -> str:
    n = int(m.group(0))
    return m.group(0) if 1950 <= n <= 2030 else " <num> "


def clean_description(text, max_chars: int = 2000) -> str:
    """Strip markup, contact info and every price-like number; keep years."""
    if not isinstance(text, str) or not text.strip():
        return ""
    s = MARKER.sub(" ", text)
    s = URL.sub(" ", s)
    s = EMAIL.sub(" ", s)
    s = PHONE.sub(" ", s)
    s = MONEY.sub(" <price> ", s)
    s = THOUSANDS.sub(" <num> ", s)
    s = K_NUM.sub(" <num> ", s)
    s = BIG_NUM.sub(" <num> ", s)
    s = FOUR_DIGIT.sub(_keep_years, s)
    s = WS.sub(" ", s).strip()
    return s[:max_chars]


# Interpretable flags. Patterns run on lower-cased *cleaned* text.
KEYWORDS: dict[str, str] = {
    "kw_lift_kit":          r"\blift kit|\blifted\b|leveling kit|level kit|\bleveled\b|suspension lift",
    "kw_aftermarket_wheels": r"aftermarket (?:wheels|rims)|custom (?:wheels|rims)|upgraded (?:wheels|rims)|\bfuel wheels\b",
    "kw_performance_mod":   r"cold air intake|supercharg|turbo kit|\btuned\b|aftermarket exhaust|performance exhaust|cat[- ]back|\bheaders\b|\bdyno\b",
    "kw_offroad":           r"off[- ]road|all[- ]terrain tires|mud tires|\bwinch\b|bull bar|light bar",
    "kw_cosmetic_damage":   r"\bdents?\b|\bdinged?\b|\bdings\b|\bscratch(?:es|ed)?\b|\bhail\b|body damage|needs paint|scuffs?\b|cracked windshield",
    "kw_rust":              r"\brust(?:y)?\b|corrosion",
    "kw_mechanical_issue":  r"mechanic'?s? special|needs work|\bas[- ]is\b|check engine|engine (?:noise|knock|issue|problem)|transmission (?:slip|issue|problem)|won'?t start|does not run|not running|needs (?:a )?(?:new )?(?:engine|transmission)",
    "kw_branded_title":     r"(?:rebuilt|salvage|reconstructed|branded|flood)[- ](?:title|vehicle)|salvage|flood damage|lemon law",
    "kw_one_owner":         r"one[- ]owner|\b1[- ]owner|single owner",
    "kw_clean_history":     r"clean (?:carfax|autocheck|history|title)|no accidents|accident[- ]free",
    "kw_well_kept":         r"garage kept|non[- ]smoker|well maintained|meticulously|immaculate|excellent condition|like new|mint condition",
    "kw_warranty":          r"warranty",
    "kw_certified":         r"certified pre[- ]owned|\bcpo\b",
    "kw_new_tires":         r"new tires|brand new tires",
    "kw_loaded":            r"fully loaded|\bloaded\b",
}
KW_COLS = list(KEYWORDS)
KW_LABELS = {
    "kw_lift_kit": "lift / leveling kit", "kw_aftermarket_wheels": "aftermarket wheels",
    "kw_performance_mod": "performance mods", "kw_offroad": "off-road equipment",
    "kw_cosmetic_damage": "cosmetic damage", "kw_rust": "rust", "kw_mechanical_issue": "mechanical issue",
    "kw_branded_title": "branded/salvage title", "kw_one_owner": "one owner",
    "kw_clean_history": "clean history", "kw_well_kept": "well kept", "kw_warranty": "warranty",
    "kw_certified": "certified pre-owned", "kw_new_tires": "new tires", "kw_loaded": "fully loaded",
}
_COMPILED = {k: re.compile(v, re.I) for k, v in KEYWORDS.items()}
TEXT_FLAG_COLS = KW_COLS + ["desc_log_words", "has_description"]


def add_text_features(df: pd.DataFrame, max_chars: int = 2000, col: str = "description") -> pd.DataFrame:
    """Adds description_clean, kw_* flags, desc_log_words, has_description."""
    raw = df[col] if col in df else pd.Series([""] * len(df), index=df.index)
    clean = raw.map(lambda t: clean_description(t, max_chars))
    df = df.copy()
    df["description_clean"] = clean
    low = clean.str.lower()
    for k, rx in _COMPILED.items():
        df[k] = low.map(lambda s, rx=rx: 1.0 if s and rx.search(s) else 0.0).astype("float32")
    n_words = clean.map(lambda s: len(s.split()) if s else 0)
    df["desc_log_words"] = np.log1p(n_words).astype("float32")
    df["has_description"] = (n_words > 0).astype("float32")
    return df


def flags_for_text(text: str, max_chars: int = 2000) -> dict:
    """Single-listing version used by the web app."""
    clean = clean_description(text, max_chars)
    low = clean.lower()
    out = {k: (1.0 if low and rx.search(low) else 0.0) for k, rx in _COMPILED.items()}
    n = len(clean.split()) if clean else 0
    out["desc_log_words"] = float(np.log1p(n))
    out["has_description"] = float(n > 0)
    out["description_clean"] = clean
    return out


def leakage_stats(raw: pd.Series) -> dict:
    """How often raw descriptions contain a dollar amount (would leak the label)."""
    s = raw.fillna("").astype(str)
    has_money = s.str.contains(MONEY)
    has_any = s.str.len() > 0
    return {"descriptions_nonempty": float(has_any.mean()),
            "share_with_dollar_amount": float(has_money[has_any].mean()) if has_any.any() else 0.0}
