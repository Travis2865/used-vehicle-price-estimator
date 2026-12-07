"""All experiments in the report, plus the deployable model bundle for the web app.

Experiments
  A  Ladder on all listings: median-MMY, hedonic ridge, GBM core -> tabular -> +keywords -> +text -> full
  B  Text-encoder comparison (TF-IDF/SVD vs MiniLM vs MPNet)
  C  Modality ablation on the photo subset (same rows for every model)
  D  Conformal intervals on the deployed model: absolute, normalized, CQR, Mondrian-CQR
  E  Under/fair/over verdicts + simulated mispricing detection power
  F  Grouped permutation importance and grouped SHAP
  G  Learning curves
  H  Error analysis
  I  Case studies
  J  Zero-shot photo-score sanity checks against description/history labels
Outputs: results/*.csv, results/results.json, artifacts/model_bundle.joblib
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from ..config import LOG, P, df_exists, env_info, load_df, load_json, save_json, timer
from ..data.text_clean import KW_COLS
from ..features.image_embed import ZS_COLS
from ..features.tabular import (CAT_COLS, FEATURE_SETS, GROUP_LABELS, SET_LABELS, EmbeddingReducer,
                                FeatureBuilder)
from ..features.text_embed import load_text_embedding
from ..models.baseline import HedonicRidge, MedianMMY
from ..models.conformal import (CQR, AbsoluteConformal, MondrianCQR, NormalizedConformal, group_coverage,
                                interval_metrics, verdict)
from ..models.explain import grouped_permutation_importance, grouped_shap
from ..models.gbm import GBM, resolve_backend, winsorize_cat_for_backend
from ..models.metrics import paired_bootstrap, point_metrics

MIN_PHOTO_TRAIN = 800


class Ctx:
    """Holds data, masks and the full feature matrix so experiments stay short."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.res: dict = {"timing": {}}
        self.backend = resolve_backend(cfg["gbm"])


# ------------------------------------------------------------------ loading
def _load(ctx: Ctx) -> None:
    cfg = ctx.cfg
    df = load_df(P(cfg, "processed_dir", "listings"))
    df["listing_id"] = df["listing_id"].astype(str)
    ctx.y = np.log(df["price"].to_numpy())
    ctx.masks = {s: (df["split"] == s).to_numpy() for s in ("train", "val", "cal", "test")}

    # ---- photos
    img_stats = load_json(P(cfg, "processed_dir", "image_stats.json")) if P(cfg, "processed_dir", "image_stats.json").exists() else {}
    feat_path = P(cfg, "processed_dir", "image_features")
    emb_path = P(cfg, "processed_dir", "image_emb.npy")
    ctx.image_encoder = None
    ctx.img_reducer = None
    df["has_photo"] = 0.0
    for c in ZS_COLS:
        df[c] = np.nan
    img_dims = 0
    if df_exists(feat_path) and emb_path.exists():
        feats = load_df(feat_path)
        feats["listing_id"] = feats["listing_id"].astype(str)
        E = np.load(emb_path)
        pos = pd.Series(np.arange(len(df)), index=df["listing_id"])
        idx = pos.reindex(feats["listing_id"]).to_numpy()
        ok = ~np.isnan(idx)
        idx, feats, E = idx[ok].astype(int), feats[ok].reset_index(drop=True), E[ok]
        in_train = ctx.masks["train"][idx]
        if in_train.sum() >= 50:
            ctx.img_reducer = EmbeddingReducer(cfg["image"]["pca_dims"], "img_pc", cfg["data"]["seed"]).fit(E[in_train])
            Z = ctx.img_reducer.transform(E)
            img_dims = ctx.img_reducer.n
            for c in Z.columns:
                df[c] = np.nan
                df.loc[idx, c] = Z[c].to_numpy()
            for c in ZS_COLS:
                if c in feats:
                    df.loc[idx, c] = feats[c].to_numpy()
            df.loc[idx, "has_photo"] = 1.0
        ctx.image_encoder = (load_json(P(cfg, "results_dir", "feature_stats.json")).get("image", {}) or {}).get("encoder") \
            if P(cfg, "results_dir", "feature_stats.json").exists() else None
    ctx.res["photos"] = {**img_stats, "rows_with_photo_features": int(df["has_photo"].sum()),
                         "image_encoder": ctx.image_encoder,
                         "pca_explained": ctx.img_reducer.explained if ctx.img_reducer else None}

    # ---- text (main encoder)
    ctx.text_main = cfg["text"]["encoder"]
    E_txt = load_text_embedding(cfg, ctx.text_main)
    if E_txt is None:
        LOG.warning("Main text encoder %s has no embeddings; falling back to tfidf.", ctx.text_main)
        ctx.text_main = "tfidf"
        E_txt = load_text_embedding(cfg, "tfidf")
    ctx.has_desc = df["has_description"].to_numpy() > 0
    ctx.txt_reducer = EmbeddingReducer(cfg["text"]["pca_dims"], "txt_pc", cfg["data"]["seed"]).fit(
        E_txt[ctx.masks["train"] & ctx.has_desc])
    Zt = ctx.txt_reducer.transform(E_txt, ctx.has_desc)
    for c in Zt.columns:
        df[c] = Zt[c].to_numpy()
    ctx.res["text"] = {"main_encoder": ctx.text_main, "pca_explained": ctx.txt_reducer.explained}
    del E_txt

    # ---- feature builder on TRAIN only
    maxcat = winsorize_cat_for_backend(cfg["gbm"]["max_categories"], ctx.backend)
    ctx.fb = FeatureBuilder(maxcat, cfg["gbm"]["min_category_count"], cfg["experiments"]["top_options"],
                            text_dims=ctx.txt_reducer.n, image_dims=img_dims).fit(df[ctx.masks["train"]])
    ctx.all_cols = ctx.fb.columns(FEATURE_SETS["full"])
    with timer("build feature matrix", ctx.res["timing"]):
        ctx.X = ctx.fb.transform(df, ctx.all_cols).reset_index(drop=True)
    ctx.df = df.reset_index(drop=True)
    ctx.photo = ctx.df["has_photo"].to_numpy() > 0


def _fit(ctx: Ctx, cols, train_m, val_m, objective="l2", alpha=None, y=None, X=None) -> GBM:
    X = ctx.X if X is None else X
    y = ctx.y if y is None else y
    m = GBM(ctx.cfg["gbm"], objective, alpha, seed=ctx.cfg["data"]["seed"])
    return m.fit(X.loc[train_m, cols], y[train_m], X.loc[val_m, cols], y[val_m], ctx.fb.cat_columns(cols))


# ------------------------------------------------------------------ A: ladder
def exp_ladder(ctx: Ctx) -> None:
    cfg, M, y, df = ctx.cfg, ctx.masks, ctx.y, ctx.df
    te, ca = M["test"], M["cal"]
    rows, preds = [], {}
    base = MedianMMY().fit(df[M["train"]], y[M["train"]])
    preds["median_mmy"] = {"test": base.predict(df[te]), "cal": base.predict(df[ca])}
    ctx.baseline = base
    try:
        ridge = HedonicRidge().fit(df[M["train"]], y[M["train"]])
        preds["hedonic_ridge"] = {"test": ridge.predict(df[te]), "cal": ridge.predict(df[ca])}
    except Exception as e:  # noqa: BLE001
        LOG.warning("Ridge baseline failed: %s", e)
    ctx.models = {}
    for s in ["core", "tabular", "tabular+kw", "tabular+text", "full"]:
        with timer(f"ladder: {s}", ctx.res["timing"]):
            cols = ctx.fb.columns(s)
            m = _fit(ctx, cols, M["train"], M["val"])
            ctx.models[s] = m
            preds[s] = {"test": m.predict(ctx.X.loc[te]), "cal": m.predict(ctx.X.loc[ca])}
    labels = {"median_mmy": "Median price of make/model/year", "hedonic_ridge": "Hedonic ridge regression", **SET_LABELS}
    for name, p in preds.items():
        r = {"model": name, "label": labels.get(name, name), **point_metrics(y[te], p["test"])}
        conf = AbsoluteConformal().fit(y[ca], p["cal"])
        lo, hi = conf.interval(p["test"], 0.1)
        r.update({f"pi90_{k}": v for k, v in interval_metrics(y[te], lo, hi, 0.1).items()})
        if name in ctx.models:
            r["n_features"] = len(ctx.models[name].columns)
            r["rounds"] = ctx.models[name].best_iter
        rows.append(r)
    lad = pd.DataFrame(rows)
    lad.to_csv(P(cfg, "results_dir", "ladder.csv"), index=False)
    reps = cfg["experiments"]["bootstrap_reps"]
    comps = [("median_mmy", "core"), ("core", "tabular"), ("tabular", "tabular+kw"), ("tabular", "tabular+text"),
             ("tabular+kw", "tabular+text"), ("tabular+text", "full"), ("median_mmy", "full")]
    ctx.res["ladder"] = lad.to_dict("records")
    ctx.res["ladder_bootstrap"] = {f"{a}->{b}": paired_bootstrap(y[te], preds[a]["test"], preds[b]["test"], reps)
                                   for a, b in comps if a in preds and b in preds}
    ctx.ladder_preds = preds


# --------------------------------------------------------- B: text encoders
def exp_text_encoders(ctx: Ctx) -> None:
    cfg, M, y = ctx.cfg, ctx.masks, ctx.y
    rows = []
    cols = ctx.fb.columns("tabular+text")
    txt_cols = [c for c in cols if c.startswith("txt_pc_")]
    for name in dict.fromkeys(cfg["text"]["compare_encoders"]):
        if name == ctx.text_main and "tabular+text" in ctx.models:
            p = ctx.ladder_preds["tabular+text"]["test"]
            rows.append({"encoder": name, **point_metrics(y[M["test"]], p)})
            continue
        E = load_text_embedding(cfg, name)
        if E is None:
            rows.append({"encoder": name, "status": "unavailable"})
            continue
        with timer(f"text encoder: {name}", ctx.res["timing"]):
            red = EmbeddingReducer(cfg["text"]["pca_dims"], "txt_pc", cfg["data"]["seed"]).fit(E[M["train"] & ctx.has_desc])
            Z = red.transform(E, ctx.has_desc)
            X2 = ctx.X.copy()
            for i, c in enumerate(txt_cols):
                X2[c] = Z.iloc[:, i].to_numpy() if i < Z.shape[1] else np.nan
            m = _fit(ctx, cols, M["train"], M["val"], X=X2)
            rows.append({"encoder": name, **point_metrics(y[M["test"]], m.predict(X2.loc[M["test"]]))})
            del E, X2
    t = pd.DataFrame(rows)
    t.to_csv(P(cfg, "results_dir", "text_encoders.csv"), index=False)
    ctx.res["text_encoders"] = t.to_dict("records")


# --------------------------------------------------- C: photo-subset ablation
def exp_photo_ablation(ctx: Ctx) -> None:
    cfg, M, y = ctx.cfg, ctx.masks, ctx.y
    tr, va, te = M["train"] & ctx.photo, M["val"] & ctx.photo, M["test"] & ctx.photo
    ctx.res["photo_subset"] = {"n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum())}
    if tr.sum() < MIN_PHOTO_TRAIN or te.sum() < 100 or va.sum() < 50:
        ctx.res["photo_subset"]["status"] = "skipped: not enough listings with usable photos"
        LOG.warning("Photo ablation skipped (%d train rows with photos).", tr.sum())
        ctx.photo_models = {}
        return
    sets = ["tabular", "tabular+kw", "tabular+text", "tabular+image", "full", "full-history",
            "core+text+image", "text_only", "image_only", "core"]
    preds, rows, ctx.photo_models = {}, [], {}
    for s in sets:
        with timer(f"photo subset: {s}", ctx.res["timing"]):
            cols = ctx.fb.columns(s)
            m = _fit(ctx, cols, tr, va)
            ctx.photo_models[s] = m
            preds[s] = m.predict(ctx.X.loc[te])
            rows.append({"model": s, "label": SET_LABELS.get(s, s), **point_metrics(y[te], preds[s])})
    base = MedianMMY().fit(ctx.df[tr], y[tr]).predict(ctx.df[te])
    preds["median_mmy"] = base
    rows.append({"model": "median_mmy", "label": "Median price of make/model/year", **point_metrics(y[te], base)})
    t = pd.DataFrame(rows)
    t.to_csv(P(cfg, "results_dir", "photo_ablation.csv"), index=False)
    reps = cfg["experiments"]["bootstrap_reps"]
    comps = [("tabular", "tabular+image"), ("tabular", "tabular+text"), ("tabular+text", "full"),
             ("tabular+image", "full"), ("tabular", "full"), ("full", "full-history"), ("tabular", "tabular+kw")]
    ctx.res["photo_subset"]["status"] = "ok"
    ctx.res["photo_ablation"] = t.to_dict("records")
    ctx.res["photo_bootstrap"] = {f"{a}->{b}": paired_bootstrap(y[te], preds[a], preds[b], reps) for a, b in comps}


# -------------------------------------------------------------- D: conformal
def exp_conformal(ctx: Ctx) -> None:
    cfg, M, y, X = ctx.cfg, ctx.masks, ctx.y, ctx.X
    cols = ctx.fb.columns("full")
    point = ctx.models["full"]
    f = point.predict(X)
    # sigma model for normalized conformal: fit on half of VAL, early-stop on the other half
    rng = np.random.default_rng(cfg["data"]["seed"])
    va_idx = np.where(M["val"])[0]
    rng.shuffle(va_idx)
    h = len(va_idx) // 2
    a_m, b_m = np.zeros(len(y), bool), np.zeros(len(y), bool)
    a_m[va_idx[:h]], b_m[va_idx[h:]] = True, True
    abs_r = np.abs(y - f)
    with timer("sigma model", ctx.res["timing"]):
        sigma_model = _fit(ctx, cols, a_m, b_m, y=abs_r)
    sigma = np.maximum(sigma_model.predict(X), 0.02)
    quant = {}
    for a in cfg["conformal"]["cqr_alphas"]:
        with timer(f"quantile models alpha={a}", ctx.res["timing"]):
            lo_m = _fit(ctx, cols, M["train"], M["val"], "quantile", a / 2)
            hi_m = _fit(ctx, cols, M["train"], M["val"], "quantile", 1 - a / 2)
        lo, hi = lo_m.predict(X), hi_m.predict(X)
        quant[a] = {"lo_model": lo_m, "hi_model": hi_m, "lo": np.minimum(lo, hi), "hi": np.maximum(lo, hi)}

    ca, te = M["cal"], M["test"]
    cal = {"absolute": AbsoluteConformal().fit(y[ca], f[ca]),
           "normalized": NormalizedConformal().fit(y[ca], f[ca], sigma[ca]),
           "cqr": {}, "mondrian": {}}
    for a, q in quant.items():
        cal["cqr"][a] = CQR().fit(y[ca], q["lo"][ca], q["hi"][ca])
        cal["mondrian"][a] = MondrianCQR(cfg["conformal"]["mondrian_bins"]).fit(y[ca], q["lo"][ca], q["hi"][ca], f[ca])

    def interval(method, a, m):
        if method == "absolute":
            return cal["absolute"].interval(f[m], a)
        if method == "normalized":
            return cal["normalized"].interval(f[m], a, sigma=sigma[m])
        if a not in quant:
            return None
        return cal[method][a].interval(f=f[m], alpha=a, lo=quant[a]["lo"][m], hi=quant[a]["hi"][m])

    rows = []
    for a in cfg["conformal"]["alphas"]:
        for meth in ["absolute", "normalized", "cqr", "mondrian"]:
            iv = interval(meth, a, te)
            if iv is None:
                continue
            rows.append({"method": meth, "alpha": a, "nominal": 1 - a, **interval_metrics(y[te], iv[0], iv[1], a)})
        if a in quant:  # raw (un-conformalized) quantile regression, to show why conformalizing matters
            rows.append({"method": "quantile_raw", "alpha": a, "nominal": 1 - a,
                         **interval_metrics(y[te], quant[a]["lo"][te], quant[a]["hi"][te], a)})
    ct = pd.DataFrame(rows)
    ct.to_csv(P(cfg, "results_dir", "conformal.csv"), index=False)

    # calibration curve (absolute + normalized over many nominal levels)
    curve = []
    for a in np.round(np.arange(0.02, 0.52, 0.04), 2):
        for meth in ["absolute", "normalized"]:
            lo, hi = interval(meth, float(a), te)
            curve.append({"method": meth, "nominal": 1 - a, "empirical": float(((y[te] >= lo) & (y[te] <= hi)).mean())})
    for meth in ["cqr", "mondrian"]:
        for a in quant:
            lo, hi = interval(meth, a, te)
            curve.append({"method": meth, "nominal": 1 - a, "empirical": float(((y[te] >= lo) & (y[te] <= hi)).mean())})
    pd.DataFrame(curve).to_csv(P(cfg, "results_dir", "calibration_curve.csv"), index=False)

    # conditional coverage at 90 %
    a90 = 0.1 if 0.1 in quant else list(quant)[0]
    d = ctx.df.loc[te]
    edges = np.quantile(f[ca], [0.2, 0.4, 0.6, 0.8])
    groups = {"pred_price_quintile": np.searchsorted(edges, f[te]) + 1,
              "age_bucket": pd.cut(d["age_years"], [0, 3, 6, 10, 100], labels=["0-3y", "3-6y", "6-10y", "10y+"]).astype(str).to_numpy(),
              "accident": np.where(d["has_accidents"].to_numpy() == 1, "accident", "no/unknown"),
              "title": d["title_status"].astype(str).to_numpy(),
              "has_photo": np.where(ctx.photo[te], "photo", "no photo")}
    top_makes = d["make_name"].value_counts().head(8).index
    groups["make"] = np.where(d["make_name"].isin(top_makes), d["make_name"].astype(str), "other")
    cond = []
    for meth in ["absolute", "normalized", "cqr", "mondrian"]:
        lo, hi = interval(meth, a90, te)
        for gname, g in groups.items():
            for k, v in group_coverage(y[te], lo, hi, np.asarray(g)).items():
                cond.append({"method": meth, "grouping": gname, "group": k, **v})
    cc = pd.DataFrame(cond)
    cc.to_csv(P(cfg, "results_dir", "conditional_coverage.csv"), index=False)
    ctx.res["conformal"] = ct.to_dict("records")
    ctx.res["conditional_coverage_spread"] = {
        meth: float(cc[(cc.method == meth) & (cc.grouping == "pred_price_quintile")]["coverage"].agg(lambda s: s.max() - s.min()))
        for meth in cc["method"].unique()}

    # pick the app method: the one with valid 90% coverage and the smallest Winkler score
    c90 = ct[(ct.alpha == a90) & (ct.method != "quantile_raw")]
    valid = c90[c90.coverage >= (1 - a90) - 0.01]
    best = (valid if len(valid) else c90).sort_values("winkler").iloc[0]["method"]
    ctx.res["app_method"] = best
    ctx.conf = {"cal": cal, "quant": quant, "sigma_model": sigma_model, "f": f, "sigma": sigma, "interval": interval}

    # test predictions for figures
    lo80, hi80 = interval(best, cfg["conformal"]["verdict_alpha"], te)
    lo90, hi90 = interval(best, a90, te)
    tp = pd.DataFrame({"listing_id": d["listing_id"].to_numpy(), "price": np.exp(y[te]), "pred": np.exp(f[te]),
                       "lo80": np.exp(lo80), "hi80": np.exp(hi80), "lo90": np.exp(lo90), "hi90": np.exp(hi90),
                       "age": d["age_years"].to_numpy(), "make": d["make_name"].astype(str).to_numpy(),
                       "model": d["model_name"].astype(str).to_numpy(), "year": d["year"].to_numpy(),
                       "mileage": d["mileage"].to_numpy(), "has_photo": ctx.photo[te]})
    tp["verdict"] = verdict(tp["price"], tp["lo80"], tp["hi80"])
    tp.to_csv(P(cfg, "results_dir", "test_predictions.csv"), index=False)
    ctx.test_preds = tp


# ---------------------------------------------------- E: verdicts and power
def exp_verdicts(ctx: Ctx) -> None:
    cfg, M, y = ctx.cfg, ctx.masks, ctx.y
    te = M["test"]
    tp = ctx.test_preds
    meth, a = ctx.res["app_method"], cfg["conformal"]["verdict_alpha"]
    lo, hi = ctx.conf["interval"](meth, a, te)
    dist = tp["verdict"].value_counts(normalize=True).to_dict()
    power = []
    for fct in cfg["experiments"]["mispricing_factors"]:
        v = verdict(np.exp(y[te]) * fct, np.exp(lo), np.exp(hi))
        power.append({"factor": fct, "flag_under": float((v == "under").mean()),
                      "flag_over": float((v == "over").mean()), "fair": float((v == "fair").mean())})
    pw = pd.DataFrame(power)
    pw.to_csv(P(cfg, "results_dir", "mispricing_power.csv"), index=False)
    d = ctx.df.loc[te].reset_index(drop=True)
    d["verdict"] = tp["verdict"].to_numpy()
    prof_cols = [c for c in ["has_accidents", "frame_damaged", "kw_cosmetic_damage", "kw_mechanical_issue",
                             "kw_branded_title", "kw_one_owner", "kw_clean_history", "img_zs_damage",
                             "age_years", "mileage"] if c in d]
    prof = d.groupby("verdict")[prof_cols].mean().T
    prof.to_csv(P(cfg, "results_dir", "verdict_profile.csv"))
    ctx.res["verdicts"] = {"method": meth, "alpha": a, "distribution": dist, "power": pw.to_dict("records"),
                           "profile": prof.to_dict()}


# ------------------------------------------------------------ F: importance
def exp_importance(ctx: Ctx) -> None:
    cfg, M, y = ctx.cfg, ctx.masks, ctx.y
    n = cfg["experiments"]["importance_rows"]
    rng = np.random.default_rng(1)
    groups = ctx.fb.groups()
    out = {}
    te_idx = np.where(M["test"])[0]
    sel = rng.choice(te_idx, size=min(n, len(te_idx)), replace=False)
    m = ctx.models["full"]
    with timer("importance: deployed model", ctx.res["timing"]):
        imp = grouped_permutation_importance(m, ctx.X.loc[sel, m.columns], y[sel], groups)
    imp.to_csv(P(cfg, "results_dir", "importance_all.csv"), index=False)
    out["all_listings"] = imp.to_dict("records")
    sh = grouped_shap(m, ctx.X.loc[sel], groups)
    if sh is not None:
        sh.to_csv(P(cfg, "results_dir", "shap_groups_all.csv"), index=False)
        out["shap_all"] = sh.to_dict("records")
    if getattr(ctx, "photo_models", None):
        pm = ctx.photo_models["full"]
        idx = np.where(M["test"] & ctx.photo)[0]
        sel2 = rng.choice(idx, size=min(n, len(idx)), replace=False)
        with timer("importance: photo-subset model", ctx.res["timing"]):
            imp2 = grouped_permutation_importance(pm, ctx.X.loc[sel2, pm.columns], y[sel2], groups)
        imp2.to_csv(P(cfg, "results_dir", "importance_photo.csv"), index=False)
        out["photo_subset"] = imp2.to_dict("records")
        sh2 = grouped_shap(pm, ctx.X.loc[sel2], groups)
        if sh2 is not None:
            sh2.to_csv(P(cfg, "results_dir", "shap_groups_photo.csv"), index=False)
            out["shap_photo"] = sh2.to_dict("records")
        # top individual features (SHAP) for the photo model
        C = pm.contributions(ctx.X.loc[sel2])
        if C is not None:
            s = pd.Series(np.abs(C[:, :-1]).mean(0), index=pm.columns).sort_values(ascending=False).head(20)
            out["top_features_photo"] = s.to_dict()
    C = m.contributions(ctx.X.loc[sel])
    if C is not None:
        out["top_features_all"] = pd.Series(np.abs(C[:, :-1]).mean(0), index=m.columns).sort_values(ascending=False).head(20).to_dict()
    ctx.res["importance"] = out


# --------------------------------------------------------- G: learning curve
def exp_learning_curve(ctx: Ctx) -> None:
    cfg, M, y = ctx.cfg, ctx.masks, ctx.y
    tr_idx = np.where(M["train"])[0]
    rng = np.random.default_rng(7)
    rows = []
    sizes = sorted({s for s in cfg["experiments"]["learning_curve_sizes"] if s < len(tr_idx)} | {len(tr_idx)})
    for s in sizes:
        sub = np.zeros(len(y), bool)
        sub[rng.choice(tr_idx, size=s, replace=False)] = True
        for fs in ["core", "tabular", "tabular+text"]:
            if s == len(tr_idx):
                p = ctx.ladder_preds[fs]["test"]
            else:
                with timer(f"learning curve n={s} {fs}", ctx.res["timing"]):
                    p = _fit(ctx, ctx.fb.columns(fs), sub, M["val"]).predict(ctx.X.loc[M["test"]])
            rows.append({"n_train": s, "feature_set": fs, **point_metrics(y[M["test"]], p)})
    lc = pd.DataFrame(rows)
    lc.to_csv(P(cfg, "results_dir", "learning_curve.csv"), index=False)
    ctx.res["learning_curve"] = lc[["n_train", "feature_set", "mae", "median_ape"]].to_dict("records")


# --------------------------------------------------------- H: error analysis
def exp_errors(ctx: Ctx) -> None:
    tp = ctx.test_preds.copy()
    tp["ae"] = (tp["price"] - tp["pred"]).abs()
    tp["ape"] = tp["ae"] / tp["price"] * 100
    out = {}
    tp["age_bucket"] = pd.cut(tp["age"], [0, 3, 6, 10, 100], labels=["0-3y", "3-6y", "6-10y", "10y+"]).astype(str)
    tp["price_decile"] = pd.qcut(tp["price"], 10, labels=False, duplicates="drop") + 1
    top = tp["make"].value_counts().head(10).index
    for g in ["age_bucket", "price_decile"]:
        out[g] = tp.groupby(g).agg(n=("ae", "size"), mae=("ae", "mean"), median_ape=("ape", "median")).reset_index().to_dict("records")
    out["make"] = (tp[tp["make"].isin(top)].groupby("make").agg(n=("ae", "size"), mae=("ae", "mean"),
                   median_ape=("ape", "median")).reset_index().sort_values("median_ape").to_dict("records"))
    d = ctx.df.loc[ctx.masks["test"]].reset_index(drop=True)
    for col in ["title_status", "has_accidents"]:
        tp[col] = d[col].astype(str).to_numpy()
        out[col] = tp.groupby(col).agg(n=("ae", "size"), mae=("ae", "mean"), median_ape=("ape", "median")).reset_index().to_dict("records")
    pd.DataFrame(out["price_decile"]).to_csv(P(ctx.cfg, "results_dir", "error_by_price_decile.csv"), index=False)
    pd.DataFrame(out["age_bucket"]).to_csv(P(ctx.cfg, "results_dir", "error_by_age.csv"), index=False)
    ctx.res["errors"] = out


# ------------------------------------------------------------ I: case studies
def exp_cases(ctx: Ctx) -> None:
    tp = ctx.test_preds.reset_index(drop=True)
    d = ctx.df.loc[ctx.masks["test"]].reset_index(drop=True)
    tp["ratio"] = tp["price"] / tp["pred"]
    picks = {}
    picks["typical"] = int((tp["ratio"] - 1).abs().idxmin())
    picks["most_under"] = int(tp["ratio"].idxmin())
    picks["most_over"] = int(tp["ratio"].idxmax())
    if (d["title_status"] == "salvage").any():
        picks["salvage"] = int(d.index[d["title_status"] == "salvage"][0])
    if d["kw_cosmetic_damage"].eq(1).any():
        picks["damage_text"] = int(d.index[d["kw_cosmetic_damage"] == 1][0])
    if d["img_zs_damage"].notna().any():
        picks["damage_photo"] = int(d["img_zs_damage"].idxmax())
    cases = []
    for k, i in picks.items():
        r, row = tp.loc[i], d.loc[i]
        cases.append({"case": k, "listing_id": str(row["listing_id"]), "vehicle": f"{int(row['year'])} {row['make_name']} {row['model_name']}",
                      "mileage": float(row["mileage"]), "price": float(r["price"]), "pred": float(r["pred"]),
                      "lo80": float(r["lo80"]), "hi80": float(r["hi80"]), "verdict": r["verdict"],
                      "title": str(row["title_status"]), "accident": float(row["has_accidents"]) if pd.notna(row["has_accidents"]) else None,
                      "img_damage": float(row["img_zs_damage"]) if pd.notna(row.get("img_zs_damage")) else None,
                      "keywords": [c for c in KW_COLS if row.get(c, 0) == 1]})
    ctx.res["cases"] = cases


# -------------------------------------------------- J: zero-shot sanity checks
def exp_zeroshot_checks(ctx: Ctx) -> None:
    from sklearn.metrics import roc_auc_score
    d = ctx.df[ctx.photo]
    out = {}
    pairs = [("img_zs_damage", "kw_cosmetic_damage"), ("img_zs_damage", "has_accidents"), ("img_zs_damage", "frame_damaged"),
             ("img_zs_lifted", "kw_lift_kit"), ("img_zs_custom_wheels", "kw_aftermarket_wheels"), ("img_zs_rust", "kw_rust")]
    for s, lab in pairs:
        if s not in d or lab not in d or d[s].isna().all():
            continue
        sub = d[[s, lab]].dropna()
        yb = (sub[lab] == 1).astype(int)
        if yb.nunique() < 2 or yb.sum() < 5:
            continue
        out[f"{s}~{lab}"] = {"auc": float(roc_auc_score(yb, sub[s])), "n_pos": int(yb.sum()), "n": int(len(sub))}
    if ZS_COLS[0] in d and d[ZS_COLS[0]].notna().any():
        out["score_means"] = d[ZS_COLS].mean().to_dict()
    ctx.res["zeroshot_checks"] = out


# ------------------------------------------------------------ model bundle
def save_bundle(ctx: Ctx) -> None:
    cfg, df = ctx.cfg, ctx.df
    tr = df[ctx.masks["train"]]
    dropdown = {}
    vc = tr.groupby(["make_name", "model_name"], observed=True).size()
    for (mk, md), n in vc.items():
        if n >= 10:
            dropdown.setdefault(str(mk), {})[str(md)] = []
    trims = tr.groupby(["make_name", "model_name", "trim_name"], observed=True).size()
    for (mk, md, tm), n in trims.items():
        if n >= 5 and str(mk) in dropdown and str(md) in dropdown[str(mk)]:
            dropdown[str(mk)][str(md)].append(str(tm))
    cats = {c: list(ctx.fb.vocab[c].keys())[:200] for c in CAT_COLS if c not in ("make_name", "model_name", "trim_name")}
    lad = {r["model"]: r for r in ctx.res["ladder"]}
    c = {(r["method"], r["alpha"]): r for r in ctx.res["conformal"]}
    meth = ctx.res["app_method"]
    card = {"mae_full": lad["full"]["mae"], "median_ape_full": lad["full"]["median_ape"],
            "mae_median_mmy": lad["median_mmy"]["mae"],
            "coverage80": c.get((meth, 0.2), {}).get("coverage"), "coverage90": c.get((meth, 0.1), {}).get("coverage"),
            "n_train": int(ctx.masks["train"].sum()), "synthetic": cfg["synthetic"], "backend": ctx.backend,
            "text_encoder": ctx.text_main, "image_encoder": ctx.image_encoder,
            "data_window": ctx.res.get("data", {}).get("listed_date_range")}
    q = {a: (v["lo_model"], v["hi_model"]) for a, v in ctx.conf["quant"].items()}
    bundle = {"fb": ctx.fb, "point": ctx.models["full"], "sigma_model": ctx.conf["sigma_model"], "quantile": q,
              "conformal": ctx.conf["cal"], "app_method": meth, "baseline": ctx.baseline,
              "text_encoder": ctx.text_main, "txt_reducer": ctx.txt_reducer,
              "image_encoder": ctx.image_encoder, "img_reducer": ctx.img_reducer,
              "dropdown": dropdown, "categories": cats, "options": ctx.fb.options, "card": card,
              # location is never missing in training, so the app must not send NaN when the state is unknown
              "default_latlon": [float(tr["latitude"].median()), float(tr["longitude"].median())],
              "reference_date": cfg["data"]["reference_date"], "year_range": [int(df["year"].min()), int(df["year"].max())],
              "groups": ctx.fb.groups(), "group_labels": GROUP_LABELS, "verdict_alpha": cfg["conformal"]["verdict_alpha"],
              "text_max_chars": cfg["text"]["max_chars"]}
    out = P(cfg, "artifacts_dir", "model_bundle.joblib")
    joblib.dump(bundle, out, compress=3)
    LOG.info("Saved model bundle -> %s", out)


def run(cfg: dict) -> dict:
    t0 = time.time()
    ctx = Ctx(cfg)
    with timer("load + features", ctx.res["timing"]):
        _load(ctx)
    ctx.res["data"] = load_json(P(cfg, "processed_dir", "prepare_stats.json"))
    ctx.res["meta"] = {"synthetic": cfg["synthetic"], "backend": ctx.backend, "env": env_info(),
                       "n_features_full": len(ctx.all_cols), "feature_groups": {k: len(v) for k, v in ctx.fb.groups().items()},
                       "options_vocab": ctx.fb.options, "seed": cfg["data"]["seed"], "splits": cfg["splits"],
                       "gbm": cfg["gbm"], "conformal_cfg": cfg["conformal"]}
    exp_ladder(ctx)
    exp_text_encoders(ctx)
    exp_photo_ablation(ctx)
    exp_conformal(ctx)
    exp_verdicts(ctx)
    exp_importance(ctx)
    exp_learning_curve(ctx)
    exp_errors(ctx)
    exp_cases(ctx)
    exp_zeroshot_checks(ctx)
    save_bundle(ctx)
    ctx.res["timing"]["total_s"] = round(time.time() - t0, 1)
    save_json(ctx.res, P(cfg, "results_dir", "results.json"))
    LOG.info("All experiments done in %.1f min -> %s", (time.time() - t0) / 60, P(cfg, "results_dir", "results.json"))
    return ctx.res
