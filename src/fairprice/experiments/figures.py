"""Report figures (vector PDF + PNG) built only from files in results/ and data/processed/.

Style: one light surface, categorical hues in a fixed, colour-blind-validated order
(blue, orange, aqua, yellow), thin marks, recessive grid, legends whenever there are
2+ series, plus marker shapes so identity never depends on colour alone.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import LOG, P, load_df, load_json

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647"]
GRAY = "#9a9a9a"
INK, INK2 = "#191919", "#666666"
MARKERS = ["o", "s", "^", "D", "v", "P"]
METHOD_LABEL = {"absolute": "Split conformal (|r|)", "normalized": "Normalized conformal",
                "cqr": "CQR", "mondrian": "Mondrian CQR", "quantile_raw": "Raw quantile GBM"}


def _style():
    import matplotlib as mpl
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": "#c8c8c8", "axes.linewidth": 0.6,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 220, "pdf.fonttype": 42})


def _save(fig, out_dir: Path, name: str):
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png")
    import matplotlib.pyplot as plt
    plt.close(fig)


def _money(x, _=None):
    return f"${x/1000:,.0f}k" if abs(x) >= 1000 else f"${x:,.0f}"


def _logmoney(axis):
    """Readable log-scale dollar ticks: $1k $2k $5k $10k $20k ..."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(_money))
    axis.set_minor_formatter(NullFormatter())


def fig_data(cfg, out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    df = load_df(P(cfg, "processed_dir", "listings"))
    d = df.sample(min(len(df), 60000), random_state=0)
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.1))
    ax[0].hist(d["price"], bins=np.geomspace(d["price"].min(), d["price"].max(), 60), color=C[0], edgecolor="white", linewidth=0.3)
    ax[0].set_xscale("log")
    _logmoney(ax[0].xaxis)
    ax[0].set_xlabel("Listing price (log scale)")
    ax[0].set_ylabel("Listings")
    ax[0].set_title("(a) Price distribution", loc="left")
    hb = ax[1].hexbin(d["age_years"], d["price"], gridsize=40, yscale="log", cmap="Blues", mincnt=3, linewidths=0.1)
    _logmoney(ax[1].yaxis)
    ax[1].set_xlabel("Vehicle age at listing (years)")
    ax[1].set_ylabel("Price (log scale)")
    ax[1].set_title("(b) Depreciation with age", loc="left")
    cb = fig.colorbar(hb, ax=ax[1], pad=0.02)
    cb.set_label("Listings per cell", fontsize=7)
    cb.outline.set_visible(False)
    fig.tight_layout()
    _save(fig, out, "fig_data")


def _barh(ax, labels, values, colors, fmt):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colors, height=0.62, edgecolor="white", linewidth=0.8)
    ax.set_yticks(y, labels)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt(v), va="center", ha="left", fontsize=7, color=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(values) * 1.22)


def fig_ladder(cfg, out, res):
    import matplotlib.pyplot as plt
    lad = pd.DataFrame(res["ladder"])
    order = ["median_mmy", "hedonic_ridge", "core", "tabular", "tabular+kw", "tabular+text", "full"]
    lad = lad.set_index("model").reindex([o for o in order if o in set(lad["model"])]).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(5.8, 2.3), sharey=True)
    cols = [GRAY if m in ("median_mmy", "hedonic_ridge") else C[0] for m in lad["model"]]
    _barh(ax[0], lad["label"].str.replace("GBM: ", "GBM ", regex=False), lad["mae"], cols, lambda v: f"${v:,.0f}")
    ax[0].set_xlabel("Test MAE, USD (lower is better)")
    ax[0].set_title("(a) Mean absolute error", loc="left")
    _barh(ax[1], lad["label"], lad["pi90_median_rel_width"] * 100, [GRAY if c == GRAY else C[1] for c in cols], lambda v: f"{v:.0f}%")
    ax[1].set_xlabel("90% interval width, % of price")
    ax[1].set_title("(b) Interval width", loc="left")
    fig.tight_layout()
    _save(fig, out, "fig_ladder")


def fig_photo_ablation(cfg, out, res):
    import matplotlib.pyplot as plt
    if res.get("photo_subset", {}).get("status") != "ok":
        return
    t = pd.DataFrame(res["photo_ablation"])
    order = ["median_mmy", "image_only", "text_only", "core", "tabular", "tabular+kw", "tabular+image",
             "tabular+text", "full-history", "core+text+image", "full"]
    t = t.set_index("model").reindex([o for o in order if o in set(t["model"])]).reset_index()
    cols = []
    for m in t["model"]:
        cols.append(GRAY if m == "median_mmy" else C[2] if "image" in m and "text" not in m else
                    C[1] if "text" in m and "image" not in m else C[0])
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    _barh(ax, t["label"], t["median_ape"], cols, lambda v: f"{v:.1f}%")
    ax.set_xlabel("Median absolute percentage error, photo-subset test listings (lower is better)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C[0], label="tabular-based / multimodal"), Patch(color=C[1], label="text, no photo"),
                       Patch(color=C[2], label="photo, no text"), Patch(color=GRAY, label="baseline")],
              loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=4, fontsize=7)
    fig.tight_layout()
    _save(fig, out, "fig_photo_ablation")


def fig_importance(cfg, out, res):
    import matplotlib.pyplot as plt
    from ..features.tabular import GROUP_LABELS
    imp = res.get("importance", {})
    data = imp.get("photo_subset") or imp.get("all_listings")
    if not data:
        return
    t = pd.DataFrame(data).sort_values("mae_increase", ascending=False)
    t = t[t["n_features"] > 0]
    fig, ax = plt.subplots(figsize=(5.6, 2.5))
    mm = {"text_flags": C[1], "text_emb": C[1], "image_emb": C[2], "image_zs": C[2]}
    _barh(ax, [GROUP_LABELS.get(g, g) for g in t["group"]], t["mae_increase"].clip(lower=0),
          [mm.get(g, C[0]) for g in t["group"]], lambda v: f"+${v:,.0f}")
    ax.set_xlabel("Increase in test MAE when the group is permuted (USD)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=C[0], label="tabular"), Patch(color=C[1], label="description"),
                       Patch(color=C[2], label="photo")], loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=7)
    fig.tight_layout()
    _save(fig, out, "fig_importance")


def fig_conformal(cfg, out, res):
    import matplotlib.pyplot as plt
    cur = pd.read_csv(P(cfg, "results_dir", "calibration_curve.csv"))
    cc = pd.read_csv(P(cfg, "results_dir", "conditional_coverage.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(5.8, 2.25))
    ax[0].plot([0.45, 1], [0.45, 1], color=GRAY, lw=0.8, ls="--")
    for i, m in enumerate(["absolute", "normalized"]):
        s = cur[cur.method == m].sort_values("nominal")
        ax[0].plot(s["nominal"], s["empirical"], color=C[i], marker=MARKERS[i], ms=2.8, lw=1.1)
    for i, m in enumerate(["cqr", "mondrian"], start=2):
        s = cur[cur.method == m]
        ax[0].scatter(s["nominal"], s["empirical"], color=C[i], marker=MARKERS[i], s=16, zorder=3)
    ax[0].set_xlabel("Nominal coverage")
    ax[0].set_ylabel("Empirical coverage")
    ax[0].set_title("(a) Calibration", loc="left")
    q = cc[cc.grouping == "pred_price_quintile"].copy()
    q["group"] = q["group"].astype(int)
    meths = ["absolute", "normalized", "cqr", "mondrian"]
    w = 0.2
    for i, m in enumerate(meths):
        s = q[q.method == m].sort_values("group")
        ax[1].bar(s["group"] + (i - 1.5) * w, s["coverage"], width=w * 0.9, color=C[i], label=METHOD_LABEL[m])
        ax[2].plot(s["group"], s["median_rel_width"] * 100, color=C[i], marker=MARKERS[i], ms=3, lw=1.1)
    ax[1].axhline(0.9, color=INK, lw=0.7, ls="--")
    ax[1].set_ylim(max(0.5, q["coverage"].min() - 0.05), min(1.0, q["coverage"].max() + 0.03))
    ax[1].set_xlabel("Predicted-price quintile")
    ax[1].set_ylabel("Coverage (target 0.90)")
    ax[1].set_title("(b) By price quintile", loc="left")
    ax[2].set_xlabel("Predicted-price quintile")
    ax[2].set_ylabel("Median width, % of price")
    ax[2].set_title("(c) Adaptivity", loc="left")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=C[i], marker=MARKERS[i], ms=4, lw=1.1, label=METHOD_LABEL[m]) for i, m in enumerate(meths)]
    handles.append(Line2D([], [], color=GRAY, lw=0.8, ls="--", label="ideal / target"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6.8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, out, "fig_conformal")


def fig_predictions(cfg, out, res):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    tp = pd.read_csv(P(cfg, "results_dir", "test_predictions.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.3))
    lo, hi = tp[["price", "pred"]].min().min(), tp[["price", "pred"]].max().max()
    hb = ax[0].hexbin(tp["pred"], tp["price"], gridsize=45, xscale="log", yscale="log", cmap="Blues", mincnt=2, linewidths=0.1)
    ax[0].plot([lo, hi], [lo, hi], color=C[1], lw=0.9, ls="--")
    for a in ax[0].xaxis, ax[0].yaxis:
        _logmoney(a)
    ax[0].set_xlabel("Predicted fair price")
    ax[0].set_ylabel("Listed price")
    ax[0].set_title("(a) Test set: predicted vs listed", loc="left")
    s = tp.sample(min(45, len(tp)), random_state=3).sort_values("pred").reset_index(drop=True)
    x = np.arange(len(s))
    col = s["verdict"].map({"fair": C[0], "under": C[2], "over": C[1]})
    ax[1].vlines(x, s["lo80"], s["hi80"], color="#b9d4f3", lw=3.2, label="80% interval")
    ax[1].scatter(x, s["pred"], color=C[0], s=6, zorder=3, label="prediction")
    for v, cc, mk in [("under", C[2], "^"), ("over", C[1], "v"), ("fair", INK, "o")]:
        m = s["verdict"] == v
        ax[1].scatter(x[m], s.loc[m, "price"], color=cc, s=11, marker=mk, zorder=4, label=f"listed ({v})",
                      facecolors="none" if v == "fair" else cc, linewidths=0.7)
    ax[1].set_yscale("log")
    _logmoney(ax[1].yaxis)
    ax[1].set_xticks([])
    ax[1].set_xlabel("45 random test listings, sorted by prediction")
    ax[1].set_title("(b) Intervals and verdicts", loc="left")
    ax[1].legend(fontsize=6, loc="upper left", ncol=1)
    fig.tight_layout()
    _save(fig, out, "fig_predictions")


def fig_learning_power(cfg, out, res):
    import matplotlib.pyplot as plt
    lc = pd.read_csv(P(cfg, "results_dir", "learning_curve.csv"))
    pw = pd.read_csv(P(cfg, "results_dir", "mispricing_power.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.1))
    lab = {"core": "make/model/year/mileage", "tabular": "all tabular", "tabular+text": "tabular + description"}
    for i, fs in enumerate(["core", "tabular", "tabular+text"]):
        s = lc[lc.feature_set == fs].sort_values("n_train")
        ax[0].plot(s["n_train"], s["mae"], color=C[i], marker=MARKERS[i], ms=3, label=lab[fs])
    ax[0].set_xscale("log")
    from matplotlib.ticker import FuncFormatter, NullFormatter
    ax[0].xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:g}k" if x >= 1000 else f"{x:g}"))
    ax[0].xaxis.set_minor_formatter(NullFormatter())
    ax[0].set_xticks(sorted(lc["n_train"].unique()))
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax[0].set_xlabel("Training listings (log scale)")
    ax[0].set_ylabel("Test MAE (USD)")
    ax[0].set_title("(a) Learning curves", loc="left")
    ax[0].legend(fontsize=6.5)
    ax[1].plot((pw["factor"] - 1) * 100, pw["flag_under"] * 100, color=C[2], marker="^", ms=3, label="flagged underpriced")
    ax[1].plot((pw["factor"] - 1) * 100, pw["flag_over"] * 100, color=C[1], marker="v", ms=3, label="flagged overpriced")
    ax[1].axvline(0, color=GRAY, lw=0.7, ls=":")
    ax[1].set_xlabel("Simulated mispricing (% change to listed price)")
    ax[1].set_ylabel("Listings flagged (%)")
    ax[1].set_title("(b) Mispricing detection", loc="left")
    ax[1].legend(fontsize=6.5)
    fig.tight_layout()
    _save(fig, out, "fig_learning_power")


def fig_errors(cfg, out, res):
    import matplotlib.pyplot as plt
    ea = pd.DataFrame(res["errors"]["age_bucket"])
    ed = pd.DataFrame(res["errors"]["price_decile"])
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 1.9))
    order = ["0-3y", "3-6y", "6-10y", "10y+"]
    ea = ea.set_index("age_bucket").reindex([o for o in order if o in set(ea["age_bucket"])]).reset_index()
    ax[0].bar(ea["age_bucket"], ea["median_ape"], color=C[0], width=0.6)
    for i, v in enumerate(ea["median_ape"]):
        ax[0].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=7)
    ax[0].set_ylabel("Median APE (%)")
    ax[0].set_xlabel("Vehicle age")
    ax[0].set_title("(a) Error by age", loc="left")
    ax[1].bar(ed["price_decile"].astype(int), ed["median_ape"], color=C[0], width=0.65)
    ax[1].set_xlabel("Listed-price decile (1 = cheapest)")
    ax[1].set_ylabel("Median APE (%)")
    ax[1].set_title("(b) Error by price decile", loc="left")
    ax[1].set_xticks(ed["price_decile"].astype(int))
    fig.tight_layout()
    _save(fig, out, "fig_errors")


def fig_photo_examples(cfg, out, res):
    import matplotlib.pyplot as plt
    from PIL import Image
    feat = P(cfg, "processed_dir", "image_features")
    try:
        f = load_df(feat)
    except FileNotFoundError:
        return
    if "img_zs_damage" not in f or f["img_zs_damage"].isna().all():
        return
    picks = []
    for col, lab in [("img_zs_damage", "damage"), ("img_zs_lifted", "lifted"), ("img_zs_custom_wheels", "custom wheels"),
                     ("img_zs_not_a_car", "no car")]:
        for _, r in f.sort_values(col, ascending=False).head(2).iterrows():
            picks.append((str(r["listing_id"]), lab, float(r[col])))
    fig, ax = plt.subplots(2, 4, figsize=(5.6, 2.4))
    for a, (lid, lab, sc) in zip(ax.T.ravel(), picks):
        p = P(cfg, "image_dir", f"{lid}.jpg")
        if p.exists():
            a.imshow(Image.open(p))
        a.set_title(f"{lab}: p={sc:.2f}", fontsize=6.5)
        a.axis("off")
    fig.tight_layout()
    _save(fig, out, "fig_photo_examples")


def make_all(cfg: dict) -> None:
    _style()
    out = Path(cfg["paths"]["report_dir"]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    res = load_json(P(cfg, "results_dir", "results.json"))
    for fn in [fig_data, fig_ladder, fig_photo_ablation, fig_importance, fig_conformal, fig_predictions,
               fig_learning_power, fig_errors, fig_photo_examples]:
        try:
            if fn is fig_data:
                fn(cfg, out)
            else:
                fn(cfg, out, res)
            LOG.info("  figure: %s", fn.__name__)
        except Exception as e:  # noqa: BLE001
            LOG.warning("  figure %s failed: %s: %s", fn.__name__, type(e).__name__, e)
