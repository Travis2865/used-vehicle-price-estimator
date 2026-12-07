"""Fast unit tests: `pytest -q` (about 10 seconds)."""
import numpy as np
import pandas as pd
import pytest

from fairprice.data.prepare import _to_bool, _to_num, add_derived
from fairprice.data.text_clean import add_text_features, clean_description, flags_for_text
from fairprice.features.tabular import FeatureBuilder
from fairprice.models.conformal import CQR, AbsoluteConformal, MondrianCQR, conformal_q, verdict


# ---------------------------------------------------------------- leakage scrub
def test_prices_are_removed_but_years_kept():
    s = "2017 Tacoma, Internet price $24,995! Was 26995. Only 45k miles, call 602-555-0199. Built 2016."
    c = clean_description(s)
    assert "24,995" not in c and "26995" not in c and "45k" not in c and "555-0199" not in c
    assert "2017" in c and "2016" in c
    assert "<price>" in c


@pytest.mark.xfail(reason="known limitation kept for reproducibility; see MONEY in text_clean.py", strict=True)
def test_dollar_amount_glued_to_next_word_is_removed():
    c = clean_description("New Tires NADA $11450Call us today. Deductible: $0Awards and $1.5kdown")
    assert "11450" not in c and "$0" not in c and "1.5" not in c
    assert "Call us" in c and "Awards" in c


def test_keyword_flags():
    f = flags_for_text("Has a 3 inch lift kit, aftermarket wheels. Small dents on the bumper. Power liftgate.")
    assert f["kw_lift_kit"] == 1 and f["kw_aftermarket_wheels"] == 1 and f["kw_cosmetic_damage"] == 1
    g = flags_for_text("Power lift gate and heated seats")
    assert g["kw_lift_kit"] == 0, "'lift gate' must not count as a lift kit"


def test_add_text_features_shapes():
    df = pd.DataFrame({"description": ["One owner, clean carfax", None, "Mechanic special, sold as-is"]})
    out = add_text_features(df)
    assert out["has_description"].tolist() == [1, 0, 1]
    assert out.loc[2, "kw_mechanical_issue"] == 1 and out.loc[0, "kw_one_owner"] == 1


# ---------------------------------------------------------------- parsing
def test_parsers():
    assert _to_num(pd.Series(["35.1 in", "--", "5 seats", "12,995"])).tolist()[0] == 35.1
    assert np.isnan(_to_num(pd.Series(["--"]))[0])
    assert _to_bool(pd.Series(["True", "False", None])).tolist()[:2] == [1.0, 0.0]


def test_age_is_positive_and_sane():
    d = pd.DataFrame({"year": [2020.0, 2010.0], "mileage": [1000.0, 120000.0], "listed_date": pd.to_datetime(["2020-09-01"] * 2)})
    d = add_derived(d)
    assert (d["age_years"] > 0).all() and 9.5 < d["age_years"][1] < 11.5


# ---------------------------------------------------------------- conformal
def test_conformal_quantile_finite_sample():
    s = np.arange(1, 100)  # n = 99
    assert conformal_q(s, 0.1) == 90  # ceil(100*0.9) = 90th smallest
    assert np.isinf(conformal_q(np.arange(5), 0.01))


def test_split_conformal_coverage_guarantee():
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(200):
        y = rng.standard_t(3, 1200)          # heavy tails, model = 0
        cal, test = y[:200], y[200:]
        lo, hi = AbsoluteConformal().fit(cal, np.zeros_like(cal)).interval(np.zeros_like(test), 0.1)
        covs.append(((test >= lo) & (test <= hi)).mean())
    assert np.mean(covs) >= 0.89            # guaranteed >= 0.90 in expectation


def test_cqr_and_mondrian_cover():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, 6000)
    y = x + rng.normal(0, 0.05 + 0.5 * x)    # heteroscedastic
    lo_hat, hi_hat = x - 0.3, x + 0.3        # deliberately wrong quantiles
    c, t = slice(0, 3000), slice(3000, None)
    l1, h1 = CQR().fit(y[c], lo_hat[c], hi_hat[c]).interval(alpha=0.1, lo=lo_hat[t], hi=hi_hat[t])
    assert ((y[t] >= l1) & (y[t] <= h1)).mean() > 0.88
    mc = MondrianCQR(5).fit(y[c], lo_hat[c], hi_hat[c], x[c])
    l2, h2 = mc.interval(f=x[t], alpha=0.1, lo=lo_hat[t], hi=hi_hat[t])
    low_x = x[t] < 0.2
    assert ((y[t] >= l2) & (y[t] <= h2))[low_x].mean() > 0.85   # group-conditional coverage
    assert (h2 - l2)[low_x].mean() < (h1 - l1)[low_x].mean()     # and tighter where noise is small


def test_verdict():
    assert verdict([5, 10, 20], [8, 8, 8], [12, 12, 12]).tolist() == ["under", "fair", "over"]


# ---------------------------------------------------------------- features
def test_feature_builder_unknown_category_is_missing():
    tr = pd.DataFrame({c: ["a"] * 30 for c in ["make_name", "model_name", "trim_name", "body_type", "fuel_type",
                                                "transmission", "wheel_system", "engine_type", "listing_color", "title_status"]})
    tr["major_options"] = "Bluetooth|Backup Camera"
    fb = FeatureBuilder(min_count=5, top_options=2).fit(tr)
    te = tr.head(2).copy()
    te.loc[1, "make_name"] = "never-seen"
    X = fb.transform(te, ["make_name", "opt_bluetooth"])
    assert X.loc[0, "make_name"] == 0 and np.isnan(X.loc[1, "make_name"])
    assert X["opt_bluetooth"].tolist() == [1.0, 1.0]
