"""Tests for src/demand.py and the metric helpers in src/evaluate.py (small synthetic data)."""
import numpy as np
import pandas as pd
import pytest

from src import demand as dm
from src import evaluate as ev


def synthetic(n=4000, seed=0):
    """Two categories; cheaper-than-median listings and reviewed listings sell more often."""
    rng = np.random.default_rng(seed)
    cat = rng.choice(["A", "B"], n)
    median = np.where(cat == "A", 200.0, 800.0)
    rel = np.exp(rng.normal(0, 0.5, n))
    price = median * rel
    reviews = rng.poisson(20, n)
    logit = -3 - 1.0 * np.log(rel) + 0.04 * reviews + (cat == "B") * 0.5
    sold = rng.random(n) < 1 / (1 + np.exp(-logit))
    tier = np.where(sold, rng.choice([50, 100, 200, 1000], n), np.nan)
    df = pd.DataFrame({
        "asin": [f"x{i}" for i in range(n)], "categoryName": cat, "parent_group": "P",
        "price": price, "listPrice": np.where(rng.random(n) < 0.5, price * 1.25, 0.0),
        "category_median_price": median, "rel_price": rel, "log_rel_price": np.log(rel),
        "stars": np.where(reviews > 0, 4.0, 0.0), "has_rating": reviews > 0,
        "log_reviews": np.log1p(reviews), "sold": sold, "tier": tier, "log_tier": np.log(tier),
    })
    df["has_list_price"] = df["listPrice"] > 0
    df["discount_depth"] = np.where(df["listPrice"] > df["price"], 1 - df["price"] / df["listPrice"].where(df["listPrice"] > 0, 1), 0.0)
    df["price_band"] = pd.cut(df["price"], [0, 300, 500, 1000, np.inf], labels=["0-300", "300-500", "500-1000", "1000+"]).astype(str)
    return df


# --------------------------------------------------------------- at_price ----
def test_at_price_recomputes_all_price_features():
    df = pd.DataFrame({"price": [250.0, 900.0], "listPrice": [400.0, 0.0],
                       "category_median_price": [250.0, 600.0], "rel_price": [1.0, 1.5],
                       "log_rel_price": [0.0, np.log(1.5)], "discount_depth": [0.375, 0.0],
                       "price_band": ["0-300", "500-1000"]})
    out = dm.at_price(df, [200.0, 1200.0])
    assert out["rel_price"].tolist() == pytest.approx([0.8, 2.0])
    assert out["log_rel_price"].tolist() == pytest.approx([np.log(0.8), np.log(2.0)])
    assert out["price_band"].tolist() == ["0-300", "1000+"]
    # list price (MRP) held fixed: 1 - 200/400 = 0.5 ; no list price -> 0
    assert out["discount_depth"].tolist() == pytest.approx([0.5, 0.0])
    assert df["price"].tolist() == [250.0, 900.0]          # input not mutated


def test_at_price_band_edges_match_fee_thresholds():
    df = pd.DataFrame({"price": [1.0] * 4, "listPrice": [0.0] * 4, "category_median_price": [500.0] * 4})
    out = dm.at_price(df, [300, 300.5, 1000, 1000.5])
    assert out["price_band"].tolist() == ["0-300", "300-500", "500-1000", "1000+"]


def test_at_price_rejects_nonpositive():
    df = pd.DataFrame({"price": [1.0], "listPrice": [0.0], "category_median_price": [1.0]})
    with pytest.raises(ValueError):
        dm.at_price(df, 0)


# ----------------------------------------------------------------- hurdle ----
@pytest.mark.parametrize("kind", ["linear", "lgbm"])
def test_hurdle_sales_proxy_is_product_of_stages(kind):
    df = synthetic()
    m = dm.HurdleModel(dm.FEATURE_SETS["full"], kind).fit(df)
    head = df.head(50)
    p, et, s = m.p_sold(head), m.expected_tier(head), m.sales_proxy(head)
    assert np.all((p > 0) & (p < 1))
    assert np.all(et > 0)
    assert s == pytest.approx(p * et)
    assert m.smearing >= 1.0          # Jensen: E[exp(resid)] >= exp(E[resid]) = 1


def test_hurdle_learns_the_synthetic_price_direction():
    df = synthetic(8000)
    m = dm.HurdleModel(dm.FEATURE_SETS["full"], "linear").fit(df)
    cheap = dm.at_price(df, df["category_median_price"] * 0.6)
    dear = dm.at_price(df, df["category_median_price"] * 1.6)
    assert m.p_sold(cheap).mean() > m.p_sold(dear).mean()


def test_unseen_category_does_not_crash():
    df = synthetic()
    m = dm.HurdleModel(dm.FEATURE_SETS["full"], "lgbm").fit(df[df.categoryName == "A"])
    assert np.isfinite(m.p_sold(df[df.categoryName == "B"].head(10))).all()


# --------------------------------------------------------------- features ----
def test_no_leakage_columns_in_any_feature_set():
    for fs in dm.FEATURE_SETS.values():
        assert "isBestSeller" not in fs
        assert not {"sold", "tier", "log_tier", "boughtInLastMonth"} & set(fs)


def test_ablation_sets_drop_what_they_claim():
    assert not set(dm.REVIEW_FEATURES) & set(dm.FEATURE_SETS["no_reviews"])
    assert not set(dm.DISCOUNT_FEATURES) & set(dm.FEATURE_SETS["no_discount"])


def test_transfer_features_replace_category_with_parent():
    f = dm.for_transfer(dm.FEATURE_SETS["full"])
    assert "categoryName" not in f and "parent_group" in f


# ----------------------------------------------------------------- metrics ----
def test_within_category_auc_ignores_between_category_signal():
    # X: all sold, Y: none sold (single-class -> skipped). Z: mixed, and the model ranks Z at random.
    # A category-only model looks perfect on overall AUC but has no within-category skill.
    g = np.repeat(["X", "Y", "Z"], 100)
    y = np.r_[np.ones(100), np.zeros(100), np.tile([1, 0], 50)].astype(int)
    p = np.r_[np.full(100, 0.9), np.full(100, 0.1), np.full(100, 0.5)]
    assert ev.within_category_auc(y, p, g) == pytest.approx(0.5)


def test_within_category_auc_skips_small_groups():
    y = np.array([1, 0, 1, 0])
    assert np.isnan(ev.within_category_auc(y, np.array([0.9, 0.1, 0.8, 0.2]), np.array(["A"] * 4)))


def test_within_category_auc_perfect_and_random():
    rng = np.random.default_rng(1)
    g = np.repeat(["A", "B"], 200)
    y = rng.integers(0, 2, 400)
    assert ev.within_category_auc(y, y + 0.0, g) == pytest.approx(1.0)
    assert ev.within_category_auc(y, np.full(400, 0.3), g) == pytest.approx(0.5)


def test_top_decile_lift():
    y = np.array([1] * 10 + [0] * 90)
    p = np.r_[np.full(10, 0.9), np.full(90, 0.1)]
    assert ev.top_decile_lift(y, p) == pytest.approx(10.0)   # all positives in top 10%: 1.0 / 0.1
