"""Tests for src/data_prep.py using tiny hand-made frames with hand-checkable answers."""
import numpy as np
import pandas as pd
import pytest

from src import data_prep as dp


def make(rows):
    """Build a raw-like frame from (asin, category, price, listPrice, bought) tuples."""
    df = pd.DataFrame(rows, columns=["asin", "categoryName", "price", "listPrice", "boughtInLastMonth"])
    df["stars"] = 4.0
    df["reviews"] = 10
    df["isBestSeller"] = False
    return df


# ------------------------------------------------------------------ clean ----
def test_drops_nonpositive_and_missing_price():
    df = make([("a", "C", 100, 0, 0), ("b", "C", 0, 0, 0), ("c", "C", -5, 0, 0), ("d", "C", None, 0, 0)])
    out, log = dp.clean(df, min_category_size=1, outlier_quantile=1.0)
    assert list(out["asin"]) == ["a"]
    assert log[1]["rows_removed"] == 3


def test_drops_invalid_sales_bucket_but_keeps_zero_and_real_buckets():
    df = make([("a", "C", 100, 0, 0), ("b", "C", 100, 0, 1), ("c", "C", 100, 0, 49),
               ("d", "C", 100, 0, 50), ("e", "C", 100, 0, 1000)])
    out, _ = dp.clean(df, min_category_size=1, outlier_quantile=1.0)
    assert sorted(out["asin"]) == ["a", "d", "e"]


def test_outlier_cap_is_per_category():
    # Category A: prices 1..100, the 0.95 quantile is 95.05 -> 96..100 removed (5 rows).
    # Category B: all prices are 10000 -> nothing removed, even though they exceed A's cap.
    rows = [(f"a{i}", "A", float(i), 0, 0) for i in range(1, 101)]
    rows += [(f"b{i}", "B", 10000.0, 0, 0) for i in range(10)]
    out, log = dp.clean(make(rows), min_category_size=1, outlier_quantile=0.95)
    assert (out["categoryName"] == "A").sum() == 95
    assert (out["categoryName"] == "B").sum() == 10
    assert log[3]["rows_removed"] == 5


def test_min_category_size_counts_rows_after_earlier_filters():
    # Big has 3 valid rows; Small has 3 rows but one has price 0 -> only 2 remain -> dropped.
    df = make([("b1", "Big", 10, 0, 0), ("b2", "Big", 10, 0, 0), ("b3", "Big", 10, 0, 0),
               ("s1", "Small", 10, 0, 0), ("s2", "Small", 10, 0, 0), ("s3", "Small", 0, 0, 0)])
    out, _ = dp.clean(df, min_category_size=3, outlier_quantile=1.0)
    assert set(out["categoryName"]) == {"Big"}


def test_log_is_consistent():
    df = make([("a", "C", 100, 0, 0), ("b", "C", 0, 0, 0), ("c", "C", 100, 0, 1)])
    out, log = dp.clean(df, min_category_size=1, outlier_quantile=1.0)
    assert log[0]["rows_left"] == 3
    assert log[-1]["rows_left"] == len(out) == 1
    assert sum(s["rows_removed"] for s in log) == 3 - len(out)


def test_sales_captured_flag_only_for_categories_with_zero_sold():
    df = make([("a1", "HasSales", 10, 0, 50), ("a2", "HasSales", 10, 0, 0),
               ("b1", "NoSales", 10, 0, 0), ("b2", "NoSales", 10, 0, 0)])
    out, _ = dp.clean(df, min_category_size=1, outlier_quantile=1.0)
    flag = out.groupby("categoryName")["sales_captured"].first()
    assert flag["HasSales"] and not flag["NoSales"]


# --------------------------------------------------------------- features ----
def test_relative_price_uses_category_median():
    # Category median of [100, 200, 300] is 200.
    df = dp.add_features(make([("a", "C", 100, 0, 0), ("b", "C", 200, 0, 0), ("c", "C", 300, 0, 0)]))
    assert df["rel_price"].tolist() == pytest.approx([0.5, 1.0, 1.5])
    assert df["log_rel_price"].iloc[1] == pytest.approx(0.0)


@pytest.mark.parametrize("price, list_price, expected_depth, expected_has_list", [
    (300, 400, 0.25, True),    # 1 - 300/400
    (300, 0, 0.0, False),      # no list price
    (300, None, 0.0, False),   # missing list price
    (300, 300, 0.0, True),     # list == price -> no discount
    (300, 250, 0.0, True),     # list below price -> treated as no discount
])
def test_discount_depth(price, list_price, expected_depth, expected_has_list):
    df = dp.add_features(make([("a", "C", price, list_price, 0)]))
    assert df["discount_depth"].iloc[0] == pytest.approx(expected_depth)
    assert bool(df["has_list_price"].iloc[0]) is expected_has_list


@pytest.mark.parametrize("price, band", [
    (299, "0-300"), (300, "0-300"), (300.5, "300-500"), (500, "300-500"),
    (501, "500-1000"), (1000, "500-1000"), (1001, "1000+"),
])
def test_price_band_edges_match_fee_thresholds(price, band):
    # Fee rules say "up to Rs 1,000", so a threshold price belongs to the lower band.
    df = dp.add_features(make([("a", "C", price, 0, 0)]))
    assert df["price_band"].iloc[0] == band


def test_targets_treat_zero_as_censored():
    df = dp.add_features(make([("a", "C", 100, 0, 0), ("b", "C", 100, 0, 200)]))
    assert df["sold"].tolist() == [False, True]
    assert np.isnan(df["tier"].iloc[0])          # not "0 sales": unknown / under 50
    assert df["tier"].iloc[1] == 200
    assert df["log_tier"].iloc[1] == pytest.approx(np.log(200))


def test_rating_and_reviews_features():
    df = make([("a", "C", 100, 0, 0), ("b", "C", 100, 0, 0)])
    df.loc[0, ["stars", "reviews"]] = [0.0, 0]
    out = dp.add_features(df)
    assert out["has_rating"].tolist() == [False, True]
    assert out["log_reviews"].tolist() == pytest.approx([0.0, np.log1p(10)])


# ---------------------------------------------------------------- leakage ----
def test_isbestseller_is_never_a_feature():
    assert "isBestSeller" not in dp.FEATURE_COLUMNS
    assert set(dp.LEAKAGE_COLUMNS).isdisjoint(dp.FEATURE_COLUMNS)
    assert set(dp.TARGET_COLUMNS).isdisjoint(dp.FEATURE_COLUMNS)


def test_all_feature_columns_are_produced():
    df = dp.add_features(make([("a", "C", 100, 120, 50)]))
    missing = set(dp.FEATURE_COLUMNS) - set(df.columns)
    assert not missing


# ----------------------------------------------------------- category map ----
def test_category_map_is_well_formed():
    cmap = dp.load_category_map()
    assert cmap["dataset_category"].is_unique
    assert cmap["english_name"].notna().all()
    assert set(cmap["confidence"]) <= {"high", "medium", "low"}
    assert (cmap["needs_review"] == "yes").equals(cmap["confidence"] == "low")


def test_attach_category_map_keeps_row_count():
    df = dp.add_features(make([("a", "C", 100, 0, 0), ("b", "Unknown", 100, 0, 0)]))
    cmap = pd.DataFrame({"dataset_category": ["C"], "english_name": ["See"], "parent_group": ["P"],
                         "fee_category_draft": ["F"], "confidence": ["high"]})
    out = dp.attach_category_map(df, cmap)
    assert len(out) == 2
    assert out["english_name"].isna().tolist() == [False, True]
