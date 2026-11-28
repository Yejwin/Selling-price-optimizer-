"""Optimizer tests with a fake demand model whose answer can be worked out by hand.

Fees used below (FC, Standard, National, 500 g, GST 18%), from config:
  weight handling 65 (first 500 g) + pick & pack 17 = 82 per unit, plus closing:
    Rs 501-1000 -> closing 30, referral 0% (Shoes / Fashion Jewellery)  => fees = (30 + 82) x 1.18 = 132.16
  With a constant-elasticity sales curve S = k p^e and constant fees F, profit (p - c - F) p^e is
  maximised at p* = e (c + F) / (1 + e).
"""
import copy

import numpy as np
import pandas as pd
import pytest

from src import optimizer as op


class FakeModel:
    """Sales proxy = k * price^e (e=0 -> flat)."""
    def __init__(self, e=0.0, k=1.0):
        self.e, self.k = e, k

    def sales_proxy(self, df):
        return self.k * np.power(df["price"].to_numpy(dtype=float), self.e)

    def p_sold(self, df):
        return np.full(len(df), 0.1)


def listing(fee_category="Shoes", cost=200.0, median=600.0):
    feats = {"categoryName": "X", "parent_group": "P", "category_median_price": median, "listPrice": 0.0,
             "has_list_price": False, "stars": 0.0, "has_rating": False, "log_reviews": 0.0,
             "discount_depth": 0.0, "price": median}
    return op.Listing(feats, fee_category, cost, 500)


@pytest.fixture
def cfg():
    c = copy.deepcopy(op.load_config())
    c["uncertainty"]["models"] = ["fake"]
    c["primary_model"] = "fake"
    return c


# ------------------------------------------------------------------- grid ----
def test_grid_spans_band_and_includes_thresholds(cfg):
    g = op.price_grid(600, cfg)          # band 360 .. 960
    assert g[0] == 360 and g[-1] == 960
    assert {499, 500, 501}.issubset(set(g))
    assert 1000 not in g                 # outside the band
    assert np.all(np.diff(g) > 0)


def test_grid_is_coarser_for_expensive_items_but_keeps_band_edges(cfg):
    g = op.price_grid(50000, cfg)
    assert len(g) <= cfg["grid"]["max_points"] + 10
    assert g[0] == 30000 and g[-1] == 80000


# ------------------------------------------------------------ profit curve ----
def test_interior_optimum_matches_formula(cfg):
    # e = -2, c = 200, F = 132.16 -> p* = 2 x 332.16 = 664.32 -> best grid price 664
    r = op.recommend(listing(cost=200, median=600), {"fake": FakeModel(-2.0)}, cfg)
    assert r["recommended_price"] == 664
    assert r["unit_profit"] == pytest.approx(664 - 200 - 132.16)
    assert not r["at_band_edge"]


def test_flat_demand_goes_to_band_cap_and_is_flagged(cfg):
    r = op.recommend(listing(cost=200, median=600), {"fake": FakeModel(0.0)}, cfg)
    assert r["recommended_price"] == 960
    assert r["at_band_edge"]


def test_fee_threshold_pins_the_optimum(cfg):
    # Fashion Jewellery: 0% referral up to Rs 1,000, 22.5% of the WHOLE price above it.
    # Scenario e = -2, cost 450, median 1049 (band 630-1678):
    #   below: unconstrained p* = 2 x (450 + 132.16) = 1164 > 1000 -> best at 1000: (1000 - 582.16)/1000^2 = 4.18e-4
    #   above: unit = 0.7345 p - 611.66 -> p* ~ 1665: (0.7345 x 1665 - 611.66)/1665^2 = 2.2e-4  -> 1000 wins
    cfg["response_scenarios"]["elasticities"] = [-2.0]
    r = op.recommend(listing("Fashion Jewellery", cost=450, median=1049), {"fake": FakeModel(0.0)}, cfg)
    s = r["scenarios"][0]
    assert s["recommended_price"] == 1000
    assert s["nearest_fee_threshold"] == {"threshold": 1000, "distance": 0.0}


def test_infeasible_when_cost_too_high(cfg):
    r = op.recommend(listing(cost=5000, median=600), {"fake": FakeModel(-2.0)}, cfg)
    assert r["recommended_price"] is None and not r["feasible"]


def test_min_margin_constraint(cfg):
    # Unconstrained optimum 664 has margin (664 - 332.16) / 664 = 49.98%, so a 50% or 60% floor binds
    # and must push the price up.
    cfg["constraints"]["min_margin_pct"] = 50
    r = op.recommend(listing(cost=200, median=600), {"fake": FakeModel(-2.0)}, cfg)
    assert r["unit_profit"] / r["recommended_price"] >= 0.5 and r["recommended_price"] > 664
    cfg["constraints"]["min_margin_pct"] = 60
    r2 = op.recommend(listing(cost=200, median=600), {"fake": FakeModel(-2.0)}, cfg)
    assert r2["unit_profit"] / r2["recommended_price"] >= 0.6 and r2["recommended_price"] > 664


def test_runner_ups_are_distinct_and_spaced(cfg):
    r = op.recommend(listing(cost=200, median=600), {"fake": FakeModel(-2.0)}, cfg)
    prices = [r["recommended_price"], *r["runner_up_prices"]]
    assert len(set(prices)) == len(prices)
    for a in prices:
        for b in prices:
            if a != b:
                assert abs(a - b) / min(a, b) * 100 >= 2.0 - 1e-9


def test_near_optimal_range_contains_best(cfg):
    r = op.recommend(listing(cost=200, median=600), {"fake": FakeModel(-2.0)}, cfg)
    lo, hi = r["near_optimal_range"]
    assert lo <= r["recommended_price"] <= hi


# ------------------------------------------------------------- scenarios ----
def test_scenario_sales_is_anchored_at_median():
    grid = np.array([300.0, 600.0, 1200.0])
    S_model = np.array([5.0, 2.0, 1.0])
    s = op.scenario_sales(S_model, grid, 600.0, -2.0)
    assert s == pytest.approx([2.0 * 4, 2.0, 2.0 / 4])


def test_tilt_identity_and_direction():
    grid = np.array([100.0, 200.0, 400.0])
    S = np.array([4.0, 2.0, 1.0])
    assert op.tilt(S, grid, 200.0, 1.0) is S
    t = op.tilt(S, grid, 200.0, 2.0)
    assert t == pytest.approx([8.0, 2.0, 0.5])        # log-slope doubled around the reference


# ------------------------------------------------------------- new listing ----
def test_new_listing_uses_category_defaults(cfg):
    stats = pd.DataFrame([{"categoryName": "हिंदी", "english_name": "Widgets", "parent_group": "P",
                           "median_price": 400.0, "n_listings": 10, "share_sold": 0.1,
                           "amazon_fee_category": "Shoes"}])
    L = op.new_listing("Widgets", 150, 500, stats, cfg)
    assert L.fee_category == "Shoes" and L.features["categoryName"] == "हिंदी"
    assert L.features["log_reviews"] == 0 and not L.features["has_rating"]
    with pytest.raises(KeyError):
        op.new_listing("Nope", 1, 1, stats, cfg)
