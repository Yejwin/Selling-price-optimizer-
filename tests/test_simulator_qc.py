"""Quick-commerce simulator tests. Expected values are hand-computed from
config/fees_quickcommerce_assumptions.yaml; arithmetic in the comments."""
import numpy as np
import pandas as pd
import pytest

from src import simulator_qc as qc

CFG = qc.load_assumptions()
ZEPTO_TIERS = CFG["platforms"]["zepto"]["storage_per_unit_per_day"]


# ----------------------------------------------------------------- storage ----
@pytest.mark.parametrize("days, expected", [
    (0, 0.0),
    (7, 7.0),                      # 7 x 1.0
    (21, 21.0),                    # 21 x 1.0
    (30, 34.5),                    # 21 x 1.0 + 9 x 1.5
    (45, 57.0),                    # 21 x 1.0 + 24 x 1.5
    (50, 67.0),                    # 57 + 5 x 2.0
])
def test_tiered_storage(days, expected):
    assert qc.storage_cost(days, ZEPTO_TIERS) == pytest.approx(expected)


@pytest.mark.parametrize("platform, days, expected", [
    ("blinkit", 21, 5.0),          # inwarding only
    ("zepto", 21, 76.0),           # fulfilment 55 + storage 21
    ("zepto", 45, 112.0),          # 55 + 57
    ("instamart", 21, 0.0),        # commission only (no per-unit fee figure found)
])
def test_per_unit_fees(platform, days, expected):
    assert qc.per_unit_fees(platform, days, CFG) == pytest.approx(expected)


# ---------------------------------------------------------- unit economics ----
def test_unit_economics_blinkit_by_hand():
    # p 299, cost 164.45, commission 10%, discount 5%, days 21:
    # received 299 x 0.95 = 284.05 ; commission 28.405 ; inwarding 5 ; GST 0.18 x 33.405 = 6.0129
    # unit = 284.05 - 164.45 - 28.405 - 5 - 6.0129 = 80.1821
    u = qc.unit_economics(299, 164.45, "blinkit", 10, 5, 21, CFG)
    assert float(u["received"]) == pytest.approx(284.05)
    assert float(u["gst"]) == pytest.approx(6.0129)
    assert float(u["unit_profit"]) == pytest.approx(80.1821)


def test_unit_economics_zepto_negative_margin_by_hand():
    # p 299, cost 164.45, commission 11%, discount 5%, days 21:
    # received 284.05 ; commission 31.2455 ; fees 76 ; GST 0.18 x 107.2455 = 19.30419
    # unit = 284.05 - 164.45 - 31.2455 - 76 - 19.30419 = -6.94969
    u = qc.unit_economics(299, 164.45, "zepto", 11, 5, 21, CFG)
    assert float(u["unit_profit"]) == pytest.approx(-6.94969)


def test_unit_economics_vectorised():
    u = qc.unit_economics(np.array([100.0, 200.0]), 50, "instamart", 12, 0, 21, CFG)
    # unit = p - 50 - 0.12p - 0.18 x 0.12p = 0.8584p - 50
    assert u["unit_profit"] == pytest.approx([35.84, 121.68])


# ----------------------------------------------------------------- optimise ----
def test_optimum_matches_formula_instamart():
    # No per-unit fees: unit = k p - cost with k = (1 - d)(1 - 1.18 c) = 0.95 x (1 - 0.1416) = 0.81548
    # S = (p/r)^e, e = -2.5  ->  p* = e/(1+e) x cost/k = (2.5/1.5) x 165 / 0.81548 = 337.22
    o = qc.optimise(300, 165, "instamart", 12, 5, 21, -2.5, CFG)
    assert abs(o["price"] - 337.22) <= 1
    assert not o["at_band_cap"]


def test_weak_response_goes_to_band_cap():
    o = qc.optimise(300, 165, "blinkit", 10, 5, 21, -0.5, CFG)   # response weaker than -1
    assert o["price"] == 480 and o["at_band_cap"]                  # 1.6 x 300


def test_no_profitable_price():
    o = qc.optimise(300, 5000, "blinkit", 10, 5, 21, -2.5, CFG)
    assert o["price"] is None


def test_grid_band():
    g = qc.price_grid(300, CFG)
    assert g[0] == 180 and g[-1] == 480 and np.all(np.diff(g) == 1)


# ---------------------------------------------------------------- robustness ----
def test_sensitivity_grid_has_27_scenarios_and_zero_regret_at_mid():
    g = qc.sensitivity_grid(300, 165, "blinkit", CFG)
    assert len(g) == 27
    mid = g[(g.commission == "mid") & (g.sensitivity == "mid") & (g.discount == "mid")].iloc[0]
    assert mid["best_price"] == g.attrs["mid_price"]
    assert mid["regret_pct"] == pytest.approx(0.0, abs=1e-9)
    assert (g["regret_pct"].dropna() >= -1e-9).all()     # mid price can never beat the scenario's best


def test_one_at_a_time_covers_each_dimension():
    rows = qc.one_at_a_time(300, 165, "zepto", CFG)
    dims = {r["dimension"] for r in rows}
    assert dims == {"commission", "discount", "sensitivity", "days"}
    rows_b = qc.one_at_a_time(300, 165, "blinkit", CFG)
    assert "days" not in {r["dimension"] for r in rows_b}   # no storage fee figure for Blinkit


# ------------------------------------------------------------------- config ----
def test_every_platform_has_ordered_commission_and_gst():
    for name, p in CFG["platforms"].items():
        c = p["commission_pct"]
        assert c["low"] < c["mid"] < c["high"], name
        assert p["gst_on_fees_pct"] == 18, name


def test_reference_prices_lookup(tmp_path):
    stats = pd.DataFrame({"english_name": ["Snack Foods", "Other"], "median_price": [299.0, 10.0]})
    path = tmp_path / "s.parquet"
    stats.to_parquet(path)
    cfg = {**CFG, "products": ["Snack Foods"]}
    assert qc.reference_prices(cfg, path) == {"Snack Foods": 299.0}
    with pytest.raises(KeyError):
        qc.reference_prices({**CFG, "products": ["Missing"]}, path)
