"""Fee calculator tests. Every expected value is hand-computed from the official tables
(config/fees_amazon_in.yaml + config/fees_amazon_in_referral.yaml); the arithmetic is in the
comment next to each case. "PAGE EXAMPLE" = a worked example printed on Amazon's fee page.

Defaults: channel FC, STEP level Standard, region National, no shipping charged to the buyer.
"""
import pytest

from src import fees

P = fees.load_profile()


# ------------------------------------------------------------- referral fee ----
@pytest.mark.parametrize("category, price, expected", [
    ("Grocery - Dried fruits and nuts", 750, 0.0),          # PAGE EXAMPLE: 750 x 0%
    ("Apparel - Baby", 1450, 101.5),                         # PAGE EXAMPLE: 1450 x 7%
    ("Shoes", 1000, 0.0),                                    # <= 1,000 -> 0%
    ("Shoes", 1001, 80.08),                                  # > 1,000 -> 8% of WHOLE price: 1001 x 0.08
    ("Fashion Jewellery", 1200, 270.0),                      # 1200 x 22.5%
    ("Books", 250, 0.0),                                     # <= 250 -> 0%
    ("Books", 251, 5.02),                                    # 251 x 2%
    ("Books", 501, 20.04),                                   # 501 x 4%
    ("Mattresses", 500, 127.5),                              # 500 x 25.5% (a HIGH rate in the lowest band)
    ("Mattresses", 501, 0.0),                                # 501-1,000 -> 0%
    ("Laptops", 50000, 3000.0),                              # flat 6%
    ("Automotive - Tyres & Rims", 2000, 140.0),              # current rate (from June 10, 2026) 7%, not old 3%
])
def test_referral_fee(category, price, expected):
    assert fees.referral_fee(price, category, P) == pytest.approx(expected)


def test_referral_is_charged_on_whole_price_not_marginal():
    # If it were marginal, Rs 1,001 would pay 8% of only Rs 1 = 0.08.
    assert fees.referral_fee(1001, "Shoes", P) == pytest.approx(1001 * 0.08)


# --------------------------------------------------------------- closing fee ----
@pytest.mark.parametrize("category, price, expected", [
    ("Grocery and Gourmet - Beverages", 249, 27),   # PAGE EXAMPLE: Group #, 0-300 -> 27
    ("Apparel - Shorts", 450, 15),                  # PAGE EXAMPLE: Group D, 301-500 -> 15
    ("Shoes", 300, 27),                             # Group #  (0-300, edge inclusive)
    ("Shoes", 301, 23),                             # Group ## (301-500)
    ("Shoes", 500, 23),                             # Group ## (edge inclusive)
    ("Shoes", 501, 30),                             # 501-1000 flat 30
    ("Shoes", 1000, 30),                            # edge inclusive
    ("Shoes", 1001, 55),                            # above 1000, standard
    ("Refrigerators", 1001, 75),                    # above 1000, "select" (*) category
    ("Fashion Jewellery", 299, 14),                 # Group B
    ("Fashion Jewellery", 450, 15),                 # Group D
    ("Apparel - Shorts", 250, 21),                  # Group A
])
def test_closing_fee_fc(category, price, expected):
    assert fees.closing_fee(price, category, "FC", P) == expected


def test_closing_fee_uses_price_including_shipping():
    # 290 + 20 shipping = 310 -> 301-500 band (Group ## for Shoes) = 23 instead of 27
    assert fees.closing_fee(290, "Shoes", "FC", P, shipping_charged=20) == 23


@pytest.mark.parametrize("channel, price, expected", [
    ("easy_ship", 299, 2),    # PAGE EXAMPLE: Sandals Rs 299
    ("easy_ship", 450, 23),   # PAGE EXAMPLE: Sandals Rs 450
    ("easy_ship", 800, 48),
    ("easy_ship", 1500, 79),
    ("self_ship", 299, 20),   # PAGE EXAMPLE: Face wash Rs 299
    ("self_ship", 499, 26),   # PAGE EXAMPLE: Shirt Rs 499
    ("self_ship", 1001, 101),
])
def test_closing_fee_other_channels(channel, price, expected):
    assert fees.closing_fee(price, "Shoes", channel, P) == expected


# ------------------------------------------------------ weight handling fee ----
@pytest.mark.parametrize("channel, weight_g, step, region, expected", [
    ("FC", 700, "standard", "regional", 54),     # PAGE EXAMPLE: 700 g book, regional (500 g-1 kg)
    ("easy_ship", 350, "standard", None, 55),    # PAGE EXAMPLE: 350 g headphone, first 500 g
    ("easy_ship", 3500, "standard", None, 180),  # PAGE EXAMPLE: 112 + 34 + 34 (3.5 kg -> 2 started kg after 2 kg)
    ("FC", 100, "standard", "national", 65),     # below 500 g minimum -> first 500 g
    ("FC", 2000, "standard", "national", 122),   # 1-2 kg edge
    ("FC", 2010, "standard", "national", 156),   # 122 + 34 x 1 started kg
    ("FC", 6200, "standard", "national", 260),   # 122 + 34 x 3 (kg 2-5) + 18 x 2 (5.2 kg -> 2 started kg)
    ("FC", 700, "basic", "national", 89),        # STEP level changes the fee
    ("self_ship", 5000, "standard", None, 0),    # seller pays own courier
])
def test_weight_handling_fee(channel, weight_g, step, region, expected):
    assert fees.weight_handling_fee(weight_g, channel, P, step, region) == expected


def test_volumetric_weight_used_when_higher():
    # 30 x 20 x 10 cm / 5000 = 1.2 kg > 0.3 kg actual -> 1-2 kg slab = 122 (FC standard national)
    assert fees.chargeable_weight_kg(300, (30, 20, 10)) == pytest.approx(1.2)
    assert fees.weight_handling_fee(300, "FC", P, dims_cm=(30, 20, 10)) == 122


def test_heavy_bulky_fc():
    # 25 kg > 22.5 kg -> heavy & bulky. Standard national: 300 + 18 x (25 - 12) = 534
    assert fees.is_heavy_bulky(25000)
    assert fees.weight_handling_fee(25000, "FC", P) == 534
    # 27 kg: 300 + 18 x 13 + 12 x 2 = 558
    assert fees.weight_handling_fee(27000, "FC", P) == 558


@pytest.mark.parametrize("weight_g, expected", [
    (800, 17),     # up to 1 kg
    (1500, 22),    # 17 + 5 x 1 started kg
    (5000, 37),    # 17 + 5 x 4
    (12000, 41),   # 17 + 5 x 4 + 2 x 2 (7 kg above 5 -> 2 started 5-kg blocks)
])
def test_pick_and_pack_fc(weight_g, expected):
    assert fees.pick_and_pack_fee(weight_g, "FC", P) == expected


def test_pick_and_pack_only_for_fc():
    assert fees.pick_and_pack_fee(800, "easy_ship", P) == 0


# ------------------------------------------------------ totals & net profit ----
def test_fee_breakdown_and_profit_below_threshold():
    # Shoes, Rs 999, 600 g, FC standard national:
    # referral 0 + closing 30 + weight 85 (500 g-1 kg) + pick&pack 17 = 132 ; x 1.18 = 155.76
    b = fees.fee_breakdown(999, "Shoes", 600, "FC", P)
    assert (b["referral"], b["closing"], b["weight_handling"], b["pick_and_pack"]) == (0, 30, 85, 17)
    assert b["total_fees"] == pytest.approx(155.76)
    # profit = 999 - 500 - 155.76 = 343.24
    assert fees.net_profit_per_unit(999, 500, "Shoes", 600, "FC", P) == pytest.approx(343.24)


def test_threshold_cliff_raising_price_by_2_loses_profit():
    # Rs 1,001: referral 80.08 + closing 55 + 85 + 17 = 237.08 ; x 1.18 = 279.7544
    # profit = 1001 - 500 - 279.7544 = 221.2456  (vs 343.24 at Rs 999)
    hi = fees.net_profit_per_unit(1001, 500, "Shoes", 600, "FC", P)
    lo = fees.net_profit_per_unit(999, 500, "Shoes", 600, "FC", P)
    assert hi == pytest.approx(221.2456)
    assert lo - hi == pytest.approx(121.9944)


def test_self_ship_profit_includes_own_courier_cost():
    # Shoes Rs 450 self ship: referral 0 + closing 26 -> x 1.18 = 30.68 ; courier 60
    # profit = 450 - 200 - 30.68 - 60 = 159.32
    assert fees.net_profit_per_unit(450, 200, "Shoes", 600, "self_ship", P,
                                    self_ship_cost=60) == pytest.approx(159.32)


def test_gst_switch():
    # default (brief): 132 x 1.18 = 155.76 ; input-tax-credit case: 132, profit 999 - 500 - 132 = 367
    assert fees.fee_breakdown(999, "Shoes", 600, "FC", P)["total_fees"] == pytest.approx(155.76)
    b = fees.fee_breakdown(999, "Shoes", 600, "FC", P, include_gst=False)
    assert (b["gst"], b["total_fees"]) == (0.0, pytest.approx(132))
    assert fees.net_profit_per_unit(999, 500, "Shoes", 600, "FC", P, include_gst=False) == pytest.approx(367)


def test_storage_fee_fc():
    # 0.1 cubic foot for 2 months -> 0.2 x 50 = 10 ; added to fees before GST
    b = fees.fee_breakdown(999, "Shoes", 600, "FC", P, storage_cubic_feet_months=0.2)
    assert b["storage"] == pytest.approx(10)
    assert b["total_fees"] == pytest.approx((132 + 10) * 1.18)


# ------------------------------------------------------- vectorised version ----
@pytest.mark.parametrize("category, channel, weight_g, gst", [
    ("Shoes", "FC", 600, True),
    ("Fashion Jewellery", "FC", 100, True),
    ("Books", "easy_ship", 700, True),
    ("Mattresses", "self_ship", 3000, False),
    ("Refrigerators", "FC", 30000, True),            # heavy & bulky, Rs 75 closing above 1000
    ("Tablets (including Graphic Tablets)", "FC", 450, True),
])
def test_total_fees_array_matches_scalar(category, channel, weight_g, gst):
    import numpy as np
    prices = np.r_[np.arange(1, 1600, 1.0), [299.5, 300.25, 500.5, 1000.5, 12000, 20001, 60000]]
    vec = fees.total_fees_array(prices, category, weight_g, channel, P, include_gst=gst)
    scalar = [fees.fee_breakdown(p, category, weight_g, channel, P, include_gst=gst)["total_fees"] for p in prices]
    assert vec == pytest.approx(scalar)


# --------------------------------------------------------------- validation ----
def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        fees.referral_fee(0, "Shoes", P)
    with pytest.raises(KeyError):
        fees.referral_fee(100, "Not a real category", P)
    with pytest.raises(ValueError):
        fees.closing_fee(100, "Shoes", "carrier_pigeon", P)
    with pytest.raises(ValueError):
        fees.weight_handling_fee(-5, "FC", P)


def test_every_referral_category_has_valid_bands_and_groups():
    for name, row in P.referral.items():
        bands = row["bands"]
        assert bands[-1]["up_to"] is None, name
        uppers = [b["up_to"] for b in bands[:-1]]
        assert uppers == sorted(uppers), name
        assert all(0 <= b["pct"] <= 100 for b in bands), name
        assert row["closing_group_0_300"] in {"#", "A", "B"}, name
        assert row["closing_group_301_500"] in {"##", "C", "D"}, name
