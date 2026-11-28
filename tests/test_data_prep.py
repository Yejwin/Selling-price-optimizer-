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


def test_no_low_confidence_categories_remain():
    cmap = dp.load_category_map()
    assert (cmap["confidence"] != "low").all()


# ----------------------------------------------------------- title rules ----
RULES = dp.load_title_rules()


def rule_for(title, bucket="Amazon Fashion (storefront)"):
    hit = dp.match_title_rule(title, bucket, RULES["rules"])
    return hit["name"] if hit else None


@pytest.mark.parametrize("title, bucket, expected", [
    # watches: a watch whose title ends with its band type is still a watch
    ("एनालॉग यूनिसेक्स वॉच (मल्टीकलर डायल गोल्ड रंग का स्ट्रैप), पट्टा", "Amazon Fashion (storefront)", "watch"),
    ("22MM वॉच लेदर स्ट्रैप ColorFit अल्ट्रा", "Jewellery", "watch_accessory"),
    ("Noise ट्विस्ट ब्लूटूथ कॉलिंग स्मार्ट वॉच 1.38\"", "Mobiles & Accessories", "smartwatch"),
    # phones vs accessories
    ("Redmi Note 12 Pro 5G (गोमेद काला, 12GB RAM, 256GB स्टोरेज)", "Mobiles & Accessories", "mobile_phone"),
    ("Nokia 150 डुअल सिम प्रीमियम कीपैड फोन | रियर कैमरा", "Mobiles & Accessories", "mobile_phone"),
    ("SanDisk Extreme 128GB microSDXC, 190MB/s, स्मार्टफोन, एक्शन कैम", "Mobiles & Accessories", None),
    ("Fashionury Shockproof Clear iQOO Neo 6 5G Back Cover Case", "Mobiles & Accessories", None),
    # phone rule must not fire outside the mobile bucket
    ("ASUS गेमिंग डेस्कटॉप (16GB RAM/1TB)", "Gamezone (storefront)", "desktop"),
    # fine jewellery
    ("RANKA ज्वेलरी 24k (995) 4GM येलो गोल्ड कॉइन, कोई रत्न नहीं", "Accessories (jewellery-related)", "gold"),
    ("गोल्ड प्लेटेड भगवान गणेश पेंडेंट लॉकेट", "Amazon Fashion (storefront)", "fashion_jewellery"),
    ("999 शुद्ध सिल्वर लक्ष्मी गणेश सिक्का 5 ग्राम", "Accessories (jewellery-related)", "silver"),
    # German silver is an alloy and "plated" means non-precious -> fashion, NOT fine silver
    ("QPID जर्मन सिल्वर कॉइन 10 ग्राम सिल्वर प्लेटेड", "Accessories (jewellery-related)", "fashion_jewellery"),
    ("6.25 कैरेट जाम्बिया पन्ना स्टोन लैब प्रमाणित", "Accessories (jewellery-related)", "gemstone"),
    ("AVIROM पारदर्शी ज्वेलरी स्टोरेज ऑर्गनाइज़र", "Accessories (jewellery-related)", "jewellery_storage"),
    # footwear before gemstones: a shoe model called "Ruby" is a shoe
    ("महिला सॉफ्ट्राइड रूबी लक्स WN's वॉकिंग शू", "Amazon Fashion (storefront)", "footwear"),
    ("पुरुषों के लिए ज़िगज़ैग स्पोर्ट्स शूज़", "Amazon Fashion (storefront)", "footwear"),
    # apparel
    ("Cantaloupe ऑरेंज कॉटन सिल्क साड़ी ब्लाउज पीस के साथ", "Amazon Fashion (storefront)", "apparel_ethnic"),
    ("पुरुषों की स्लिम फिट टी-शर्ट", "Men's Clothing", "apparel_tshirt"),
    ("नेवी सिल्क टाई पॉकेट स्क्वायर मेटल कफ़लिंक सेट", "Amazon Fashion (storefront)", "apparel_accessory"),
    # Hindi word ending: "टाईट" (tight) must not count as "टाई" (tie); these are jeans
    ("महिलाओं के लिए टाईट फिट जींस", "Women's Fashion", "apparel_other"),
    ("महिलाओं के लिए टाईट फिट", "Women's Fashion", None),
    # wallets
    ("असली लेदर डॉक्यूमेंट होल्डर कैरी मल्टीपल पासपोर्ट", "Amazon Fashion (storefront)", "wallet"),
    # bucket-specific traps found in spot checks (generic words misfire in some buckets)
    ("KAPA Back Cover for Samsung Galaxy S21 FE, Ring Stand and Card Pocket", "Mobiles & Accessories", None),
    ("Pikkme Flip Cover Leather Finish | Card Pockets | Wallet Stand", "Mobiles & Accessories", None),
    ("Tukzer टेबलटॉप डेस्कटॉप टैबलेट मोबाइल स्टैंड होल्डर", "Mobiles & Accessories", None),
    ("Vemigon रग्ड आर्मर कवर केस Apple वॉच सीरीज़ 8 45mm", "Mobiles & Accessories", "watch_accessory"),
    ("NEXG 3 मुखी रुद्राक्ष ओरिजिनल सर्टिफाइड शुद्ध सिल्वर कैपिंग के साथ", "Accessories (jewellery-related)", None),
    ("All Stone 6 मुखी रुद्राक्ष सिल्वर कैप के साथ", "Accessories (jewellery-related)", None),
    ("Small रबर बैंड हेयर टाई पोनीटेल होल्डर लड़कियों के लिए", "Jewellery", None),
    ("Moxic आभूषण घड़ी हार के लिए यात्रा आभूषण आयोजक पु चमड़ा", "Accessories (jewellery-related)", "jewellery_storage"),
    ("Girls Clubs शू चार्म्स सिलिकॉन स्टिकर Crocs के लिए", "Jewellery", None),
])
def test_title_rules(title, bucket, expected):
    assert rule_for(title, bucket) == expected


def test_rule_buckets_exist_in_category_map():
    cmap = dp.load_category_map()
    assert set(RULES["buckets"]) <= set(cmap["english_name"])


def test_assign_fee_category_sources():
    df = pd.DataFrame({
        "asin": ["a", "b", "c"],
        "english_name": ["Mixed", "Mixed", "Plain"],
        "fee_category_draft": ["Default", "Default", "Shoes"],
    })
    hits = pd.DataFrame({"asin": ["a", "b"], "title_rule": ["watch", None],
                         "title_rule_fee_category": ["Watches", None]})
    out = dp.assign_fee_category(df, hits, buckets=["Mixed"])
    assert out["fee_category"].tolist() == ["Watches", "Default", "Shoes"]
    assert out["fee_category_source"].tolist() == ["title_rule", "bucket_default", "category_map"]


def test_amazon_fee_category_override_beats_crosswalk_except_for_title_rules():
    df = pd.DataFrame({
        "asin": ["a", "b", "c"],
        "fee_category": ["Shoes", "Shoes", "Watches"],
        "fee_category_source": ["category_map", "category_map", "title_rule"],
        "amazon_fee_category_override": ["Sports - Footwear", "", "Sports - Footwear"],
    })
    cw = pd.DataFrame({"fee_category_draft": ["Shoes", "Watches"],
                       "amazon_fee_category": ["Shoes", "Watches"], "confidence": ["high", "high"]})
    out = dp.assign_amazon_fee_category(df, cw)
    assert out["amazon_fee_category"].tolist() == ["Sports - Footwear", "Shoes", "Watches"]


def test_crosswalk_and_overrides_use_real_official_names():
    from src import fees
    official = set(fees.load_profile().referral)
    cw = dp.load_crosswalk()
    assert set(cw["amazon_fee_category"]) <= official
    cmap = dp.load_category_map()
    ov = set(cmap["amazon_fee_category_override"].dropna()) - {""}
    assert ov <= official
    drafts = set(cmap["fee_category_draft"]) | {r["fee_category"] for r in RULES["rules"]}
    assert drafts <= set(cw["fee_category_draft"])


def test_price_groups_split_mixed_buckets_only_when_large_enough():
    # Bucket M: 3 watches at 100 (rule 'watch') + 3 sarees at 1000 (rule 'apparel_ethnic') + 1 unmatched at 500
    df = pd.DataFrame({
        "asin": list("abcdefg"),
        "categoryName": ["M"] * 7,
        "title_rule": ["watch"] * 3 + ["apparel_ethnic"] * 3 + [None],
        "price": [100, 100, 100, 1000, 1000, 1000, 500],
    })
    out = dp.apply_price_groups(df, min_size=3)
    assert out.loc[0, "price_group"] == "M | watch"
    assert out.loc[0, "rel_price"] == pytest.approx(1.0)        # 100 vs watch median 100, not bucket median 500
    assert out.loc[6, "price_group"] == "M"                      # unmatched -> bucket
    small = dp.apply_price_groups(df, min_size=4)               # groups of 3 too small -> fall back
    assert set(small["price_group"]) == {"M"}


def test_attach_category_map_keeps_row_count():
    df = dp.add_features(make([("a", "C", 100, 0, 0), ("b", "Unknown", 100, 0, 0)]))
    cmap = pd.DataFrame({"dataset_category": ["C"], "english_name": ["See"], "parent_group": ["P"],
                         "fee_category_draft": ["F"], "confidence": ["high"]})
    out = dp.attach_category_map(df, cmap)
    assert len(out) == 2
    assert out["english_name"].isna().tolist() == [False, True]
