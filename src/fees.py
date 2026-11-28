"""Amazon India seller fee calculator (pure functions, all numbers from config).

Fee components per unit sold (all EXCLUDE GST; 18% GST is added on the total):
  referral       price x pct of the band the WHOLE price falls in (not marginal)
  closing        flat Rs by price band (price INCLUDING shipping charged), channel and,
                 for FC, the category's closing-fee group
  weight_handling  shipping fee by chargeable weight, channel, STEP level and region
  pick_and_pack  FC only, by weight
  storage        FC only, optional (cubic feet x months)

net_profit_per_unit = price - cost - (sum of fees) x (1 + GST) - self_ship_cost

Sources: config/fees_amazon_in.yaml (hand-transcribed images + page text) and
config/fees_amazon_in_referral.yaml (generated from page text by src/fee_page_parser.py).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
FEES_PATH = ROOT / "config" / "fees_amazon_in.yaml"

CHANNELS = ("FC", "easy_ship", "self_ship")
STEP_LEVELS = ("premium_advanced", "standard", "basic")
REGIONS = ("local", "regional", "national")

# Heavy & Bulky thresholds (page text)
HB_MAX_WEIGHT_KG = 22.5
HB_MAX_SIDE_CM = 183
HB_MAX_GIRTH_CM = 300
VOLUMETRIC_DIVISOR = 5000      # kg = L x B x H (cm) / 5000
MIN_CHARGEABLE_KG = 0.5


@dataclass(frozen=True)
class FeeProfile:
    gst_pct: float
    referral: dict            # official category name -> row (bands + closing groups)
    closing: dict
    weight_handling: dict
    pick_and_pack: dict
    storage: dict
    defaults: dict


def load_profile(path: Path = FEES_PATH) -> FeeProfile:
    return _load_profile_cached(str(path))


@lru_cache(maxsize=4)
def _load_profile_cached(path: str) -> FeeProfile:
    p = Path(path)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    ref = yaml.safe_load((ROOT / cfg["referral_file"]).read_text(encoding="utf-8"))
    return FeeProfile(
        gst_pct=float(cfg["gst_on_fees_pct"]),
        referral={r["category"]: r for r in ref["referral"]},
        closing=cfg["closing_fee"],
        weight_handling=cfg["weight_handling"],
        pick_and_pack=cfg["pick_and_pack"],
        storage=cfg["storage"],
        defaults=cfg["defaults"],
    )


# --------------------------------------------------------------- helpers ----
def _check_price(price: float) -> None:
    if not (price > 0 and math.isfinite(price)):
        raise ValueError(f"price must be a positive number, got {price!r}")


def _check_channel(channel: str) -> None:
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel!r}; expected one of {CHANNELS}")


def _band_lookup(value: float, bands: list[dict], key: str):
    """Bands are [{up_to: X|None, <key>: v}] with inclusive upper edges, ascending."""
    for b in bands:
        if b["up_to"] is None or value <= b["up_to"]:
            return b[key]
    raise ValueError(f"no band for value {value}")  # unreachable if last band is unbounded


def _referral_row(fee_category: str, profile: FeeProfile) -> dict:
    try:
        return profile.referral[fee_category]
    except KeyError:
        raise KeyError(
            f"unknown Amazon fee category {fee_category!r}; use an exact name from "
            "config/fees_amazon_in_referral.yaml"
        ) from None


# ---------------------------------------------------------------- referral ----
def referral_pct(price: float, fee_category: str, profile: FeeProfile) -> float:
    _check_price(price)
    return float(_band_lookup(price, _referral_row(fee_category, profile)["bands"], "pct"))


def referral_fee(price: float, fee_category: str, profile: FeeProfile) -> float:
    """WHOLE price x the band's rate (page example: Rs 1,450 x 7% = Rs 101.5)."""
    return price * referral_pct(price, fee_category, profile) / 100.0


# ----------------------------------------------------------------- closing ----
def closing_fee(price: float, fee_category: str, channel: str, profile: FeeProfile,
                shipping_charged: float | None = None) -> float:
    """Closing fee bands use item price INCLUDING shipping charged to the customer."""
    _check_price(price)
    _check_channel(channel)
    ship = profile.defaults["shipping_charged_to_customer"] if shipping_charged is None else shipping_charged
    p = price + ship
    cfg = profile.closing[channel]
    if channel != "FC":
        return float(_band_lookup(p, cfg["all_categories"], "fee"))
    row = _referral_row(fee_category, profile)
    if p <= 300:
        return float(cfg["groups"][row["closing_group_0_300"]])
    if p <= 500:
        return float(cfg["groups"][row["closing_group_301_500"]])
    if p <= 1000:
        return float(cfg["band_501_1000"])
    return float(cfg["above_1000_select"] if row["closing_above_1000_select"] else cfg["above_1000_standard"])


# ---------------------------------------------------------------- shipping ----
def chargeable_weight_kg(weight_g: float, dims_cm: tuple[float, float, float] | None = None) -> float:
    """Higher of actual and volumetric weight, with the 500 g minimum (page text)."""
    if weight_g is None or weight_g <= 0:
        raise ValueError(f"weight_g must be positive, got {weight_g!r}")
    kg = weight_g / 1000.0
    if dims_cm is not None:
        l, b, h = dims_cm
        kg = max(kg, l * b * h / VOLUMETRIC_DIVISOR)
    return max(kg, MIN_CHARGEABLE_KG)


def is_heavy_bulky(weight_g: float, dims_cm: tuple[float, float, float] | None = None) -> bool:
    """Weight/size criteria only. Some categories (fridges, TVs, large furniture...) are Heavy &
    Bulky by category on the page; pass heavy_bulky=True explicitly for those."""
    if weight_g / 1000.0 > HB_MAX_WEIGHT_KG:
        return True
    if dims_cm is not None:
        l, w, h = sorted(dims_cm, reverse=True)
        if l > HB_MAX_SIDE_CM or l + 2 * (w + h) > HB_MAX_GIRTH_CM:
            return True
    return False


def _standard_slab_fee(kg: float, s: dict) -> float:
    """first 500 g | 500 g-1 kg | 1-2 kg | + per started kg up to 5 kg | + per started kg above 5 kg."""
    if kg <= 0.5:
        return s["first_500g"]
    if kg <= 1:
        return s["to_1kg"]
    if kg <= 2:
        return s["to_2kg"]
    if kg <= 5:
        return s["to_2kg"] + s["per_kg_2_to_5"] * math.ceil(round(kg - 2, 9))
    return s["to_2kg"] + 3 * s["per_kg_2_to_5"] + s["per_kg_above_5"] * math.ceil(round(kg - 5, 9))


def weight_handling_fee(weight_g: float, channel: str, profile: FeeProfile,
                        step_level: str | None = None, region: str | None = None,
                        dims_cm: tuple[float, float, float] | None = None,
                        heavy_bulky: bool | None = None) -> float:
    _check_channel(channel)
    if channel == "self_ship":
        return 0.0
    step = step_level or profile.defaults["step_level"]
    reg = region or profile.defaults["region"]
    if step not in STEP_LEVELS:
        raise ValueError(f"unknown STEP level {step!r}")
    kg = chargeable_weight_kg(weight_g, dims_cm)
    hb = is_heavy_bulky(weight_g, dims_cm) if heavy_bulky is None else heavy_bulky
    cfg = profile.weight_handling[channel]

    if channel == "easy_ship":
        if hb:
            raise NotImplementedError("Easy Ship heavy & bulky fees are not in the config")
        return float(_standard_slab_fee(kg, cfg["standard_size"][step]))

    # FC
    if hb:
        h = cfg["heavy_bulky"]
        if reg not in REGIONS:
            raise ValueError(f"unknown region {reg!r}")
        fee = h["first_12kg"][step][reg]
        if kg > 12:
            fee += h["per_kg_12_to_25"][reg] * math.ceil(round(min(kg, 25) - 12, 9))
        if kg > 25:
            fee += h["per_kg_above_25"][reg] * math.ceil(round(kg - 25, 9))
        return float(fee)
    if reg not in ("regional", "national"):
        raise ValueError("FC standard-size fees exist only for 'regional' and 'national'")
    return float(_standard_slab_fee(kg, cfg["standard_size"][step][reg]))


def pick_and_pack_fee(weight_g: float, channel: str, profile: FeeProfile,
                      heavy_bulky: bool = False) -> float:
    """FC only: Rs 17 up to 1 kg, + Rs 5 per additional kg up to 5 kg, + Rs 2 per additional 5 kg."""
    _check_channel(channel)
    if channel != "FC":
        return 0.0
    p = profile.pick_and_pack
    if heavy_bulky:
        return float(p["heavy_bulky_per_unit"])
    kg = max(weight_g / 1000.0, 0)
    fee = p["standard_first_kg"]
    if kg > 1:
        fee += p["standard_per_kg_1_to_5"] * math.ceil(round(min(kg, 5) - 1, 9))
    if kg > 5:
        fee += p["standard_per_5kg_above_5"] * math.ceil(round((kg - 5) / 5, 9))
    return float(fee)


def storage_fee(cubic_feet_months: float, channel: str, profile: FeeProfile) -> float:
    """FC only: Rs 50 per cubic foot per month, allocated per unit by the caller."""
    _check_channel(channel)
    return 0.0 if channel != "FC" else cubic_feet_months * profile.storage["per_cubic_foot_per_month"]


# --------------------------------------------------------------- totals ----
def fee_breakdown(price: float, fee_category: str, weight_g: float, channel: str | None = None,
                  profile: FeeProfile | None = None, *, step_level: str | None = None,
                  region: str | None = None, dims_cm: tuple[float, float, float] | None = None,
                  heavy_bulky: bool | None = None, shipping_charged: float | None = None,
                  storage_cubic_feet_months: float = 0.0,
                  include_gst: bool | None = None) -> dict:
    """All fee components for one unit, before and after GST.

    include_gst: add GST on fees (default from config `defaults.include_gst_on_fees`, true =
    brief's conservative formula). False models a GST-registered seller who claims the GST on
    Amazon's fees back as input tax credit; `gst` is then reported as 0.
    """
    profile = profile or load_profile()
    channel = channel or profile.defaults["channel"]
    hb = is_heavy_bulky(weight_g, dims_cm) if heavy_bulky is None else heavy_bulky
    parts = {
        "referral": referral_fee(price, fee_category, profile),
        "closing": closing_fee(price, fee_category, channel, profile, shipping_charged),
        "weight_handling": weight_handling_fee(weight_g, channel, profile, step_level, region, dims_cm, hb),
        "pick_and_pack": pick_and_pack_fee(weight_g, channel, profile, hb),
        "storage": storage_fee(storage_cubic_feet_months, channel, profile),
    }
    fees_ex_gst = sum(parts.values())
    if include_gst is None:
        include_gst = bool(profile.defaults.get("include_gst_on_fees", True))
    gst = fees_ex_gst * profile.gst_pct / 100.0 if include_gst else 0.0
    return {**parts, "fees_ex_gst": fees_ex_gst, "gst": gst, "total_fees": fees_ex_gst + gst,
            "referral_pct": referral_pct(price, fee_category, profile)}


def net_profit_per_unit(price: float, cost: float, fee_category: str, weight_g: float,
                        channel: str | None = None, profile: FeeProfile | None = None,
                        *, self_ship_cost: float = 0.0, **kwargs) -> float:
    """price - cost - Amazon fees incl. GST - own courier cost (Self Ship only).

    `price` is what the seller receives from the buyer for the item; the seller's own output GST
    on the sale is not modelled (see README limitations).
    """
    b = fee_breakdown(price, fee_category, weight_g, channel, profile, **kwargs)
    return price - cost - b["total_fees"] - self_ship_cost


def total_fees_array(prices, fee_category: str, weight_g: float, channel: str | None = None,
                     profile: FeeProfile | None = None, *, step_level: str | None = None,
                     region: str | None = None, dims_cm=None, heavy_bulky: bool | None = None,
                     shipping_charged: float | None = None, include_gst: bool | None = None) -> np.ndarray:
    """Vectorised total fees (incl. GST if enabled) for many prices of ONE product.

    Same rules as fee_breakdown (tested to match it exactly); used by the optimizer's price grid.
    """
    profile = profile or load_profile()
    channel = channel or profile.defaults["channel"]
    _check_channel(channel)
    p = np.asarray(prices, dtype=float)
    if (p <= 0).any():
        raise ValueError("prices must be positive")
    row = _referral_row(fee_category, profile)

    # referral: whole price x rate of the band containing the price (upper edges inclusive)
    edges = np.array([b["up_to"] for b in row["bands"][:-1]], dtype=float)
    pcts = np.array([b["pct"] for b in row["bands"]], dtype=float)
    referral = p * pcts[np.searchsorted(edges, p, side="left")] / 100.0

    # closing: bands on price incl. shipping
    ship = profile.defaults["shipping_charged_to_customer"] if shipping_charged is None else shipping_charged
    pc = p + ship
    cfg = profile.closing[channel]
    if channel == "FC":
        gr = cfg["groups"]
        high = cfg["above_1000_select"] if row["closing_above_1000_select"] else cfg["above_1000_standard"]
        closing = np.select([pc <= 300, pc <= 500, pc <= 1000],
                            [gr[row["closing_group_0_300"]], gr[row["closing_group_301_500"]], cfg["band_501_1000"]],
                            default=high).astype(float)
    else:
        bands = cfg["all_categories"]
        e = np.array([b["up_to"] for b in bands[:-1]], dtype=float)
        f = np.array([b["fee"] for b in bands], dtype=float)
        closing = f[np.searchsorted(e, pc, side="left")]

    # weight-based fees do not depend on price
    hb = is_heavy_bulky(weight_g, dims_cm) if heavy_bulky is None else heavy_bulky
    fixed = (weight_handling_fee(weight_g, channel, profile, step_level, region, dims_cm, hb)
             + pick_and_pack_fee(weight_g, channel, profile, hb))
    ex_gst = referral + closing + fixed
    if include_gst is None:
        include_gst = bool(profile.defaults.get("include_gst_on_fees", True))
    return ex_gst * (1 + profile.gst_pct / 100.0) if include_gst else ex_gst


# ---------------------------------------------------------------- report ----
REPORT_PRICES = [199, 299, 300, 301, 499, 500, 501, 999, 1000, 1001, 1499]
REPORT_EXAMPLES = [  # (official fee category, weight_g) - illustrative products, not from the data
    ("Shoes", 600),
    ("Fashion Jewellery", 100),
    ("Apparel - Men's T-shirts (except Polos, Tank tops and full sleeve tops)", 250),
]


def report(profile: FeeProfile | None = None) -> str:
    from src.results import md_table

    profile = profile or load_profile()
    d = profile.defaults
    lines = [
        "## Amazon India fees (`python -m src.fees`)",
        "",
        f"Defaults: channel {d['channel']}, STEP level {d['step_level']}, region {d['region']}, "
        f"no shipping charged to buyer; GST {profile.gst_pct:g}% on all fees. Source: official fee page "
        "(2026-11-28); image tables transcribed by hand (see `config/fees_amazon_in.yaml`).",
        "",
        f"Official referral-fee categories parsed: {len(profile.referral)}",
    ]
    for cat, w in REPORT_EXAMPLES:
        rows = []
        for p in REPORT_PRICES:
            b = fee_breakdown(p, cat, w, profile=profile)
            rows.append({
                "price": p, "referral %": f"{b['referral_pct']:g}", "referral": f"{b['referral']:.2f}",
                "closing": f"{b['closing']:.0f}", "weight": f"{b['weight_handling']:.0f}",
                "pick&pack": f"{b['pick_and_pack']:.0f}", "total incl. GST": f"{b['total_fees']:.2f}",
                "fees % of price": f"{b['total_fees'] / p:.1%}",
            })
        lines += ["", f"### {cat}, {w} g", md_table(rows)]
    lines += [
        "",
        "Fees jump at Rs 300 / 500 / 1,000: the referral rate applies to the whole price once a "
        "threshold is crossed, and the closing fee changes band.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    from src.results import write_section

    write_section("fees", report())
    print("Updated docs/results.md (section: fees)")
