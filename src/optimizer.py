"""Day 4: commission-aware price optimizer.

    expected_profit_proxy(p) = S(p) x unit_profit(p)
    unit_profit(p)           = p - cost - Amazon fees(p) incl. GST - own courier cost (Self Ship)

S(p) is the hurdle model's sales proxy (src/demand.py) - an expected "bought last month" bucket
score from a cross-sectional snapshot. The expected profit proxy is therefore for COMPARING
prices for one product, not a forecast of rupees earned. Fees are exact (src/fees.py), so the
non-smooth fee schedule (jumps at Rs 300 / 500 / 1,000) shows up directly in the profit curve.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import demand as dm
from src import fees as fz

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "optimizer.yaml"
CATEGORY_STATS = ROOT / "data" / "processed" / "category_stats.parquet"


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------- grid ----
def price_grid(median: float, cfg: dict) -> np.ndarray:
    """Rupee prices from band_low x median to band_high x median.

    Step is Rs 1 when the band holds <= max_points prices, otherwise coarser; the fee thresholds
    (and Rs 1 either side) are always added so a jump is never stepped over.
    """
    g = cfg["grid"]
    lo, hi = max(1.0, math.ceil(g["band_low"] * median)), math.floor(g["band_high"] * median)
    if hi < lo:
        return np.array([float(lo)])
    step = max(1, math.ceil((hi - lo + 1) / g["max_points"]))
    pts = set(np.arange(lo, hi + 1, step, dtype=float))
    pts.add(float(hi))
    for t in g["threshold_prices"]:
        pts.update(x for x in (t - 1.0, float(t), t + 1.0) if lo <= x <= hi)
    return np.array(sorted(pts))


# ---------------------------------------------------------------- listing ----
@dataclass
class Listing:
    """One product to price. `features` holds what the demand model needs (category, median,
    reviews, ...); the rest drives fees and cost."""
    features: dict
    fee_category: str
    cost: float
    weight_g: float
    channel: str | None = None
    self_ship_cost: float = 0.0
    fee_kwargs: dict = field(default_factory=dict)


def build_category_stats(clean: pd.DataFrame) -> pd.DataFrame:
    """Per dataset category: median price, parent group, default official fee category.

    Used to create a NEW listing from just a category name (cold start). The default fee category
    is the most common one among listings mapped at category level (mixed buckets: overall mode).
    """
    rows = []
    for cat, g in clean[clean["sales_captured"]].groupby("categoryName"):
        mapped = g[g["fee_category_source"] == "category_map"]
        src = mapped if len(mapped) else g
        rows.append({
            "categoryName": cat, "english_name": g["english_name"].iloc[0],
            "parent_group": g["parent_group"].iloc[0], "median_price": float(g["price"].median()),
            "n_listings": len(g), "share_sold": float(g["sold"].mean()),
            "amazon_fee_category": src["amazon_fee_category"].mode().iloc[0],
        })
    return pd.DataFrame(rows)


def load_category_stats(path: Path = CATEGORY_STATS) -> pd.DataFrame:
    return pd.read_parquet(path)


def new_listing(category: str, cost: float, weight_g: float, stats: pd.DataFrame, cfg: dict,
                fee_category: str | None = None, channel: str | None = None,
                reviews: int | None = None, stars: float | None = None,
                list_price: float | None = None, self_ship_cost: float = 0.0, **fee_kwargs) -> Listing:
    """A listing for a seller with no history: model features come from category defaults."""
    m = stats[(stats["categoryName"] == category) | (stats["english_name"] == category)]
    if m.empty:
        raise KeyError(f"unknown category {category!r} (use a dataset or English category name)")
    s = m.iloc[0]
    d = cfg["new_listing_defaults"]
    reviews = d["reviews"] if reviews is None else reviews
    stars = d["stars"] if stars is None else stars
    list_price = d["list_price"] if list_price is None else list_price
    feats = {
        "categoryName": s["categoryName"], "parent_group": s["parent_group"],
        "category_median_price": s["median_price"], "listPrice": float(list_price),
        "has_list_price": list_price > 0, "stars": float(stars), "has_rating": stars > 0,
        "log_reviews": float(np.log1p(reviews)), "discount_depth": 0.0,
        "price": s["median_price"],
    }
    return Listing(feats, fee_category or s["amazon_fee_category"], cost, weight_g, channel,
                   self_ship_cost, fee_kwargs)


def listing_from_row(row: pd.Series, cost: float, weight_g: float, channel: str | None = None) -> Listing:
    """An EXISTING listing from the dataset (keeps its own reviews, rating, list price)."""
    keys = ["categoryName", "parent_group", "category_median_price", "listPrice", "has_list_price",
            "stars", "has_rating", "log_reviews", "discount_depth", "price"]
    return Listing({k: row[k] for k in keys}, row["amazon_fee_category"], cost, weight_g, channel)


# ------------------------------------------------------------ profit curve ----
def sales_proxy_curve(listing: Listing, model: dm.HurdleModel, grid: np.ndarray) -> np.ndarray:
    base = pd.DataFrame([listing.features] * len(grid))
    return model.sales_proxy(dm.at_price(base, grid))


def tilt(S: np.ndarray, grid: np.ndarray, ref_price: float, factor: float) -> np.ndarray:
    """Scale the price response: log S(p) - log S(ref) is multiplied by `factor`.

    factor 1.3 = 30% stronger response to price than the model says; 0.7 = 30% weaker.
    """
    if factor == 1.0:
        return S
    s_ref = np.interp(ref_price, grid, S)
    return s_ref * np.power(np.maximum(S, 1e-12) / max(s_ref, 1e-12), factor)


def scenario_sales(S_model: np.ndarray, grid: np.ndarray, anchor_price: float, elasticity: float) -> np.ndarray:
    """Assumed constant price response anchored on the model's sales level at `anchor_price`:
    S(p) = S_model(anchor) x (p / anchor) ^ elasticity."""
    s_anchor = float(np.interp(anchor_price, grid, S_model))
    return s_anchor * np.power(grid / anchor_price, elasticity)


def profit_curve(listing: Listing, S: np.ndarray, grid: np.ndarray, cfg: dict,
                 profile: fz.FeeProfile | None = None) -> pd.DataFrame:
    fees = fz.total_fees_array(grid, listing.fee_category, listing.weight_g, listing.channel,
                               profile, **listing.fee_kwargs)
    unit = grid - listing.cost - fees - listing.self_ship_cost
    c = cfg["constraints"]
    feasible = (unit >= c["min_unit_profit"]) & (unit / grid * 100 >= c["min_margin_pct"])
    return pd.DataFrame({"price": grid, "sales_proxy": S, "fees": fees, "unit_profit": unit,
                         "expected_profit": S * unit, "feasible": feasible})


def best_price(curve: pd.DataFrame) -> float | None:
    f = curve[curve["feasible"]]
    return None if f.empty else float(f.loc[f["expected_profit"].idxmax(), "price"])


def runner_ups(curve: pd.DataFrame, best: float, k: int = 3, min_gap_pct: float = 2.0) -> list[float]:
    """Next-best prices that are at least min_gap_pct away from each other and from the best."""
    f = curve[curve["feasible"]].sort_values("expected_profit", ascending=False)
    chosen = [best]
    for p in f["price"]:
        if all(abs(p - c) / c * 100 >= min_gap_pct for c in chosen):
            chosen.append(float(p))
        if len(chosen) > k:
            break
    return chosen[1:]


def nearest_threshold(price: float, thresholds: list[int]) -> dict:
    t = min(thresholds, key=lambda x: abs(price - x))
    return {"threshold": t, "distance": price - t}


# --------------------------------------------------------------- recommend ----
def recommend(listing: Listing, models: dict[str, dm.HurdleModel], cfg: dict | None = None,
              profile: fz.FeeProfile | None = None) -> dict:
    """Recommended price for one listing, with profit curve, runner-ups and uncertainty ranges."""
    cfg = cfg or load_config()
    profile = profile or fz.load_profile()
    median = float(listing.features["category_median_price"])
    grid = price_grid(median, cfg)
    primary = cfg["primary_model"]
    S0 = sales_proxy_curve(listing, models[primary], grid)
    curve = profit_curve(listing, S0, grid, cfg, profile)
    best = best_price(curve)
    out = {"grid_low": float(grid[0]), "grid_high": float(grid[-1]), "category_median_price": median,
           "fee_category": listing.fee_category, "curve": curve}
    if best is None:
        out.update(recommended_price=None, feasible=False,
                   message="No price in the search band covers cost + fees. Lower cost or widen the band.")
        return out

    row = curve.loc[curve["price"] == best].iloc[0]
    top = row["expected_profit"]
    near = curve[curve["feasible"] & (curve["expected_profit"] >= top * cfg["near_optimal_pct"] / 100)]

    # uncertainty: alternative models x price-response tilts
    alts = []
    for mname in cfg["uncertainty"]["models"]:
        if mname not in models:
            continue
        S = S0 if mname == primary else sales_proxy_curve(listing, models[mname], grid)
        for f in cfg["uncertainty"]["slope_factors"]:
            b = best_price(profit_curve(listing, tilt(S, grid, best, f), grid, cfg, profile))
            if b is not None:
                alts.append({"model": mname, "slope_factor": f, "best_price": b})
    alt_prices = [a["best_price"] for a in alts]

    b = fz.fee_breakdown(best, listing.fee_category, listing.weight_g, listing.channel, profile,
                         **listing.fee_kwargs)
    tol = cfg["band_edge_tolerance_pct"] / 100
    at_edge = best >= grid[-1] * (1 - tol) or best <= grid[0] * (1 + tol)

    # assumed price-response scenarios (model level at the median, assumed slope)
    scenarios = []
    for e in cfg["response_scenarios"]["elasticities"]:
        sc_curve = profit_curve(listing, scenario_sales(S0, grid, median, e), grid, cfg, profile)
        sb = best_price(sc_curve)
        if sb is None:
            continue
        srow = sc_curve.loc[sc_curve["price"] == sb].iloc[0]
        snear = sc_curve[sc_curve["feasible"] &
                         (sc_curve["expected_profit"] >= srow["expected_profit"] * cfg["near_optimal_pct"] / 100)]
        scenarios.append({
            "elasticity": e, "recommended_price": sb, "unit_profit": float(srow["unit_profit"]),
            "expected_profit_proxy": float(srow["expected_profit"]),
            "near_optimal_range": (float(snear["price"].min()), float(snear["price"].max())),
            "nearest_fee_threshold": nearest_threshold(sb, cfg["grid"]["threshold_prices"]),
            "curve": sc_curve,
        })

    out.update(
        feasible=True,
        at_band_edge=bool(at_edge),
        scenarios=scenarios,
        recommended_price=best,
        expected_profit_proxy=float(top),
        unit_profit=float(row["unit_profit"]),
        sales_proxy=float(row["sales_proxy"]),
        fee_breakdown={k: round(float(v), 2) for k, v in b.items()},
        runner_up_prices=runner_ups(curve, best),
        near_optimal_range=(float(near["price"].min()), float(near["price"].max())),
        uncertainty_range=(min(alt_prices), max(alt_prices)) if alt_prices else (best, best),
        uncertainty_detail=alts,
        nearest_fee_threshold=nearest_threshold(best, cfg["grid"]["threshold_prices"]),
    )
    return out
