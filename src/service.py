"""Shared application layer used by BOTH the FastAPI service and the Streamlit app.

Loads the small runtime artifacts once (artifacts/, see src/export_artifacts.py) and turns the
optimizer / simulator results into plain JSON-safe dicts, with confidence labels and limitations
attached to every response so no screen or API client can show a number without its caveats.
"""
from __future__ import annotations

import copy
import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import demand as dm
from src import fees as fz
from src import optimizer as op
from src import simulator_qc as qc

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"

LIMITATIONS_ECOMMERCE = [
    "Sales proxy is estimated from a single cross-sectional Amazon India listings snapshot (about early 2024): "
    "price relationships are associations, not causal effects, and not an elasticity.",
    "The data-only price response is weak (confounding pulls it toward zero), so data-only optima often sit at "
    "the 1.6x-median cap; the assumed-response scenarios (-1.5 / -2.5 / -4) are assumptions, not estimates.",
    "Expected profit is a model-estimated PROXY for comparing prices of one product, not a forecast of rupees "
    "earned. No live price experiments; no real users or sellers.",
    "Fees follow Amazon India's published fee page (accessed 2026-11-28; image tables transcribed by hand). "
    "The category-to-fee mapping is approximate. Fee schedules change - verify before use.",
]
LIMITATIONS_QC = [
    "Scenario analysis under stated assumptions only: there is no public quick-commerce data and no official "
    "rate card. Commissions and per-unit fees are third-party estimates; mid values are assumptions.",
    "Demand response is an assumed constant sensitivity; the low value (-0.5) comes from the Amazon model, "
    "mid/high are widened assumptions. No accuracy metrics exist for this segment.",
    "Fee items with no figure found are not modelled (see config/fees_quickcommerce_assumptions.yaml).",
]


# ------------------------------------------------------------------ loading ----
@lru_cache(maxsize=1)
def load_models() -> dict:
    return joblib.load(ARTIFACTS / "models.joblib")["models"]


@lru_cache(maxsize=1)
def load_stats() -> pd.DataFrame:
    return pd.read_parquet(ARTIFACTS / "category_stats.parquet")


def _clean(x):
    """Make results JSON-safe: numpy -> python, NaN/inf -> None, tuples -> lists."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 4)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def health() -> dict:
    models = load_models()
    return {"status": "ok", "models": list(models), "categories": int(len(load_stats()))}


def list_categories() -> list[dict]:
    s = load_stats().sort_values("english_name")
    return _clean([{"category": r.english_name, "dataset_category": r.categoryName,
                    "median_price": r.median_price, "default_fee_category": r.amazon_fee_category,
                    "share_sold_50plus": r.share_sold, "listings": r.n_listings}
                   for r in s.itertuples()])


def list_fee_categories() -> list[str]:
    return sorted(fz.load_profile().referral)


# --------------------------------------------------------------- e-commerce ----
def _profit_at(listing: op.Listing, price: float, S_model_at_median: float, model,
               elasticity: float | None, profile) -> dict:
    """Unit profit and expected profit proxy at one price (data-only if elasticity is None)."""
    fees = float(fz.total_fees_array([price], listing.fee_category, listing.weight_g, listing.channel,
                                     profile, **listing.fee_kwargs)[0])
    unit = price - listing.cost - fees - listing.self_ship_cost
    if elasticity is None:
        S = float(model.sales_proxy(dm.at_price(pd.DataFrame([listing.features]), [price]))[0])
    else:
        S = S_model_at_median * (price / listing.features["category_median_price"]) ** elasticity
    return {"price": price, "unit_profit": unit, "expected_profit_proxy": S * unit}


def recommend_ecommerce(category: str, cost: float, weight_g: float, channel: str = "FC", *,
                        current_price: float | None = None, stars: float | None = None,
                        reviews: int | None = None, list_price: float | None = None,
                        fee_category: str | None = None, self_ship_cost: float = 0.0,
                        step_level: str | None = None, region: str | None = None,
                        include_gst: bool | None = None) -> dict:
    cfg, profile, models = op.load_config(), fz.load_profile(), load_models()
    fee_kwargs = {k: v for k, v in {"step_level": step_level, "region": region,
                                    "include_gst": include_gst}.items() if v is not None}
    listing = op.new_listing(category, cost, weight_g, load_stats(), cfg, fee_category=fee_category,
                             channel=channel, reviews=reviews, stars=stars, list_price=list_price,
                             self_ship_cost=self_ship_cost, **fee_kwargs)
    r = op.recommend(listing, models, cfg, profile)

    curve = r["curve"][["price", "sales_proxy", "fees", "unit_profit", "expected_profit", "feasible"]].rename(
        columns={"expected_profit": "expected_profit_data_only"})
    for s in r.get("scenarios", []):
        curve[f"expected_profit_assumed_{s['elasticity']:g}"] = s["curve"]["expected_profit"].to_numpy()

    out = {
        "segment": "ecommerce_amazon_in",
        "confidence": "estimated from data (sales proxy) + official fee schedule; scenarios are assumed",
        "inputs": {"category": category, "cost": cost, "weight_g": weight_g, "channel": channel or "FC",
                   "reviews": reviews, "stars": stars, "list_price": list_price,
                   "fee_category": r["fee_category"], "current_price": current_price},
        "category_median_price": r["category_median_price"],
        "search_band": [r["grid_low"], r["grid_high"]],
        "feasible": r["feasible"],
        "limitations": LIMITATIONS_ECOMMERCE,
    }
    if not r["feasible"]:
        out["message"] = r["message"]
        out["profit_curve"] = curve.to_dict("records")
        return _clean(out)

    out["data_only"] = {
        "recommended_price": r["recommended_price"], "unit_profit": r["unit_profit"],
        "expected_profit_proxy": r["expected_profit_proxy"], "at_band_edge": r["at_band_edge"],
        "near_optimal_range": r["near_optimal_range"], "runner_up_prices": r["runner_up_prices"],
        "uncertainty_range": r["uncertainty_range"], "nearest_fee_threshold": r["nearest_fee_threshold"],
        "fee_breakdown": r["fee_breakdown"],
    }
    out["assumed_response_scenarios"] = [
        {k: v for k, v in s.items() if k != "curve"} | {
            "fee_breakdown": {k: round(float(v), 2) for k, v in fz.fee_breakdown(
                s["recommended_price"], listing.fee_category, weight_g, listing.channel, profile,
                **fee_kwargs).items()}}
        for s in r["scenarios"]]

    if current_price:
        S_med = float(np.interp(r["category_median_price"], curve["price"], curve["sales_proxy"]))
        m = models[cfg["primary_model"]]
        cmp_rows = []
        for label, e in [("data-only", None)] + [(f"assumed {s['elasticity']:g}", s["elasticity"])
                                                 for s in r["scenarios"]]:
            rec = r["recommended_price"] if e is None else next(
                s["recommended_price"] for s in r["scenarios"] if s["elasticity"] == e)
            cur = _profit_at(listing, current_price, S_med, m, e, profile)
            best = _profit_at(listing, rec, S_med, m, e, profile)
            cmp_rows.append({"regime": label, "current_price": current_price, "recommended_price": rec,
                             "current_unit_profit": cur["unit_profit"],
                             "current_expected_profit_proxy": cur["expected_profit_proxy"],
                             "recommended_expected_profit_proxy": best["expected_profit_proxy"]})
        out["current_vs_recommended"] = cmp_rows
    out["profit_curve"] = curve.to_dict("records")
    return _clean(out)


# ---------------------------------------------------------- quick commerce ----
def simulate_quickcommerce(platform: str, cost: float, reference_price: float, *,
                           commission_pct: float | None = None, discount_pct: float | None = None,
                           days_in_store: float | None = None, sensitivity: float | None = None) -> dict:
    """Best price under the chosen assumptions (defaults = mid), by sensitivity level, and the full
    27-scenario grid with the regret of pricing for the chosen assumptions."""
    base = qc.load_assumptions()
    if platform not in base["platforms"]:
        raise KeyError(f"unknown platform {platform!r}; expected one of {list(base['platforms'])}")
    cfg = copy.deepcopy(base)
    v = qc.scenario_values(cfg, platform)
    chosen = {
        "commission_pct": v["commission"]["mid"] if commission_pct is None else commission_pct,
        "discount_pct": v["discount"]["mid"] if discount_pct is None else discount_pct,
        "days_in_store": v["days"]["mid"] if days_in_store is None else days_in_store,
        "sensitivity": v["sensitivity"]["mid"] if sensitivity is None else sensitivity,
    }
    # the user's choices become the "mid" scenario, so regret is measured against them
    cfg["platforms"][platform]["commission_pct"]["mid"] = chosen["commission_pct"]
    cfg["common"]["seller_funded_discount_pct"]["mid"] = chosen["discount_pct"]
    cfg["common"]["days_in_dark_store"]["mid"] = chosen["days_in_store"]
    cfg["demand_sensitivity"]["mid"] = chosen["sensitivity"]

    best = qc.optimise(reference_price, cost, platform, chosen["commission_pct"], chosen["discount_pct"],
                       chosen["days_in_store"], chosen["sensitivity"], cfg)
    econ = None
    if best["price"] is not None:
        u = qc.unit_economics(best["price"], cost, platform, chosen["commission_pct"], chosen["discount_pct"],
                              chosen["days_in_store"], cfg)
        econ = {k: float(np.asarray(val)) for k, val in u.items()}

    by_sens = []
    for lvl in qc.LEVELS:
        s = cfg["demand_sensitivity"][lvl]
        o = qc.optimise(reference_price, cost, platform, chosen["commission_pct"], chosen["discount_pct"],
                        chosen["days_in_store"], s, cfg)
        by_sens.append({"sensitivity_level": lvl, "sensitivity": s, "best_price": o["price"],
                        "unit_profit": o["unit_profit"], "at_band_cap": o["at_band_cap"]})

    grid = qc.sensitivity_grid(reference_price, cost, platform, cfg)
    return _clean({
        "segment": "quick_commerce",
        "confidence": "scenario analysis: third_party_estimate + assumed (not validated)",
        "platform": platform,
        "inputs": {"cost": cost, "reference_price": reference_price, **chosen},
        "not_modelled": cfg["platforms"][platform].get("not_modelled", []),
        "recommended": {"price": best["price"], "expected_profit_proxy": best["expected_profit"],
                        "at_band_cap": best["at_band_cap"], "unit_economics": econ},
        "by_sensitivity": by_sens,
        "scenario_grid": grid.to_dict("records"),
        "regret_summary": {
            "median_pct": float(np.nanmedian(grid["regret_pct"])) if grid["regret_pct"].notna().any() else None,
            "worst_pct": float(np.nanmax(grid["regret_pct"])) if grid["regret_pct"].notna().any() else None,
            "scenarios_without_profitable_price": int(grid["best_price"].isna().sum()),
        },
        "limitations": LIMITATIONS_QC,
    })
