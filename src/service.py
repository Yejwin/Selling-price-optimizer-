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

# Written for sellers, in plain words (the technical version is in README / docs/results.md).
LIMITATIONS_ECOMMERCE = [
    "The suggestions come from a one-time snapshot of Amazon India listings (collected around 2023-24). They "
    "show patterns "
    "in that data, not proof that changing your price will change your sales.",
    "In this data, higher prices barely seem to put shoppers off - mostly because pricier products are often "
    "better products. So we also show the best price if shoppers react a little, moderately or strongly to "
    "price. Those three cases are our guesses, not measured facts.",
    "The 'score' used to compare prices is only for comparing prices of the same product. It is not a forecast "
    "of how much money you will make. This is a student project, not a live service with real sellers.",
    "Fees come from Amazon's official fee page (November 2026). We matched product categories to Amazon's fee "
    "types as best we could, and Amazon changes fees, so check them before relying on the numbers.",
]
LIMITATIONS_QC = [
    "There is no public sales data or official fee list for Blinkit, Zepto or Instamart. The commission and "
    "fees come from reports on other websites, and the default values are our own picks.",
    "Nobody knows exactly how much shoppers on these apps react to price, so you choose it. 'Barely' is what "
    "the Amazon data suggests; the other options are guesses.",
    "Costs we could not find figures for (such as ads or penalties) are left out, so your real profit may be "
    "lower.",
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


def list_qc_categories(typical_only: bool = True) -> list[dict]:
    """Categories for the quick-commerce tab, flagged if typically stocked by dark stores (assumed list)."""
    typical = set(qc.load_assumptions()["category_selection"]["typical_parent_groups"])
    s = load_stats()
    rows = []
    for r in s.sort_values(["parent_group", "english_name"]).itertuples():
        is_typ = r.parent_group in typical
        if typical_only and not is_typ:
            continue
        rows.append({"category": r.english_name, "parent_group": r.parent_group,
                     "reference_price": r.median_price, "qc_typical": is_typ})
    return _clean(rows)


def resolve_qc_product(category: str | None, reference_price: float | None, cost: float | None) -> dict:
    """Reference price + cost for the simulator: explicit values win; otherwise the category's
    Amazon-snapshot median and cost = configured ratio x reference price (assumed)."""
    cfg = qc.load_assumptions()
    source = "entered by user"
    if reference_price is None:
        if not category:
            raise ValueError("give either a product category or a reference price")
        s = load_stats()
        m = s[(s["english_name"] == category) | (s["categoryName"] == category)]
        if m.empty:
            raise KeyError(f"unknown category {category!r}")
        reference_price = float(m["median_price"].iloc[0])
        source = "Amazon India snapshot median for the category (often multi-packs)"
    cost_source = "entered by user"
    if cost is None:
        cost = cfg["cost_ratio_of_reference_price"] * reference_price
        cost_source = f"assumed {cfg['cost_ratio_of_reference_price']:.0%} of reference price"
    return {"category": category, "reference_price": reference_price, "reference_price_source": source,
            "cost": cost, "cost_source": cost_source}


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
def qc_platform_defaults(platform: str) -> dict:
    """Mid (default) and low/high values of each assumption for a platform, for UI defaults."""
    cfg = qc.load_assumptions()
    v = qc.scenario_values(cfg, platform)
    return _clean({k: {"low": v[k]["low"], "mid": v[k]["mid"], "high": v[k]["high"]} for k in v} |
                  {"has_storage_fee": "storage_per_unit_per_day" in cfg["platforms"][platform],
                   "not_modelled": cfg["platforms"][platform].get("not_modelled", [])})


def simulate_quickcommerce(platform: str, cost: float | None = None, reference_price: float | None = None, *,
                           category: str | None = None, product_name: str | None = None,
                           commission_pct: float | None = None, discount_pct: float | None = None,
                           days_in_store: float | None = None, sensitivity: float | None = None) -> dict:
    """Best price under the chosen assumptions (defaults = mid), by sensitivity level, and the full
    27-scenario grid with the regret of pricing for the chosen assumptions.

    Give a product `category` (reference price = its Amazon-snapshot median, cost = assumed ratio)
    and/or explicit `reference_price` / `cost`, which take precedence."""
    base = qc.load_assumptions()
    if platform not in base["platforms"]:
        raise KeyError(f"unknown platform {platform!r}; expected one of {list(base['platforms'])}")
    product = resolve_qc_product(category, reference_price, cost)
    reference_price, cost = product["reference_price"], product["cost"]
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
    oat = qc.one_at_a_time(reference_price, cost, platform, cfg)   # vary one unknown, others at your values

    # Same "cases" as the Amazon tab: the data-implied reaction + the optimizer's assumed reactions,
    # each with its best price and a profit curve over the same price grid.
    prices = qc.price_grid(reference_price, cfg)
    ue_grid = qc.unit_economics(prices, cost, platform, chosen["commission_pct"], chosen["discount_pct"],
                                chosen["days_in_store"], cfg)
    unit = ue_grid["unit_profit"]
    near_pct = op.load_config()["near_optimal_pct"] / 100
    case_values = [base["demand_sensitivity"]["low"]] + list(op.load_config()["response_scenarios"]["elasticities"])
    curve = pd.DataFrame({"price": prices, "unit_profit": unit, "commission": ue_grid["commission"],
                          "fees": ue_grid["commission"] + ue_grid["per_unit_fees"] + ue_grid["gst"],
                          "feasible": unit > 0})
    cases = []
    for i, e in enumerate(case_values):
        exp = qc.sales_proxy(prices, reference_price, e) * unit
        col = f"expected_profit_{e:g}"
        curve[col] = exp
        ok = unit > 0
        if not ok.any():
            cases.append({"sensitivity": e, "based_on_data": i == 0, "recommended_price": None})
            continue
        j = int(np.argmax(np.where(ok, exp, -np.inf)))
        near = prices[ok & (exp >= exp[j] * near_pct)]
        econ = {k: float(np.asarray(v)[j]) if np.ndim(v) else float(v) for k, v in ue_grid.items()}
        cases.append({"sensitivity": e, "based_on_data": i == 0, "recommended_price": float(prices[j]),
                      "unit_profit": float(unit[j]), "at_band_cap": bool(j == len(prices) - 1),
                      "near_optimal_range": [float(near.min()), float(near.max())], "unit_economics": econ})
    return _clean({
        "segment": "quick_commerce",
        "confidence": "scenario analysis: third_party_estimate + assumed (not validated)",
        "platform": platform,
        "inputs": {"product_name": product_name or None, **product, **chosen},
        "what_matters": oat,
        "cases": cases,
        "search_band": [float(prices[0]), float(prices[-1])],
        "profit_curve": curve.to_dict("records"),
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
