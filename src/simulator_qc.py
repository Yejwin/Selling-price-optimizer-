"""Day 5: quick-commerce (Blinkit / Zepto / Instamart) pricing SCENARIO simulator.

There is no usable public quick-commerce data and no official rate card, so nothing here is
estimated or validated: every input is a third-party estimate or an assumption
(config/fees_quickcommerce_assumptions.yaml). The question this answers is
"how robust is the recommended price to the unknowns?", not "what will happen".

Per unit sold at list price p:
    received       = p x (1 - seller-funded discount)
    commission     = commission % x received            (assumed base: price after seller discount)
    per-unit fees  = inwarding (Blinkit) | fulfilment + tiered storage x days held (Zepto)
    GST            = 18% x (commission + per-unit fees)
    unit profit    = received - cost - commission - per-unit fees - GST
Sales proxy (shape reused from Segment 1):  S(p) = (p / reference price) ^ sensitivity
Expected profit proxy = S(p) x unit profit -> maximised over a price grid (0.6x-1.6x reference).

Robustness: price for the MID scenario, then measure the REGRET (profit proxy lost vs the best
price) if another scenario turns out to be true. Run: python -m src.simulator_qc
"""
from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.results import md_table, write_section

ROOT = Path(__file__).resolve().parents[1]
ASSUMPTIONS = ROOT / "config" / "fees_quickcommerce_assumptions.yaml"
CATEGORY_STATS = ROOT / "data" / "processed" / "category_stats.parquet"
LEVELS = ("low", "mid", "high")


def load_assumptions(path: Path = ASSUMPTIONS) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


# --------------------------------------------------------- unit economics ----
def storage_cost(days: float, tiers: dict) -> float:
    """Tiered per-unit storage for `days` days held: days 1-21 at d1_21, 22-45 at d22_45, 46+ at d46_plus."""
    if days <= 0:
        return 0.0
    d1 = min(days, 21)
    d2 = min(max(days - 21, 0), 24)
    d3 = max(days - 45, 0)
    return d1 * tiers["d1_21"] + d2 * tiers["d22_45"] + d3 * tiers["d46_plus"]


def per_unit_fees(platform: str, days: float, cfg: dict) -> float:
    p = cfg["platforms"][platform]
    fee = p.get("inwarding_fee_per_unit", 0) + p.get("fulfilment_fee_per_unit", 0)
    if "storage_per_unit_per_day" in p:
        fee += storage_cost(days, p["storage_per_unit_per_day"])
    return float(fee)


def unit_economics(price, cost: float, platform: str, commission_pct: float, discount_pct: float,
                   days: float, cfg: dict) -> dict:
    """Per-unit breakdown for one price or an array of prices."""
    p = np.asarray(price, dtype=float)
    received = p * (1 - discount_pct / 100)
    commission = received * commission_pct / 100
    fixed = per_unit_fees(platform, days, cfg)
    gst = (commission + fixed) * cfg["platforms"][platform]["gst_on_fees_pct"] / 100
    unit = received - cost - commission - fixed - gst
    return {"received": received, "commission": commission, "per_unit_fees": np.full_like(p, fixed),
            "gst": gst, "unit_profit": unit}


def sales_proxy(price, reference_price: float, sensitivity: float) -> np.ndarray:
    return np.power(np.asarray(price, dtype=float) / reference_price, sensitivity)


def price_grid(reference_price: float, cfg: dict) -> np.ndarray:
    b = cfg["price_band"]
    return np.arange(math.ceil(b["low"] * reference_price), math.floor(b["high"] * reference_price) + 1,
                     dtype=float)


# --------------------------------------------------------------- optimise ----
def optimise(reference_price: float, cost: float, platform: str, commission_pct: float,
             discount_pct: float, days: float, sensitivity: float, cfg: dict) -> dict:
    grid = price_grid(reference_price, cfg)
    unit = unit_economics(grid, cost, platform, commission_pct, discount_pct, days, cfg)["unit_profit"]
    exp = sales_proxy(grid, reference_price, sensitivity) * unit
    ok = unit > 0
    if not ok.any():
        return {"price": None, "expected_profit": None, "unit_profit": None, "at_band_cap": False}
    i = int(np.argmax(np.where(ok, exp, -np.inf)))
    return {"price": float(grid[i]), "expected_profit": float(exp[i]), "unit_profit": float(unit[i]),
            "at_band_cap": bool(i == len(grid) - 1)}


def expected_profit_at(price: float, reference_price: float, cost: float, platform: str,
                       commission_pct: float, discount_pct: float, days: float, sensitivity: float,
                       cfg: dict) -> float:
    u = unit_economics(price, cost, platform, commission_pct, discount_pct, days, cfg)["unit_profit"]
    return float(sales_proxy(price, reference_price, sensitivity) * u)


def scenario_values(cfg: dict, platform: str) -> dict:
    return {
        "commission": cfg["platforms"][platform]["commission_pct"],
        "sensitivity": {k: cfg["demand_sensitivity"][k] for k in LEVELS},
        "discount": cfg["common"]["seller_funded_discount_pct"],
        "days": cfg["common"]["days_in_dark_store"],
    }


def sensitivity_grid(reference_price: float, cost: float, platform: str, cfg: dict) -> pd.DataFrame:
    """All 27 combinations of commission x demand sensitivity x discount (days held at mid),
    with the best price per combination and the regret of using the mid-scenario price instead."""
    v = scenario_values(cfg, platform)
    days = v["days"]["mid"]
    mid = optimise(reference_price, cost, platform, v["commission"]["mid"], v["discount"]["mid"], days,
                   v["sensitivity"]["mid"], cfg)
    rows = []
    for c, s, d in itertools.product(LEVELS, LEVELS, LEVELS):
        args = (v["commission"][c], v["discount"][d], days, v["sensitivity"][s])
        best = optimise(reference_price, cost, platform, args[0], args[1], args[2], args[3], cfg)
        row = {"commission": c, "sensitivity": s, "discount": d,
               "commission_pct": args[0], "sensitivity_value": args[3], "discount_pct": args[1],
               "best_price": best["price"], "unit_profit": best["unit_profit"],
               "at_band_cap": best["at_band_cap"]}
        if best["price"] is None or mid["price"] is None:
            row["regret_pct"] = np.nan
        else:
            got = expected_profit_at(mid["price"], reference_price, cost, platform, *args, cfg)
            row["regret_pct"] = 100 * (1 - got / best["expected_profit"])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.attrs["mid_price"] = mid["price"]
    return df


def one_at_a_time(reference_price: float, cost: float, platform: str, cfg: dict) -> list[dict]:
    """Which unknown matters most? Vary ONE dimension to low/high (others at mid) and report the
    best price and the regret of keeping the mid-scenario price."""
    v = scenario_values(cfg, platform)
    mid = {k: v[k]["mid"] for k in v}

    def solve(x):
        return optimise(reference_price, cost, platform, x["commission"], x["discount"], x["days"],
                        x["sensitivity"], cfg)

    p_mid = solve(mid)["price"]
    rows = []
    for dim in ["commission", "discount", "sensitivity", "days"]:
        if dim == "days" and "storage_per_unit_per_day" not in cfg["platforms"][platform]:
            continue
        for lvl in ("low", "high"):
            x = {**mid, dim: v[dim][lvl]}
            best = solve(x)
            regret = np.nan
            if best["price"] is not None and p_mid is not None:
                got = expected_profit_at(p_mid, reference_price, cost, platform, x["commission"],
                                         x["discount"], x["days"], x["sensitivity"], cfg)
                regret = 100 * (1 - got / best["expected_profit"])
            rows.append({"dimension": dim, "level": f"{lvl} ({v[dim][lvl]:g})",
                         "best price": None if best["price"] is None else best["price"],
                         "at_band_cap": best["at_band_cap"], "regret_pct": regret})
    return rows


# ----------------------------------------------------------------- report ----
def reference_prices(cfg: dict, stats_path: Path = CATEGORY_STATS) -> dict[str, float]:
    stats = pd.read_parquet(stats_path)
    out = {}
    for name in cfg["products"]:
        m = stats[stats["english_name"] == name]
        if m.empty:
            raise KeyError(f"product category {name!r} not in {stats_path.name}")
        out[name] = float(m["median_price"].iloc[0])
    return out


def run() -> str:
    cfg = load_assumptions()
    refs = reference_prices(cfg)
    ratio = cfg["cost_ratio_of_reference_price"]
    platforms = list(cfg["platforms"])

    # 1. unit economics at the reference price, mid assumptions
    econ = []
    for prod, ref in refs.items():
        cost = ratio * ref
        for pl in platforms:
            v = scenario_values(cfg, pl)
            u = unit_economics(ref, cost, pl, v["commission"]["mid"], v["discount"]["mid"], v["days"]["mid"], cfg)
            econ.append({"product": prod, "platform": pl, "price": f"{ref:.0f}", "cost": f"{cost:.0f}",
                         "received": f"{float(u['received']):.0f}", "commission": f"{float(u['commission']):.1f}",
                         "per-unit fees": f"{float(u['per_unit_fees']):.0f}", "GST on fees": f"{float(u['gst']):.1f}",
                         "unit profit": f"{float(u['unit_profit']):.1f}",
                         "margin % of price": f"{100 * float(u['unit_profit']) / ref:.0f}%"})

    # 2. recommended price per platform x product x sensitivity (mid fees)
    recs, robust, full_tables, days_rows = [], [], {}, []
    for prod, ref in refs.items():
        cost = ratio * ref
        for pl in platforms:
            v = scenario_values(cfg, pl)
            row = {"product": prod, "platform": pl}
            for s in LEVELS:
                o = optimise(ref, cost, pl, v["commission"]["mid"], v["discount"]["mid"], v["days"]["mid"],
                             v["sensitivity"][s], cfg)
                row[f"sensitivity {s} ({v['sensitivity'][s]:g})"] = (
                    "no profitable price" if o["price"] is None else
                    f"{o['price']:.0f}" + (" (band cap)" if o["at_band_cap"] else "") +
                    f" / proxy {o['expected_profit']:.1f}")
            recs.append(row)

            g = sensitivity_grid(ref, cost, pl, cfg)
            mid_p = g.attrs["mid_price"]
            feas = g.dropna(subset=["best_price"])
            within = ((feas["best_price"] - mid_p).abs() / mid_p <= 0.05).mean() if mid_p else np.nan
            robust.append({
                "product": prod, "platform": pl,
                "mid-scenario price": "none" if mid_p is None else f"{mid_p:.0f}",
                "best price range (27 scenarios)": f"{feas['best_price'].min():.0f}-{feas['best_price'].max():.0f}"
                if len(feas) else "none",
                "scenarios within +-5% of mid price": f"{within:.0%}" if mid_p else "n/a",
                "regret of mid price: median": f"{np.nanmedian(g['regret_pct']):.1f}%" if mid_p else "n/a",
                "regret: worst": f"{np.nanmax(g['regret_pct']):.1f}%" if mid_p else "n/a",
                "scenarios with no profitable price": f"{g['best_price'].isna().sum()}/27",
            })
            if prod == cfg["products"][0]:
                full_tables[pl] = g

            if "storage_per_unit_per_day" in cfg["platforms"][pl]:
                for dl in LEVELS:
                    o = optimise(ref, cost, pl, v["commission"]["mid"], v["discount"]["mid"], v["days"][dl],
                                 v["sensitivity"]["mid"], cfg)
                    days_rows.append({"product": prod, "platform": pl, "days held": f"{dl} ({v['days'][dl]})",
                                      "storage per unit": f"{storage_cost(v['days'][dl], cfg['platforms'][pl]['storage_per_unit_per_day']):.1f}",
                                      "best price": "none" if o["price"] is None else f"{o['price']:.0f}",
                                      "unit profit": "none" if o["unit_profit"] is None else f"{o['unit_profit']:.1f}"})

    # 3. one-at-a-time: which unknown matters most (median over products)
    oat = []
    for pl in platforms:
        per = [pd.DataFrame(one_at_a_time(ref, ratio * ref, pl, cfg)) for ref in refs.values()]
        allr = pd.concat(per)
        for (dim, lvl), g in allr.groupby(["dimension", "level"], sort=False):
            oat.append({"platform": pl, "unknown varied (others at mid)": dim, "to": lvl,
                        "best price (range over products)": f"{g['best price'].min():.0f}-{g['best price'].max():.0f}"
                        + (" (band cap)" if g["at_band_cap"].all() else ""),
                        "regret of mid price (median over products)": f"{np.nanmedian(g['regret_pct']):.1f}%"})

    first = cfg["products"][0]
    md = [
        "## Quick-commerce scenario simulator (`python -m src.simulator_qc`)",
        "",
        "**Scenario analysis under stated assumptions - not estimated from data, not validated.** "
        "Commission and per-unit fees are third-party estimates; mid values, discounts, days held, cost "
        f"({ratio:.0%} of reference price) and the demand sensitivities are assumptions "
        "(`config/fees_quickcommerce_assumptions.yaml`). Reference prices = Amazon snapshot category medians "
        "(often multi-packs). Fees not modelled for lack of a figure are listed in the config. "
        "Sales proxy S(p) = (p / reference)^sensitivity; low sensitivity (-0.5) is Segment 1's data-implied "
        "value, mid/high are widened assumptions.",
        "",
        "### Unit economics at the reference price (mid assumptions)",
        md_table(econ),
        "",
        "### Recommended price / expected profit proxy by demand sensitivity (mid fees and discount)",
        md_table(recs),
        "",
        "### Robustness: price for the mid scenario, then measure regret if another scenario is true",
        "Regret = expected profit proxy lost vs the best price for that scenario (27 = 3 commission x 3 "
        "sensitivity x 3 discount levels, days held at mid).",
        "",
        md_table(robust),
        "",
        "Note: when the mid-scenario price is itself at the band cap (Zepto, where the assumed Rs 55 "
        "fulfilment fee makes margins thin), low regret means 'most scenarios also want the cap', not that the "
        "price is well determined.",
        "",
        "### Which unknown matters most? (vary one, others at mid)",
        md_table(oat),
    ]
    for pl, g in full_tables.items():
        piv = g.assign(cell=g.apply(
            lambda r: "none" if pd.isna(r["best_price"]) else
            f"{r['best_price']:.0f}{'*' if r['at_band_cap'] else ''} ({r['regret_pct']:.0f}%)", axis=1))
        tbl = piv.pivot_table(index=["commission", "discount"], columns="sensitivity", values="cell",
                              aggfunc="first").reindex(columns=list(LEVELS))
        tbl = tbl.reindex(pd.MultiIndex.from_product([LEVELS, LEVELS], names=["commission", "discount"]))
        v = scenario_values(cfg, pl)
        rows = [{"commission": f"{c} ({v['commission'][c]}%)", "seller discount": f"{d} ({v['discount'][d]}%)",
                 **{f"sens. {s} ({v['sensitivity'][s]:g})": tbl.loc[(c, d), s] for s in LEVELS}}
                for c, d in tbl.index]
        md += ["", f"### Full sensitivity table: {first}, {pl} (best price; * = band cap; (regret of mid price))",
               md_table(rows)]
    md += ["", "### Days held in the dark store (Zepto storage fee; mid commission/discount/sensitivity)",
           md_table(days_rows)]
    text = "\n".join(md)
    write_section("quickcommerce", text)
    return text


if __name__ == "__main__":
    run()
    print("Updated docs/results.md (section: quickcommerce)")
