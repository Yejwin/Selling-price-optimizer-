"""Day 3 evaluation of the demand (sales-proxy) models.  Run: python -m src.evaluate

Splits (no time dimension in a single snapshot -> no time split):
  A. random split stratified by category (80/20)            -> main metrics, ablations
  B. 5-fold hold-out BY CATEGORY (GroupKFold)               -> transfer to unseen categories
     (category identity is unknown there, so models use the parent group instead)

Stage 1 metrics: ROC-AUC, PR-AUC, log loss, within-category AUC, top-decile lift, calibration.
Stage 2 metrics: MAE on log(tier) among sold listings, vs the category-mean baseline.
Every number is written to docs/results.md (section "demand"); plots to docs/figures/.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, log_loss, mean_absolute_error, roc_auc_score
from sklearn.model_selection import GroupKFold, train_test_split

from src import demand as dm
from src.data_prep import CLEAN_PARQUET, ROOT
from src.results import md_table, write_section

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

FIG_DIR = ROOT / "docs" / "figures"
MODEL_DIR = ROOT / "models"
SEED = 42

# Chart style (dataviz reference palette, light mode): categorical slots 1-3 validated all-pairs.
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894",
     "text": "#191919", "muted": "#666666", "grid": "#e6e6e6", "ref": "#9c9c9c"}

COLUMNS = ["asin", "price", "listPrice", "categoryName", "parent_group", "price_group",
           "category_median_price", "rel_price", "log_rel_price", "discount_depth", "has_list_price",
           "stars", "has_rating", "log_reviews", "price_band", "sold", "tier", "log_tier",
           "boughtInLastMonth", "sales_captured", "amazon_fee_category"]


# --------------------------------------------------------------------- data ----
def load_model_data(path: Path = CLEAN_PARQUET, sample: int | None = None) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=COLUMNS)
    df = df[df["sales_captured"]].reset_index(drop=True)   # drop the 17 zero-sales categories
    df["price_band"] = df["price_band"].astype(str)
    if sample:
        df = df.sample(sample, random_state=SEED).reset_index(drop=True)
    return df


def stratified_split(df: pd.DataFrame, test_size: float = 0.2):
    tr, te = train_test_split(df.index, test_size=test_size, stratify=df["categoryName"], random_state=SEED)
    return df.loc[tr].reset_index(drop=True), df.loc[te].reset_index(drop=True)


# ------------------------------------------------------------------ metrics ----
def within_category_auc(y: np.ndarray, p: np.ndarray, groups: np.ndarray) -> float:
    """Size-weighted mean of per-category ROC-AUC (categories with both classes in the test set).

    This is the metric that matters for pricing: the optimizer compares prices WITHIN a category,
    so a model must rank listings well within a category, not just know which categories sell.
    """
    d = pd.DataFrame({"y": y, "p": p, "g": groups})
    aucs, weights = [], []
    for _, g in d.groupby("g"):
        if g["y"].nunique() == 2 and len(g) >= 50:
            aucs.append(roc_auc_score(g["y"], g["p"]))
            weights.append(len(g))
    return float(np.average(aucs, weights=weights)) if aucs else float("nan")


def top_decile_lift(y: np.ndarray, p: np.ndarray) -> float:
    cut = np.quantile(p, 0.9)
    return float(y[p >= cut].mean() / y.mean())


def stage1_metrics(name: str, y, p, groups) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "model": name,
        "ROC-AUC": f"{roc_auc_score(y, p):.3f}",
        "PR-AUC": f"{average_precision_score(y, p):.3f}",
        "log loss": f"{log_loss(y, p):.4f}",
        "within-category AUC": f"{within_category_auc(y, p, groups):.3f}",
        "top-decile lift": f"{top_decile_lift(y, p):.1f}x",
    }


def base_rate(train: pd.DataFrame, test: pd.DataFrame, key: str) -> np.ndarray:
    rates = train.groupby(key)["sold"].mean()
    return test[key].map(rates).fillna(train["sold"].mean()).to_numpy()


# --------------------------------------------------------- price sensitivity ----
def price_sensitivity(model: dm.HurdleModel, df: pd.DataFrame, step: float = 0.05) -> dict:
    """Average d log(S) / d log(price) at observed prices, by central finite difference (+-5%).

    An ASSOCIATION summary of the fitted model (how the sales proxy co-varies with price
    positioning in this snapshot), NOT a causal elasticity. Used to scale Day 5 scenarios.
    """
    up = dm.at_price(df, df["price"] * (1 + step))
    dn = dm.at_price(df, df["price"] * (1 - step))
    dlogp = np.log(1 + step) - np.log(1 - step)
    s_up, s_dn = model.sales_proxy(up), model.sales_proxy(dn)
    p_up, p_dn = model.p_sold(up), model.p_sold(dn)
    eps = 1e-9
    sens_s = (np.log(s_up + eps) - np.log(s_dn + eps)) / dlogp
    sens_p = (np.log(p_up + eps) - np.log(p_dn + eps)) / dlogp
    w = model.sales_proxy(df)  # weight by sales proxy so near-zero listings do not dominate
    return {
        "median dlogS/dlogP": float(np.median(sens_s)),
        "S-weighted mean dlogS/dlogP": float(np.average(sens_s, weights=w + eps)),
        "median dlogP(sold)/dlogP": float(np.median(sens_p)),
    }


# -------------------------------------------------------------------- plots ----
def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=C["text"], fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=C["muted"])
    ax.set_ylabel(ylabel, color=C["muted"])
    ax.tick_params(colors=C["muted"])
    ax.grid(True, color=C["grid"], linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C["grid"])


def plot_calibration(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    lim = max(max(x.max(), y.max()) for x, y in curves.values()) * 1.05
    ax.plot([0, lim], [0, lim], color=C["ref"], lw=1, ls="--", label="perfect calibration")
    for (name, (x, y)), col in zip(curves.items(), [C["blue"], C["orange"], C["aqua"]]):
        ax.plot(x, y, color=col, lw=2, marker="o", ms=5, label=name)
    _style(ax, "Calibration, stage 1 (random split, test set)", "mean predicted P(50+ sold)",
           "observed share with 50+ sold")
    ax.legend(frameon=False, labelcolor=C["text"])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def calibration_curve_quantile(y, p, bins: int = 15):
    d = pd.DataFrame({"y": y, "p": p})
    d["b"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False)
    g = d.groupby("b").agg(p=("p", "mean"), y=("y", "mean"))
    return g["p"].to_numpy(), g["y"].to_numpy()


def partial_dependence_price(models: dict[str, dm.HurdleModel], df: pd.DataFrame,
                             multipliers: np.ndarray) -> pd.DataFrame:
    """Mean P(sold) and sales proxy when every listing is re-priced to m x its group median."""
    rows = []
    for m in multipliers:
        cf = dm.at_price(df, df["category_median_price"] * m)
        for name, model in models.items():
            rows.append({"model": name, "multiplier": m, "p_sold": model.p_sold(cf).mean(),
                         "sales_proxy": model.sales_proxy(cf).mean()})
    return pd.DataFrame(rows)


def plot_pd_price(pdp: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    cols = [C["blue"], C["orange"], C["aqua"]]
    for ax, metric, title, ylab in [
        (axes[0], "p_sold", "P(50+ sold) vs price position", "mean predicted P(50+ sold)"),
        (axes[1], "sales_proxy", "Sales proxy vs price position (indexed, 1x = 100)", "index (price = median = 100)"),
    ]:
        for (name, g), col in zip(pdp.groupby("model", sort=False), cols):
            y = g[metric].to_numpy()
            if metric == "sales_proxy":
                base = np.interp(1.0, g["multiplier"], y)
                y = 100 * y / base
            ax.plot(g["multiplier"], y, color=col, lw=2, label=name)
        ax.set_xscale("log")
        ticks = [0.3, 0.5, 1, 2, 3]
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([f"{t:g}x" for t in ticks]))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.axvline(1.0, color=C["ref"], lw=1, ls="--")
        _style(ax, title, "price / median price of its group (log scale)", ylab)
    axes[0].legend(frameon=False, labelcolor=C["text"], fontsize=8)
    fig.suptitle("Partial dependence (association in a cross-sectional snapshot, not a causal effect)",
                 color=C["muted"], fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def pd_discount(model: dm.HurdleModel, df: pd.DataFrame, grid: np.ndarray) -> pd.DataFrame:
    """Set discount depth directly (price fixed) for listings that show a list price."""
    sub = df[df["has_list_price"].astype(bool)]
    rows = []
    for d in grid:
        cf = sub.copy()
        cf["discount_depth"] = d
        rows.append({"discount_depth": d, "p_sold_model": model.p_sold(cf).mean()})
    obs = sub.groupby(pd.cut(sub["discount_depth"], np.r_[-0.001, grid[1:] - 0.05, 1.0]), observed=True)["sold"].mean()
    out = pd.DataFrame(rows)
    out["observed_share"] = obs.to_numpy()[: len(out)] if len(obs) >= len(out) else np.nan
    return out


def plot_discount(pdd: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.plot(pdd["discount_depth"], pdd["p_sold_model"], color=C["blue"], lw=2, marker="o", ms=5,
            label="model (partial dependence)")
    ax.plot(pdd["discount_depth"], pdd["observed_share"], color=C["orange"], lw=2, marker="s", ms=5,
            label="observed share (raw)")
    _style(ax, "Discount depth vs P(50+ sold), listings with a list price",
           "discount depth = 1 - price / list price", "P(50+ sold)")
    ax.legend(frameon=False, labelcolor=C["text"])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


PLOT_MODELS = ["logistic, full", "LightGBM, full", "LightGBM, no reviews/stars"]


def plots_and_sensitivity(models: dict, test: pd.DataFrame):
    """Figures + sensitivity on a fixed 20k test sample. Returns (partial-dependence frame, sensitivity rows)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sub = test.sample(min(20000, len(test)), random_state=SEED)
    plot_calibration({n: calibration_curve_quantile(sub["sold"].astype(int), models[n].p_sold(sub))
                      for n in PLOT_MODELS}, FIG_DIR / "calibration.png")
    mult = np.exp(np.linspace(np.log(0.3), np.log(3.0), 25))
    pdp = partial_dependence_price({n: models[n] for n in PLOT_MODELS}, sub, mult)
    plot_pd_price(pdp, FIG_DIR / "pd_price.png")
    pdd = pd_discount(models["LightGBM, full"], sub, np.round(np.arange(0.05, 0.96, 0.1), 2))
    plot_discount(pdd, FIG_DIR / "pd_discount.png")
    sens = [{"model": n, **{k: f"{v:+.2f}" for k, v in price_sensitivity(models[n], sub).items()}}
            for n in PLOT_MODELS]
    return pdp, sens


def plots_only() -> None:
    """Redraw figures from saved models (same data, same split) without refitting."""
    saved = joblib.load(MODEL_DIR / "hurdle_models.joblib")
    _, test = stratified_split(load_model_data())
    plots_and_sensitivity(saved["models"], test)
    print("Redrew figures in docs/figures/")


# ---------------------------------------------------------------------- run ----
def run(sample: int | None = None) -> None:
    t0 = time.time()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    df = load_model_data(sample=sample)
    levels = dm.category_levels(df)
    train, test = stratified_split(df)
    y, g = test["sold"].astype(int).to_numpy(), test["categoryName"].to_numpy()
    print(f"[{time.time()-t0:.0f}s] data: {len(df):,} rows, train {len(train):,}, test {len(test):,}")

    # ---------------- A. stratified split: stage 1 -------------
    s1 = [stage1_metrics("baseline: category base rate", y, base_rate(train, test, "categoryName"), g)]
    po = dm.make_logistic(dm.FEATURE_SETS["price_only"]).fit(
        dm.prepare(train, dm.FEATURE_SETS["price_only"], levels), train["sold"].astype(int))
    s1.append(stage1_metrics("baseline: price-only logistic", y,
                             po.predict_proba(dm.prepare(test, dm.FEATURE_SETS["price_only"], levels))[:, 1], g))

    specs = [("logistic, full", "linear", "full"), ("LightGBM, full", "lgbm", "full"),
             ("logistic, no reviews/stars", "linear", "no_reviews"),
             ("LightGBM, no reviews/stars", "lgbm", "no_reviews"),
             ("LightGBM, no discount features", "lgbm", "no_discount")]
    models, s2, combined = {}, [], []
    s2.append({"model": "baseline: category mean log(tier)",
               "MAE log(tier)": f"{mean_absolute_error(test.loc[test.sold, 'log_tier'], test.loc[test.sold, 'categoryName'].map(train[train.sold].groupby('categoryName')['log_tier'].mean()).fillna(train.loc[train.sold, 'log_tier'].mean())):.3f}"})
    for name, kind, fs in specs:
        m = dm.HurdleModel(dm.FEATURE_SETS[fs], kind, levels=levels).fit(train)
        models[name] = m
        s1.append(stage1_metrics(name, y, m.p_sold(test), g))
        sold = test[test["sold"]]
        s2.append({"model": name, "MAE log(tier)": f"{mean_absolute_error(sold['log_tier'], m.log_tier(sold)):.3f}"})
        rho = spearmanr(m.sales_proxy(test), test["boughtInLastMonth"]).correlation
        combined.append({"model": name, "Spearman(S, boughtInLastMonth)": f"{rho:.3f}"})
        print(f"[{time.time()-t0:.0f}s] fitted {name}")
    joblib.dump({"models": models, "levels": levels}, MODEL_DIR / "hurdle_models.joblib")

    # ---------------- B. category hold-out (transfer) ----------
    gkf = GroupKFold(n_splits=5)
    transfer_rows = {k: [] for k in ["baseline: parent-group base rate", "logistic, full (parent group)",
                                     "LightGBM, full (parent group)", "LightGBM, no reviews/stars (parent group)"]}
    for fold, (tr_i, te_i) in enumerate(gkf.split(df, groups=df["categoryName"])):
        tr, te = df.iloc[tr_i], df.iloc[te_i]
        yt, gt = te["sold"].astype(int).to_numpy(), te["categoryName"].to_numpy()
        preds = {"baseline: parent-group base rate": base_rate(tr, te, "parent_group")}
        for name, kind, fs in [("logistic, full (parent group)", "linear", "full"),
                               ("LightGBM, full (parent group)", "lgbm", "full"),
                               ("LightGBM, no reviews/stars (parent group)", "lgbm", "no_reviews")]:
            feats = dm.for_transfer(dm.FEATURE_SETS[fs])
            clf = (dm.make_lgbm_classifier() if kind == "lgbm" else dm.make_logistic(feats))
            clf.fit(dm.prepare(tr, feats, levels), tr["sold"].astype(int))
            preds[name] = clf.predict_proba(dm.prepare(te, feats, levels))[:, 1]
        for k, p in preds.items():
            p = np.clip(p, 1e-6, 1 - 1e-6)
            transfer_rows[k].append((roc_auc_score(yt, p), average_precision_score(yt, p),
                                     within_category_auc(yt, p, gt)))
        print(f"[{time.time()-t0:.0f}s] transfer fold {fold + 1}/5")
    transfer = []
    for k, vals in transfer_rows.items():
        a = np.array(vals)
        transfer.append({"model": k,
                         "ROC-AUC (mean ± sd)": f"{a[:, 0].mean():.3f} ± {a[:, 0].std():.3f}",
                         "PR-AUC": f"{a[:, 1].mean():.3f} ± {a[:, 1].std():.3f}",
                         "within-category AUC": f"{np.nanmean(a[:, 2]):.3f} ± {np.nanstd(a[:, 2]):.3f}"})

    # ---------------- plots + sensitivity ----------------------
    pdp, sens = plots_and_sensitivity(models, test)
    print(f"[{time.time()-t0:.0f}s] plots + sensitivity done")

    pd_tbl = pdp.pivot(index="multiplier", columns="model", values="p_sold").iloc[::4]
    pd_rows = [{"price / group median": f"{i:.2f}", **{c: f"{v:.3f}" for c, v in r.items()}}
               for i, r in pd_tbl.iterrows()]

    md = [
        "## Demand model: hurdle sales proxy (`python -m src.evaluate`)",
        "",
        f"Training data: {len(df):,} listings in categories with sales captured "
        f"(the 17 categories with zero sold listings are excluded). Target: `sold` = 50+ bought last month "
        f"({df['sold'].mean():.1%} of listings). Random split stratified by category: train {len(train):,} / "
        f"test {len(test):,}. **All relationships are associations in one cross-sectional snapshot, not causal "
        "price effects.**",
        "",
        "### Stage 1: P(50+ sold), random split (test set)",
        md_table(s1),
        "",
        "Within-category AUC = size-weighted mean of per-category AUC: how well a model ranks listings "
        "*within* a category, which is what price optimisation relies on. The category base rate scores "
        "0.5 on it by construction.",
        "",
        "### Stage 2: log(tier) among sold listings, random split",
        md_table(s2),
        "",
        "### Combined sales proxy S = P(sold) x E[tier | sold]",
        md_table(combined),
        "",
        "### Transfer to unseen categories (5-fold hold-out by category; parent group replaces category)",
        md_table(transfer),
        "",
        "### Price-positioning sensitivity of the fitted models (association, not elasticity)",
        "Average change in log S (and log P(sold)) per change in log price, at observed prices "
        "(+-5% finite difference, 20k test listings; list price held fixed so discount depth moves with price).",
        "",
        md_table(sens),
        "",
        "### Partial dependence: mean P(50+ sold) when every listing is re-priced to m x its group median",
        md_table(pd_rows),
        "",
        "Figures: `docs/figures/calibration.png`, `docs/figures/pd_price.png`, `docs/figures/pd_discount.png`.",
    ]
    write_section("demand", "\n".join(md))
    print(f"[{time.time()-t0:.0f}s] Updated docs/results.md (section: demand)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None, help="subsample rows for a quick run")
    ap.add_argument("--plots-only", action="store_true", help="redraw figures from saved models")
    a = ap.parse_args()
    plots_only() if a.plots_only else run(a.sample)
