"""Day 3: hurdle model for the "50+ bought last month" sales proxy.

Why a hurdle model: boughtInLastMonth is censored and bucketed. 0 means "under 50 or not shown",
so we cannot regress units directly. Instead:
  stage 1  P(sold)                    sold = listing shows a 50+ bucket       (classifier)
  stage 2  E[tier | sold]             tier = the bucket value (50, 100, ...)  (regression on log tier)
  sales proxy  S = P(sold) x E[tier | sold]   -> an expected-bucket score, NOT unit sales.

This is a single cross-sectional snapshot: every relationship learned here is an ASSOCIATION
between price positioning and the sales proxy, not a causal price effect / elasticity.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_prep import LEAKAGE_COLUMNS, PRICE_BAND_EDGES, PRICE_BAND_LABELS

# ------------------------------------------------------------- feature sets ----
REVIEW_FEATURES = ["stars", "has_rating", "log_reviews"]
DISCOUNT_FEATURES = ["discount_depth", "has_list_price"]
FEATURE_SETS = {
    "full": ["log_rel_price", "discount_depth", "has_list_price", "stars", "has_rating",
             "log_reviews", "price_band", "categoryName"],
    "no_reviews": ["log_rel_price", "discount_depth", "has_list_price", "price_band", "categoryName"],
    "no_discount": ["log_rel_price", "stars", "has_rating", "log_reviews", "price_band", "categoryName"],
    "price_only": ["log_rel_price"],
}
CATEGORICAL = ["price_band", "categoryName", "parent_group"]
# Numeric features that get a squared term in the linear models (both relationships are curved in EDA).
SQUARED = ["log_rel_price", "discount_depth"]

for _fs in FEATURE_SETS.values():
    assert not set(_fs) & set(LEAKAGE_COLUMNS), "leakage column in a feature set"


def for_transfer(features: list[str]) -> list[str]:
    """Unseen-category evaluation: category identity is unknown, use its parent group instead."""
    return [("parent_group" if f == "categoryName" else f) for f in features]


def prepare(df: pd.DataFrame, features: list[str], categories: dict | None = None) -> pd.DataFrame:
    """Model-ready frame: booleans -> 0/1, categoricals -> pandas category with fixed levels."""
    X = df[features].copy()
    for c in features:
        if c in CATEGORICAL:
            levels = (categories or {}).get(c)
            X[c] = pd.Categorical(X[c].astype(str), categories=levels)
        elif X[c].dtype == bool:
            X[c] = X[c].astype(np.int8)
    return X


def category_levels(df: pd.DataFrame) -> dict:
    return {c: sorted(df[c].astype(str).unique()) for c in CATEGORICAL if c in df}


# ----------------------------------------------------------------- models ----
class AppendSquares(BaseEstimator, TransformerMixin):
    """Append squared copies of selected numeric columns (picklable, unlike a lambda)."""

    def __init__(self, idx=()):
        self.idx = idx

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        a = np.asarray(X, dtype=float)
        return np.hstack([a, a[:, list(self.idx)] ** 2]) if self.idx else a


def _linear_design(features: list[str]) -> ColumnTransformer:
    num = [f for f in features if f not in CATEGORICAL]
    cat = [f for f in features if f in CATEGORICAL]
    idx = tuple(num.index(f) for f in num if f in SQUARED)

    parts = []
    if num:
        parts.append(("num", Pipeline([("sq", AppendSquares(idx)), ("scale", StandardScaler())]), num))
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat))
    return ColumnTransformer(parts)


def make_logistic(features: list[str]) -> Pipeline:
    return Pipeline([("design", _linear_design(features)),
                     ("clf", LogisticRegression(max_iter=1000, C=1.0))])


def make_ridge(features: list[str]) -> Pipeline:
    return Pipeline([("design", _linear_design(features)), ("reg", Ridge(alpha=1.0))])


# n_jobs = physical cores: using all logical (hyper-threaded) cores was 2.7x SLOWER in a benchmark
# on this machine (200k rows: 12 threads 19.4s, 6 threads 7.1s).
LGBM_PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=100,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
                   random_state=42, verbose=-1, n_jobs=max(1, (os.cpu_count() or 2) // 2))


def make_lgbm_classifier() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(**LGBM_PARAMS)


def make_lgbm_regressor() -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(**{**LGBM_PARAMS, "n_estimators": 300, "min_child_samples": 50})


# ----------------------------------------------------------- hurdle model ----
@dataclass
class HurdleModel:
    """Stage 1 classifier + stage 2 regressor on log(tier), combined into a sales proxy."""
    features: list[str]
    kind: str = "lgbm"                      # "lgbm" or "linear"
    levels: dict = field(default_factory=dict)
    stage1: object = None
    stage2: object = None
    smearing: float = 1.0                   # Duan smearing: E[tier] = exp(pred log tier) x smearing

    def fit(self, df: pd.DataFrame) -> "HurdleModel":
        self.levels = self.levels or category_levels(df)
        X = prepare(df, self.features, self.levels)
        y = df["sold"].astype(int).to_numpy()
        self.stage1 = make_lgbm_classifier() if self.kind == "lgbm" else make_logistic(self.features)
        self.stage1.fit(X, y)
        sold = df[df["sold"]]
        Xs = prepare(sold, self.features, self.levels)
        ys = sold["log_tier"].to_numpy()
        self.stage2 = make_lgbm_regressor() if self.kind == "lgbm" else make_ridge(self.features)
        self.stage2.fit(Xs, ys)
        resid = ys - self.stage2.predict(Xs)
        self.smearing = float(np.mean(np.exp(resid)))
        return self

    def p_sold(self, df: pd.DataFrame) -> np.ndarray:
        return self.stage1.predict_proba(prepare(df, self.features, self.levels))[:, 1]

    def log_tier(self, df: pd.DataFrame) -> np.ndarray:
        return self.stage2.predict(prepare(df, self.features, self.levels))

    def expected_tier(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.log_tier(df)) * self.smearing

    def sales_proxy(self, df: pd.DataFrame) -> np.ndarray:
        """Expected 'bought last month' bucket score. Relative comparisons only."""
        return self.p_sold(df) * self.expected_tier(df)


# ------------------------------------------------------ counterfactual price ----
def at_price(df: pd.DataFrame, new_price, hold_list_price: bool = True) -> pd.DataFrame:
    """Re-price listings: recompute every price-derived feature consistently.

    hold_list_price=True keeps the listing's list price (MRP) fixed, so lowering the price
    deepens the shown discount - which is how a price change looks on Amazon.
    """
    out = df.copy()
    p = np.broadcast_to(np.asarray(new_price, dtype=float), (len(out),)).copy()
    if (p <= 0).any():
        raise ValueError("prices must be positive")
    out["price"] = p
    out["rel_price"] = p / out["category_median_price"].to_numpy()
    out["log_rel_price"] = np.log(out["rel_price"])
    out["price_band"] = pd.cut(p, bins=PRICE_BAND_EDGES, labels=PRICE_BAND_LABELS, right=True).astype(str)
    if hold_list_price:
        lp = out["listPrice"].fillna(0).to_numpy()
        disc = lp > p
        out["discount_depth"] = np.where(disc, 1 - p / np.where(disc, lp, 1), 0.0)
    return out
