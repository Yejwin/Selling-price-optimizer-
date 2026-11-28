"""Day 1: load the Amazon India listings snapshot, clean it, and build features.

Pipeline (run with `python -m src.data_prep`):

1. convert_to_parquet  - read the 640 MB CSV once with DuckDB, keep only the
                          columns we need, write a compact Parquet file.
2. clean               - apply the cleaning rules from PROJECT_BRIEF 4.1, one
                          step at a time, logging how many rows each removes.
3. add_features        - relative price, discount depth, review/rating features,
                          price bands, and the hurdle-model targets.
4. attach_category_map - join English names / draft fee categories.

Important data facts (see PROJECT_BRIEF 2.1):
- One snapshot, no time dimension.
- boughtInLastMonth is bucketed (50, 100, 200, ...) and 0 means "under 50 or not
  shown", NOT zero sales. So `sold` really means "50+ bought last month".
- isBestSeller is derived from sales -> it is kept for EDA only and must never be
  a model feature (see FEATURE_COLUMNS and LEAKAGE_COLUMNS).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from src.results import md_table, write_section

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "amazon" / "amz_in_total_products_data_processed.csv"
RAW_PARQUET = ROOT / "data" / "processed" / "listings_raw.parquet"
CLEAN_PARQUET = ROOT / "data" / "processed" / "listings_clean.parquet"
CATEGORY_MAP = ROOT / "config" / "category_map.csv"

# Columns kept from the CSV. title / imgUrl / productURL are dropped: they are
# large, and we do not use text or images in this prototype.
KEEP_COLUMNS = [
    "asin", "stars", "reviews", "price", "listPrice",
    "categoryName", "isBestSeller", "boughtInLastMonth",
]

# --- Cleaning parameters (modelling choices, not facts; documented in README) ---
MIN_CATEGORY_SIZE = 500          # brief 4.1: keep categories with >= 500 products
OUTLIER_QUANTILE = 0.999         # drop prices above this per-category quantile
MIN_VALID_BUCKET = 50            # smallest real bucket; values in (0, 50) are invalid
# A category where NO listing shows a sales bucket (e.g. thousands of laptops, zero
# sold) almost certainly did not have the field captured. A 0 there carries no
# information. Only exact zeros are flagged: per-category shares rise smoothly from
# 0.01% upward with no natural break, so any higher cutoff would be arbitrary and
# would mislabel genuinely low-selling categories. Day 3 decides on exclusion and
# can test cutoffs via LOW_SALES_REPORT_THRESHOLDS.
SALES_CAPTURED_MIN_SOLD = 1
LOW_SALES_REPORT_THRESHOLDS = [0.0005, 0.001, 0.002, 0.005, 0.01]

# Amazon India fee thresholds (PROJECT_BRIEF 3.1) used as price bands.
PRICE_BAND_EDGES = [0, 300, 500, 1000, np.inf]
PRICE_BAND_LABELS = ["0-300", "300-500", "500-1000", "1000+"]

# Columns a model may use. isBestSeller is deliberately absent (leakage).
# reviews/stars are partly consequences of sales -> Day 3 runs an ablation without them.
FEATURE_COLUMNS = [
    "log_rel_price", "discount_depth", "has_list_price",
    "stars", "has_rating", "log_reviews", "price_band", "categoryName",
]
LEAKAGE_COLUMNS = ["isBestSeller"]
TARGET_COLUMNS = ["sold", "tier", "log_tier"]


# ---------------------------------------------------------------- 1. load ----
def convert_to_parquet(csv_path: Path = RAW_CSV, out_path: Path = RAW_PARQUET) -> Path:
    """Read the raw CSV once with DuckDB and write only KEEP_COLUMNS to Parquet."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = ", ".join(f'"{c}"' for c in KEEP_COLUMNS)
    src = str(csv_path).replace("'", "''")
    dst = str(out_path).replace("'", "''")
    duckdb.execute(
        f"COPY (SELECT {cols} FROM read_csv('{src}', header=true)) "
        f"TO '{dst}' (FORMAT parquet, COMPRESSION zstd)"
    )
    return out_path


def load_raw(path: Path = RAW_PARQUET) -> pd.DataFrame:
    return pd.read_parquet(path)


# --------------------------------------------------------------- 2. clean ----
def clean(
    df: pd.DataFrame,
    min_category_size: int = MIN_CATEGORY_SIZE,
    outlier_quantile: float = OUTLIER_QUANTILE,
) -> tuple[pd.DataFrame, list[dict]]:
    """Apply cleaning rules in order. Returns (clean_df, log of rows removed per step).

    Order matters: outlier caps and category sizes are computed after invalid
    prices are removed, so bad rows cannot distort them.
    """
    log: list[dict] = []

    def step(name: str, keep_mask: pd.Series, frame: pd.DataFrame) -> pd.DataFrame:
        removed = int((~keep_mask).sum())
        log.append({"step": name, "rows_removed": removed, "rows_left": int(keep_mask.sum())})
        return frame[keep_mask]

    log.append({"step": "start", "rows_removed": 0, "rows_left": len(df)})

    df = step("price <= 0 or missing", df["price"].fillna(0) > 0, df)

    b = df["boughtInLastMonth"].fillna(0)
    df = step(
        f"invalid sales bucket (0 < value < {MIN_VALID_BUCKET})",
        (b == 0) | (b >= MIN_VALID_BUCKET), df,
    )

    cap = df.groupby("categoryName")["price"].transform(lambda s: s.quantile(outlier_quantile))
    df = step(f"price above per-category {outlier_quantile:.1%} quantile", df["price"] <= cap, df)

    sizes = df.groupby("categoryName")["asin"].transform("size")
    df = step(f"category with < {min_category_size} products", sizes >= min_category_size, df)

    df = df.copy()
    n_sold = df.groupby("categoryName")["boughtInLastMonth"].transform(lambda s: int((s > 0).sum()))
    df["sales_captured"] = n_sold >= SALES_CAPTURED_MIN_SOLD
    return df.reset_index(drop=True), log


# ------------------------------------------------------------ 3. features ----
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features and hurdle targets. Pure: returns a new frame."""
    df = df.copy()
    df["category_median_price"] = df.groupby("categoryName")["price"].transform("median")
    df["rel_price"] = df["price"] / df["category_median_price"]
    df["log_rel_price"] = np.log(df["rel_price"])

    lp = df["listPrice"].fillna(0)
    df["has_list_price"] = lp > 0
    discounted = lp > df["price"]
    df["discount_depth"] = np.where(discounted, 1 - df["price"] / lp.where(discounted, 1), 0.0)

    df["reviews"] = df["reviews"].fillna(0)
    df["stars"] = df["stars"].fillna(0)
    df["log_reviews"] = np.log1p(df["reviews"])
    df["has_rating"] = df["stars"] > 0  # stars == 0 means "no rating yet", not a 0-star rating

    df["price_band"] = pd.cut(
        df["price"], bins=PRICE_BAND_EDGES, labels=PRICE_BAND_LABELS, right=True
    )

    bought = df["boughtInLastMonth"].fillna(0)
    df["sold"] = bought > 0                       # "50+ bought last month"
    df["tier"] = bought.where(df["sold"])         # NaN when not sold (censored)
    df["log_tier"] = np.log(df["tier"])
    return df


# -------------------------------------------------------- 4. category map ----
def load_category_map(path: Path = CATEGORY_MAP) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def attach_category_map(df: pd.DataFrame, cmap: pd.DataFrame) -> pd.DataFrame:
    cols = ["dataset_category", "english_name", "parent_group", "fee_category_draft", "confidence"]
    out = df.merge(
        cmap[cols].rename(columns={"dataset_category": "categoryName", "confidence": "map_confidence"}),
        on="categoryName", how="left", validate="many_to_one",
    )
    return out


def mapping_coverage(df: pd.DataFrame) -> list[dict]:
    """Share of cleaned rows by mapping confidence (unmapped shown as 'unmapped')."""
    conf = df["map_confidence"].fillna("unmapped")
    counts = conf.value_counts()
    cats = df.groupby(conf)["categoryName"].nunique()
    return [
        {"confidence": k, "categories": int(cats[k]), "rows": int(v), "share_of_rows": f"{v / len(df):.1%}"}
        for k, v in counts.items()
    ]


# ---------------------------------------------------------------- report ----
def low_sales_table(clean_df: pd.DataFrame, cat_stats: pd.DataFrame) -> list[dict]:
    total_sold = int(clean_df["sold"].sum())
    n_sold = clean_df.groupby("categoryName")["sold"].sum()
    rows = []
    for t in LOW_SALES_REPORT_THRESHOLDS:
        keep = cat_stats["share_sold"] > t
        rows.append({
            "drop if share_sold <=": f"{t:.2%}",
            "categories kept": int(keep.sum()),
            "rows kept": f"{int(cat_stats.loc[keep, 'n'].sum()):,}",
            "sold listings kept": f"{int(n_sold[keep].sum()):,} of {total_sold:,}",
        })
    return rows


def report(raw: pd.DataFrame, clean_df: pd.DataFrame, log: list[dict]) -> str:
    n = len(raw)
    raw_sold = (raw["boughtInLastMonth"].fillna(0) > 0).mean()
    cat_stats = clean_df.groupby("categoryName").agg(
        english=("english_name", "first"), n=("asin", "size"), share_sold=("sold", "mean"),
        captured=("sales_captured", "first"),
    )
    not_captured = cat_stats[~cat_stats["captured"]].sort_values("n", ascending=False)

    lines = [
        "## Data preparation (`python -m src.data_prep`)",
        "",
        "### Raw snapshot",
        md_table([
            {"metric": "rows", "value": f"{n:,}"},
            {"metric": "unique asin", "value": f"{raw['asin'].nunique():,}"},
            {"metric": "share price > 0", "value": f"{(raw['price'] > 0).mean():.1%}"},
            {"metric": "share listPrice > 0", "value": f"{(raw['listPrice'] > 0).mean():.1%}"},
            {"metric": "share boughtInLastMonth > 0", "value": f"{raw_sold:.1%}"},
            {"metric": "distinct categories", "value": raw["categoryName"].nunique()},
            {"metric": "max price (INR)", "value": f"{raw['price'].max():,.0f}"},
        ]),
        "",
        "### Cleaning steps (rows removed per rule, in order)",
        md_table(log),
        "",
        "### Cleaned dataset",
        md_table([
            {"metric": "rows", "value": f"{len(clean_df):,}"},
            {"metric": "categories", "value": clean_df["categoryName"].nunique()},
            {"metric": "share sold (50+ last month)", "value": f"{clean_df['sold'].mean():.1%}"},
            {"metric": "categories with at least one sold listing (sales_captured)",
             "value": int(cat_stats["captured"].sum())},
            {"metric": "rows in sales-captured categories",
             "value": f"{int(clean_df['sales_captured'].sum()):,}"},
        ]),
        "",
        f"### Categories flagged `sales_captured = False` ({len(not_captured)})",
        "Zero listings with a sales bucket: the field was almost certainly not captured for these "
        "categories, so a 0 is uninformative. Exclusion from modelling is decided on Day 3.",
        "",
        md_table([
            {"category (English)": r.english, "products": f"{r.n:,}"}
            for r in not_captured.itertuples()
        ]),
        "",
        "### Low-sales continuum (for the Day 3 cutoff decision)",
        "Per-category share sold rises smoothly from 0.01% with no natural break. Effect of "
        "dropping categories whose share sold is at or below each cutoff:",
        "",
        md_table(low_sales_table(clean_df, cat_stats)),
        "",
        "### Category mapping coverage (cleaned rows, `config/category_map.csv`)",
        "Fee-category mapping is a draft until verified against the official fee page (Day 2).",
        "",
        md_table(mapping_coverage(clean_df)),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=RAW_CSV)
    ap.add_argument("--force-convert", action="store_true", help="rebuild the raw Parquet file")
    args = ap.parse_args(argv)

    if args.force_convert or not RAW_PARQUET.exists():
        print(f"Converting {args.csv.name} -> {RAW_PARQUET.name} ...")
        convert_to_parquet(args.csv, RAW_PARQUET)
    raw = load_raw()
    print(f"Loaded {len(raw):,} raw rows")

    clean_df, log = clean(raw)
    clean_df = add_features(clean_df)
    clean_df = attach_category_map(clean_df, load_category_map())
    unmapped = clean_df.loc[clean_df["english_name"].isna(), "categoryName"].unique()
    if len(unmapped):
        print(f"WARNING: {len(unmapped)} categories missing from category_map.csv")

    clean_df.to_parquet(CLEAN_PARQUET, index=False)
    print(f"Wrote {len(clean_df):,} rows -> {CLEAN_PARQUET.relative_to(ROOT)}")

    write_section("data_prep", report(raw, clean_df, log))
    print("Updated docs/results.md (section: data_prep)")


if __name__ == "__main__":
    main()
