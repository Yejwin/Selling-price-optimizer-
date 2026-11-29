"""Day 1: load the Amazon India listings snapshot, clean it, and build features.

Pipeline (run with `python -m src.data_prep`):

1. convert_to_parquet  - read the 640 MB CSV once with DuckDB, keep only the
                          columns we need, write a compact Parquet file.
2. clean               - apply the cleaning rules from PROJECT_BRIEF 4.1, one
                          step at a time, logging how many rows each removes.
3. add_features        - relative price, discount depth, review/rating features,
                          price bands, and the hurdle-model targets.
4. attach_category_map - join English names / draft fee categories.
5. assign_fee_category - for MIXED buckets (storefronts like "Amazon Fashion"), pick a
                          fee category per listing from title keywords
                          (config/fee_category_rules.yaml); otherwise use the map.

Important data facts (see PROJECT_BRIEF 2.1):
- One snapshot, no time dimension.
- boughtInLastMonth is bucketed (50, 100, 200, ...) and 0 means "under 50 or not
  shown", NOT zero sales. So `sold` really means "50+ bought last month".
- isBestSeller is derived from sales -> it is kept for EDA only and must never be
  a model feature (see FEATURE_COLUMNS and LEAKAGE_COLUMNS).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.constants import LEAKAGE_COLUMNS, PRICE_BAND_EDGES, PRICE_BAND_LABELS  # noqa: F401 (re-exported)
from src.results import md_table, write_section

# DuckDB is a training-time dependency only: it is imported inside the two functions that read the
# raw CSV, so runtime code (the app) never needs it installed.

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "amazon" / "amz_in_total_products_data_processed.csv"
RAW_PARQUET = ROOT / "data" / "processed" / "listings_raw.parquet"
CLEAN_PARQUET = ROOT / "data" / "processed" / "listings_clean.parquet"
CATEGORY_MAP = ROOT / "config" / "category_map.csv"
TITLE_RULES = ROOT / "config" / "fee_category_rules.yaml"
RULE_TITLES_PARQUET = ROOT / "data" / "processed" / "rule_bucket_titles.parquet"
CROSSWALK = ROOT / "config" / "fee_category_crosswalk.csv"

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

# Price bands (Amazon fee thresholds) and LEAKAGE_COLUMNS live in src/constants.py.

# Columns a model may use. isBestSeller is deliberately absent (leakage).
# reviews/stars are partly consequences of sales -> Day 3 runs an ablation without them.
FEATURE_COLUMNS = [
    "log_rel_price", "discount_depth", "has_list_price",
    "stars", "has_rating", "log_reviews", "price_band", "categoryName",
]
TARGET_COLUMNS = ["sold", "tier", "log_tier"]


# ---------------------------------------------------------------- 1. load ----
def convert_to_parquet(csv_path: Path = RAW_CSV, out_path: Path = RAW_PARQUET) -> Path:
    """Read the raw CSV once with DuckDB and write only KEEP_COLUMNS to Parquet."""
    import duckdb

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
    if "amazon_fee_category_override" in cmap:
        cols.append("amazon_fee_category_override")
    out = df.merge(
        cmap[cols].rename(columns={"dataset_category": "categoryName", "confidence": "map_confidence"}),
        on="categoryName", how="left", validate="many_to_one",
    )
    return out


# ----------------------------------------------- 5. per-listing title rules ----
def load_title_rules(path: Path = TITLE_RULES) -> dict:
    """Load and compile the title rules. Patterns are case-insensitive regexes."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for r in cfg["rules"]:
        r["_rx"] = re.compile(r["pattern"], re.IGNORECASE)
        r["_ex"] = re.compile(r["exclude"], re.IGNORECASE) if r.get("exclude") else None
    return cfg


def match_title_rule(title: str, bucket: str, rules: list[dict]) -> dict | None:
    """Return the first rule that matches `title` (respecting only_in / not_in / exclude), else None."""
    if not isinstance(title, str):
        return None
    for r in rules:
        if r.get("only_in") and bucket not in r["only_in"]:
            continue
        if r.get("not_in") and bucket in r["not_in"]:
            continue
        if r["_rx"].search(title) and not (r["_ex"] is not None and r["_ex"].search(title)):
            return r
    return None


def apply_title_rules(titles: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """titles: columns asin, title, english_name. Returns asin, title_rule, title_rule_fee_category."""
    hits = [match_title_rule(t, b, cfg["rules"]) for t, b in zip(titles["title"], titles["english_name"])]
    return pd.DataFrame({
        "asin": titles["asin"].to_numpy(),
        "title_rule": [h["name"] if h else None for h in hits],
        "title_rule_fee_category": [h["fee_category"] if h else None for h in hits],
    })


def extract_rule_titles(cmap: pd.DataFrame, cfg: dict, csv_path: Path = RAW_CSV,
                        out_path: Path = RULE_TITLES_PARQUET) -> pd.DataFrame:
    """Read titles from the raw CSV, but only for listings in rule buckets (keeps it small)."""
    unknown = set(cfg["buckets"]) - set(cmap["english_name"])
    if unknown:
        raise ValueError(f"fee_category_rules.yaml names buckets missing from category_map.csv: {unknown}")
    buckets = cmap.loc[cmap["english_name"].isin(cfg["buckets"]), ["dataset_category", "english_name"]]
    import duckdb

    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    con.register("buckets", buckets)
    src = str(csv_path).replace("'", "''")
    titles = con.execute(
        f"SELECT t.asin, t.title, b.english_name FROM read_csv('{src}', header=true) t "
        "JOIN buckets b ON t.categoryName = b.dataset_category"
    ).df()
    titles.to_parquet(out_path, index=False)
    return titles


def assign_fee_category(df: pd.DataFrame, rule_hits: pd.DataFrame, buckets: list[str]) -> pd.DataFrame:
    """Final per-listing fee category: title rule if one matched, else the category-map value.

    fee_category_source records where each value came from:
      title_rule     - matched a keyword rule (mixed bucket)
      bucket_default - in a mixed bucket but no rule matched -> bucket's default from the map
      category_map   - ordinary category, mapped at category level
    """
    out = df.merge(rule_hits, on="asin", how="left", validate="one_to_one")
    out["fee_category"] = out["title_rule_fee_category"].fillna(out["fee_category_draft"])
    out["fee_category_source"] = np.select(
        [out["title_rule"].notna(), out["english_name"].isin(buckets)],
        ["title_rule", "bucket_default"], default="category_map",
    )
    return out.drop(columns=["title_rule_fee_category"])


MIN_PRICE_GROUP_SIZE = 30   # smaller product-type groups fall back to the whole bucket's median


def apply_price_groups(df: pd.DataFrame, min_size: int = MIN_PRICE_GROUP_SIZE) -> pd.DataFrame:
    """Relative price against a like-for-like median.

    In mixed buckets (e.g. "Amazon Fashion" holds Rs 300 watches and Rs 5,000 sarees) the bucket
    median is not a meaningful reference, so listings matched by a title rule are compared within
    bucket + product type ("<bucket> | watch"), provided that group has >= min_size listings.
    Everything else keeps its dataset category as the price group.
    """
    out = df.copy()
    sub = out["categoryName"].astype(str) + " | " + out["title_rule"].fillna("")
    group = np.where(out["title_rule"].notna(), sub, out["categoryName"].astype(str))
    sizes = pd.Series(group).map(pd.Series(group).value_counts()).to_numpy()
    out["price_group"] = np.where(sizes >= min_size, group, out["categoryName"].astype(str))
    out["category_median_price"] = out.groupby("price_group")["price"].transform("median")
    out["rel_price"] = out["price"] / out["category_median_price"]
    out["log_rel_price"] = np.log(out["rel_price"])
    return out


def load_crosswalk(path: Path = CROSSWALK) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8")


def assign_amazon_fee_category(df: pd.DataFrame, crosswalk: pd.DataFrame) -> pd.DataFrame:
    """Official Amazon referral-fee category per listing.

    1. A dataset category with a dedicated official row (category_map override) uses it,
       unless the listing's fee category came from a title rule (mixed buckets).
    2. Otherwise the draft fee category is translated via config/fee_category_crosswalk.csv.
    """
    out = df.copy()
    cw = crosswalk.set_index("fee_category_draft")
    missing = set(out["fee_category"].dropna()) - set(cw.index)
    if missing:
        raise ValueError(f"fee categories missing from fee_category_crosswalk.csv: {sorted(missing)}")
    via_cw = out["fee_category"].map(cw["amazon_fee_category"])
    conf_cw = out["fee_category"].map(cw["confidence"])
    override = out.get("amazon_fee_category_override", pd.Series("", index=out.index)).fillna("")
    use_override = (override != "") & (out["fee_category_source"] == "category_map")
    out["amazon_fee_category"] = np.where(use_override, override, via_cw)
    out["amazon_fee_confidence"] = np.where(use_override, "high (dedicated official row)", conf_cw)
    return out


def mapping_coverage(df: pd.DataFrame) -> list[dict]:
    """Share of cleaned rows by how their fee category was assigned, and with what confidence."""
    src = df["fee_category_source"] if "fee_category_source" in df else pd.Series("category_map", index=df.index)
    conf = df["map_confidence"].fillna("unmapped")
    key = np.where(src == "title_rule", "medium (title keyword rule)", src + " / " + conf)
    g = df.groupby(key).agg(categories=("categoryName", "nunique"), rows=("asin", "size"))
    g = g.sort_values("rows", ascending=False)
    return [
        {"fee category assigned by / confidence": k, "categories": int(r.categories),
         "rows": f"{int(r.rows):,}", "share_of_rows": f"{r.rows / len(df):.1%}"}
        for k, r in g.iterrows()
    ]


def rule_hits_table(df: pd.DataFrame, buckets: list[str]) -> list[dict]:
    """Per mixed bucket (cleaned rows): how many listings each rule claimed."""
    sub = df[df["english_name"].isin(buckets)]
    rows = []
    for bucket, g in sub.groupby("english_name"):
        counts = g["title_rule"].fillna("(bucket default)").value_counts()
        top = ", ".join(f"{k} {v:,}" for k, v in counts.items())
        rows.append({"bucket": bucket, "listings": f"{len(g):,}",
                     "matched by a rule": f"{g['title_rule'].notna().mean():.0%}", "breakdown": top})
    return rows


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


def report(raw: pd.DataFrame, clean_df: pd.DataFrame, log: list[dict],
           buckets: list[str] | None = None) -> str:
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
        "### Fee-category mapping coverage (cleaned rows)",
        "Category level: `config/category_map.csv`. Mixed buckets: per-listing title rules in "
        "`config/fee_category_rules.yaml`. Fee-category names are drafts until verified against the "
        "official fee page (Day 2).",
        "",
        md_table(mapping_coverage(clean_df)),
    ]
    if buckets:
        lines += [
            "",
            "### Title-rule hits in mixed buckets (cleaned rows)",
            md_table(rule_hits_table(clean_df, buckets)),
        ]
    if "amazon_fee_category" in clean_df:
        conf = clean_df["amazon_fee_confidence"].value_counts()
        lines += [
            "",
            "### Official Amazon fee category coverage (cleaned rows)",
            "Draft fee category -> official referral-fee row via `config/fee_category_crosswalk.csv`, or a "
            "dedicated official row via `amazon_fee_category_override` in `config/category_map.csv`.",
            "",
            md_table([{"confidence": k, "rows": f"{v:,}", "share_of_rows": f"{v / len(clean_df):.1%}"}
                      for k, v in conf.items()]),
            "",
            f"Distinct official fee categories used: {clean_df['amazon_fee_category'].nunique()}",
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
    cmap = load_category_map()
    clean_df = attach_category_map(clean_df, cmap)
    unmapped = clean_df.loc[clean_df["english_name"].isna(), "categoryName"].unique()
    if len(unmapped):
        print(f"WARNING: {len(unmapped)} categories missing from category_map.csv")

    rules = load_title_rules()
    titles = extract_rule_titles(cmap, rules, args.csv)
    hits = apply_title_rules(titles, rules)
    clean_df = assign_fee_category(clean_df, hits, rules["buckets"])
    print(f"Title rules: {hits['title_rule'].notna().sum():,} of {len(hits):,} mixed-bucket listings matched")
    clean_df = assign_amazon_fee_category(clean_df, load_crosswalk())
    clean_df = apply_price_groups(clean_df)

    clean_df.to_parquet(CLEAN_PARQUET, index=False)
    print(f"Wrote {len(clean_df):,} rows -> {CLEAN_PARQUET.relative_to(ROOT)}")

    write_section("data_prep", report(raw, clean_df, log, rules["buckets"]))
    print("Updated docs/results.md (section: data_prep)")


if __name__ == "__main__":
    main()
