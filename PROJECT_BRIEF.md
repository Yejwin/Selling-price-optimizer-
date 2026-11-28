# Seller Pricing Optimizer (India) — Project Brief for Claude Code

**One-line description:** A two-segment pricing tool for marketplace sellers in India.
- **Segment 1 — E-commerce (Amazon India):** demand/price-positioning model *estimated from real listing data* + *official Amazon India fee rate card* + profit-maximizing price optimizer.
- **Segment 2 — Quick commerce (Blinkit / Zepto / Instamart):** a *scenario simulator* built on **stated assumptions** (no usable public data exists), with sensitivity analysis.

This is a **prototype for a student portfolio**. It must be honest about what is estimated from data and what is assumed.

---

## 0. How to use this file

1. Put this file in the repo root as `PROJECT_BRIEF.md` and copy section 14 into `CLAUDE.md`.
2. Work **one day at a time** (section 12). Use plan mode first, read the plan, then implement.
3. Commit after every milestone.
4. After each day: run it, read every file, and be able to explain it. The owner will defend this in interviews.

---

## 1. Hard rules (read first)

1. **Never claim what the data cannot support.** Allowed claims: "price-positioning model on an Amazon India listings snapshot", "profit optimizer using Amazon India's published fee schedule", "quick-commerce scenario analysis under stated assumptions".
   **Forbidden claims:** "quick-commerce demand model", "price elasticity" (the data is a single cross-sectional snapshot), "live platform", "real users/sellers", "increases profit by X%" as an observed result (profit effects are *model-estimated*).
2. **Do not invent numbers.** Fees, commissions, metrics: each value comes from the official page, a labelled assumption, or a script output. Unknown = `TODO`.
3. **Every assumption goes in a config file** with `source`, `date_accessed` and a `confidence` tag: `official` | `third_party_estimate` | `assumed`.
4. **No leakage:** do not use `isBestSeller` as a model feature (it is derived from sales).
5. **No scraping** of marketplace sites for data. Official fee pages may be read once to build the fee config.
6. **Every reported number comes from a script** that writes to `docs/results.md`.

---

## 2. Data

### 2.1 Primary dataset — Amazon India listings snapshot (REAL, usable)
File: `amz_in_total_products_data_processed.csv` (about 670 MB uncompressed, provided as a zip by the user; place it in `data/raw/`; it is gitignored).

Verified facts (from the owner's file):
- 1,589,160 rows, every `asin` unique → **one snapshot, no time dimension**.
- Columns: `asin, title, imgUrl, productURL, stars, reviews, price, listPrice, categoryName, isBestSeller, boughtInLastMonth`.
- `price` > 0 for 94.2% of rows; `listPrice` > 0 for only 33.5%; max price about ₹10.4 lakh (outliers).
- `boughtInLastMonth` > 0 for only **5.2%** of rows, and values are **coarse buckets** (50, 100, 200, 300, 400, 500, 1000, ...). A `0` means "under 50 or not shown", **not** zero sales.
- 214 distinct `categoryName` values; **titles and many category names are in Hindi**, some in English. Needs an English mapping.
- `isBestSeller` strongly tied to sales (66.7% of bestsellers have sales vs 5.3% of non-bestsellers) → leakage → exclude.
- Early signal check (categories with >= 500 products): share of products with sales is 7.2% for items priced under half the category median vs 4.0% for items over twice the median → price positioning has signal, but is confounded.
- Discount depth vs sales is non-monotonic (likely inflated list prices on deep discounts) → handle carefully, include ablation.
- The file's timestamp suggests an early-2024 snapshot while fee schedules are from late 2026 → state this mismatch as a limitation.

### 2.2 Datasets that must NOT be used for claims (checked, synthetic or toy)
- `Ecommerce_Delivery_Analytics_New.csv` — 100k orders; uniform platform/category counts, 13 feedback strings used equally, broken timestamps.
- `qcommerce_orders_2015..2025.csv` — about 10M orders; identical per-item price across categories, discount uncorrelated with order size, "Dunzo Daily" 100% of 2015 orders, same 499 dark stores every year.
- `zepto_sales_dataset.csv` — 300 rows, 10 products; prices random per row, current price above original price in 73% of rows, orders uncorrelated with price/discount.
Optional: may be used **only** as a clearly-labelled *synthetic test bed* for API/dashboard plumbing. Never for results or resume claims.

---

## 3. Fee models

### 3.1 Amazon India — official (source: https://sell.amazon.in/fees-and-pricing , read 27 Nov 2026)
Fee components (all exclude GST; **18% GST applies to all fees**):
- **Referral fee**: percentage of selling price, by fee category and **price band**. Most categories are **0% up to ₹1,000**, then a category-specific rate on the price (examples from the page: Shoes 8% above ₹1,000; Fashion Jewellery 22.5% above ₹1,000; Beauty - Makeup 7% above ₹1,000; Grocery Dried fruits and nuts 9% above ₹1,000). Some categories have different bands (₹300 / ₹500) and a few have flat rates (e.g. Mobile phones 5%).
- **Closing fee**: flat ₹ amount by price band, fee-category group and fulfilment channel. For the Fulfilment Centre (FC) channel the page lists groups: ₹27 (items ₹0–300, "Group #"), ₹23 (₹301–500, "Group ##"), ₹21 (₹0–300, Group A), ₹14 (₹0–300, Group B), ₹19 (₹301–500, Group C), ₹15 (₹301–500, Group D), ₹75 for some items above ₹1,000. **A closing-fee increase took effect 7 Sep 2026** (+₹1 up to ₹500, +₹3 above ₹500; FC, Easy Ship, Seller Flex). Verify whether the listed amounts are post-increase.
- **Weight-handling (shipping) fee**: by weight (min chargeable 500 g, then per 500 g), distance (local/regional/national) and channel. **These tables and the Easy Ship / Self Ship / Seller Flex closing-fee tables are images on the page** → the owner must transcribe them. Leave `TODO` until provided.
- Other FC fees (per unit): pick and pack ₹17 for standard items up to 1 kg, etc.; storage ₹50 per cubic foot per month.

**Implementation:** `config/fees_amazon_in.yaml`, built from the official page, every field tagged `confidence: official`. Referral-fee rows should be parsed programmatically from the page text, then reviewed manually. The mapping from the dataset's 214 `categoryName` values to Amazon fee categories is **approximate**: build `config/category_map.csv` (dataset category → English name → fee category), mark unmapped ones as "Other products" of the nearest parent, and report the mapping coverage in the README. The owner must review this mapping.

Fee function (pure, tested): `net_profit_per_unit(price, cost, fee_category, weight_g, channel, profile) -> float` where
`profit = price - cost - (referral + closing + weight_handling + other) * 1.18`.
Write at least 8 unit tests with hand-verified numbers, including values just below and just above the ₹300 / ₹500 / ₹1,000 thresholds.

**Expected insight:** fees are *non-smooth in price* (they jump at thresholds), so the profit-maximizing price can sit just below a threshold. Show this on a profit-curve plot.

### 3.2 Quick commerce — assumptions only (no official public rate card)
Blinkit/Zepto/Instamart commissions are finalized per brand/category during onboarding. Public figures are third-party and conflict. Encode them as **ranges with `confidence: third_party_estimate`**, and run low / mid / high scenarios.

`config/fees_quickcommerce_assumptions.yaml` (values below are the third-party claims found on 27 Nov 2026; keep the source and tag in the file):
```yaml
blinkit:
  commission_pct: {low: 2, mid: 10, high: 20}   # sources vary: 2-18% and 8-20%
  inwarding_fee_per_unit: 5                      # third-party estimate
  gst_on_fees_pct: 18
zepto:
  commission_pct: {low: 3, mid: 11, high: 20}    # third-party: 3-20%
  fulfilment_fee_per_unit: 55                    # third-party estimate
  storage_per_unit_per_day: {d1_21: 1.0, d22_45: 1.5, d46_plus: 2.0}   # third-party
  gst_on_fees_pct: 18
instamart:
  commission_pct: {low: 3, mid: 12, high: 22}    # third-party: 3-18%; one report suggests 20-22%
  gst_on_fees_pct: 18
common:
  seller_funded_discount_pct: {low: 0, mid: 5, high: 15}   # assumed
  days_in_dark_store: {low: 7, mid: 21, high: 45}          # assumed
```
All `mid` values are the owner's modelling choices, **not** sourced facts. Label them `assumed`.

---

## 4. Modeling (Segment 1: E-commerce)

Because the data is a single snapshot with a censored, bucketed sales proxy, this is a **price-positioning model**, not an elasticity model.

### 4.1 Data preparation (`src/data_prep.py`)
- Load with `usecols` (drop `title`, `imgUrl`, `productURL`) and convert to Parquet. Use DuckDB or pyarrow; avoid loading the raw CSV repeatedly.
- Clean: drop `price <= 0`; clip/remove extreme price outliers (e.g. above the 99.9th percentile per category) and report how many rows were removed; keep categories with >= 500 products (about 179 categories in the exploratory check).
- Map categories to English (section 3.1).
- Features:
  - `rel_price = price / category_median_price` (use `log`)
  - `discount_depth = 1 - price/listPrice` when `listPrice > price`, else 0, plus `has_list_price` indicator
  - `stars`, `log1p(reviews)`, category (categorical or target-encoded), price band indicators
- Targets: `sold = boughtInLastMonth > 0` (i.e. "50+ bought last month"), and `tier = boughtInLastMonth` among sold items.
- **Exclude** `isBestSeller`.

### 4.2 Models (`src/demand.py`) — hurdle structure
1. **Baselines:** category base rate of `sold`; price-only logistic model.
2. **Stage 1:** logistic regression and gradient boosting (LightGBM) for `P(sold | features)`.
3. **Stage 2:** regression on `log(boughtInLastMonth)` among sold items (or ordinal model on tiers).
4. **Sales proxy:** `S(price) = P(sold | price, ...) * E[boughtInLastMonth | sold, price, ...]` — an *expected monthly sales proxy*, not units.
5. **Ablations:** with vs without `reviews` and `stars` (they are partly *consequences* of sales; report both).

### 4.3 Splits and evaluation (`src/evaluate.py`)
No time dimension → no time split. Use:
- **Stratified-by-category random split** for the main metrics.
- **Group hold-out by category** (train on some categories, test on unseen ones) to measure transfer.
Metrics: ROC-AUC and PR-AUC (stage 1), calibration curve, MAE on log tiers (stage 2), lift vs. the category-base-rate baseline.
Report `rel_price` partial dependence plots and the discount-depth plot (expect non-monotonic).

### 4.4 Optimizer (`src/optimizer.py`)
`expected_profit_proxy(p) = S(p) * net_profit_per_unit(p, cost, ...)` over a price grid (e.g. 0.6x–1.6x category median, step ₹1 or finer near thresholds).
Constraints: `p > cost + fees` and an optional minimum margin. Output: recommended price, profit-proxy curve, runner-up prices, and an uncertainty range (bootstrap over the model, or +/-X% on the sales proxy).
**New-seller case:** a new listing has `reviews = 0` and no stars; the model already sees many such listings, so cold start is handled by the features. Document the assumed defaults.

**Policy comparison (model-estimated, not observed):** recommended price vs (a) cost-plus 20%, (b) category median price, (c) the listing's current price in the data. State clearly that this is estimated under the model.

---

## 5. Quick-commerce simulator (Segment 2)

Reuse the same optimizer with:
- the quick-commerce fee profile (section 3.2) in place of Amazon's;
- the **same sales-proxy shape** from Segment 1, scaled by an *assumed* demand-sensitivity scenario (`low / mid / high`; set the range from the Segment 1 model's implied sensitivity of `S` to `log(rel_price)`, then widen it and label it `assumed`).
Outputs: for each platform and each scenario, the recommended price and expected profit proxy, plus a **sensitivity table** (commission x demand sensitivity x discount funding). No accuracy metrics. The message of this segment is *"how robust is the recommendation to the unknowns?"*

Unit economics to model: commission, GST on fees, per-unit inwarding/fulfilment, storage cost by days held, seller-funded discount. If the recommendation barely moves across scenarios, say it is robust; if it swings, say so.

---

## 6. Architecture

```
seller-pricing-optimizer/
  CLAUDE.md
  PROJECT_BRIEF.md
  README.md
  requirements.txt
  config/
    fees_amazon_in.yaml
    fees_quickcommerce_assumptions.yaml
    category_map.csv
  data/raw/            (gitignored)
  data/processed/      (gitignored, parquet)
  notebooks/01_eda.ipynb
  src/
    data_prep.py
    fees.py            # pure functions, both segments
    demand.py          # hurdle model, baselines, ablations
    optimizer.py
    simulator_qc.py    # quick-commerce scenarios
    evaluate.py
  api/main.py          # FastAPI
  app/streamlit_app.py # two tabs: E-commerce / Quick-commerce simulator
  tests/
  Dockerfile
  docs/results.md      # tables + plots, generated
```

**API**
- `POST /recommend/ecommerce`: `category, cost, weight_g, channel, optional current_price, stars, reviews` → recommended price, profit-proxy curve, fee breakdown, uncertainty range.
- `POST /simulate/quickcommerce`: `platform, cost, scenario overrides` → table of recommended prices across scenarios.
- `GET /health`.

**Streamlit:** Tab 1 (Amazon India, labelled "estimated from data"), Tab 2 (Quick commerce, labelled "scenario analysis — assumptions"). Each tab shows its confidence labels and limitations banner.

**Deployment:** Docker; deploy on AWS (EC2 free tier is simplest) or a free UI host as a fallback. Check cost, stop the instance when not demoing. Include a 2-minute recorded walkthrough.

---

## 7. Evaluation summary table (goes in README)

| Check | Segment | Metric |
|---|---|---|
| Stage-1 prediction | E-commerce | ROC-AUC, PR-AUC, calibration vs category base rate |
| Transfer | E-commerce | Same metrics on held-out categories |
| Feature ablation | E-commerce | With/without reviews & stars |
| Fee correctness | Both | Unit tests vs hand-calculated examples |
| Policy comparison | E-commerce | Model-estimated profit proxy: recommended vs cost-plus vs median vs current |
| Fee-threshold effect | E-commerce | Profit curve around ₹300 / ₹500 / ₹1,000 |
| Robustness | Quick commerce | Sensitivity table across commission x sensitivity x discount |

---

## 8. Limitations to state in the README

- Single cross-sectional snapshot: associations, **not causal** price effects; no within-product elasticity.
- `boughtInLastMonth` is bucketed and censored (0 = unknown/<50); the sales proxy is not unit sales.
- Price and sales are confounded by product quality, brand, ranking, and reviews (which are partly consequences of sales).
- Snapshot date (about early 2024) differs from fee-schedule date (Nov 2026).
- Category-to-fee mapping is approximate.
- Policy profit is **model-estimated**, not observed; no live price experiments.
- Quick-commerce fees and demand sensitivity are **assumptions** from third-party sources; sensitivity analysis only, no validation.

---

## 9. Definition of done

- [ ] Runs from a clean clone using README steps
- [ ] `pytest` passes (fees, optimizer, data prep)
- [ ] `docs/results.md` generated by scripts; README tables match it
- [ ] Fee configs contain source URL, access date and confidence tags
- [ ] Both Streamlit tabs show confidence labels and the limitations banner
- [ ] Live demo link + recorded walkthrough
- [ ] Every resume number appears in `docs/results.md`

---

## 10. Resume bullets (fill with real numbers only; label as prototype)

**Seller Pricing Optimizer — India (prototype)** | Python, LightGBM, scikit-learn, DuckDB, FastAPI, Streamlit, Docker, AWS
- Built a price-positioning model on [N] Amazon India listings (hurdle model: [AUC/PR-AUC] vs [baseline]) and a profit optimizer using Amazon India's published fee rate card, including threshold effects at ₹300/₹500/₹1,000.
- Added a quick-commerce scenario simulator (Blinkit/Zepto/Instamart) with sensitivity analysis over commission, demand and discount-funding assumptions; deployed as a Dockerized FastAPI/Streamlit app on AWS.

(Do not write "elasticity", "live", "users" or observed profit uplift.)

---

## 11. Interview questions to prepare

- Why a hurdle model? What does `boughtInLastMonth = 0` mean here?
- Why no time split? What did you do instead, and what are its weaknesses?
- Why exclude `isBestSeller`? What other leakage risks exist (reviews, stars)?
- What does a non-smooth fee schedule do to the optimal price?
- Why can't this data estimate a price elasticity, and what experiment would?
- How did you handle quick commerce without data, and how do you know the recommendation is robust?
- How accurate is your category-to-fee mapping, and how would you improve it?

---

## 12. Schedule (7 days max; with Claude Code, expect about 2–3 days wall-clock)

| Day | Goal | Done when |
|---|---|---|
| 1 | Data load -> Parquet, cleaning, EDA, category mapping | `data_prep.py` works; EDA notebook; mapping coverage reported |
| 2 | Fee configs + `fees.py` + tests | 8+ hand-verified tests pass; owner transcribes the image-only tables |
| 3 | Hurdle model, baselines, ablations | Metrics table for in-category and held-out-category splits |
| 4 | Optimizer + policy comparison + threshold plots | `evaluate.py` writes results to `docs/results.md` |
| 5 | Quick-commerce simulator + sensitivity table | Scenario outputs for 3 platforms |
| 6 | FastAPI + Streamlit (2 tabs) + Docker | `docker run` serves everything locally; API tests pass |
| 7 | Deploy, README, recording, resume bullets | Live link, README with results and limitations |

**If time slips:** drop LightGBM (keep logistic + stage-2 regression) and the held-out-category split; never drop the fee tests or the limitations section.

---

## 13. Claude Code kickoff prompts

**Day 1:** "Read PROJECT_BRIEF.md and CLAUDE.md. Create the repo structure from section 6. I will place the Amazon zip in data/raw. Build `data_prep.py` to load only the needed columns, convert to Parquet with DuckDB/pyarrow, apply the cleaning rules in 4.1, and write notebooks/01_eda.ipynb reproducing the facts in 2.1 (row count, share with sales, price outliers, categories). Also draft `config/category_map.csv` mapping the dataset's categories to English names and Amazon fee categories; flag low-confidence rows for my review. Do not train models yet. Explain each step."

**Day 2:** "Implement `config/fees_amazon_in.yaml` from the official page (https://sell.amazon.in/fees-and-pricing) with source, date and confidence tags; parse the referral-fee table programmatically and show me the result for review. Leave image-only tables as TODO. Implement `src/fees.py` as pure functions with 8+ unit tests, including threshold edge cases. I will supply hand-calculated expected values."

**Day 3:** "Implement `src/demand.py` per 4.2: baselines, logistic and LightGBM stage 1, stage-2 regression, and the with/without reviews/stars ablation. Evaluate with the two splits in 4.3 and save metrics to docs/results.md. Explain why the target is censored and how the hurdle structure handles it."

**Day 4:** "Implement `src/optimizer.py` and the policy comparison per 4.4, including profit-curve plots around the ₹300/₹500/₹1,000 thresholds and an uncertainty range."

**Day 5:** "Implement `src/simulator_qc.py` and `config/fees_quickcommerce_assumptions.yaml` per sections 3.2 and 5. Produce the sensitivity table. Every assumption must carry its confidence tag; do not add validation metrics."

**Day 6:** "Build the FastAPI endpoints and the two-tab Streamlit app (section 6) with confidence labels and a limitations banner, plus a Dockerfile and API tests."

**Day 7:** "Write the README from docs/results.md (no numbers that are not in it), include the limitations from section 8, and help me draft resume bullets using only numbers in docs/results.md."

---

## 14. CLAUDE.md (copy into repo root)

```markdown
# Project: Seller Pricing Optimizer (India)
Two segments: (1) Amazon India price-positioning model + profit optimizer using official fees;
(2) quick-commerce scenario simulator under stated assumptions.

## Rules
- Follow PROJECT_BRIEF.md; one day's scope at a time; summarize and stop after each day.
- Never claim causal price effects or "elasticity": the data is a single snapshot.
- Never use isBestSeller as a feature (leakage). Treat boughtInLastMonth == 0 as censored (<50 or unknown).
- Fee and assumption values live only in config/*.yaml with source, date_accessed and confidence
  (official | third_party_estimate | assumed). Unknown values stay TODO. Do not invent numbers.
- Do not scrape marketplaces. Do not use the synthetic quick-commerce CSVs for any result.
- Every reported number must be produced by a script and written to docs/results.md.
- Write tests for fees (including price-threshold edge cases), optimizer and data prep; run them before finishing a task.
- Explain what you build in plain language so I can defend it in an interview.
- No claims of real users, live platforms or observed profit uplift anywhere.

## Stack
Python, pandas/DuckDB/pyarrow, scikit-learn, LightGBM, statsmodels, FastAPI, Streamlit, Docker, pytest.
```

---

## 15. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Category mapping to fee categories is messy | Map the top categories well (cover most rows), use "Other products" for the rest, report coverage |
| Image-only fee tables not transcribed in time | Use FC channel only (text is available), mark others TODO and exclude them from the UI |
| Stage-1 signal weak after controls | Report honestly; keep the fee-threshold analysis and the quick-commerce simulator, which stand on their own |
| Loading the 670 MB file is slow or memory-heavy | Convert once to Parquet; use DuckDB queries and column selection |
| Time overrun | Cut LightGBM and the held-out-category split; keep tests, optimizer, simulator, README limitations |
