# Seller Pricing Optimizer (India) — prototype

Finds the price that leaves a marketplace seller the most profit **after platform fees**, for two kinds of
marketplace:

1. **Amazon India**: a demand model trained on **1.4 million public Amazon India listings**, combined with
   **Amazon's official fee schedule** (234 fee categories, parsed from the official page).
2. **Quick commerce (Blinkit, Zepto, Instamart)**: a **what-if simulator** built on reported fees and stated
   assumptions, because no public data or official rate card exists.

> **Prototype for a student portfolio.** No real sellers, users or live platform data. Profit figures are
> model-estimated, not observed, and price effects are associations in one snapshot, not causal effects.
> See [Limitations](#limitations).

| Amazon India tab | Quick-commerce tab |
|---|---|
| ![Amazon tab](docs/screenshots/amazon_tab.png) | ![Quick-commerce tab](docs/screenshots/quickcommerce_tab.png) |

---

## What it shows a seller

Pick a category and enter your cost, weight and shipping method. The app shows:

- **The best price for four cases of how shoppers react to price.** The answer depends on how many buyers a higher
  price puts off, which nobody knows exactly, so the app shows each case side by side.
- **Profit-per-unit and profit curves**, with Amazon's fee jumps at ₹300 / ₹500 / ₹1,000 marked.
- **Your profit** and **what the platform charges** (referral, closing, shipping, packing, GST) at the chosen price.
- For quick commerce: **which unknown matters most** and the best price under 27 what-if cases.

## Key results

All numbers below are produced by scripts and recorded in [`docs/results.md`](docs/results.md).

**1. Fee thresholds create cliffs.** Amazon's referral fee applies to the **whole** price once a threshold is
crossed (Amazon's own example: ₹1,450 × 7% = ₹101.5). For fashion jewellery (100 g, shipped by Amazon), total
fees are **₹132.16 at ₹1,000 but ₹427.43 at ₹1,001**, which takes fees from 13.2% to 42.7% of the price for
₹1 more. Under the assumed "shoppers react somewhat" case, the optimizer prices a new men's shoe listing at
**exactly ₹1,000**.

**2. Demand model (hurdle model, 1,415,813 listings, random split stratified by category):**

| Model | ROC-AUC | PR-AUC | Within-category AUC | Top-decile lift |
|---|---|---|---|---|
| Category base rate (baseline) | 0.881 | 0.387 | 0.500 | 5.7x |
| Price only (baseline) | 0.562 | 0.069 | 0.617 | 1.4x |
| Logistic regression, full | 0.946 | 0.542 | 0.898 | 7.3x |
| **LightGBM, full** | **0.956** | **0.604** | **0.913** | **7.7x** |
| LightGBM, without reviews/stars | 0.900 | 0.433 | 0.702 | 6.0x |

- **Within-category AUC** is the honest metric for pricing: the category alone already gets 0.881 overall AUC, but
  pricing compares listings *within* a category.
- **Removing reviews and stars** drops within-category AUC from 0.913 to 0.702. Reviews are partly a *result* of
  sales, so this ablation measures that leakage risk.
- **Unseen categories** (5-fold hold-out by category): LightGBM reaches ROC-AUC **0.922 ± 0.015**, against
  0.730 ± 0.053 for the parent-group baseline.
- **Stage 2** (how far above the 50-sales bar a listing goes): MAE on log(bucket) of **0.679**, against 0.854
  for the category-mean baseline.

**3. Cost-plus pricing loses money once fees are counted.** On 1,449 real test listings (assuming a unit cost of
50% of the current price), pricing at cost + 20% leaves **95% of listings selling at a loss per unit**.

**4. The data alone can't pin down the price, so robustness matters.** In a single snapshot, pricier products tend
to be better products, so the measured price response is weak (median d log(sales proxy) / d log(price) = −0.47
for LightGBM). With a response that weak, the profit-maximising price runs to the top of the search range. Each
recommendation was therefore **chosen under one assumption and scored under all the others**
(expected-profit index, current prices = 100):

| Price chosen under ↓ / scored under → | Model's own response | Alternative model | Assumed −1.5 | Assumed −2.5 | Assumed −4 |
|---|---|---|---|---|---|
| Recommended (model's own response) | 210 | 218 | 143 | 107 | **61** |
| **Recommended (assumed −2.5)** | **146** | **125** | **134** | **121** | **101** |

The "−2.5" recommendation beats current pricing under **every** assumption tested. The data-only one doesn't.
33% of the −2.5 recommendations sit at a fee threshold or up to ₹20 below it, against 17% of current prices.

**5. Quick commerce: the unknown that matters is how shoppers react, not the commission.** Varying one assumption
at a time (Blinkit, Instamart), a wrong guess about how shoppers react to price costs up to **41.5–42.0%** of
achievable profit. Getting commission or discount wrong costs at most **5.0%**. Under the reported ₹55
fulfilment fee plus storage, a ₹299 snack is **loss-making on Zepto** at its typical price (−2% margin), against
27% on Blinkit and Instamart.

## How it works

```mermaid
flowchart LR
    A[Amazon India listings CSV<br/>1.59M rows] -->|src/data_prep.py<br/>DuckDB, cleaning, features| B[Clean listings<br/>1.49M rows]
    F[Official Amazon fee page<br/>text + images] -->|src/fee_page_parser.py<br/>+ hand-transcribed images| G[config/fees_amazon_in*.yaml]
    B -->|src/demand.py<br/>hurdle model: LightGBM / logistic| M[Sales proxy model]
    M --> O[src/optimizer.py<br/>price grid x fees x sales proxy]
    G --> O
    Q[config/fees_quickcommerce_assumptions.yaml<br/>reported fees + assumptions] --> S[src/simulator_qc.py]
    O --> SV[src/service.py]
    S --> SV
    SV --> API[FastAPI<br/>api/main.py]
    SV --> UI[Streamlit<br/>app/streamlit_app.py]
```

- **Sales proxy.** `boughtInLastMonth` is a bucket (50, 100, 200, …) and **0 means "under 50 or not shown"**,
  not zero sales. A hurdle model predicts P(50+ sold) and the expected bucket among sold listings. Their product is
  an *expected-bucket score* for comparing prices, not unit sales.
- **Fees** are exact: referral by price band (whole price), closing fee by band and category group, weight-based
  shipping, pick & pack, storage, and 18% GST on fees (with a switch for sellers who claim GST back).
- **Optimizer:** expected profit = sales proxy × (price − cost − fees), searched over 0.6×–1.6× the category median.
  The grid always includes ₹1 below, at and above each fee threshold.
- **Leakage control:** `isBestSeller` is never a feature (it is derived from sales); a test enforces this.
- **Category mapping:** 214 dataset categories (mostly in Hindi) were mapped to English names and to official
  Amazon fee categories. Ten mixed "storefront" buckets are split per listing by Hindi/English title rules.

## Limitations

- **One snapshot, no time dimension** (listings collected around 2023-24): relationships are associations, **not
  causal** price effects and **not an elasticity**. Confirming a price effect would need a price experiment
  (A/B or switchback test).
- **The sales signal is coarse and censored:** buckets of 50+, and 0 means "under 50 or unknown". 17 categories
  had no sales captured at all and were excluded.
- **Confounding:** price, brand, quality, search ranking and reviews move together; reviews are partly a result
  of sales.
- **Snapshot date (around 2023-24) differs from the fee date (November 2026).**
- **The category-to-fee mapping is approximate:** 59.4% of listings are mapped at high confidence and 10.5% to a
  dedicated official fee row; the rest are medium confidence (see `docs/results.md`).
- **Profit is model-estimated, not observed.** The dataset has no cost or weight, so the policy comparison assumes
  them (labelled `assumed` in `config/optimizer.yaml`, with cost sensitivity).
- **Quick-commerce fees are third-party estimates; demand response is assumed.** That part is scenario analysis
  only and is not validated.

## Run it locally

Requires Python 3.13 (the saved models are pinned to the library versions in `requirements-app.txt`).

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app/streamlit_app.py        # UI  -> http://localhost:8501
uvicorn api.main:app --port 8000          # API -> http://localhost:8000/docs
pytest -q                                 # tests (no dataset needed)
```

**With Docker** (one image, both services):

```bash
docker build -t seller-pricing .
docker run --rm -p 8501:8501 -p 8000:8000 seller-pricing
```

The app needs only `artifacts/` (trained models, 4.8 MB, plus a category table) and `config/`. The dataset is
never shipped.

**API example**

```bash
curl -X POST localhost:8000/recommend/ecommerce -H "Content-Type: application/json" \
     -d '{"category": "Men'\''s Shoes", "cost": 450, "weight_g": 500}'
curl -X POST localhost:8000/simulate/quickcommerce -H "Content-Type: application/json" \
     -d '{"platform": "blinkit", "category": "Snack Foods"}'
```

## Reproduce the results from raw data

Download `amz_in_total_products_data_processed.csv` from the Kaggle dataset
[Amazon India Products 2023 (1.5M products)](https://www.kaggle.com/datasets/asaniczka/amazon-india-products-2023-1-5m-products)
and place it in `data/raw/amazon/`, then run in order (on Windows add `-X utf8`):

```bash
python -m src.data_prep            # CSV -> Parquet, cleaning, features, category + fee mapping
python -m src.fees                 # fee tables around the thresholds
python -m src.evaluate             # demand models, both splits, plots (~11 min)
python -m src.evaluate --policy    # optimizer, robustness matrix, threshold plot
python -m src.simulator_qc         # quick-commerce scenarios
python -m src.export_artifacts     # refresh artifacts/ for the app
```

`python -m src.fee_page_parser` rebuilds the referral-fee config from a saved copy of the official fee page.
Each script writes its own section of `docs/results.md`, so nothing in it is typed by hand.

## Project structure

```
config/        fee configs (official + transcribed), category map, title rules, assumptions
src/           data_prep, fees, fee_page_parser, demand, optimizer, simulator_qc, evaluate, service
api/           FastAPI service          app/   Streamlit UI
artifacts/     models + category table used by the app
docs/          results.md (all reported numbers), figures/, screenshots/
notebooks/     01_eda.ipynb             tests/  pytest suite (fees, optimizer, data prep, models, API, UI)
```

**Testing:** the pytest suite covers fees (every worked example on Amazon's fee page, threshold edges, and a
vectorised version that matches the scalar one exactly), data prep, title rules, models, optimizer (hand-derived
optima), the simulator, the API, the UI (headless) and a check that the app runs without training-only packages.
GitHub Actions runs it on every push.

## Design decisions (and why)

| Decision | Why |
|---|---|
| Hurdle model instead of regressing sales | 0 means "under 50 or unknown", so treating it as zero sales would be wrong |
| Random split stratified by category, plus hold-out by category | A single snapshot has no time dimension to split on; the category hold-out tests transfer |
| Within-category AUC as the headline metric | The category alone explains most sales; pricing compares listings within a category |
| Reviews/stars ablation | They are partly consequences of sales; the no-reviews model is the honest one for new sellers |
| Robustness matrix instead of "recommended vs current" | Choosing and scoring with the same model wins by construction |
| Fees as data (YAML), never hard-coded | Fees change; every value carries its source and confidence tag |

---
*PLAN.md is an earlier, superseded plan; PROJECT_BRIEF.md is the project specification.*
