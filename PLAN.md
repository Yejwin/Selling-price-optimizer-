# Seller Profit Optimizer — Implementation Plan

A commission-aware pricing prototype for marketplace sellers (quick-commerce, food delivery, e-commerce).
Goal: recommend the price that maximizes a seller's **net profit after platform fees**, including for
sellers with no sales history (cold start).

**Positioning (use this wording everywhere):** an ML *prototype* built on public marketplace data, with a
configurable fee model. Not a live platform. Do not claim real sellers, users or revenue.

---

## 0. How to use this file with Claude Code

1. Create the repo folder, copy this file in as `PLAN.md`.
2. Copy section 12 ("CLAUDE.md") into a file named `CLAUDE.md` in the repo root.
3. Start Claude Code in the repo and work **one day at a time**, using the day's kickoff prompt (section 11).
4. Use plan mode first for each day: have it propose the approach, read it, then let it implement.
5. Commit after every milestone (`git commit`), so you can roll back.
6. **Rule:** after each day, read every file Claude wrote, run it yourself, and explain it aloud. If you can't, ask it to walk you through. An interviewer will ask why you made each choice.

---

## 1. Problem statement

New and small sellers on marketplaces price by guesswork (cost + fixed margin, or copying competitors).
That ignores (a) platform fees that eat margin non-linearly, and (b) how demand responds to price.
The product answers: *"Given my cost and category, what price maximizes my profit after fees, and how
confident is that estimate?"*

## 2. Scope

**In scope (7 days):**
- Fee calculator (commission, fixed fee, shipping/fulfilment, GST on fees), config-driven
- Demand / price-elasticity model by category, with a cold-start fallback
- Price optimizer with constraints
- Backtest against baselines
- FastAPI service + Streamlit demo, Dockerized, deployed
- README with results and honest limitations

**Out of scope:** real seller onboarding, live platform integrations/scraping, competitor price feeds,
causal claims, multi-product inventory optimization.

## 3. Data

**Primary candidate:** Olist Brazilian e-commerce public dataset (Kaggle). It is a *marketplace* with
`seller_id`, item `price`, `freight_value`, product category, weight/dimensions and order timestamps.
Verify the schema on Day 1.

**Fallback:** UCI "Online Retail II" (invoice-level: `StockCode`, `Quantity`, `InvoiceDate`, `Price`).
It has much more price variation per product, which makes elasticity easier to estimate, but it is
not a marketplace.

**Day-1 decision rule (2 hours max):** load the data, aggregate to product-week, and check how many
products have >= 20 weeks of data *and* real price variation (e.g., price varies > 5% across weeks).
- Enough such products (hundreds+)? Use it.
- Too few? Switch to the fallback, or pool at category level and say so in the README.

**Note:** public data is in a different currency/country from India. State this plainly. The fee model is
parametrized so Indian platform fee schedules can be plugged in; the demand model is a methodology
demonstration, not an India-calibrated estimate.

## 4. Fee model

Config-driven (`config/fees.yaml`). Never hard-code fees in Python.

```yaml
# For each platform profile, fill from the platform's OFFICIAL seller fee page.
# Record source_url and date_accessed. Fees change; do not copy numbers from blogs.
platform_profile:
  name: marketplace_example
  source_url: TODO
  date_accessed: TODO
  commission:            # by category, as % of selling price
    default_pct: TODO
    by_category: {}
  fixed_fee_slabs:       # closing/fixed fee by price band
    - {max_price: TODO, fee: TODO}
  shipping_fee:          # by weight band (or flat)
    - {max_weight_g: TODO, fee: TODO}
  gst_on_fees_pct: TODO
```

Function: `net_profit_per_unit(price, cost, category, weight, profile) -> float`
Test it with hand-calculated examples (write at least 5 unit tests with numbers you verified manually).

## 5. Modeling

### 5.1 Data prep
- Aggregate to **product x week**: units sold, average price, category, number of sellers (if available).
- Features: log price, price relative to the category median, week-of-year, trend.
- Drop products with too little data; keep a separate set of "cold" products for the cold-start test.

### 5.2 Demand model (three levels, compared)
1. **Baseline:** category-average demand, no price effect.
2. **Elasticity model:** log-log regression per category with product fixed effects
   (`log(units) ~ log(price) + product FE + time controls`). The coefficient on log(price) is the elasticity.
   Check the sign (should be negative) and report confidence intervals.
3. **Gradient boosting (LightGBM/XGBoost):** features above; predict units. Used to check whether a
   flexible model predicts better than the log-log model.

### 5.3 Cold start (the interesting part)
For a product/seller with no history, estimate elasticity by **shrinkage toward the category prior**:
`elasticity_new = w * product_estimate + (1 - w) * category_mean`, where `w` grows with the amount of data
(empirical Bayes or a mixed-effects model via `statsmodels`). With zero data, `w = 0` and you use the category
prior. Evaluate by hiding history for held-out products and comparing error against (a) global mean,
(b) category mean, (c) the full-history model.

### 5.4 Optimizer
Maximize `(price - cost - fees(price)) * predicted_units(price)` over a price grid.
Constraints: price within a band around the category median (e.g., 0.7x to 1.5x), minimum margin,
and a floor so price > cost + fees. Output: recommended price, expected profit, profit curve,
and an uncertainty range from the elasticity confidence interval.

## 6. Evaluation (what makes this credible)

Use a **time-based split** (train on earlier weeks, test on the last weeks). Never random-split time series.

| Check | Metric | Why |
|---|---|---|
| Demand accuracy | WAPE / MAPE on held-out weeks vs. baselines | Is the demand model any good? |
| Elasticity sanity | Sign, magnitude, 95% CI per category | Are the estimates plausible? |
| Cold start | Error with hidden history vs. global/category means | Does shrinkage help? |
| Pricing policy | Model-estimated profit: recommended vs. cost-plus 20% vs. match-category-median vs. actual price | Is the optimizer better than naive rules? |
| Sensitivity | Profit change if elasticity is off by +/-20% | How fragile is the advice? |

**Honest limitations to write in the README:**
- Policy profit is *model-estimated*, not observed. We cannot test counterfactual prices on a historical dataset.
- Observational price changes are confounded (promotions, stockouts, seasonality), so elasticities are
  associations, not causal effects. Live price experiments would be needed to confirm.
- Public data is not from Indian quick-commerce; fee schedules are plugged in separately.

## 7. Architecture

```
seller-profit-optimizer/
  CLAUDE.md
  PLAN.md
  README.md
  requirements.txt
  config/fees.yaml
  data/raw/            (gitignored)
  data/processed/      (gitignored)
  notebooks/01_eda.ipynb
  src/
    data_prep.py       # load, clean, aggregate to product-week
    fees.py            # fee calculator (pure functions)
    demand.py          # baseline, log-log, GBM, cold-start shrinkage
    optimizer.py       # price grid search with constraints
    evaluate.py        # backtest, metrics, baselines, sensitivity
  api/main.py          # FastAPI: POST /recommend, GET /health
  app/streamlit_app.py # demo UI: inputs -> profit curve + recommendation
  tests/               # test_fees.py, test_optimizer.py, test_data_prep.py
  Dockerfile
  docs/results.md      # tables + plots used in README
```

**API contract**
- `POST /recommend` — body: `category, cost, weight_g, platform_profile, optional history`
  — returns: `recommended_price, expected_profit, elasticity, ci_low, ci_high, profit_curve[]`.
- `GET /health`.

## 8. Deployment

- Dockerize API + Streamlit (two services, or one container if simpler).
- Deploy on AWS (EC2 free tier is simplest; App Runner/ECS are alternatives). Put the model artifacts
  in the image or in S3.
- Keep an inexpensive fallback: Hugging Face Spaces / Streamlit Community Cloud for the demo UI.
- Check costs before you leave anything running; stop the instance when you are not demoing.
- Record a 2-minute screen recording as a backup in case the live demo is down during an interview.

## 9. 7-day schedule

| Day | Goal | Done when |
|---|---|---|
| 1 | Data decision + EDA + product-week table | Dataset chosen by the decision rule; EDA notebook committed; count of usable products recorded |
| 2 | Fee model + tests | `fees.py` passes 5+ hand-verified tests; `fees.yaml` filled from official pages with sources |
| 3 | Demand models (baseline, log-log, GBM) | Time-split WAPE for all three; elasticity table with CIs |
| 4 | Cold-start shrinkage + evaluation | Cold-start comparison table |
| 5 | Optimizer + backtest vs. baselines + sensitivity | `evaluate.py` outputs the policy table and a sensitivity plot |
| 6 | FastAPI + Streamlit + Docker | `docker run` serves the demo locally; tests pass |
| 7 | Deploy + README + resume bullets + recording | Live link, README with results/limits, repo public |

**Apply while building:** after Day 5 you have results worth listing; start sending applications then,
and finish deployment during the week.

**If you fall behind:** cut GBM (keep baseline + log-log), keep cold-start and the policy comparison.
Cold start plus honest evaluation is the part that stands out.

## 10. Definition of done

- [ ] Code runs from a clean clone using README steps
- [ ] Tests pass (`pytest`)
- [ ] Results table in README (demand accuracy, cold start, policy comparison, sensitivity)
- [ ] Limitations section written (see section 6)
- [ ] Fee config has source URLs and access dates
- [ ] Live demo link and a recorded walkthrough
- [ ] Every resume number appears in the README and came from your own run

## 11. Claude Code kickoff prompts (one per day)

**Day 1:** "Read PLAN.md and CLAUDE.md. Set up the repo structure from section 7 with a virtualenv and
requirements.txt. Download/load the Olist dataset from data/raw (I will place the CSVs there), build
`data_prep.py` to aggregate to product-week, and write notebooks/01_eda.ipynb that reports how many
products have >= 20 weeks of data and > 5% price variation. Do not choose models yet. Explain each step."

**Day 2:** "Implement `src/fees.py` and `config/fees.yaml` per section 4 as pure functions with unit tests.
Leave fee numbers as TODO; I will fill them from official seller pages. Write tests using values I will
provide and verify by hand."

**Day 3:** "Implement `src/demand.py` with three models (category baseline, log-log with product fixed
effects, LightGBM) using a time-based split, and report WAPE and elasticity CIs. Show me results before
moving on and explain how product fixed effects work."

**Day 4:** "Add cold-start shrinkage toward category priors (empirical Bayes or statsmodels MixedLM).
Evaluate by hiding history for held-out products and compare against global mean, category mean and the
full-history model."

**Day 5:** "Implement `src/optimizer.py` (grid search with constraints) and `src/evaluate.py`: policy
comparison (recommended vs. cost-plus 20% vs. category median vs. actual) and +/-20% elasticity
sensitivity. Output tables to docs/results.md and plots as PNG."

**Day 6:** "Build the FastAPI service and Streamlit app per section 7, add a Dockerfile, and add tests for
the API. Everything must run locally with docker."

**Day 7:** "Write the README: problem, architecture diagram, results tables from docs/results.md,
limitations from PLAN section 6, how to run. Help me draft resume bullets using only numbers present in
docs/results.md."

## 12. CLAUDE.md (copy into repo root)

```markdown
# Project: Seller Profit Optimizer
ML prototype: recommends marketplace seller prices that maximize net profit after fees.

## Rules
- Follow PLAN.md. Work one day's scope at a time; stop and summarize after each.
- Never hard-code fee numbers; read them from config/fees.yaml.
- Time-based splits only. Never random-split time series.
- Every reported number must come from a script I can re-run; save outputs to docs/results.md.
- Do not invent metrics, datasets or fee values. If a number is unknown, leave a TODO.
- Explain what you build in plain language so I can defend it in an interview.
- Write tests for fees, optimizer and data prep. Run them before declaring a task done.
- Do not claim real users or live-platform results anywhere in code, README or comments.

## Stack
Python, pandas, statsmodels, scikit-learn, LightGBM, FastAPI, Streamlit, Docker, pytest.
```

## 13. Resume bullets (fill after you have real numbers; label it a prototype)

**Seller Profit Optimizer (prototype)** | Python, statsmodels, LightGBM, FastAPI, Streamlit, Docker, AWS
- Built a commission-aware pricing optimizer on [N] marketplace transactions, combining a configurable
  fee model with a log-log elasticity model and a category-prior cold-start method.
- Backtested on a time-based split: [X]% lower demand WAPE than the category baseline; model-estimated
  profit [Y]% above cost-plus pricing; deployed as a Dockerized FastAPI/Streamlit app on AWS.

## 14. Interview questions to prepare

- Why log-log? What does the coefficient mean in business terms?
- Why product fixed effects? What confounds the elasticity estimate and how would you test causally?
- How does shrinkage help a seller with no history? What happens as data accumulates?
- Why a time-based split? What would go wrong with a random split?
- How did you validate the optimizer when you cannot observe counterfactual prices?
- How would you run a live price experiment (A/B or switchback) to confirm the elasticity?
- What would change for quick-commerce (dark stores, surge, availability) vs. general e-commerce?

## 15. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Not enough price variation per product | Pool at category level; use the UCI Online Retail II fallback dataset |
| Elasticity estimates positive or noisy | Report it honestly, constrain with category priors, increase aggregation (week -> month) |
| Fee schedule hard to find or changing | Keep config-driven; document source and date; cover 1 platform profile well rather than many poorly |
| Deployment issues | Streamlit Community Cloud / Hugging Face Spaces for the UI; keep the recording |
| Time overrun | Cut GBM, keep cold-start + policy comparison + deployment |
