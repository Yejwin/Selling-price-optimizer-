# Project: Seller Pricing Optimizer (India)
Two segments: (1) Amazon India price-positioning model + profit optimizer using official fees;
(2) quick-commerce scenario simulator under stated assumptions.

PROJECT_BRIEF.md is the source of truth. PLAN.md is an earlier, superseded plan (Olist / elasticity) — do not follow it.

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
