"""Small shared constants used by both the training pipeline and the runtime app.

Kept dependency-free on purpose: the app (src/demand.py, src/optimizer.py, api/, app/) must not
import training-only modules such as src/data_prep.py, which needs DuckDB.
"""
import numpy as np

# Amazon India fee thresholds (PROJECT_BRIEF 3.1) used as price bands; edges are "up to and including".
PRICE_BAND_EDGES = [0, 300, 500, 1000, np.inf]
PRICE_BAND_LABELS = ["0-300", "300-500", "500-1000", "1000+"]

# isBestSeller is derived from sales -> never a model feature.
LEAKAGE_COLUMNS = ["isBestSeller"]
