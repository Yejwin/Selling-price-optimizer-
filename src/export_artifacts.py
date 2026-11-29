"""Export the small set of files the app needs at runtime into artifacts/ (committed to git).

The app never needs the 640 MB dataset. It needs:
  artifacts/models.joblib          - only the demand models named in config/optimizer.yaml
  artifacts/category_stats.parquet - per-category median price, parent group, default fee category
  artifacts/manifest.json          - library versions (pickled models must be loaded with the same
                                     scikit-learn / LightGBM versions) and file hashes
Run after `python -m src.evaluate` and `python -m src.evaluate --policy`:
    python -m src.export_artifacts
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import date
from pathlib import Path

import joblib
import lightgbm
import numpy
import pandas
import sklearn

from src import optimizer as op

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
MODELS_IN = ROOT / "models" / "hurdle_models.joblib"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def main() -> None:
    cfg = op.load_config()
    keep = list(dict.fromkeys([cfg["primary_model"], *cfg["uncertainty"]["models"]]))
    saved = joblib.load(MODELS_IN)
    missing = [k for k in keep if k not in saved["models"]]
    if missing:
        raise SystemExit(f"models missing from {MODELS_IN.name}: {missing} (run python -m src.evaluate)")
    ART.mkdir(exist_ok=True)
    joblib.dump({"models": {k: saved["models"][k] for k in keep}, "levels": saved["levels"]},
                ART / "models.joblib", compress=3)
    shutil.copy(op.CATEGORY_STATS, ART / "category_stats.parquet")
    manifest = {
        "exported": date.today().isoformat(),
        "models": keep,
        "versions": {"python_packages": {"scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__,
                                          "pandas": pandas.__version__, "numpy": numpy.__version__}},
        "files": {f.name: {"bytes": f.stat().st_size, "sha256_16": _sha256(f)}
                  for f in [ART / "models.joblib", ART / "category_stats.parquet"]},
        "note": "Model-estimated sales proxy from a single cross-sectional Amazon India snapshot; not causal.",
    }
    (ART / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for name, meta in manifest["files"].items():
        print(f"{name}: {meta['bytes'] / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
