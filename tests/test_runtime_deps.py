"""The app must run with ONLY the runtime dependencies in requirements-app.txt.

Regression test for a bug found when first running the Docker image: src/demand.py imported
src/data_prep.py, which imported DuckDB (training-only) -> the API crashed at startup in the slim
image while all local tests passed (the dev environment has everything installed).
This test imports the runtime entry points in a fresh interpreter with training-only packages blocked.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAINING_ONLY = ["duckdb", "matplotlib", "bs4", "lxml", "jupyter", "statsmodels"]

SCRIPT = f"""
import sys
for name in {TRAINING_ONLY!r}:
    sys.modules[name] = None          # any import of these now raises ImportError
import api.main
from src import service
service.health()
r = service.recommend_ecommerce("Men's Shoes", 450, 500)
assert r["feasible"]
q = service.simulate_quickcommerce("blinkit", 165, 299)
assert q["recommended"]["price"]
print("ok")
"""


def test_api_and_service_import_without_training_only_packages():
    out = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("ok")


def test_runtime_requirements_do_not_list_training_only_packages():
    reqs = (ROOT / "requirements-app.txt").read_text().lower()
    for name in TRAINING_ONLY:
        assert f"\n{name}" not in reqs and not reqs.startswith(name), name
