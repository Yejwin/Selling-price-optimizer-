"""API tests (FastAPI TestClient; uses the committed artifacts/, no dataset needed)."""
import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and "LightGBM, full" in body["models"]


def test_categories_and_fee_categories():
    cats = client.get("/categories").json()
    names = {c["category"] for c in cats}
    assert "Men's Shoes" in names and len(cats) > 100
    fees = client.get("/fee-categories").json()
    assert "Shoes" in fees and len(fees) == 234


def test_recommend_ecommerce_happy_path():
    r = client.post("/recommend/ecommerce", json={"category": "Men's Shoes", "cost": 450, "weight_g": 600,
                                                  "current_price": 1199})
    assert r.status_code == 200
    b = r.json()
    assert b["feasible"] and b["inputs"]["fee_category"] == "Shoes"
    lo, hi = b["search_band"]
    assert lo <= b["data_only"]["recommended_price"] <= hi
    assert len(b["assumed_response_scenarios"]) == 3
    assert any("not proof" in line for line in b["limitations"])
    assert "confidence" in b
    assert {"price", "unit_profit", "expected_profit_data_only"} <= set(b["profit_curve"][0])
    assert len(b["current_vs_recommended"]) == 4


def test_recommend_fee_breakdown_matches_fee_module():
    from src import fees
    b = client.post("/recommend/ecommerce", json={"category": "Men's Shoes", "cost": 450,
                                                  "weight_g": 600}).json()
    s = next(x for x in b["assumed_response_scenarios"] if x["elasticity"] == -1.5)
    expected = fees.fee_breakdown(s["recommended_price"], "Shoes", 600, "FC")["total_fees"]
    assert s["fee_breakdown"]["total_fees"] == pytest.approx(expected, abs=0.01)


def test_recommend_threshold_scenario_pins_to_1000():
    # Men's Shoes, cost 450: under the -1.5 scenario the best price sits exactly at the Rs 1,000 cliff
    # (docs/results.md policy section). Fees jump by Rs 122 one rupee higher.
    b = client.post("/recommend/ecommerce", json={"category": "Men's Shoes", "cost": 450,
                                                  "weight_g": 500}).json()
    s = next(x for x in b["assumed_response_scenarios"] if x["elasticity"] == -1.5)
    assert s["recommended_price"] == 1000


def test_recommend_unknown_category_404():
    r = client.post("/recommend/ecommerce", json={"category": "Spaceships", "cost": 1, "weight_g": 100})
    assert r.status_code == 404


@pytest.mark.parametrize("payload", [
    {"category": "Men's Shoes", "cost": -5, "weight_g": 600},
    {"category": "Men's Shoes", "cost": 5, "weight_g": 0},
    {"category": "Men's Shoes", "cost": 5, "weight_g": 600, "channel": "carrier_pigeon"},
    {"category": "Men's Shoes", "cost": 5, "weight_g": 600, "stars": 7},
    {"cost": 5, "weight_g": 600},
])
def test_recommend_validation_422(payload):
    assert client.post("/recommend/ecommerce", json=payload).status_code == 422


def test_recommend_infeasible_is_200_with_message():
    b = client.post("/recommend/ecommerce", json={"category": "Men's Shoes", "cost": 100000,
                                                  "weight_g": 600}).json()
    assert b["feasible"] is False and "message" in b


def test_recommend_self_ship_includes_courier_cost():
    base = {"category": "Men's Shoes", "cost": 450, "weight_g": 600, "channel": "self_ship"}
    a = client.post("/recommend/ecommerce", json=base).json()
    b = client.post("/recommend/ecommerce", json={**base, "self_ship_cost": 80}).json()
    pa = {r["price"]: r["unit_profit"] for r in a["profit_curve"]}
    pb = {r["price"]: r["unit_profit"] for r in b["profit_curve"]}
    p = next(iter(pa))
    assert pa[p] - pb[p] == pytest.approx(80)


def test_simulate_quickcommerce_defaults_are_mid():
    r = client.post("/simulate/quickcommerce", json={"platform": "blinkit", "cost": 165, "reference_price": 299})
    assert r.status_code == 200
    b = r.json()
    assert b["inputs"]["commission_pct"] == 10 and b["inputs"]["sensitivity"] == -2.5
    assert len(b["scenario_grid"]) == 27 and len(b["by_sensitivity"]) == 3
    assert b["recommended"]["price"] is not None
    assert b["limitations"] and "no public sales data" in b["limitations"][0]


def test_simulate_overrides_change_the_answer():
    base = {"platform": "instamart", "cost": 165, "reference_price": 299}
    low = client.post("/simulate/quickcommerce", json={**base, "commission_pct": 3}).json()
    high = client.post("/simulate/quickcommerce", json={**base, "commission_pct": 22}).json()
    assert high["recommended"]["price"] > low["recommended"]["price"]


def test_simulate_with_category_only_uses_median_and_assumed_cost():
    b = client.post("/simulate/quickcommerce", json={"platform": "blinkit", "category": "Snack Foods"}).json()
    snack = next(c for c in client.get("/quickcommerce/categories").json() if c["category"] == "Snack Foods")
    assert b["inputs"]["reference_price"] == pytest.approx(snack["reference_price"])
    assert b["inputs"]["cost"] == pytest.approx(0.55 * snack["reference_price"])   # assumed cost ratio
    assert "Amazon" in b["inputs"]["reference_price_source"] and "assumed" in b["inputs"]["cost_source"]


def test_simulate_explicit_price_and_cost_override_category():
    b = client.post("/simulate/quickcommerce", json={"platform": "blinkit", "category": "Snack Foods",
                                                     "reference_price": 50, "cost": 30}).json()
    assert b["inputs"]["reference_price"] == 50 and b["inputs"]["cost"] == 30
    assert b["inputs"]["category"] == "Snack Foods"
    assert b["inputs"]["reference_price_source"] == "entered by user"


def test_simulate_needs_category_or_price():
    assert client.post("/simulate/quickcommerce", json={"platform": "blinkit", "cost": 10}).status_code == 422


def test_simulate_unknown_category_404():
    r = client.post("/simulate/quickcommerce", json={"platform": "blinkit", "category": "Spaceships"})
    assert r.status_code == 404


def test_quickcommerce_category_list():
    typical = client.get("/quickcommerce/categories").json()
    every = client.get("/quickcommerce/categories", params={"typical_only": False}).json()
    names = {c["category"] for c in typical}
    assert "Snack Foods" in names and "Men's Shoes" not in names
    assert all(c["qc_typical"] for c in typical)
    assert len(every) == 162 and names <= {c["category"] for c in every}


@pytest.mark.parametrize("payload", [
    {"platform": "dunzo", "cost": 1, "reference_price": 100},
    {"platform": "zepto", "cost": 1, "reference_price": 0},
    {"platform": "zepto", "cost": 1, "reference_price": 100, "sensitivity": 2},
])
def test_simulate_validation_422(payload):
    assert client.post("/simulate/quickcommerce", json=payload).status_code == 422


def test_simulate_product_name_and_what_matters():
    b = client.post("/simulate/quickcommerce", json={"platform": "blinkit", "category": "Snack Foods",
                                                     "product_name": "Masala chips 150 g"}).json()
    assert b["inputs"]["product_name"] == "Masala chips 150 g"
    dims = {r["dimension"] for r in b["what_matters"]}
    assert dims == {"commission", "discount", "sensitivity"}          # no storage figure for Blinkit
