"""FastAPI service for the Seller Pricing Optimizer (India) prototype.

Run locally:   uvicorn api.main:app --port 8000     then open http://localhost:8000/docs
Endpoints:
  GET  /health                  - liveness + which models are loaded
  GET  /categories              - categories the e-commerce model knows (for dropdowns)
  GET  /fee-categories          - official Amazon India referral-fee categories
  POST /recommend/ecommerce     - Amazon India price recommendation (data-only + assumed scenarios)
  GET  /quickcommerce/categories - product categories for the simulator
  POST /simulate/quickcommerce  - Blinkit / Zepto / Instamart scenario simulation
Every response carries `confidence` and `limitations`. Prototype: no real users or live platforms.
"""
from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from src import service

app = FastAPI(
    title="Seller Pricing Optimizer (India) - prototype",
    description="Commission-aware price recommendations. Amazon India: sales proxy estimated from a public "
                "listings snapshot + official fee schedule. Quick commerce: scenario analysis under stated "
                "assumptions. Model-estimated, not observed; not causal.",
    version="0.1.0",
)


class EcommerceRequest(BaseModel):
    category: str = Field(..., description="English or dataset category name, see GET /categories",
                          examples=["Men's Shoes"])
    cost: float = Field(..., ge=0, description="Unit cost to the seller (Rs)", examples=[450])
    weight_g: float = Field(..., gt=0, le=200_000, description="Shipping weight in grams", examples=[600])
    channel: Literal["FC", "easy_ship", "self_ship"] = "FC"
    current_price: float | None = Field(None, gt=0, description="Optional: compare with this price")
    stars: float | None = Field(None, ge=0, le=5, description="Optional; default 0 = new listing")
    reviews: int | None = Field(None, ge=0, description="Optional; default 0 = new listing")
    list_price: float | None = Field(None, ge=0, description="Optional MRP shown as list price")
    fee_category: str | None = Field(None, description="Override the official fee category")
    self_ship_cost: float = Field(0, ge=0, description="Own courier cost per unit (Self Ship only)")
    step_level: Literal["premium_advanced", "standard", "basic"] | None = None
    region: Literal["local", "regional", "national"] | None = None
    include_gst: bool | None = Field(None, description="Add 18% GST on fees (default true)")


class QuickCommerceRequest(BaseModel):
    platform: Literal["blinkit", "zepto", "instamart"]
    product_name: str | None = Field(None, max_length=120, description="Your label for the product (not used in "
                                     "the calculation)", examples=["Masala chips 150 g"])
    category: str | None = Field(None, description="Product category (see GET /quickcommerce/categories): "
                                 "sets reference price = its Amazon-snapshot median", examples=["Snack Foods"])
    cost: float | None = Field(None, ge=0, description="Unit cost; default = assumed 55% of reference price",
                               examples=[165])
    reference_price: float | None = Field(None, gt=0, description="Typical market price; overrides the "
                                          "category median", examples=[299])
    commission_pct: float | None = Field(None, ge=0, le=60)
    discount_pct: float | None = Field(None, ge=0, lt=100, description="Seller-funded discount %")
    days_in_store: float | None = Field(None, ge=0, le=365)
    sensitivity: float | None = Field(None, ge=-10, le=0,
                                      description="Assumed d log(sales) / d log(price), e.g. -2.5")

    @model_validator(mode="after")
    def _need_price_anchor(self):
        if self.category is None and self.reference_price is None:
            raise ValueError("give a product category or a reference_price")
        return self


@app.get("/health")
def health() -> dict:
    return service.health()


@app.get("/categories")
def categories() -> list[dict]:
    return service.list_categories()


@app.get("/quickcommerce/categories")
def qc_categories(typical_only: bool = True) -> list[dict]:
    """Product categories for the simulator; typical_only = groups dark stores usually stock (assumed)."""
    return service.list_qc_categories(typical_only)


@app.get("/fee-categories")
def fee_categories() -> list[str]:
    return service.list_fee_categories()


@app.post("/recommend/ecommerce")
def recommend_ecommerce(req: EcommerceRequest) -> dict:
    try:
        return service.recommend_ecommerce(**req.model_dump())
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e).strip("'\"")) from None
    except (ValueError, NotImplementedError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from None


@app.post("/simulate/quickcommerce")
def simulate_quickcommerce(req: QuickCommerceRequest) -> dict:
    try:
        d = req.model_dump()
        return service.simulate_quickcommerce(d.pop("platform"), **d)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e).strip("'\"")) from None
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from None
