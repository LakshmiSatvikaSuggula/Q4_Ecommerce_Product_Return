from pydantic import BaseModel, Field, field_validator
from typing import List, Literal

class OrderIn(BaseModel):
    order_id: str
    product_category: str = "Unknown"
    original_price_inr: float = Field(..., gt=0)
    discount_amount_inr: float = Field(0.0, ge=0)
    promised_delivery_days: int = Field(..., ge=0)
    actual_delivery_days: int
    historical_customer_rating: float = Field(..., ge=0, le=5)
    previous_orders: int = Field(..., ge=0)
    previous_returns: int = Field(..., ge=0)
    payment_method: Literal["UPI", "Card", "COD"] = "Card"

    @field_validator("previous_returns")
    @classmethod
    def returns_le_orders(cls, v, info):
        if "previous_orders" in info.data and v > info.data["previous_orders"]:
            raise ValueError("previous_returns cannot exceed previous_orders")
        return v

class PredictionOut(BaseModel):
    order_id: str
    return_probability: float
    predicted_return: bool
    risk_tier: Literal["Low", "Medium", "High"]

class BatchRequest(BaseModel):
    orders: List[OrderIn]

class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    feature_count: int
    version: str