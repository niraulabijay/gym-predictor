"""Pydantic schemas for the gym churn prediction API."""

import uuid
from typing import Literal

from pydantic import BaseModel, Field


class MemberFeatures(BaseModel):
    """Raw gym member data — no preprocessing needed."""

    gender: int = Field(..., ge=0, le=1, description="0=F, 1=M")
    near_location: int = Field(..., ge=0, le=1)
    partner: int = Field(..., ge=0, le=1)
    promo_friends: int = Field(..., ge=0, le=1)
    phone: int = Field(..., ge=0, le=1)
    contract_period: Literal[1, 6, 12] = Field(
        ..., description="Membership plan length in months — 1, 6, or 12 are the only plans the gym offers"
    )
    group_visits: int = Field(..., ge=0, le=1)
    age: float = Field(..., ge=18, le=80)
    avg_additional_charges: float = Field(..., ge=0)
    month_to_end_contract: float = Field(..., ge=0)
    lifetime: float = Field(..., ge=0)
    avg_class_frequency_total: float = Field(..., ge=0)
    avg_class_frequency_current_month: float = Field(..., ge=0)
    member_id: str = Field(default_factory=lambda: str(uuid.uuid4()))


class ShapDriver(BaseModel):
    feature: str
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    member_id: str
    churn_probability: float
    churn_prediction: bool
    risk_level: Literal["low", "medium", "high"]
    top_drivers: list[ShapDriver]
    model_version: str
    inference_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
