from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CustomerRecordIn(BaseModel):
    recency: int = Field(default=4, ge=1, le=24, description="Months since last purchase")
    history: float = Field(default=240.0, ge=0.0, le=10000.0, description="Historical spend ($)")
    mens: int = Field(default=1, ge=0, le=1)
    womens: int = Field(default=0, ge=0, le=1)
    zip_code: Literal["Urban", "Surburban", "Rural"] = "Urban"
    newbie: int = Field(default=0, ge=0, le=1)
    channel: Literal["Phone", "Web", "Multichannel"] = "Web"


class PredictUpliftRequest(BaseModel):
    customer: CustomerRecordIn
    avg_order_value: float = Field(default=65.0, gt=0.0)
    margin_rate: float = Field(default=0.45, gt=0.0, le=1.0)
    promo_cost: float = Field(default=1.0, ge=0.0)


class ShapDriverOut(BaseModel):
    feature: str
    value: float
    shap_uplift: float
    shap_treatment: float
    shap_control: float
    direction: Literal["positive", "negative", "neutral"]


class PredictUpliftResponse(BaseModel):
    champion_model: str
    p_control: float
    p_treatment: float
    uplift_score: float
    segment: Literal["Persuadable", "Sure Thing", "Lost Cause", "Sleeping Dog"]
    recommended_action: str
    expected_net_value: float
    shap_drivers: list[ShapDriverOut]


class BatchPredictRequest(BaseModel):
    customers: list[CustomerRecordIn] = Field(min_length=1, max_length=500)
    avg_order_value: float = Field(default=65.0, gt=0.0)
    margin_rate: float = Field(default=0.45, gt=0.0, le=1.0)
    promo_cost: float = Field(default=1.0, ge=0.0)


class BatchPredictItemOut(BaseModel):
    index: int
    p_control: float
    p_treatment: float
    uplift_score: float
    segment: str
    expected_net_value: float


class BatchPredictResponse(BaseModel):
    count: int
    persuadable_count: int
    total_expected_net_targeted: float
    total_expected_net_all: float
    predictions: list[BatchPredictItemOut]


class ABTestAnalyzeRequest(BaseModel):
    n_control: int = Field(gt=0)
    conversions_control: int = Field(ge=0)
    n_treatment: int = Field(gt=0)
    conversions_treatment: int = Field(ge=0)
    avg_order_value: float = Field(default=65.0, gt=0.0)
    margin_rate: float = Field(default=0.45, gt=0.0, le=1.0)
    promo_cost: float = Field(default=1.0, ge=0.0)
    alpha: float = Field(default=0.05, gt=0.001, lt=0.5)
    expected_treatment_ratio: float = Field(default=0.5, gt=0.05, lt=0.95)


class SampleSizeRequest(BaseModel):
    baseline_rate: float = Field(ge=0.001, le=0.99)
    mde_relative: float = Field(gt=0.001, le=5.0)
    alpha: float = Field(default=0.05, gt=0.001, lt=0.5)
    power: float = Field(default=0.80, gt=0.5, lt=0.999)


class DriftMonitorRequest(BaseModel):
    records: list[CustomerRecordIn] | None = None
    simulate_intensity: float = Field(default=0.0, ge=0.0, le=1.0)
    n_rows: int = Field(default=400, ge=50, le=1500)
