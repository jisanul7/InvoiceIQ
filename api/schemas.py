from typing import List, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    service: str = Field(..., examples=["InvoiceIQ Explainable API"])
    models_loaded: bool


class InvoicePredictionResponse(BaseModel):
    invoice_id: str
    due_date: str
    total_amount: float
    late_probability: float = Field(..., ge=0.0, le=1.0)
    expected_delay_days: float = Field(..., ge=0.0)
    expected_payment_date: str
    invoice_risk_score: float = Field(..., ge=0.0, le=100.0)
    risk_category: str = Field(..., examples=["LOW", "MEDIUM", "HIGH"])


class CustomerRiskItem(BaseModel):
    customer: str
    risk_score: float
    customer_risk_tier: str
    outstanding: float
    average_delay: float
    late_payment_pct: float
    total_invoices: int


class CustomerRiskResponse(BaseModel):
    total_customers: int
    returned: int
    customers: List[CustomerRiskItem]


class CashFlowHorizonItem(BaseModel):
    horizon: str
    horizon_days: int
    invoices_in_window: int
    worst_case_collections: float
    base_case_expected: float
    best_case_collections: float


class CashFlowResponse(BaseModel):
    currency: str = "USD"
    horizons: List[CashFlowHorizonItem]


class FeatureContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str


class ExplanationResponse(BaseModel):
    invoice_id: str
    late_probability: float
    expected_delay_days: float
    expected_payment_date: str
    risk_category: str
    top_reasons: List[str]
    top_features: List[FeatureContribution]