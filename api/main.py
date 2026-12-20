from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Query

from api.schemas import (
    CashFlowHorizonItem,
    CashFlowResponse,
    CustomerRiskItem,
    CustomerRiskResponse,
    ExplanationResponse,
    FeatureContribution,
    HealthResponse,
    InvoicePredictionResponse,
)
from src.risk_and_forecasting import (
    InvoiceIQModels,
    compute_invoice_risk_scores,
    predict_invoice_signals,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

app = FastAPI(
    title="InvoiceIQ Explainable API",
    description="REST API serving calibrated late-payment predictions, expected delay, risk scores, 30/60/90-day cash-flow forecasts, and SHAP explanations.",
    version="1.0.0",
)

# ------------------------------------------------------------------------------
# Load models, lookup tables & SHAP TreeExplainer once on startup
# ------------------------------------------------------------------------------
models = InvoiceIQModels.load(MODELS_DIR)
clf_bundle = models.clf_bundle
base_estimator = (
    clf_bundle["model"].calibrated_classifiers_[0].estimator
    if hasattr(clf_bundle["model"], "calibrated_classifiers_")
    else clf_bundle["model"]
)
while hasattr(base_estimator, "estimator"):
    base_estimator = base_estimator.estimator

explainer = shap.TreeExplainer(base_estimator)

# Load test split metadata for invoice lookup
raw_meta = pd.read_parquet(
    PROCESSED_DIR / "cleaned_invoices.parquet",
    columns=["invoice_id", "due_date", "customer_id", "payment_status"],
).drop_duplicates("invoice_id")
test_df = pd.read_parquet(PROCESSED_DIR / "ml_test.parquet")
invoice_store = (
    test_df.drop(columns=["due_date", "customer_id", "payment_status"], errors="ignore")
    .merge(raw_meta, on="invoice_id", how="left")
    .drop_duplicates("invoice_id")
)
invoice_store["invoice_id_str"] = invoice_store["invoice_id"].astype(str)
invoice_lookup = invoice_store.set_index("invoice_id_str")

# Load precomputed Week 6 CSV reports
customer_risk_csv = pd.read_csv(REPORTS_DIR / "week06_customer_risk_table.csv")
cashflow_csv = pd.read_csv(REPORTS_DIR / "week06_cash_flow_forecast_30_60_90.csv")


def _get_scored_invoice(invoice_id: str) -> pd.DataFrame:
    if invoice_id not in invoice_lookup.index:
        raise HTTPException(
            status_code=404,
            detail=f"Invoice ID '{invoice_id}' was not found in the InvoiceIQ database.",
        )
    row = invoice_lookup.loc[[invoice_id]].copy()
    row = predict_invoice_signals(row, models)
    row = compute_invoice_risk_scores(row)
    return row


def _plain_language_reason(feat: str, val: float, shap_val: float) -> str:
    direction = "increases" if shap_val > 0 else "reduces"
    name_l = feat.lower()
    if "late_rate" in name_l or "late_pct" in name_l:
        return f"Customer paid late on {val*100:.0f}% of earlier invoices ({direction} risk)."
    if "prev_invoice_count" in name_l:
        return f"Customer has {int(val)} prior invoices on record ({direction} risk)."
    if "payment_term" in name_l:
        return f"Invoice carries Net-{int(val)} payment terms ({direction} risk)."
    if "total_amount" in name_l:
        return f"Invoice amount is ${val:,.2f} ({direction} risk)."
    if "delay" in name_l:
        return f"Historical average delay is {val:.1f} days ({direction} risk)."
    return f"{feat.replace('_', ' ').capitalize()} ({val:.2f}) {direction} late-payment risk."


# ==============================================================================
# ENDPOINTS
# ==============================================================================
@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Confirm that the FastAPI service and ML models are running."""
    return HealthResponse(
        status="ok",
        service="InvoiceIQ Explainable API",
        models_loaded=(models is not None),
    )


@app.get("/invoice/{invoice_id}", response_model=InvoicePredictionResponse, tags=["Predictions"])
def get_invoice_prediction(invoice_id: str):
    """Return late probability, expected delay, expected payment date, and risk tier."""
    row = _get_scored_invoice(invoice_id).iloc[0]
    due_dt = pd.to_datetime(row["due_date"], errors="coerce")
    exp_dt = pd.to_datetime(row["expected_payment_date"], errors="coerce")
    return InvoicePredictionResponse(
        invoice_id=invoice_id,
        due_date=due_dt.strftime("%Y-%m-%d") if pd.notna(due_dt) else "UNAVAILABLE",
        total_amount=round(float(row["total_amount"]), 2),
        late_probability=round(float(row["late_probability"]), 4),
        expected_delay_days=round(float(row["expected_delay_days"]), 2),
        expected_payment_date=exp_dt.strftime("%Y-%m-%d") if pd.notna(exp_dt) else "UNAVAILABLE",
        invoice_risk_score=round(float(row["invoice_risk_score"]), 2),
        risk_category=str(row["risk_category"]),
    )


@app.get("/customers/risk", response_model=CustomerRiskResponse, tags=["Risk Scoring"])
def get_customer_risk(
    tier: Optional[str] = Query(None, description="Filter by tier: LOW, MEDIUM, or HIGH"),
    limit: int = Query(20, ge=1, le=200, description="Max customers to return"),
):
    """Return customer-level risk scores, outstanding amounts, and late payment percentages."""
    df = customer_risk_csv.copy()
    if tier is not None:
        tier_up = tier.upper()
        if tier_up not in {"LOW", "MEDIUM", "HIGH"}:
            raise HTTPException(status_code=422, detail="Parameter 'tier' must be one of LOW, MEDIUM, or HIGH.")
        df = df[df["Customer Risk Tier"] == tier_up]

    subset = df.head(limit)
    items = [
        CustomerRiskItem(
            customer=str(r["Customer"]),
            risk_score=float(r["Risk Score (0-100)"]),
            customer_risk_tier=str(r["Customer Risk Tier"]),
            outstanding=float(r["Outstanding"]),
            average_delay=float(r["Average Delay"]),
            late_payment_pct=float(r["Late Payment %"]),
            total_invoices=int(r["Total_Invoices"]),
        )
        for _, r in subset.iterrows()
    ]
    return CustomerRiskResponse(
        total_customers=len(df),
        returned=len(items),
        customers=items,
    )


@app.get("/cashflow", response_model=CashFlowResponse, tags=["Forecasting"])
def get_cashflow_forecast(
    horizon: Optional[int] = Query(None, description="Optional single horizon filter: 30, 60, or 90"),
):
    """Expose 30/60/90-day scenario cash-flow collection forecasts."""
    df = cashflow_csv.copy()
    if horizon is not None:
        if horizon not in {30, 60, 90}:
            raise HTTPException(status_code=422, detail="Parameter 'horizon' must be 30, 60, or 90.")
        df = df[df["Horizon_Days"] == horizon]

    items = [
        CashFlowHorizonItem(
            horizon=str(r["Horizon"]),
            horizon_days=int(r["Horizon_Days"]),
            invoices_in_window=int(r["Invoices_In_Window (Base)"]),
            worst_case_collections=float(r["Worst_Case_Collections"]),
            base_case_expected=float(r["Base_Case_Expected"]),
            best_case_collections=float(r["Best_Case_Collections"]),
        )
        for _, r in df.iterrows()
    ]
    return CashFlowResponse(horizons=items)


@app.get("/explain/{invoice_id}", response_model=ExplanationResponse, tags=["Explainability"])
def explain_invoice(invoice_id: str, top_k: int = Query(5, ge=3, le=10)):
    """Return prediction summary plus top plain-language SHAP drivers for a specific invoice."""
    row_df = _get_scored_invoice(invoice_id)
    row = row_df.iloc[0]

    clf_feats = clf_bundle["feature_columns"]
    clf_medians = pd.Series(clf_bundle["train_medians"])[clf_feats]
    X_row = row_df[clf_feats].fillna(clf_medians)

    sv = explainer(X_row)
    vals = sv.values[0, :, 1] if len(sv.shape) == 3 else sv.values[0]
    order = np.argsort(np.abs(vals))[::-1][:top_k]

    top_features = []
    top_reasons = []
    for i in order:
        feat = clf_feats[i]
        f_val = float(X_row.iloc[0][feat])
        s_val = float(vals[i])
        top_features.append(
            FeatureContribution(
                feature=feat,
                value=round(f_val, 4),
                shap_value=round(s_val, 4),
                direction="increases_risk" if s_val > 0 else "reduces_risk",
            )
        )
        top_reasons.append(_plain_language_reason(feat, f_val, s_val))

    exp_dt = pd.to_datetime(row["expected_payment_date"], errors="coerce")
    return ExplanationResponse(
        invoice_id=invoice_id,
        late_probability=round(float(row["late_probability"]), 4),
        expected_delay_days=round(float(row["expected_delay_days"]), 2),
        expected_payment_date=exp_dt.strftime("%Y-%m-%d") if pd.notna(exp_dt) else "UNAVAILABLE",
        risk_category=str(row["risk_category"]),
        top_reasons=top_reasons,
        top_features=top_features,
    )