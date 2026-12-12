"""
InvoiceIQ — Week 6 Reusable Risk Scoring & Cash-Flow Forecasting Module
Connects Week 4 calibrated late-payment probabilities and Week 5 expected delay
predictions to invoice-level risk bands, customer risk profiles, 30/60/90-day
scenario cash-flow forecasts, and historical back-testing.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd


# ==============================================================================
# TRANSPARENT RISK THRESHOLDS & SCORING CONSTANTS
# ==============================================================================
# Calibrated to empirical score distribution (~53.0–58.0) so LOW (~30%),
# MEDIUM (~50%), and HIGH (~20%) risk tiers separate actionable segments.
RISK_BANDS = {
    "LOW": (0.0, 54.0),
    "MEDIUM": (54.0, 54.6),
    "HIGH": (54.6, 100.01),
}

# Weights combining calibrated late probability (60%) and expected delay (40%)
PROB_WEIGHT = 0.60
DELAY_WEIGHT = 0.40
PROB_CAP = 0.30    # Calibrated probabilities cluster around ~0.10–0.25; 0.30 maps to 100 pts
DELAY_CAP = 30.0   # 30+ expected delay days maps to 100 pts on the delay component


@dataclass
class InvoiceIQModels:
    clf_bundle: dict
    reg_bundle: dict

    @classmethod
    def load(cls, models_dir: Path) -> "InvoiceIQModels":
        clf_bundle = joblib.load(models_dir / "late_payment_classifier_week4.joblib")
        reg_bundle = joblib.load(models_dir / "delay_regressor_week5.joblib")
        return cls(clf_bundle=clf_bundle, reg_bundle=reg_bundle)


def predict_invoice_signals(df: pd.DataFrame, models: InvoiceIQModels) -> pd.DataFrame:
    """
    Applies Week 4 classifier and Week 5 regressor using saved training medians
    and feature schemas to produce `late_probability`, `expected_delay_days`,
    and `expected_payment_date`.
    """
    out = df.copy()

    # 1. Week 4 Calibrated Late Probability
    clf_feats = models.clf_bundle["feature_columns"]
    clf_medians = pd.Series(models.clf_bundle["train_medians"])[clf_feats]
    X_clf = out[clf_feats].fillna(clf_medians)
    out["late_probability"] = models.clf_bundle["model"].predict_proba(X_clf)[:, 1]

    # 2. Week 5 Expected Delay (Days)
    reg_feats = models.reg_bundle["feature_columns"]
    reg_medians = pd.Series(models.reg_bundle["train_medians"])[reg_feats]
    X_reg = out[reg_feats].fillna(reg_medians)
    raw_delay = models.reg_bundle["model"].predict(X_reg)
    if models.reg_bundle.get("target_mode") == "log1p":
        pred_delay = np.expm1(np.clip(raw_delay, 0, np.log1p(models.reg_bundle["cap_value"])))
    else:
        pred_delay = np.clip(raw_delay, 0, None)
    out["expected_delay_days"] = np.round(pred_delay, 2)

    # 3. Expected Payment Date = Due Date + Rounded Predicted Delay
    due_dt = pd.to_datetime(out["due_date"], errors="coerce")
    out["expected_payment_date"] = due_dt + pd.to_timedelta(np.rint(pred_delay).astype(int), unit="D")
    return out


def compute_invoice_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    """
    Task 1: Combine late-payment probability and expected delay into a transparent
    0–100 Invoice Risk Score and assign LOW, MEDIUM, or HIGH categories.
    """
    out = df.copy()
    prob_component = np.clip(out["late_probability"] / PROB_CAP, 0.0, 1.0) * 100.0
    delay_component = np.clip(out["expected_delay_days"] / DELAY_CAP, 0.0, 1.0) * 100.0

    out["invoice_risk_score"] = np.round(
        PROB_WEIGHT * prob_component + DELAY_WEIGHT * delay_component, 2
    )

    conditions = [
        out["invoice_risk_score"] >= RISK_BANDS["HIGH"][0],
        out["invoice_risk_score"] >= RISK_BANDS["MEDIUM"][0],
    ]
    choices = ["HIGH", "MEDIUM"]
    out["risk_category"] = np.select(conditions, choices, default="LOW")
    return out


def build_customer_risk_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Task 2: Aggregate invoice-level scores and historical/open metrics into a
    Customer Risk Table with columns:
    Customer, Risk Score (0-100), Outstanding, Average Delay, Late Payment %
    """
    work = df.copy()
    cust_col = "customer_id" if "customer_id" in work.columns else "customer_name"

    if "payment_status" in work.columns:
        is_open = work["payment_status"].isin(["Pending", "Overdue"])
    elif "paid_late" in work.columns:
        is_open = work["paid_late"].astype(int) == 1
    else:
        is_open = pd.Series(True, index=work.index)

    work["open_amount"] = np.where(is_open, work["total_amount"], 0.0)
    work["actual_delay_clean"] = work["actual_delay"].fillna(0.0) if "actual_delay" in work.columns else work["expected_delay_days"]
    work["is_late_num"] = work["paid_late"].astype(float) if "paid_late" in work.columns else work["late_probability"]
    work["weighted_score_num"] = work["invoice_risk_score"] * work["total_amount"]

    agg = work.groupby(cust_col, as_index=False).agg(
        Total_Invoices=("total_amount", "count"),
        Total_Billed=("total_amount", "sum"),
        Weighted_Score_Sum=("weighted_score_num", "sum"),
        Outstanding=("open_amount", "sum"),
        Average_Delay=("actual_delay_clean", "mean"),
        Late_Rate=("is_late_num", "mean"),
    )

    agg["Risk Score (0-100)"] = np.round(
        np.where(agg["Total_Billed"] > 0, agg["Weighted_Score_Sum"] / agg["Total_Billed"], 0.0), 2
    )
    agg["Outstanding"] = np.round(agg["Outstanding"], 2)
    agg["Average Delay"] = np.round(agg["Average_Delay"], 2)
    agg["Late Payment %"] = np.round(agg["Late_Rate"] * 100.0, 2)
    agg["Customer Risk Tier"] = np.select(
        [
            agg["Risk Score (0-100)"] >= RISK_BANDS["HIGH"][0],
            agg["Risk Score (0-100)"] >= RISK_BANDS["MEDIUM"][0],
        ],
        ["HIGH", "MEDIUM"],
        default="LOW",
    )

    customer_table = (
        agg.rename(columns={cust_col: "Customer"})
        [["Customer", "Risk Score (0-100)", "Customer Risk Tier", "Outstanding", "Average Delay", "Late Payment %", "Total_Invoices"]]
        .sort_values(by=["Risk Score (0-100)", "Outstanding"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return customer_table


def forecast_cash_flow_scenarios(
    unpaid_df: pd.DataFrame,
    as_of_date: pd.Timestamp,
    horizons: Tuple[int, ...] = (30, 60, 90),
) -> pd.DataFrame:
    """
    Tasks 4 & 5: Forecast expected collections within 30, 60, and 90 days across
    Base-Case, Best-Case, and Worst-Case scenarios using expected payment dates,
    unpaid invoice amounts, and calibrated payment probabilities.
    """
    work = unpaid_df.copy()
    due_dt = pd.to_datetime(work["due_date"], errors="coerce")
    exp_dt = pd.to_datetime(work["expected_payment_date"], errors="coerce")
    amt = work["total_amount"].fillna(0.0).values
    p_late = np.clip(work["late_probability"].fillna(0.17).values, 0.0, 1.0)
    p_on_time = 1.0 - p_late

    stress_days = np.where(
        work["risk_category"] == "HIGH", 30,
        np.where(work["risk_category"] == "MEDIUM", 15, 5)
    )
    worst_dt = exp_dt + pd.to_timedelta(stress_days, unit="D")

    days_best = (due_dt - as_of_date).dt.days.values
    days_base = (exp_dt - as_of_date).dt.days.values
    days_worst = (worst_dt - as_of_date).dt.days.values

    w_best = np.ones_like(amt)
    w_base = 1.0 - 0.5 * p_late
    w_worst = p_on_time

    rows = []
    for h in horizons:
        in_best = (days_best <= h) & (days_best >= -30)
        in_base = (days_base <= h) & (days_base >= -30)
        in_worst = (days_worst <= h) & (days_worst >= -30)

        best_val = float(np.sum(amt[in_best] * w_best[in_best]))
        base_val = float(np.sum(amt[in_base] * w_base[in_base]))
        worst_val = float(np.sum(amt[in_worst] * w_worst[in_worst]))

        rows.append({
            "Horizon": f"{h} Days",
            "Horizon_Days": h,
            "Invoices_In_Window (Base)": int(np.sum(in_base)),
            "Worst_Case_Collections": round(worst_val, 2),
            "Base_Case_Expected": round(base_val, 2),
            "Best_Case_Collections": round(best_val, 2),
        })

    return pd.DataFrame(rows)


def backtest_cash_flow_forecast(
    historical_df: pd.DataFrame,
    cutoff_date: pd.Timestamp,
    horizons: Tuple[int, ...] = (30, 60, 90),
) -> pd.DataFrame:
    """
    Task 6: Back-test the Base-Case cash-flow forecast on a past historical time window
    starting at `cutoff_date` and compare predicted collections against actual cash collected.
    """
    work = historical_df.copy()
    inv_dt = pd.to_datetime(work["invoice_date"], errors="coerce")
    due_dt = pd.to_datetime(work["due_date"], errors="coerce")
    pay_dt = pd.to_datetime(work["payment_date"], errors="coerce")

    is_settled_after_cutoff = work["days_to_pay"].notna() & (pay_dt > cutoff_date)
    is_still_unpaid = work["days_to_pay"].isna() & (due_dt >= cutoff_date - pd.Timedelta(days=30))
    open_at_cutoff = work[(inv_dt <= cutoff_date) & (is_settled_after_cutoff | is_still_unpaid)].copy()

    exp_dt = pd.to_datetime(open_at_cutoff["expected_payment_date"], errors="coerce")
    pay_dt_sub = pd.to_datetime(open_at_cutoff["payment_date"], errors="coerce")
    settled_mask = open_at_cutoff["days_to_pay"].notna().values
    amt = open_at_cutoff["total_amount"].fillna(0.0).values
    p_late = np.clip(open_at_cutoff["late_probability"].fillna(0.17).values, 0.0, 1.0)
    w_base = 1.0 - 0.5 * p_late

    days_pred = (exp_dt - cutoff_date).dt.days.values
    days_actual = (pay_dt_sub - cutoff_date).dt.days.values

    bt_rows = []
    for h in horizons:
        pred_mask = (days_pred <= h) & (days_pred >= -30)
        actual_mask = settled_mask & (days_actual <= h) & (days_actual >= -30)

        predicted_col = float(np.sum(amt[pred_mask] * w_base[pred_mask]))
        actual_col = float(np.sum(amt[actual_mask]))
        abs_err = abs(actual_col - predicted_col)
        pct_err = (abs_err / actual_col * 100.0) if actual_col > 0 else np.nan

        bt_rows.append({
            "Backtest_Horizon": f"{h} Days",
            "Open_Receivables_Evaluated": len(open_at_cutoff),
            "Predicted_Collections": round(predicted_col, 2),
            "Actual_Collections": round(actual_col, 2),
            "Forecast_Error (Actual - Pred)": round(actual_col - predicted_col, 2),
            "Absolute_Percentage_Error_%": round(pct_err, 2),
        })

    return pd.DataFrame(bt_rows)


def compute_overview_kpis(
    customer_table: pd.DataFrame,
    forecast_df: pd.DataFrame,
) -> Dict[str, object]:
    """
    Task 7: Compute executive overview KPIs required for Dashboard Page 4.
    """
    high_risk_cust = int((customer_table["Customer Risk Tier"] == "HIGH").sum())
    med_risk_cust = int((customer_table["Customer Risk Tier"] == "MEDIUM").sum())
    low_risk_cust = int((customer_table["Customer Risk Tier"] == "LOW").sum())
    exp_30 = float(forecast_df.loc[forecast_df["Horizon_Days"] == 30, "Base_Case_Expected"].iloc[0])
    exp_90 = float(forecast_df.loc[forecast_df["Horizon_Days"] == 90, "Base_Case_Expected"].iloc[0])

    return {
        "High-Risk Customers": high_risk_cust,
        "Medium-Risk Customers": med_risk_cust,
        "Low-Risk Customers": low_risk_cust,
        "Total Customers Evaluated": len(customer_table),
        "Expected 30-Day Collection": round(exp_30, 2),
        "Expected 90-Day Collection": round(exp_90, 2),
    }
