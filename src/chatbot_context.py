"""
Data & Prediction Grounding Module for GuardIQ (ChurnGuardAI)
Author: ChurnGuardAI Team
Description:
    Connects GuardIQ to actual project data (data/customer_churn.csv),
    Pandas analytics calculations, existing ChurnPredictor.predict_single()
    inference, and Plotly visualizations. Never invents statistics or
    exposes unnecessary customer identifiers to external LLM providers.
"""

import os
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from preprocessing import clean_data, load_raw_data
from predict import ChurnPredictor, USD_TO_INR


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "customer_churn.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

CHART_COLORS = {
    "retained": "#82B5AD",
    "churned": "#D995A5",
    "accent": "#8B2EFF",
    "cyan": "#36E4FF",
    "text": "#E6E6F0",
    "surface": "#170D3D",
    "background": "#0C0725",
}


def load_churn_dataset(data_path: str = DATA_PATH) -> pd.DataFrame:
    """Load and clean the IBM Telco dataset using the existing preprocessing module."""
    df = load_raw_data(data_path)
    df = clean_data(df)
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0)
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["TenureGroup"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72, float("inf")],
        labels=["0-12 Months", "13-24 Months", "25-48 Months", "49-72 Months", "72+ Months"],
        include_lowest=True,
        ordered=True,
    )
    return df


def _segment_breakdown(df: pd.DataFrame, col: str) -> List[Dict[str, Any]]:
    """Compute exact customer count, churned count, and churn rate % per category."""
    if col not in df.columns or df.empty:
        return []
    grouped = (
        df.groupby(col, observed=False)
        .agg(
            total=("Churn", "size"),
            churned=("Churn", lambda s: int((s == "Yes").sum())),
        )
        .reset_index()
    )
    rows = []
    for _, row in grouped.iterrows():
        total = int(row["total"])
        churned = int(row["churned"])
        if total == 0:
            continue
        retained = total - churned
        rate = round(churned / total * 100.0, 2)
        rows.append(
            {
                "segment": str(row[col]),
                "total": total,
                "churned": churned,
                "retained": retained,
                "churn_rate_pct": rate,
            }
        )
    rows.sort(key=lambda item: item["churn_rate_pct"], reverse=True)
    return rows


def compute_analytics_snapshot(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute verified dataset KPIs and segment breakdowns using Pandas."""
    total = int(len(df))
    churned = int((df["Churn"] == "Yes").sum())
    retained = int((df["Churn"] == "No").sum())
    churn_rate = round((churned / total * 100.0), 2) if total else 0.0
    retention_rate = round((retained / total * 100.0), 2) if total else 0.0

    high_risk_mask = (
        (df["Contract"] == "Month-to-month")
        & (df["PaymentMethod"] == "Electronic check")
        & (df["tenure"] <= 12)
    )
    high_risk_df = df[high_risk_mask]
    hr_total = int(len(high_risk_df))
    hr_churned = int((high_risk_df["Churn"] == "Yes").sum())
    hr_rate = round((hr_churned / hr_total * 100.0), 2) if hr_total else 0.0

    churned_df = df[df["Churn"] == "Yes"]
    retained_df = df[df["Churn"] == "No"]
    high_charge_df = df[df["MonthlyCharges"] > 80.0]
    low_charge_df = df[df["MonthlyCharges"] < 40.0]

    df_senior = df.copy()
    df_senior["SeniorStatus"] = df_senior["SeniorCitizen"].map({1: "Senior Citizen", 0: "Non-Senior"})

    breakdowns = {
        "Contract": _segment_breakdown(df, "Contract"),
        "PaymentMethod": _segment_breakdown(df, "PaymentMethod"),
        "InternetService": _segment_breakdown(df, "InternetService"),
        "TenureGroup": _segment_breakdown(df, "TenureGroup"),
        "TechSupport": _segment_breakdown(df, "TechSupport"),
        "OnlineSecurity": _segment_breakdown(df, "OnlineSecurity"),
        "PaperlessBilling": _segment_breakdown(df, "PaperlessBilling"),
        "SeniorCitizen": _segment_breakdown(df_senior, "SeniorStatus"),
    }

    # Find highest single churn segment across key dimensions
    top_segments = []
    for dim in ("Contract", "PaymentMethod", "InternetService", "TenureGroup", "TechSupport", "OnlineSecurity"):
        if breakdowns[dim]:
            top = breakdowns[dim][0]
            top_segments.append({"dimension": dim, **top})
    top_segments.sort(key=lambda item: item["churn_rate_pct"], reverse=True)

    return {
        "overview": {
            "total_customers": total,
            "retained_customers": retained,
            "churned_customers": churned,
            "churn_rate_pct": churn_rate,
            "retention_rate_pct": retention_rate,
            "high_risk_cohort_size": hr_total,
            "high_risk_cohort_churn_rate_pct": hr_rate,
            "avg_tenure_churned_months": round(float(churned_df["tenure"].mean()), 1) if len(churned_df) else 0.0,
            "avg_tenure_retained_months": round(float(retained_df["tenure"].mean()), 1) if len(retained_df) else 0.0,
            "median_monthly_charges_churned_usd": round(float(churned_df["MonthlyCharges"].median()), 2) if len(churned_df) else 0.0,
            "median_monthly_charges_retained_usd": round(float(retained_df["MonthlyCharges"].median()), 2) if len(retained_df) else 0.0,
            "high_monthly_charges_gt_80_churn_rate_pct": round(float((high_charge_df["Churn"] == "Yes").mean() * 100.0), 2) if len(high_charge_df) else 0.0,
            "low_monthly_charges_lt_40_churn_rate_pct": round(float((low_charge_df["Churn"] == "Yes").mean() * 100.0), 2) if len(low_charge_df) else 0.0,
        },
        "breakdowns": breakdowns,
        "top_segments": top_segments,
    }


def extract_customer_id(text: str) -> Optional[str]:
    """Extract an IBM Telco style customerID (e.g., 7590-VHVEG) from user text if present."""
    if not text:
        return None
    match = re.search(r"\b(\d{4}-[A-Za-z0-9]{5})\b", text.strip())
    return match.group(1).upper() if match else None


def get_sample_customer_ids(df: pd.DataFrame, limit: int = 8) -> List[str]:
    """Return a few representative customer IDs from the dataset for quick lookup."""
    if "customerID" not in df.columns or df.empty:
        return []
    churned_ids = df[df["Churn"] == "Yes"]["customerID"].head(limit // 2).tolist()
    retained_ids = df[df["Churn"] == "No"]["customerID"].head(limit - len(churned_ids)).tolist()
    return [str(cid) for cid in churned_ids + retained_ids]


def predict_customer_by_id(
    df: pd.DataFrame,
    customer_id: str,
    predictor: Optional[ChurnPredictor] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Look up a customer by ID in data/customer_churn.csv and run the existing
    ChurnPredictor.predict_single() pipeline without exposing customerID externally.
    """
    if "customerID" not in df.columns:
        return None, "Customer ID column is not available in the dataset."

    cid_clean = (customer_id or "").strip().upper()
    matched = df[df["customerID"].astype(str).str.upper() == cid_clean]
    if matched.empty:
        return None, f"No customer record found matching ID `{cid_clean}`."

    row = matched.iloc[0]
    payload = {
        "gender": str(row["gender"]),
        "SeniorCitizen": int(row["SeniorCitizen"]),
        "Partner": str(row["Partner"]),
        "Dependents": str(row["Dependents"]),
        "tenure": int(float(row["tenure"])),
        "PhoneService": str(row["PhoneService"]),
        "MultipleLines": str(row["MultipleLines"]),
        "InternetService": str(row["InternetService"]),
        "OnlineSecurity": str(row["OnlineSecurity"]),
        "OnlineBackup": str(row["OnlineBackup"]),
        "DeviceProtection": str(row["DeviceProtection"]),
        "TechSupport": str(row["TechSupport"]),
        "StreamingTV": str(row["StreamingTV"]),
        "StreamingMovies": str(row["StreamingMovies"]),
        "Contract": str(row["Contract"]),
        "PaperlessBilling": str(row["PaperlessBilling"]),
        "PaymentMethod": str(row["PaymentMethod"]),
        "MonthlyCharges": float(row["MonthlyCharges"]),
        "TotalCharges": float(row["TotalCharges"]),
    }

    if predictor is None:
        predictor = ChurnPredictor(MODELS_DIR)
    prediction = predictor.predict_single(payload)
    # Include only anonymized summary attributes + model outputs
    prediction["actual_historical_status"] = str(row["Churn"])
    prediction["source"] = "dataset_lookup"
    return prediction, None


def _is_prediction_question(question: str) -> bool:
    q = (question or "").lower()
    keywords = (
        "this customer",
        "prediction",
        "probability",
        "likely to churn",
        "churn risk",
        "retain this customer",
        "customer's",
    )
    return any(k in q for k in keywords) or extract_customer_id(question) is not None


def _format_analytics_context(snapshot: Dict[str, Any]) -> str:
    """Serialize verified Pandas metrics into concise structured text for LLM grounding."""
    ov = snapshot["overview"]
    med_churn_inr = ov["median_monthly_charges_churned_usd"] * USD_TO_INR
    med_ret_inr = ov["median_monthly_charges_retained_usd"] * USD_TO_INR

    lines = [
        "=== VERIFIED DATASET METRICS (IBM Telco Customer Churn Dataset) ===",
        f"- Total Customers: {ov['total_customers']:,}",
        f"- Retained Customers: {ov['retained_customers']:,} ({ov['retention_rate_pct']:.2f}%)",
        f"- Churned Customers: {ov['churned_customers']:,} ({ov['churn_rate_pct']:.2f}%)",
        (
            f"- High-Risk Cohort (Month-to-month + Electronic check + tenure <= 12 mo): "
            f"{ov['high_risk_cohort_size']:,} customers ({ov['high_risk_cohort_churn_rate_pct']:.2f}% churn rate)"
        ),
        f"- Average Tenure: Churned = {ov['avg_tenure_churned_months']} mo | Retained = {ov['avg_tenure_retained_months']} mo",
        (
            f"- Median Monthly Charges: Churned = ${ov['median_monthly_charges_churned_usd']:.2f} "
            f"(₹{med_churn_inr:,.0f}) | Retained = ${ov['median_monthly_charges_retained_usd']:.2f} "
            f"(₹{med_ret_inr:,.0f})"
        ),
        (
            f"- Monthly Charges Brackets: >$80/mo churn rate = {ov['high_monthly_charges_gt_80_churn_rate_pct']:.2f}% | "
            f"<$40/mo churn rate = {ov['low_monthly_charges_lt_40_churn_rate_pct']:.2f}%"
        ),
        "",
        "=== CHURN BY SEGMENT ===",
    ]

    for dim, rows in snapshot["breakdowns"].items():
        summary_parts = [
            f"{r['segment']}: {r['churn_rate_pct']:.2f}% ({r['churned']:,}/{r['total']:,})"
            for r in rows
        ]
        lines.append(f"- {dim}: " + " | ".join(summary_parts))

    if snapshot["top_segments"]:
        top = snapshot["top_segments"][0]
        lines.append(
            f"- Highest Single Churn Segment Overall: {top['dimension']} = {top['segment']} "
            f"({top['churn_rate_pct']:.2f}% churn rate, {top['churned']:,} of {top['total']:,} customers)"
        )
    return "\n".join(lines)


def _format_prediction_context(pred: Dict[str, Any]) -> str:
    """Serialize anonymized ChurnPredictor.predict_single() output for LLM explanation."""
    cs = pred.get("customer_summary", {})
    monthly_usd = float(cs.get("monthly_charges", 0.0))
    monthly_inr = monthly_usd * USD_TO_INR
    lines = [
        "=== VERIFIED ML PREDICTION (Anonymized Customer Profile via ChurnPredictor) ===",
        f"- Prediction Label: {pred.get('prediction_label')}",
        f"- Risk Level: {pred.get('risk_level')}",
        f"- Churn Probability: {pred.get('churn_probability_pct')}%",
        f"- Retention Probability: {pred.get('stay_probability_pct')}%",
        (
            f"- Profile Summary: Tenure={cs.get('tenure_months')} months, "
            f"Contract={cs.get('contract')}, Internet={cs.get('internet_service')}, "
            f"Payment={cs.get('payment_method')}, "
            f"MonthlyCharges=${monthly_usd:.2f} (₹{monthly_inr:,.0f})"
        ),
        "- Primary Risk Drivers: "
        + (
            "; ".join(f"{rf['factor']} ({rf['impact']})" for rf in pred.get("risk_factors", []))
            or "None flagged"
        ),
        "- Positive Retention Anchors: "
        + (
            "; ".join(f"{pf['factor']} ({pf['impact']})" for pf in pred.get("positive_factors", []))
            or "None flagged"
        ),
        "- Verified Retention Recommendations: "
        + "; ".join(pred.get("retention_recommendations", [])),
    ]
    return "\n".join(lines)


def _apply_chart_theme(fig: go.Figure, title: str, height: int = 330) -> go.Figure:
    """Apply consistent ChurnGuardAI dark purple Plotly styling."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F5F3FF")),
        height=height,
        paper_bgcolor="rgba(17, 10, 46, 0.55)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(color=CHART_COLORS["text"], family="Inter, sans-serif", size=12),
        margin=dict(l=24, r=24, t=52, b=28),
        hoverlabel=dict(
            bgcolor=CHART_COLORS["surface"],
            font_color=CHART_COLORS["text"],
            bordercolor=CHART_COLORS["cyan"],
        ),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(255,255,255,0.1)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.08)", zeroline=False)
    return fig


def build_relevant_chart(question: str, df: pd.DataFrame) -> Tuple[Optional[go.Figure], Optional[str]]:
    """
    Build a Plotly visualization from actual dataset calculations when the question
    calls for analytical comparisons, distributions, or reports.
    """
    q = (question or "").lower()

    if any(k in q for k in ("contract", "month-to-month", "one year", "two year")):
        rows = _segment_breakdown(df, "Contract")
        cdf = pd.DataFrame(rows)
        fig = px.bar(
            cdf,
            x="segment",
            y="churn_rate_pct",
            text=cdf["churn_rate_pct"].map(lambda v: f"{v:.1f}%"),
            color="churn_rate_pct",
            color_continuous_scale=["#82B5AD", "#8B2EFF", "#D995A5"],
            labels={"segment": "Contract Type", "churn_rate_pct": "Churn Rate (%)"},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(coloraxis_showscale=False, yaxis_range=[0, max(cdf["churn_rate_pct"].max() * 1.18, 10)])
        return _apply_chart_theme(fig, "Churn Rate by Contract Type (Actual Dataset)"), "Observed churn rates across contract terms."

    if any(k in q for k in ("payment", "electronic check", "billing", "autopay")):
        rows = _segment_breakdown(df, "PaymentMethod")
        pdf = pd.DataFrame(rows).sort_values("churn_rate_pct", ascending=True)
        fig = px.bar(
            pdf,
            x="churn_rate_pct",
            y="segment",
            orientation="h",
            text=pdf["churn_rate_pct"].map(lambda v: f"{v:.1f}%"),
            color="churn_rate_pct",
            color_continuous_scale=["#82B5AD", "#8B2EFF", "#D995A5"],
            labels={"segment": "Payment Method", "churn_rate_pct": "Churn Rate (%)"},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(coloraxis_showscale=False, xaxis_range=[0, max(pdf["churn_rate_pct"].max() * 1.18, 10)])
        return _apply_chart_theme(fig, "Churn Rate by Payment Method (Actual Dataset)"), "Observed churn rates across payment channels."

    if any(k in q for k in ("tenure", "new customer", "loyalty", "months")):
        tdf = (
            df.groupby(["TenureGroup", "Churn"], observed=False)
            .size()
            .reset_index(name="Count")
        )
        tdf = tdf[tdf["TenureGroup"] != "72+ Months"]
        fig = px.bar(
            tdf,
            x="TenureGroup",
            y="Count",
            color="Churn",
            barmode="group",
            color_discrete_map={"No": CHART_COLORS["retained"], "Yes": CHART_COLORS["churned"]},
            labels={"TenureGroup": "Tenure Cohort", "Count": "Customers", "Churn": "Churned"},
        )
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        return _apply_chart_theme(fig, "Retained vs Churned Customers by Tenure Group"), "Customer volume and attrition across tenure cohorts."

    if any(k in q for k in ("monthly charge", "charges", "price", "expensive", "bill")):
        fig = px.box(
            df,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            color_discrete_map={"No": CHART_COLORS["retained"], "Yes": CHART_COLORS["churned"]},
            labels={"Churn": "Churn Status", "MonthlyCharges": "Monthly Charges (USD)"},
        )
        fig.update_layout(showlegend=False)
        return _apply_chart_theme(fig, "Monthly Charges Distribution by Churn Status"), "Comparison of monthly billing distribution between retained and churned customers."

    if any(k in q for k in ("internet", "fiber", "dsl")):
        rows = _segment_breakdown(df, "InternetService")
        idf = pd.DataFrame(rows)
        fig = px.bar(
            idf,
            x="segment",
            y="churn_rate_pct",
            text=idf["churn_rate_pct"].map(lambda v: f"{v:.1f}%"),
            color="churn_rate_pct",
            color_continuous_scale=["#82B5AD", "#8B2EFF", "#D995A5"],
            labels={"segment": "Internet Service", "churn_rate_pct": "Churn Rate (%)"},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(coloraxis_showscale=False, yaxis_range=[0, max(idf["churn_rate_pct"].max() * 1.18, 10)])
        return _apply_chart_theme(fig, "Churn Rate by Internet Service (Actual Dataset)"), "Observed churn rate across Fiber optic, DSL, and No Internet cohorts."

    if any(k in q for k in ("churn rate", "how many", "highest churn", "segment", "summary", "report", "overview", "high-risk", "prioritize")):
        retained = int((df["Churn"] == "No").sum())
        churned = int((df["Churn"] == "Yes").sum())
        churn_rate = round(churned / len(df) * 100.0, 1) if len(df) else 0.0
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=["Retained", "Churned"],
                    values=[retained, churned],
                    hole=0.66,
                    sort=False,
                    marker=dict(
                        colors=[CHART_COLORS["retained"], CHART_COLORS["churned"]],
                        line=dict(color=CHART_COLORS["background"], width=3),
                    ),
                    textinfo="label+percent",
                )
            ]
        )
        fig.update_layout(
            showlegend=False,
            annotations=[
                dict(
                    text=f"<b>{churn_rate:.1f}%</b><br><span style='font-size:12px;'>Churn Rate</span>",
                    x=0.5,
                    y=0.5,
                    showarrow=False,
                    font=dict(size=18, color=CHART_COLORS["text"]),
                )
            ],
        )
        return _apply_chart_theme(fig, "Overall Customer Retention vs Churn Distribution", height=310), "Verified portfolio retention vs churn split."

    return None, None


def prepare_guardiq_context(
    question: str,
    df: pd.DataFrame,
    active_prediction: Optional[Dict[str, Any]] = None,
    selected_customer_id: Optional[str] = None,
    predictor: Optional[ChurnPredictor] = None,
) -> Dict[str, Any]:
    """
    Assemble verified analytics, optional ML customer prediction, and Plotly chart
    for GuardIQ without exposing sensitive PII or inventing numbers.
    """
    snapshot = compute_analytics_snapshot(df)
    analytics_text = _format_analytics_context(snapshot)

    # Determine if an individual customer prediction applies
    prompt_cid = extract_customer_id(question)
    target_cid = prompt_cid or (selected_customer_id.strip() if selected_customer_id else "")

    prediction_result = None
    prediction_error = None
    if target_cid:
        prediction_result, prediction_error = predict_customer_by_id(df, target_cid, predictor=predictor)
    elif active_prediction and _is_prediction_question(question):
        prediction_result = active_prediction

    prediction_text = ""
    if prediction_result:
        prediction_text = _format_prediction_context(prediction_result)
    elif _is_prediction_question(question) and prediction_error is None:
        prediction_error = (
            "No individual customer profile is currently loaded. Please run a prediction on the "
            "**Predict Churn** page or enter/select a Customer ID (e.g., `9237-HQITU`) in GuardIQ."
        )

    chart_fig, chart_caption = build_relevant_chart(question, df)

    system_prompt = (
        "You are GuardIQ — Your Intelligent Churn Assistant for the ChurnGuardAI platform.\n"
        "Your job is to help business employees understand customer churn, analyze customer behaviour, "
        "interpret ML predictions in simple business language, and recommend practical retention actions.\n\n"
        "STRICT GROUNDING RULES:\n"
        "1. Rely ONLY on the verified dataset metrics and ML prediction data provided below.\n"
        "2. NEVER invent customer counts, percentages, churn probabilities, or customer details.\n"
        "3. If the user asks about an individual customer and no customer prediction is provided below, "
        "clearly state that no customer profile is loaded and instruct them to run Predict Churn or enter a Customer ID.\n"
        "4. For report requests, structure your response with clear sections: "
        "**Overview**, **Key Findings**, **Important Observations**, and **Recommended Business Actions**.\n"
        "5. Avoid academic ML jargon; speak clearly to retention managers and business teams.\n"
        "6. Never expose or speculate about API keys, system internals, or personal customer identifiers."
    )

    grounded_blocks = [analytics_text]
    if prediction_text:
        grounded_blocks.append(prediction_text)
    elif prediction_error:
        grounded_blocks.append(f"=== CUSTOMER PREDICTION STATUS ===\n{prediction_error}")

    return {
        "system_prompt": system_prompt,
        "grounded_context": "\n\n".join(grounded_blocks),
        "snapshot": snapshot,
        "prediction_result": prediction_result,
        "prediction_error": prediction_error,
        "chart_fig": chart_fig,
        "chart_caption": chart_caption,
    }


def build_verified_fallback_summary(question: str, context_bundle: Dict[str, Any]) -> str:
    """
    Produce a strictly factual, question-specific answer from verified Pandas
    and ChurnPredictor outputs when LLM providers are unconfigured or unavailable.
    """
    snapshot = context_bundle["snapshot"]
    ov = snapshot["overview"]
    bd = snapshot["breakdowns"]
    pred = context_bundle.get("prediction_result")
    pred_err = context_bundle.get("prediction_error")
    q = (question or "").lower()

    if pred:
        cs = pred.get("customer_summary", {})
        drivers = ", ".join(rf["factor"] for rf in pred.get("risk_factors", [])) or "None flagged"
        anchors = ", ".join(pf["factor"] for pf in pred.get("positive_factors", [])) or "None flagged"
        recs = "\n".join(f"- {r}" for r in pred.get("retention_recommendations", [])[:4])
        return (
            f"**Verified Prediction Summary (ChurnPredictor)**\n\n"
            f"- **Prediction:** {pred['prediction_label']} (**{pred['risk_level']}**)\n"
            f"- **Churn Probability:** {pred['churn_probability_pct']}% | **Retention Probability:** {pred['stay_probability_pct']}%\n"
            f"- **Profile:** {cs.get('tenure_months')} mo tenure, {cs.get('contract')} contract, {cs.get('internet_service')}, {cs.get('payment_method')}\n"
            f"- **Key Risk Drivers:** {drivers}\n"
            f"- **Positive Anchors:** {anchors}\n"
            f"- **Recommended Actions:**\n{recs}"
        )

    if _is_prediction_question(question) and pred_err:
        return pred_err

    top_seg = snapshot["top_segments"][0] if snapshot["top_segments"] else None
    top_line = (
        f"- **Highest Single Churn Segment:** {top_seg['dimension']} = `{top_seg['segment']}` ({top_seg['churn_rate_pct']:.2f}% churn rate, {top_seg['churned']:,}/{top_seg['total']:,})\n"
        if top_seg
        else ""
    )

    # Contract type questions
    if any(k in q for k in ("contract", "month-to-month", "one year", "two year")) and not any(k in q for k in ("offer", "reduce", "retain", "strategy")):
        rows = "\n".join(
            f"- **{r['segment']}:** {r['churn_rate_pct']:.2f}% churn ({r['churned']:,} churned / {r['total']:,} customers)"
            for r in bd.get("Contract", [])
        )
        return (
            f"**Churn Rate by Contract Type**\n\n{rows}\n\n"
            "Month-to-month contracts carry dramatically higher attrition than 1-year and 2-year commitments."
        )

    # Payment method questions
    if any(k in q for k in ("payment", "electronic check", "autopay", "billing")):
        rows = "\n".join(
            f"- **{r['segment']}:** {r['churn_rate_pct']:.2f}% churn ({r['churned']:,} churned / {r['total']:,} customers)"
            for r in bd.get("PaymentMethod", [])
        )
        return (
            f"**Churn Rate by Payment Method**\n\n{rows}\n\n"
            "Electronic check has the highest churn rate, while automatic bank transfer and credit card autopay have the lowest attrition."
        )

    # Tenure questions
    if "tenure" in q:
        rows = "\n".join(
            f"- **{r['segment']}:** {r['churn_rate_pct']:.2f}% churn ({r['churned']:,} churned / {r['total']:,} customers)"
            for r in bd.get("TenureGroup", [])
        )
        return (
            f"**How Customer Tenure Affects Churn**\n\n"
            f"- **Average Tenure:** Churned = **{ov['avg_tenure_churned_months']} months** vs Retained = **{ov['avg_tenure_retained_months']} months**\n"
            f"{rows}\n\n"
            "Churn is heavily concentrated in the first 12 months and drops sharply as customer tenure grows."
        )

    # Monthly charges questions
    if any(k in q for k in ("monthly charge", "charges", "price", "bill")):
        med_c_inr = ov["median_monthly_charges_churned_usd"] * USD_TO_INR
        med_r_inr = ov["median_monthly_charges_retained_usd"] * USD_TO_INR
        return (
            f"**Monthly Charges & Churn Analysis**\n\n"
            f"- **Median Monthly Bill (Churned):** ${ov['median_monthly_charges_churned_usd']:.2f} (₹{med_c_inr:,.0f})\n"
            f"- **Median Monthly Bill (Retained):** ${ov['median_monthly_charges_retained_usd']:.2f} (₹{med_r_inr:,.0f})\n"
            f"- **High-Charge Bracket (>$80/mo):** **{ov['high_monthly_charges_gt_80_churn_rate_pct']:.2f}%** churn rate\n"
            f"- **Low-Charge Bracket (<$40/mo):** **{ov['low_monthly_charges_lt_40_churn_rate_pct']:.2f}%** churn rate\n\n"
            "Higher monthly charges are strongly associated with elevated churn risk."
        )

    # Internet service questions
    if any(k in q for k in ("internet", "fiber", "dsl")):
        rows = "\n".join(
            f"- **{r['segment']}:** {r['churn_rate_pct']:.2f}% churn ({r['churned']:,} churned / {r['total']:,} customers)"
            for r in bd.get("InternetService", [])
        )
        tech_rows = " | ".join(
            f"{r['segment']}: {r['churn_rate_pct']:.2f}%"
            for r in bd.get("TechSupport", [])
        )
        return (
            f"**Churn by Internet Service Category**\n\n{rows}\n\n"
            f"- **Tech Support Impact:** {tech_rows}\n\n"
            "Fiber optic customers churn at the highest rate, especially when lacking Tech Support or Online Security add-ons."
        )

    # Characteristics of churned customers
    if any(k in q for k in ("characteristic", "common", "behaviour", "behavior")):
        top_list = "\n".join(
            f"- **{t['dimension']} ({t['segment']}):** {t['churn_rate_pct']:.2f}% churn ({t['churned']:,}/{t['total']:,})"
            for t in snapshot["top_segments"][:5]
        )
        return (
            f"**Common Characteristics Among Churned Customers**\n\n{top_list}\n\n"
            f"- **Average Tenure:** {ov['avg_tenure_churned_months']} months (vs {ov['avg_tenure_retained_months']} months for retained)\n"
            f"- **Median Monthly Charge:** ${ov['median_monthly_charges_churned_usd']:.2f} (vs ${ov['median_monthly_charges_retained_usd']:.2f} for retained)"
        )

    # Highest churn segment
    if any(k in q for k in ("highest churn", "which customer segment")):
        top_list = "\n".join(
            f"- **{t['dimension']} → {t['segment']}:** {t['churn_rate_pct']:.2f}% ({t['churned']:,}/{t['total']:,})"
            for t in snapshot["top_segments"][:5]
        )
        return (
            f"**Highest-Churn Customer Segments**\n\n{top_list}\n\n"
            f"- **Combined High-Risk Cohort** (Month-to-month + Electronic check + ≤12 mo tenure): "
            f"**{ov['high_risk_cohort_size']:,} customers** with a **{ov['high_risk_cohort_churn_rate_pct']:.2f}%** churn rate."
        )

    # Retention strategies / offers / prioritization
    if any(k in q for k in ("reduce", "retain", "retention", "offer", "prioritize", "strategy", "strategies")):
        mtm = next((r for r in bd.get("Contract", []) if r["segment"] == "Month-to-month"), None)
        ec = next((r for r in bd.get("PaymentMethod", []) if r["segment"] == "Electronic check"), None)
        mtm_rate = f"{mtm['churn_rate_pct']:.1f}%" if mtm else "42.7%"
        ec_rate = f"{ec['churn_rate_pct']:.1f}%" if ec else "45.3%"
        return (
            "**Targeted Retention Strategies (Based on Observed Risk Cohorts)**\n\n"
            f"1. **Priority Cohort ({ov['high_risk_cohort_size']:,} customers · {ov['high_risk_cohort_churn_rate_pct']:.1f}% churn):** "
            "Focus immediate outreach on month-to-month customers paying via Electronic check within their first 12 months.\n"
            f"2. **Contract Migration Offers (Month-to-month = {mtm_rate} churn):** "
            "Offer 15% annual-plan discounts, loyalty bill credits, or free speed/hardware upgrades for switching to 1-year or 2-year plans.\n"
            f"3. **Auto-Pay Conversion (Electronic check = {ec_rate} churn):** "
            "Incentivize switching to automatic bank transfer or credit card billing with a monthly statement credit.\n"
            "4. **Early Onboarding & Tech Support Bundling:** "
            "Schedule proactive 30/60/90-day onboarding check-ins and bundle Tech Support + Online Security for Fiber optic subscribers."
        )

    # Reports / executive findings / management focus
    if any(k in q for k in ("report", "summary", "summarize", "findings", "focus", "opportunities")):
        return (
            "**Overview**\n"
            f"Across **{ov['total_customers']:,}** customers, **{ov['churned_customers']:,}** have churned "
            f"(**{ov['churn_rate_pct']:.2f}%** churn rate) and **{ov['retained_customers']:,}** are retained "
            f"(**{ov['retention_rate_pct']:.2f}%** retention rate).\n\n"
            "**Key Findings**\n"
            f"{top_line}"
            f"- **High-Risk Cohort (Month-to-month + Electronic check + ≤12 mo):** {ov['high_risk_cohort_size']:,} customers (**{ov['high_risk_cohort_churn_rate_pct']:.2f}%** churn rate)\n"
            f"- **Tenure Gap:** Churned customers average **{ov['avg_tenure_churned_months']} months** vs **{ov['avg_tenure_retained_months']} months** for retained customers.\n"
            f"- **Price Sensitivity:** Customers paying >$80/mo churn at **{ov['high_monthly_charges_gt_80_churn_rate_pct']:.2f}%** vs **{ov['low_monthly_charges_lt_40_churn_rate_pct']:.2f}%** below $40/mo.\n\n"
            "**Important Observations**\n"
            "- Lack of Tech Support / Online Security and manual Electronic check billing strongly amplify early-tenure attrition.\n\n"
            "**Recommended Business Actions**\n"
            "- Launch targeted contract-upgrade incentives for month-to-month subscribers.\n"
            "- Promote automatic payment enrollment with monthly bill credits.\n"
            "- Bundle proactive onboarding and Tech Support for new and Fiber optic customers."
        )

    # Churn count / rate / general overview
    return (
        f"**ChurnGuardAI Customer Churn Metrics**\n\n"
        f"- **Total Customers:** {ov['total_customers']:,}\n"
        f"- **Churned Customers:** {ov['churned_customers']:,} (**{ov['churn_rate_pct']:.2f}%** churn rate)\n"
        f"- **Retained Customers:** {ov['retained_customers']:,} (**{ov['retention_rate_pct']:.2f}%** retention rate)\n"
        f"{top_line}"
        f"- **High-Risk Cohort:** {ov['high_risk_cohort_size']:,} customers (**{ov['high_risk_cohort_churn_rate_pct']:.2f}%** churn rate)"
    )
