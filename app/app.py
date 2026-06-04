"""Streamlit frontend for the Credit Score Explainer."""

from concurrent.futures import ThreadPoolExecutor
from typing import Any

import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE_URL = "http://localhost:8000"

BAND_COLORS = {
    "Poor": "#FF4B4B",
    "Standard": "#FFA500",
    "Good": "#00CC44",
}

FEATURE_TIPS = {
    "Outstanding_Debt": "Pay down outstanding balances — even small extra payments help over time.",
    "Credit_Utilization_Ratio": "Keep credit card usage below 30% of your limit when possible.",
    "Num_of_Delayed_Payment": "Set up auto-pay or reminders so bills are never late.",
    "Delay_from_due_date": "Pay at least the minimum before the due date to avoid late marks.",
    "Annual_Income": "Stable or growing income improves lenders' view of repayment ability.",
    "Age": "A longer, stable credit file often improves scores as you maintain good habits.",
    "Credit_History_Age": "Keep old accounts open when possible to lengthen your credit history.",
    "Monthly_Balance": "Avoid large swings in reported balances month to month.",
    "Num_Credit_Card": "Limit new card applications — each inquiry can temporarily lower your score.",
    "Interest_Rate": "High rates often reflect higher risk; paying down balances can reduce utilization.",
}


class ApiError(Exception):
    """Raised when the backend returns a non-success response."""


# --- Page configuration ---
st.set_page_config(
    page_title="Credit Score Explainer",
    page_icon="📊",
    layout="wide",
)


def call_api(endpoint: str, payload: dict) -> dict:
    """POST to backend, return JSON. Raise on non-200. Never crash app."""
    try:
        response = requests.post(
            f"{API_BASE_URL}{endpoint}",
            json=payload,
            timeout=60,
        )
        if response.status_code != 200:
            try:
                detail = response.json().get("detail", "The server could not process your request.")
            except ValueError:
                detail = "The server could not process your request."
            raise ApiError(str(detail))

        return response.json()
    except requests.RequestException as exc:
        raise ApiError(
            "Could not reach the API. Start the backend with: "
            "uvicorn backend.main:app --reload"
        ) from exc


def build_payload(
    age: int,
    annual_income: float,
    outstanding_debt: float,
    credit_utilization_ratio: float,
    num_of_delayed_payment: int,
    credit_history_age: float,
    monthly_balance: float,
    num_credit_card: int,
    interest_rate: float,
    delay_from_due_date: float,
    new_outstanding_debt: float | None = None,
    new_credit_utilization: float | None = None,
) -> dict[str, Any]:
    """Build a request body that matches the FastAPI CreditInput / SimulateInput schema."""
    payload: dict[str, Any] = {
        "age": int(age),
        "annual_income": float(annual_income),
        "outstanding_debt": float(outstanding_debt),
        "credit_utilization_ratio": float(credit_utilization_ratio),
        "num_of_delayed_payment": int(num_of_delayed_payment),
        "credit_history_age": float(credit_history_age),
        "monthly_balance": float(monthly_balance),
        "num_credit_card": int(num_credit_card),
        "interest_rate": float(interest_rate),
        "delay_from_due_date": float(delay_from_due_date),
    }

    if new_outstanding_debt is not None:
        payload["new_outstanding_debt"] = float(new_outstanding_debt)
    if new_credit_utilization is not None:
        payload["new_credit_utilization"] = float(new_credit_utilization)

    return payload


def fetch_prediction_bundle(payload: dict[str, Any]) -> None:
    """Call predict, explain, and simulate in parallel and store results in session state."""
    with ThreadPoolExecutor(max_workers=3) as executor:
        predict_future = executor.submit(call_api, "/predict", payload)
        explain_future = executor.submit(call_api, "/explain", payload)
        simulate_future = executor.submit(call_api, "/simulate", payload)

        st.session_state.predict_result = predict_future.result()
        st.session_state.explain_result = explain_future.result()
        st.session_state.simulate_result = simulate_future.result()


def render_score_card(predict_result: dict[str, Any]) -> None:
    """Show the predicted band, confidence bar, and class probabilities."""
    band = predict_result["score_band"]
    confidence = float(predict_result["confidence"])
    probabilities = predict_result["probabilities"]
    color = BAND_COLORS.get(band, "#808080")

    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, {color} 0%, {color}dd 100%);
            padding: 28px 32px;
            border-radius: 16px;
            color: white;
            margin-bottom: 1rem;
        ">
            <p style="margin: 0; font-size: 14px; opacity: 0.9;">Your predicted score band</p>
            <h1 style="margin: 8px 0 0 0; font-size: 48px;">{band}</h1>
            <p style="margin: 12px 0 0 0; font-size: 16px;">
                Model confidence: {confidence * 100:.1f}%
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(confidence, text=f"Confidence: {confidence * 100:.1f}%")

    st.subheader("Probability breakdown")
    prob_cols = st.columns(len(probabilities))
    for column, (label, value) in zip(prob_cols, probabilities.items()):
        with column:
            st.metric(label=label, value=f"{float(value) * 100:.1f}%")


def render_shap_chart(explain_result: dict[str, Any]) -> None:
    """Render a horizontal bar chart of the top SHAP impacts using Plotly graph_objects."""
    shap_values = explain_result.get("shap_values", [])
    top_features = sorted(shap_values, key=lambda item: abs(item["impact"]), reverse=True)[:8]
    top_features = list(reversed(top_features))

    feature_names = [item["feature"] for item in top_features]
    impacts = [item["impact"] for item in top_features]
    bar_colors = [
        "#00CC44" if impact >= 0 else "#FF4B4B"
        for impact in impacts
    ]

    figure = go.Figure(
        data=[
            go.Bar(
                x=impacts,
                y=feature_names,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{impact:+.3f}" for impact in impacts],
                textposition="outside",
            )
        ]
    )
    figure.update_layout(
        title="Top feature impacts (SHAP)",
        xaxis_title="Impact on predicted class",
        yaxis_title="Feature",
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(figure, use_container_width=True)


def render_plain_english(explain_result: dict[str, Any]) -> None:
    """Display the plain-English explanation as bullet points."""
    plain_text = explain_result.get("plain_english", "")
    st.subheader("Plain English summary")

    if plain_text:
        st.markdown(f"- {plain_text}")

    st.markdown(
        "- Green bars **help** your predicted score band.\n"
        "- Red bars **hurt** your predicted score band.\n"
        "- Larger absolute values mean a stronger effect."
    )


def render_band_card(title: str, band: str, message: str = "") -> None:
    """Render a compact before/after score band card."""
    color = BAND_COLORS.get(band, "#808080")
    message_html = f"<p style='margin: 8px 0 0 0;'>{message}</p>" if message else ""
    st.markdown(
        f"""
        <div style="
            border: 2px solid {color};
            border-radius: 12px;
            padding: 20px;
            text-align: center;
        ">
            <p style="margin: 0; color: #666;">{title}</p>
            <h2 style="margin: 8px 0 0 0; color: {color};">{band}</h2>
            {message_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_actionable_tip(feature_name: str) -> str:
    """Return a short actionable tip for a given model feature."""
    return FEATURE_TIPS.get(
        feature_name,
        f"Review your {feature_name.replace('_', ' ').lower()} and improve it if possible.",
    )


def render_tips(explain_result: dict[str, Any]) -> None:
    """Show actionable tips for the top three negative SHAP features."""
    shap_values = explain_result.get("shap_values", [])
    negative_features = [
        item for item in shap_values if item.get("direction") == "hurts"
    ]
    negative_features.sort(key=lambda item: abs(item["impact"]), reverse=True)
    top_negative = negative_features[:3]

    st.subheader("Personalized improvement tips")
    if not top_negative:
        st.info("No major negative drivers found — keep maintaining healthy credit habits.")
        return

    tip_columns = st.columns(len(top_negative))
    for column, item in zip(tip_columns, top_negative):
        feature_label = item["feature"].replace("_", " ")
        with column:
            st.info(
                f"**{feature_label}** (impact: {item['impact']:.3f})\n\n"
                f"{get_actionable_tip(item['feature'])}"
            )


# --- Session state initialization ---
if "predict_result" not in st.session_state:
    st.session_state.predict_result = None
if "explain_result" not in st.session_state:
    st.session_state.explain_result = None
if "simulate_result" not in st.session_state:
    st.session_state.simulate_result = None
if "input_payload" not in st.session_state:
    st.session_state.input_payload = None


# --- App header ---
st.title("Credit Score Explainer")
st.caption("Predict your score band, understand why, and explore what-if scenarios.")


# --- Sidebar: user inputs ---
with st.sidebar:
    st.header("Your financial profile")

    annual_income = st.number_input(
        "Annual Income (₹)",
        min_value=10000,
        max_value=2000000,
        value=60000,
        step=1000,
    )
    outstanding_debt = st.number_input(
        "Outstanding Debt (₹)",
        min_value=0,
        value=20000,
        step=500,
    )
    credit_utilization_ratio = st.slider(
        "Credit Utilisation (%)",
        min_value=0,
        max_value=100,
        value=30,
    )
    num_of_delayed_payment = st.number_input(
        "Delayed Payments (count)",
        min_value=0,
        max_value=50,
        value=1,
    )
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    credit_history_age = st.slider(
        "Credit History Age (years)",
        min_value=0,
        max_value=40,
        value=5,
    )
    monthly_balance = st.number_input("Monthly Balance (₹)", value=8000)
    num_credit_card = st.number_input(
        "Credit Cards (count)",
        min_value=0,
        max_value=20,
        value=2,
    )
    interest_rate = st.slider(
        "Interest Rate (%)",
        min_value=0,
        max_value=40,
        value=12,
    )
    delay_from_due_date = st.number_input(
        "Days past due date",
        min_value=0,
        value=5,
    )

    predict_clicked = st.button(
        "Predict My Score",
        type="primary",
        use_container_width=True,
    )


# --- Main action: call backend APIs ---
if predict_clicked:
    payload = build_payload(
        age=age,
        annual_income=annual_income,
        outstanding_debt=outstanding_debt,
        credit_utilization_ratio=credit_utilization_ratio,
        num_of_delayed_payment=num_of_delayed_payment,
        credit_history_age=credit_history_age,
        monthly_balance=monthly_balance,
        num_credit_card=num_credit_card,
        interest_rate=interest_rate,
        delay_from_due_date=delay_from_due_date,
    )
    st.session_state.input_payload = payload

    try:
        with st.spinner("Calculating your credit score..."):
            fetch_prediction_bundle(payload)
    except ApiError as error:
        st.error(str(error))
    except Exception:
        st.error("Something went wrong while fetching results. Please try again.")


# --- Results sections (only after a successful prediction) ---
if st.session_state.get("predict_result"):
    st.divider()
    st.header("Your score result")
    render_score_card(st.session_state.predict_result)

    st.divider()
    st.header("Why this score?")
    col1, col2 = st.columns(2)

    with col1:
        if st.session_state.get("explain_result"):
            render_shap_chart(st.session_state.explain_result)

    with col2:
        if st.session_state.get("explain_result"):
            render_plain_english(st.session_state.explain_result)

    st.divider()
    st.header("What-if simulator")

    current_debt = float(outstanding_debt)
    current_util = float(credit_utilization_ratio)

    new_debt = st.slider(
        "Reduce debt to...",
        min_value=0,
        max_value=int(current_debt) if current_debt > 0 else 0,
        value=int(current_debt),
    )
    new_util = st.slider(
        "Reduce utilisation to...",
        min_value=0,
        max_value=100,
        value=int(current_util),
    )

    run_simulation = st.button("Run Simulation", type="secondary")

    if run_simulation and st.session_state.get("input_payload"):
        simulate_payload = {
            **st.session_state.input_payload,
            "new_outstanding_debt": float(new_debt),
            "new_credit_utilization": float(new_util),
        }
        try:
            with st.spinner("Running what-if simulation..."):
                st.session_state.simulate_result = call_api("/simulate", simulate_payload)
        except ApiError as error:
            st.error(str(error))
        except Exception:
            st.error("Simulation failed. Please try again.")

    if st.session_state.get("simulate_result"):
        simulate_result = st.session_state.simulate_result
        sim_col1, sim_col2 = st.columns(2)

        with sim_col1:
            render_band_card(
                title="Before",
                band=simulate_result["original_band"],
            )

        with sim_col2:
            render_band_card(
                title="After",
                band=simulate_result["simulated_band"],
                message=simulate_result.get("message", ""),
            )

        if simulate_result.get("improved"):
            st.success(simulate_result.get("message", "Your simulated score band improved."))
        else:
            st.warning(simulate_result.get("message", "No improvement in score band."))

    if st.session_state.get("explain_result"):
        st.divider()
        render_tips(st.session_state.explain_result)

else:
    st.info("Enter your details in the sidebar and click **Predict My Score** to get started.")
