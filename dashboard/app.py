"""Streamlit dashboard for the GymGuard member churn predictor."""

import os

import matplotlib.pyplot as plt
import mlflow
import pandas as pd
import requests
import streamlit as st
from mlflow.tracking import MlflowClient

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

CONFIG = {
    "page_title": "🏋️ GymGuard — Member Retention Intelligence",
    "page_icon": "🏋️",
    "api_base_url": os.environ.get("API_URL", "http://localhost:8000"),
    "predict_timeout_s": 15,
    "batch_predict_timeout_s": 120,
    "run_id_path": "models/run_id.txt",
    "mlflow_tracking_uri": "mlflow/",
    "shap_beeswarm_path": "models/shap/beeswarm.png",
    "shap_summary_bar_path": "models/shap/summary_bar.png",
    "risk_colors": {"low": "#2ecc71", "medium": "#f1c40f", "high": "#e74c3c"},
    "required_columns": [
        "gender",
        "near_location",
        "partner",
        "promo_friends",
        "phone",
        "contract_period",
        "group_visits",
        "age",
        "avg_additional_charges",
        "month_to_end_contract",
        "lifetime",
        "avg_class_frequency_total",
        "avg_class_frequency_current_month",
    ],
    "metric_display_names": {
        "auc_roc": "AUC-ROC",
        "f1": "F1",
        "precision": "Precision",
        "recall": "Recall",
    },
    "recommendations": {
        "engagement_drop": "🏃 Schedule a personal trainer check-in — their class attendance has dropped off recently.",
        "contract_risk": "💳 Offer a renewal discount now — their contract is ending soon.",
        "social_score": "👥 Invite them to a free group class this week — low social engagement is driving risk.",
    },
    "default_recommendation": "📋 Monitor this member closely — {feature} is their biggest risk factor.",
}


def _strip_feature_prefix(feature: str) -> str:
    return feature.split("__")[-1]


def get_recommendation(top_driver: dict) -> str:
    feature = _strip_feature_prefix(top_driver["feature"])
    if top_driver["direction"] == "increases_risk" and feature in CONFIG["recommendations"]:
        return CONFIG["recommendations"][feature]
    return CONFIG["default_recommendation"].format(feature=feature.replace("_", " "))


def call_predict(payload: dict) -> dict | None:
    try:
        response = requests.post(
            f"{CONFIG['api_base_url']}/predict",
            json=payload,
            timeout=CONFIG["predict_timeout_s"],
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach the prediction API at {CONFIG['api_base_url']}: {e}")
        return None


def call_predict_batch(records: list[dict]) -> list[dict] | None:
    try:
        response = requests.post(
            f"{CONFIG['api_base_url']}/predict/batch",
            json=records,
            timeout=CONFIG["batch_predict_timeout_s"],
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach the prediction API at {CONFIG['api_base_url']}: {e}")
        return None


@st.cache_resource
def load_model_metrics() -> dict:
    try:
        with open(CONFIG["run_id_path"]) as f:
            run_id = f.read().strip()
    except FileNotFoundError:
        return {}

    try:
        mlflow.set_tracking_uri(CONFIG["mlflow_tracking_uri"])
        run = MlflowClient().get_run(run_id)
        return run.data.metrics
    except Exception:
        return {}


def render_risk_card(risk_level: str, churn_probability: float) -> None:
    color = CONFIG["risk_colors"][risk_level]
    st.markdown(
        f"""
        <div style="background-color:{color}; padding:1.5rem; border-radius:0.5rem;
                    text-align:center; color:white;">
            <div style="font-size:1.1rem; opacity:0.9;">Churn Risk</div>
            <div style="font-size:2.5rem; font-weight:700;">{risk_level.upper()}</div>
            <div style="font-size:1.2rem;">{churn_probability:.1%} probability</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_shap_drivers_chart(top_drivers: list[dict]) -> None:
    drivers = list(reversed(top_drivers))
    labels = [_strip_feature_prefix(d["feature"]) for d in drivers]
    values = [d["shap_value"] for d in drivers]
    colors = [
        CONFIG["risk_colors"]["high"] if d["direction"] == "increases_risk"
        else CONFIG["risk_colors"]["low"]
        for d in drivers
    ]

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(labels, values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on churn risk)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_predict_form() -> dict:
    st.sidebar.markdown("## 🏋️ GymGuard")
    st.sidebar.caption("Member Retention Intelligence")
    st.sidebar.header("Predict a Member")

    with st.sidebar.form("member_form"):
        gender_label = st.selectbox("Gender", ["Female", "Male"])
        near_location_label = st.selectbox("Lives near location?", ["No", "Yes"])
        partner_label = st.selectbox("Partner member?", ["No", "Yes"], index=1)
        promo_friends_label = st.selectbox("Joined via friend promo?", ["No", "Yes"])
        phone_label = st.selectbox("Phone on file?", ["No", "Yes"], index=1)
        group_visits_label = st.selectbox("Attends group visits?", ["No", "Yes"])

        age = st.slider("Age", 18, 80, 29)
        contract_period = st.select_slider(
            "Contract period (months)", options=[1, 6, 12], value=6
        )
        avg_class_frequency_total = st.slider(
            "Avg. class frequency (all-time)", 0.0, 6.0, 1.5, 0.1
        )
        avg_class_frequency_current_month = st.slider(
            "Avg. class frequency (this month)", 0.0, 6.0, 1.5, 0.1
        )

        avg_additional_charges = st.number_input(
            "Avg. additional charges ($)", min_value=0.0, value=150.0, step=10.0
        )
        month_to_end_contract = st.number_input(
            "Months to end of contract", min_value=0.0, value=5.0, step=0.5
        )
        lifetime = st.number_input(
            "Lifetime (months as member)", min_value=0.0, value=3.0, step=1.0
        )

        submitted = st.form_submit_button("Analyze Member Risk")

    if not submitted:
        return None

    return {
        "gender": 1 if gender_label == "Male" else 0,
        "near_location": 1 if near_location_label == "Yes" else 0,
        "partner": 1 if partner_label == "Yes" else 0,
        "promo_friends": 1 if promo_friends_label == "Yes" else 0,
        "phone": 1 if phone_label == "Yes" else 0,
        "contract_period": contract_period,
        "group_visits": 1 if group_visits_label == "Yes" else 0,
        "age": float(age),
        "avg_additional_charges": avg_additional_charges,
        "month_to_end_contract": month_to_end_contract,
        "lifetime": lifetime,
        "avg_class_frequency_total": avg_class_frequency_total,
        "avg_class_frequency_current_month": avg_class_frequency_current_month,
    }


def render_member_prediction_tab() -> None:
    result = st.session_state.get("prediction_result")
    if result is None:
        st.info("Fill out the member details in the sidebar and click **Analyze Member Risk**.")
        return

    col1, col2 = st.columns([1, 2])
    with col1:
        render_risk_card(result["risk_level"], result["churn_probability"])
        st.progress(min(max(result["churn_probability"], 0.0), 1.0))
        st.caption(f"Model version: `{result['model_version']}` · inference: {result['inference_ms']:.1f}ms")

    with col2:
        st.subheader("Top 5 SHAP Drivers")
        render_shap_drivers_chart(result["top_drivers"])

    st.subheader("Retention Recommendation")
    if result["top_drivers"]:
        st.success(get_recommendation(result["top_drivers"][0]))
    else:
        st.info("No driver data available for a recommendation.")


def render_global_model_tab() -> None:
    col1, col2 = st.columns(2)
    with col1:
        if os.path.exists(CONFIG["shap_beeswarm_path"]):
            st.image(CONFIG["shap_beeswarm_path"], caption="SHAP Beeswarm", width="stretch")
        else:
            st.warning("Beeswarm plot not found. Run `python src/evaluate.py` to generate it.")
    with col2:
        if os.path.exists(CONFIG["shap_summary_bar_path"]):
            st.image(CONFIG["shap_summary_bar_path"], caption="Global Feature Importance", width="stretch")
        else:
            st.warning("Summary bar plot not found. Run `python src/evaluate.py` to generate it.")

    st.subheader("Model Metrics")
    metrics = load_model_metrics()
    rows = []
    for key, display_name in CONFIG["metric_display_names"].items():
        mean_v = metrics.get(f"{key}_mean")
        std_v = metrics.get(f"{key}_std")
        if mean_v is not None:
            rows.append({"Metric": display_name, "Mean": round(mean_v, 4), "Std": round(std_v, 4) if std_v is not None else None})

    if rows:
        st.table(pd.DataFrame(rows))
    else:
        st.warning("No MLflow metrics found. Train the model first with `python src/train.py <data_path>`.")


def render_batch_analysis_tab() -> None:
    uploaded = st.file_uploader("Upload a CSV of members", type=["csv"])
    if uploaded is None:
        return

    df = pd.read_csv(uploaded)
    missing = set(CONFIG["required_columns"]) - set(df.columns)
    if missing:
        st.error(f"CSV is missing required columns: {sorted(missing)}")
        return

    records = df[CONFIG["required_columns"]].to_dict(orient="records")
    with st.spinner(f"Scoring {len(records)} members..."):
        predictions = call_predict_batch(records)

    if predictions is None:
        return

    rows = []
    for pred in predictions:
        top = pred["top_drivers"][0] if pred["top_drivers"] else {}
        rows.append(
            {
                "member_id": pred["member_id"],
                "churn_probability": round(pred["churn_probability"], 4),
                "churn_prediction": pred["churn_prediction"],
                "risk_level": pred["risk_level"],
                "top_driver": _strip_feature_prefix(top.get("feature", "")),
                "top_driver_direction": top.get("direction", ""),
                "inference_ms": round(pred["inference_ms"], 2),
            }
        )
    results_df = pd.DataFrame(rows)

    def _color_risk(val):
        color = CONFIG["risk_colors"].get(val, "")
        return f"background-color: {color}; color: white;" if color else ""

    styled = results_df.style.map(_color_risk, subset=["risk_level"])
    st.dataframe(styled, width="stretch")

    st.download_button(
        "Download Predictions CSV",
        data=results_df.to_csv(index=False).encode("utf-8"),
        file_name="churn_predictions.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title=CONFIG["page_title"], page_icon=CONFIG["page_icon"], layout="wide"
    )
    st.title(CONFIG["page_title"])

    payload = render_predict_form()
    if payload is not None:
        with st.spinner("Analyzing member risk..."):
            result = call_predict(payload)
        if result is not None:
            st.session_state["prediction_result"] = result

    tab1, tab2, tab3 = st.tabs(
        ["🎯 Member Prediction", "📈 Global Model", "📋 Batch Analysis"]
    )
    with tab1:
        render_member_prediction_tab()
    with tab2:
        render_global_model_tab()
    with tab3:
        render_batch_analysis_tab()


if __name__ == "__main__":
    main()
