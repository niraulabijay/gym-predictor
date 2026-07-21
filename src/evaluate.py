"""SHAP explainability for the gym churn model."""

import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from features import engineer_features, load_and_prepare

CONFIG = {
    "model_path": "models/churn_pipeline.joblib",
    "training_data_path": "data/raw/gym_churn_us.csv",
    "loyalty_tier_bins_path": "models/loyalty_tier_bins.json",
    "explainer_path": "models/shap_explainer.joblib",
    "shap_output_dir": "models/shap/",
    "summary_bar_filename": "summary_bar.png",
    "beeswarm_filename": "beeswarm.png",
    "shap_values_filename": "shap_values.npy",
    "feature_names_filename": "feature_names.json",
    "risk_thresholds": {"low": 0.35, "high": 0.65},
    "churn_decision_threshold": 0.5,
    "top_n_drivers": 5,
}

_ARTIFACT_CACHE: dict = {}


def _load_pipeline():
    if "pipeline" not in _ARTIFACT_CACHE:
        _ARTIFACT_CACHE["pipeline"] = joblib.load(CONFIG["model_path"])
    return _ARTIFACT_CACHE["pipeline"]


def _load_loyalty_tier_bins():
    if "loyalty_tier_bins" not in _ARTIFACT_CACHE:
        with open(CONFIG["loyalty_tier_bins_path"]) as f:
            _ARTIFACT_CACHE["loyalty_tier_bins"] = json.load(f)
    return _ARTIFACT_CACHE["loyalty_tier_bins"]


def _to_dense(X):
    return X.toarray() if hasattr(X, "toarray") else X


def _extract_shap_values(explainer, X_transformed):
    shap_values = explainer.shap_values(X_transformed)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    return shap_values


def _risk_level(probability: float) -> str:
    thresholds = CONFIG["risk_thresholds"]
    if probability < thresholds["low"]:
        return "low"
    if probability > thresholds["high"]:
        return "high"
    return "medium"


def generate_global_shap(output_dir: str = CONFIG["shap_output_dir"]):
    """Compute and save global SHAP explanations for the trained model."""
    os.makedirs(output_dir, exist_ok=True)

    pipeline = _load_pipeline()
    preprocessor = pipeline.named_steps["preprocessor"]
    xgb_model = pipeline.named_steps["model"]

    X, _ = load_and_prepare(CONFIG["training_data_path"])
    X_transformed = _to_dense(preprocessor.transform(X))
    feature_names = list(preprocessor.get_feature_names_out())

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = _extract_shap_values(explainer, X_transformed)

    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, CONFIG["summary_bar_filename"]))
    plt.close()

    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=feature_names,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, CONFIG["beeswarm_filename"]))
    plt.close()

    np.save(os.path.join(output_dir, CONFIG["shap_values_filename"]), shap_values)
    with open(os.path.join(output_dir, CONFIG["feature_names_filename"]), "w") as f:
        json.dump(feature_names, f)

    joblib.dump(explainer, CONFIG["explainer_path"])


def explain_single(member_dict: dict) -> dict:
    """Explain a single member's churn prediction using SHAP."""
    pipeline = _load_pipeline()
    preprocessor = pipeline.named_steps["preprocessor"]
    xgb_model = pipeline.named_steps["model"]

    df = pd.DataFrame([member_dict])
    df = engineer_features(df, loyalty_tier_bins=_load_loyalty_tier_bins())
    X_transformed = _to_dense(preprocessor.transform(df))
    feature_names = list(preprocessor.get_feature_names_out())

    churn_probability = float(xgb_model.predict_proba(X_transformed)[0, 1])
    churn_prediction = churn_probability >= CONFIG["churn_decision_threshold"]
    risk_level = _risk_level(churn_probability)

    explainer = shap.TreeExplainer(xgb_model)
    shap_row = _extract_shap_values(explainer, X_transformed)[0]

    top_n = CONFIG["top_n_drivers"]
    top_idx = np.argsort(-np.abs(shap_row))[:top_n]
    top_5_drivers = [
        {
            "feature": feature_names[i],
            "shap_value": float(shap_row[i]),
            "direction": "increases_risk" if shap_row[i] > 0 else "decreases_risk",
        }
        for i in top_idx
    ]

    return {
        "churn_probability": churn_probability,
        "churn_prediction": bool(churn_prediction),
        "risk_level": risk_level,
        "top_5_drivers": top_5_drivers,
    }


if __name__ == "__main__":
    generate_global_shap()
