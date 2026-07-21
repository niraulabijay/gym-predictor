"""Training pipeline for the gym churn XGBoost model."""

import json
import os
import sys

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from features import build_preprocessor, compute_loyalty_tier_bins, load_and_prepare

CONFIG = {
    "tracking_uri": "mlflow/",
    "n_splits": 5,
    "random_state": 42,
    "model_path": "models/churn_pipeline.joblib",
    "run_id_path": "models/run_id.txt",
    "confusion_matrix_path": "models/confusion_matrix.png",
    "feature_importance_path": "models/feature_importance.png",
    "loyalty_tier_bins_path": "models/loyalty_tier_bins.json",
    "xgb_params": {
        "n_estimators": 300,
        "max_depth": 5,
        "learning_rate": 0.05,
        "eval_metric": "auc",
        "use_label_encoder": False,
    },
}


def _build_pipeline(scale_pos_weight: float) -> Pipeline:
    model = XGBClassifier(
        **CONFIG["xgb_params"],
        scale_pos_weight=scale_pos_weight,
        random_state=CONFIG["random_state"],
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", model),
        ]
    )


def _plot_confusion_matrix(y_true, y_pred, path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_feature_importance(pipeline: Pipeline, path: str) -> None:
    model = pipeline.named_steps["model"]
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = model.feature_importances_

    order = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, len(feature_names) * 0.3)))
    ax.barh(
        np.array(feature_names)[order][::-1],
        importances[order][::-1],
    )
    ax.set_xlabel("Importance")
    ax.set_title("Feature Importance")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def train(data_path: str, experiment_name: str = "gym_churn") -> str:
    mlflow.set_tracking_uri(CONFIG["tracking_uri"])
    mlflow.set_experiment(experiment_name)

    X, y = load_and_prepare(data_path)
    scale_pos_weight = (y == 0).sum() / (y == 1).sum()

    skf = StratifiedKFold(
        n_splits=CONFIG["n_splits"], shuffle=True, random_state=CONFIG["random_state"]
    )

    fold_metrics = {"auc_roc": [], "f1": [], "precision": [], "recall": []}

    with mlflow.start_run() as run:
        mlflow.log_params(CONFIG["xgb_params"])
        mlflow.log_param("scale_pos_weight", scale_pos_weight)
        mlflow.log_param("n_splits", CONFIG["n_splits"])

        last_fold_pipeline = None
        last_fold_y_val = None
        last_fold_y_pred = None

        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            pipeline = _build_pipeline(scale_pos_weight)
            pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_val)
            y_proba = pipeline.predict_proba(X_val)[:, 1]

            auc = roc_auc_score(y_val, y_proba)
            f1 = f1_score(y_val, y_pred)
            precision = precision_score(y_val, y_pred)
            recall = recall_score(y_val, y_pred)

            fold_metrics["auc_roc"].append(auc)
            fold_metrics["f1"].append(f1)
            fold_metrics["precision"].append(precision)
            fold_metrics["recall"].append(recall)

            mlflow.log_metric("auc_roc", auc, step=fold_idx)
            mlflow.log_metric("f1", f1, step=fold_idx)
            mlflow.log_metric("precision", precision, step=fold_idx)
            mlflow.log_metric("recall", recall, step=fold_idx)

            last_fold_pipeline = pipeline
            last_fold_y_val = y_val
            last_fold_y_pred = y_pred

        for metric_name, values in fold_metrics.items():
            mlflow.log_metric(f"{metric_name}_mean", float(np.mean(values)))
            mlflow.log_metric(f"{metric_name}_std", float(np.std(values)))

        _plot_confusion_matrix(
            last_fold_y_val, last_fold_y_pred, CONFIG["confusion_matrix_path"]
        )
        mlflow.log_artifact(CONFIG["confusion_matrix_path"])

        _plot_feature_importance(
            last_fold_pipeline, CONFIG["feature_importance_path"]
        )
        mlflow.log_artifact(CONFIG["feature_importance_path"])

        final_pipeline = _build_pipeline(scale_pos_weight)
        final_pipeline.fit(X, y)
        joblib.dump(final_pipeline, CONFIG["model_path"])

        with open(CONFIG["loyalty_tier_bins_path"], "w") as f:
            json.dump(compute_loyalty_tier_bins(X), f)

        with open(CONFIG["run_id_path"], "w") as f:
            f.write(run.info.run_id)

        mean_auc = float(np.mean(fold_metrics["auc_roc"]))
        mean_f1 = float(np.mean(fold_metrics["f1"]))
        print(f"Mean AUC-ROC: {mean_auc:.4f}")
        print(f"Mean F1: {mean_f1:.4f}")

        return run.info.run_id


if __name__ == "__main__":
    train(sys.argv[1])
