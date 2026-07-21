"""Feature engineering and preprocessing for the gym churn dataset."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

CONFIG = {
    "raw_columns": [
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
        "churn",
    ],
    "target": "churn",
    "binary_cols": [
        "gender",
        "near_location",
        "partner",
        "promo_friends",
        "phone",
        "group_visits",
        "contract_risk",
    ],
    "ordinal_cols": ["contract_period"],
    "categorical_cols": ["loyalty_tier"],
    "numeric_cols": [
        "age",
        "avg_additional_charges",
        "month_to_end_contract",
        "lifetime",
        "avg_class_frequency_total",
        "avg_class_frequency_current_month",
        "engagement_drop",
        "social_score",
        "spend_per_lifetime",
    ],
    "loyalty_tier_labels": ["new", "growing", "established", "veteran"],
    "loyalty_tier_bins": 4,
    # Raw Kaggle CSV headers are capitalized and name one column differently;
    # lowercasing then applying this map normalizes them to raw_columns above.
    "column_rename": {"avg_additional_charges_total": "avg_additional_charges"},
}


def engineer_features(
    df: pd.DataFrame, loyalty_tier_bins: list[float] | None = None
) -> pd.DataFrame:
    """Add derived features to the raw gym churn dataframe.

    loyalty_tier is quantile-based, so binning it requires a distribution to
    bin against. Pass loyalty_tier_bins (edges from compute_loyalty_tier_bins,
    fit on the training set) to score a single row; leave it None to fit
    fresh quantile edges on the batch passed in, e.g. during training.
    """
    df = df.copy()

    df["engagement_drop"] = (
        df["avg_class_frequency_total"] - df["avg_class_frequency_current_month"]
    )
    df["contract_risk"] = (df["month_to_end_contract"] < 1).astype(int)
    df["social_score"] = df["promo_friends"] + df["partner"] + df["group_visits"]
    df["spend_per_lifetime"] = df["avg_additional_charges"] / (df["lifetime"] + 1)

    if loyalty_tier_bins is None:
        df["loyalty_tier"] = pd.qcut(
            df["lifetime"],
            CONFIG["loyalty_tier_bins"],
            labels=CONFIG["loyalty_tier_labels"],
        )
    else:
        df["loyalty_tier"] = pd.cut(
            df["lifetime"],
            bins=loyalty_tier_bins,
            labels=CONFIG["loyalty_tier_labels"],
            include_lowest=True,
        )

    return df


def compute_loyalty_tier_bins(df: pd.DataFrame) -> list[float]:
    """Fit loyalty_tier quantile edges on a training batch for reuse at inference time."""
    _, bins = pd.qcut(
        df["lifetime"],
        CONFIG["loyalty_tier_bins"],
        retbins=True,
        duplicates="drop",
    )
    bins = list(bins)
    bins[0] = float("-inf")
    bins[-1] = float("inf")
    return bins


def build_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer for the engineered gym churn features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("binary", "passthrough", CONFIG["binary_cols"]),
            (
                "ordinal",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CONFIG["ordinal_cols"],
            ),
            (
                "categorical",
                OneHotEncoder(drop="first", handle_unknown="ignore"),
                CONFIG["categorical_cols"],
            ),
            ("numeric", numeric_pipeline, CONFIG["numeric_cols"]),
        ]
    )


def load_and_prepare(path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load the raw CSV, engineer features, and split into X, y."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower()
    df = df.rename(columns=CONFIG["column_rename"])
    df = engineer_features(df)

    y = df[CONFIG["target"]]
    X = df.drop(columns=[CONFIG["target"]])

    return X, y
