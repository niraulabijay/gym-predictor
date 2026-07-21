# Gym Churn Pipeline — Documentation

Covers the three pipeline modules under `src/` — `features.py`, `train.py`,
`evaluate.py` — how they fit together, and what was tested to validate them
against the real dataset (`data/raw/gym_churn_us.csv`, Kaggle:
`adrianvinueza/gym-customers-features-and-churn`).

## 1. Architecture overview

```mermaid
flowchart TD
    A["data/raw/gym_churn_us.csv"] --> B["features.load_and_prepare()"]
    B --> B1["normalize column names\n(lowercase + rename map)"]
    B1 --> B2["engineer_features()\n+ derived columns"]
    B2 --> C["X, y"]
    C --> D["train.train()"]
    D --> D1["StratifiedKFold(5)"]
    D1 --> D2["Pipeline:\npreprocessor -> XGBClassifier"]
    D2 --> D3["MLflow: params, per-fold metrics,\nmean/std, confusion matrix,\nfeature importance"]
    D2 --> E["models/churn_pipeline.joblib"]
    D --> F["models/loyalty_tier_bins.json"]
    D --> G["models/run_id.txt"]

    E --> H["evaluate.generate_global_shap()"]
    F --> H
    H --> H1["shap.TreeExplainer"]
    H1 --> I["models/shap/*.png, shap_values.npy,\nfeature_names.json"]
    H1 --> J["models/shap_explainer.joblib"]

    E --> K["evaluate.explain_single(member_dict)"]
    F --> K
    K --> K1["engineer_features(df, loyalty_tier_bins)"]
    K1 --> K2["preprocessor.transform"]
    K2 --> K3["xgb_model.predict_proba + SHAP"]
    K3 --> L["churn_probability, risk_level,\ntop_5_drivers"]
```

## 2. `src/features.py` — feature engineering & preprocessing

### Column normalization

The raw Kaggle CSV headers don't match the lowercase snake_case columns the
rest of the pipeline assumes:

| Raw CSV header                    | Normalized to             |
|------------------------------------|----------------------------|
| `Near_Location`, `Partner`, `Phone`, `Age`, ... | lowercased as-is |
| `Avg_additional_charges_total`     | `avg_additional_charges`  |

`load_and_prepare()` lowercases all columns, then applies
`CONFIG["column_rename"]` for the one true name mismatch, before calling
`engineer_features()`. This was discovered and fixed after the real CSV was
added — the pipeline previously assumed already-normalized column names.

### Derived features

```mermaid
flowchart LR
    raw["avg_class_frequency_total\navg_class_frequency_current_month"] --> ed["engagement_drop\n(total - current_month)"]
    mtec["month_to_end_contract"] --> cr["contract_risk\n(< 1 month -> 1)"]
    social["promo_friends + partner\n+ group_visits"] --> ss["social_score"]
    charges["avg_additional_charges"] --> spl["spend_per_lifetime\n(charges / (lifetime + 1))"]
    lifetime["lifetime"] --> lt["loyalty_tier\n(quartile bins: new/growing/\nestablished/veteran)"]
```

`loyalty_tier` is quantile-based (`pd.qcut`), which only works when fit on a
full batch — it cannot be recomputed on a single row (there's nothing to take
quartiles of). This blocked `explain_single()` entirely on first test (a
`ValueError` on bin edges). Fixed by:

- `engineer_features(df, loyalty_tier_bins=None)` — fits fresh `qcut` edges
  when `loyalty_tier_bins` is `None` (training/batch path, unchanged
  behavior), or applies fixed edges via `pd.cut` when given (single-row
  inference path).
- `compute_loyalty_tier_bins(df)` — fits quartile edges once on the full
  training set, with outer edges widened to `-inf`/`inf` so any future
  lifetime value still lands in the first/last tier.
- `train.py` persists those edges to `models/loyalty_tier_bins.json` after
  training; `evaluate.py` loads them for `explain_single`.

### Preprocessor (`build_preprocessor()`)

| Column group    | Columns                                                                 | Transform |
|------------------|--------------------------------------------------------------------------|-----------|
| Binary           | gender, near_location, partner, promo_friends, phone, group_visits, contract_risk | passthrough |
| Ordinal          | contract_period                                                          | `OrdinalEncoder` |
| Categorical      | loyalty_tier                                                              | `OneHotEncoder(drop="first")` |
| Numeric          | age, avg_additional_charges, month_to_end_contract, lifetime, avg_class_frequency_total, avg_class_frequency_current_month, engagement_drop, social_score, spend_per_lifetime | `SimpleImputer(median)` -> `StandardScaler` |

## 3. `src/train.py` — model training

- 5-fold `StratifiedKFold`, each fold builds a fresh
  `Pipeline(preprocessor -> XGBClassifier)`.
- `XGBClassifier`: `n_estimators=300`, `max_depth=5`, `learning_rate=0.05`,
  `scale_pos_weight = (y==0).sum() / (y==1).sum()` to handle class imbalance
  (~26.5% churn rate in the real data).
- MLflow (local file-store at `mlflow/`) logs hyperparameters, per-fold
  AUC-ROC/F1/precision/recall, mean/std of each, a confusion matrix PNG, and
  a feature-importance bar chart PNG.
- Final pipeline refit on all data, saved to `models/churn_pipeline.joblib`.
- MLflow run ID saved to `models/run_id.txt`.

Note: MLflow 3.x rejects the plain filesystem backend by default (requires a
DB backend unless explicitly opted out). `train.py` sets
`MLFLOW_ALLOW_FILE_STORE=true` so the requested local `mlflow/` tracking
directory keeps working regardless of installed MLflow version.

## 4. `src/evaluate.py` — SHAP explainability

- `generate_global_shap(output_dir="models/shap/")` — loads the trained
  pipeline, extracts the `XGBClassifier`, builds a `shap.TreeExplainer`,
  computes SHAP values over the full (transformed) training set, and saves:
  `summary_bar.png`, `beeswarm.png`, `shap_values.npy`, `feature_names.json`,
  plus the fitted explainer to `models/shap_explainer.joblib`.
- `explain_single(member_dict)` — takes one raw (pre-feature-engineering)
  member record, runs it through `engineer_features` (using the persisted
  `loyalty_tier_bins`) and the preprocessor, then returns:
  - `churn_probability` (float)
  - `churn_prediction` (bool, threshold 0.5)
  - `risk_level` — `low` (< 0.35), `medium` (0.35–0.65), `high` (> 0.65)
  - `top_5_drivers` — top 5 features by `|SHAP value|`, each tagged
    `increases_risk` / `decreases_risk`

## 5. Testing performed

### Synthetic data (before real CSV was available)

- Built a 200–500 row synthetic dataset matching the 13-column raw schema to
  smoke-test `engineer_features`, `build_preprocessor`, `load_and_prepare`,
  the full `train()` run (MLflow artifacts, `models/churn_pipeline.joblib`,
  `run_id.txt`), and `generate_global_shap` / `explain_single`.
- This surfaced two real bugs before they could reach production use:
  1. `use_label_encoder` requires the `libomp` runtime on macOS for XGBoost
     to load at all (`brew install libomp`) — an environment dependency, not
     a code issue.
  2. `explain_single` crashed on any single-row input because of the
     `pd.qcut` batch-only limitation described above (fixed as noted).

### Real dataset (`data/raw/gym_churn_us.csv`, 4,000 rows)

- Verified no nulls, clean 0/1 binary columns, `Contract_period` in
  `{1, 6, 12}`, `Lifetime` in `[0, 31]`.
- `load_and_prepare()` on the real CSV: `X.shape == (4000, 18)`,
  `loyalty_tier` split — new: 1330, growing: 1100, established: 656,
  veteran: 914. Churn rate: 26.5%.
- Full `train()` run:
  - **Mean AUC-ROC: 0.989**
  - **Mean F1: 0.913**
  - Last-fold confusion matrix: 571 TN / 16 FP / 21 FN / 192 TP
- `generate_global_shap()`: all four artifacts + explainer generated;
  visually confirmed the summary bar and beeswarm plots render correctly.
  Top global driver: `engagement_drop`, followed by `lifetime` and `age` —
  consistent with churn intuition (members whose attendance drops off are
  most at risk).
- `explain_single()` sanity-checked against two real members with known
  outcomes:
  - A member who churned: predicted probability **0.96** (`high` risk,
    correctly predicted `True`).
  - A member who stayed: predicted probability **0.04** (`low` risk,
    correctly predicted `False`).

## 6. Generated artifacts

| Path                                | Produced by                     |
|--------------------------------------|----------------------------------|
| `models/churn_pipeline.joblib`      | `train.train()`                 |
| `models/run_id.txt`                 | `train.train()`                 |
| `models/loyalty_tier_bins.json`     | `train.train()`                 |
| `models/confusion_matrix.png`       | `train.train()`                 |
| `models/feature_importance.png`     | `train.train()`                 |
| `mlflow/`                           | `train.train()` (local tracking) |
| `models/shap/summary_bar.png`       | `evaluate.generate_global_shap()` |
| `models/shap/beeswarm.png`          | `evaluate.generate_global_shap()` |
| `models/shap/shap_values.npy`       | `evaluate.generate_global_shap()` |
| `models/shap/feature_names.json`    | `evaluate.generate_global_shap()` |
| `models/shap_explainer.joblib`      | `evaluate.generate_global_shap()` |

## 7. `api/` — prediction service

```mermaid
flowchart TD
    S["FastAPI startup (lifespan)"] --> S1["joblib.load churn_pipeline.joblib\n-> app.state.pipeline"]
    S --> S2["joblib.load shap_explainer.joblib\n-> app.state.explainer"]
    S --> S3["read models/run_id.txt\n-> app.state.model_version"]

    Req["Incoming request"] --> MW["logging middleware\n(method, path, status_code, duration_ms)"]
    MW --> CORS["CORS check\n(allow http://localhost:8501)"]
    CORS --> Route

    subgraph Route["Routes"]
        H["GET /health"] --> HR["HealthResponse"]
        MI["GET /model-info"] --> MI1["preprocessor.get_feature_names_out()"]
        MI --> MI2["MlflowClient.get_run(model_version)\n-> *_mean / *_std metrics"]
        P["POST /predict"] --> P1["MemberFeatures\n(pydantic validation)"]
        P1 --> P2["evaluate.explain_single()"]
        P2 --> P3["PredictionResponse\n+ inference_ms via perf_counter"]
        PB["POST /predict/batch"] --> P2
    end
```

- **`api/schemas.py`** — Pydantic v2 models: `MemberFeatures` (raw input,
  range-validated, auto-generated `member_id`), `ShapDriver`,
  `PredictionResponse`, `HealthResponse`.
- **`api/main.py`**:
  - `lifespan` startup handler loads `churn_pipeline.joblib` and
    `shap_explainer.joblib` into `app.state`, plus the MLflow run ID from
    `models/run_id.txt`.
  - `GET /health` — reports load status and model version.
  - `GET /model-info` — transformed feature names (from the preprocessor)
    and the `*_mean`/`*_std` metrics pulled from the MLflow run via
    `MlflowClient`.
  - `POST /predict` / `POST /predict/batch` — both funnel through a shared
    `_predict_one()` helper that calls `evaluate.explain_single()` and times
    inference with `time.perf_counter()`.
  - HTTP middleware logs every request (method, path, status code,
    duration).
  - CORS restricted to `http://localhost:8501` for the Streamlit dashboard.
  - `src/` is added to `sys.path` at import time (via `Path(__file__)`) so
    `import evaluate` resolves regardless of the working directory the
    server is launched from (`uvicorn api.main:app` from repo root vs. from
    inside `api/`).

### Testing performed

Retrained a real model (`data/raw/gym_churn_us.csv`) and ran
`generate_global_shap()` to produce `shap_explainer.joblib`, then exercised
the app with FastAPI's `TestClient` (which drives the `lifespan` startup):

- `GET /health` → `200`, `model_loaded: true`, real MLflow run ID returned.
- `GET /model-info` → `200`, 20 transformed feature names, `*_mean`/`*_std`
  metrics matching the training run (AUC-ROC mean 0.988, F1 mean 0.913).
- `POST /predict` with a short-tenure, low-attendance member → `200`,
  `churn_probability: 0.9998`, `risk_level: high`, top driver
  `engagement_drop` (`increases_risk`) — consistent with the global SHAP
  ranking in §4.
- `POST /predict/batch` with 2 members → `200`, 2 responses returned.
- Invalid payload (`gender: 5`, outside `ge=0, le=1`) → `422` with a clear
  Pydantic validation message, confirming request validation short-circuits
  before reaching the model.
- Request-logging middleware confirmed firing on every call with the
  `method path status_code duration_ms` format specified.

All model artifacts from this test run were cleared afterward — see
`models/` reset in the session history.

## 8. `dashboard/app.py` — Streamlit UI

```mermaid
flowchart TD
    Sidebar["Sidebar form\n(sliders/selectboxes/number_inputs)"] -- "Analyze Member Risk" --> Payload["MemberFeatures-shaped dict"]
    Payload --> API1["POST /predict"]
    API1 --> Session["st.session_state.prediction_result"]

    Session --> Tab1["Tab 1: 🎯 Member Prediction"]
    Tab1 --> Card["Colored risk card\n(green/yellow/red)"]
    Tab1 --> Prog["st.progress(churn_probability)"]
    Tab1 --> Chart["matplotlib barh\ntop 5 SHAP drivers\n(red=increases, green=decreases)"]
    Tab1 --> Rec["get_recommendation(top_driver)"]

    Tab2["Tab 2: 📈 Global Model"] --> Img1["models/shap/beeswarm.png"]
    Tab2 --> Img2["models/shap/summary_bar.png"]
    Tab2 --> Metrics["load_model_metrics()\n@st.cache_resource\nMlflowClient.get_run()"]

    CSV["Tab 3: 📋 Batch Analysis\nCSV upload"] --> API2["POST /predict/batch"]
    API2 --> Styled["Styler.map risk_level\ncolor-coded dataframe"]
    Styled --> DL["st.download_button\nchurn_predictions.csv"]
```

- **Sidebar form** — one `st.form` with sliders (age, contract_period, both
  class-frequency fields), selectboxes (all binary fields, mapped
  Yes/No ↔ 1/0), and number inputs (avg_additional_charges,
  month_to_end_contract, lifetime), submitted via **Analyze Member Risk**.
  Submitting posts directly to the API and stores the response in
  `st.session_state["prediction_result"]` so it survives tab switches.
- **Tab 1** — HTML/CSS risk card colored by `risk_level`, a probability
  progress bar, a matplotlib horizontal bar chart of the top 5 SHAP drivers
  (colored red/green by direction), and a plain-English recommendation from
  `get_recommendation()`, which strips the `ColumnTransformer` prefix
  (`numeric__`, `binary__`, etc.) off the top driver's feature name and maps
  it to one of three spec'd messages (`engagement_drop`, `contract_risk`,
  `social_score`) when that driver is pushing risk up, or a generic fallback
  otherwise.
- **Tab 2** — the two SHAP plots via `st.image`, with a `st.warning` fallback
  if `evaluate.generate_global_shap()` hasn't been run yet; a metrics table
  (AUC-ROC/F1/Precision/Recall, mean ± std) loaded from the MLflow run via a
  `@st.cache_resource`-decorated function.
- **Tab 3** — CSV upload, column validation against `MemberFeatures`'
  required fields, batch scoring via `/predict/batch`, a risk-level
  color-coded `Styler` dataframe, and a CSV download button.
- All HTTP calls (`call_predict`, `call_predict_batch`) catch
  `requests.exceptions.RequestException` and surface `st.error()` instead of
  crashing the app.

### Bugs found and fixed while testing

- **`api/main.py` import crash under real deployment**: `from schemas import
  ...` only resolved when running `python api/main.py` directly (which adds
  the script's own directory to `sys.path[0]`). The standard `uvicorn
  api.main:app` invocation from the repo root does **not** add `api/` to
  `sys.path`, so the app crashed on startup with `ModuleNotFoundError: No
  module named 'schemas'` — caught by actually booting the server via
  `uvicorn`, not just importing the module in-process. Fixed by inserting
  both `api/` and `src/` onto `sys.path` at the top of `main.py`.
- **Deprecated Streamlit/pandas APIs already past their removal date**:
  `use_container_width` (`st.image`) and `Styler.applymap` both emitted
  deprecation warnings against the installed library versions. Migrated to
  `width="stretch"` and `Styler.map` respectively, and bumped the `pandas`
  floor in `requirements.txt` to `>=2.1` (the version `Styler.map` requires).
- **`requests` was used but never declared**: added `requests>=2.31` to
  `requirements.txt`, since the dashboard talks to the API over HTTP
  directly rather than importing `src`/`api` code.

### Testing performed

Retrained a real model and started the API with `uvicorn` on a private test
port (not 8000 — that port had an unrelated pre-existing service on the test
machine), then drove the dashboard headlessly with Streamlit's
`AppTest.from_file()` against a copy of the script pointed at that test port:

- Initial load: all sidebar widgets present (6 selectboxes, 4 sliders, 3
  number inputs), 3 tabs render, no exceptions.
- Filled the sidebar form with a short-tenure/low-attendance member profile,
  clicked **Analyze Member Risk**: `st.session_state.prediction_result`
  populated correctly (`risk_level: high`, `churn_probability: 0.978`), risk
  card rendered with the correct red background, recommendation caption and
  model-version/inference-time caption both rendered.
- Unit-tested `get_recommendation()` directly against all three spec'd
  trigger cases (`engagement_drop`, `contract_risk`, `social_score`, each
  with `direction="increases_risk"`) plus a non-triggering
  `decreases_risk` case and an unmapped feature — all five produced the
  expected message.
- Tab 2: both SHAP images loaded without warnings, metrics table showed the
  real training run's AUC-ROC/F1/Precision/Recall mean ± std.
- Tab 3: uploaded a 5-row CSV sample of real members, batch endpoint
  returned 5 scored rows, result dataframe correctly shaped (5×7), download
  button present, no `FutureWarning`.
- Disconnected the API (pointed the dashboard at a closed port) and clicked
  **Analyze Member Risk**: no exception, a clear `st.error()` message shown,
  and no stale result written to session state.

All test artifacts (model files, MLflow tracking dir, temporary API server,
temp script copies) were removed afterward.
