# 🏋️ GymGuard — Gym Member Retention Engine

![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Made with FastAPI](https://img.shields.io/badge/made%20with-FastAPI-009688.svg)

## What it does

GymGuard predicts which gym members are likely to cancel their membership next
month, using an XGBoost model trained on demographic, behavioral, and
contract data. Every prediction is explained with SHAP — not just a
probability, but *why* the model thinks a member is at risk — and a Streamlit
dashboard turns that explanation into a plain-English retention
recommendation staff can act on immediately.

## Architecture

```mermaid
flowchart LR
    CSV["data/raw/gym_churn_us.csv"] --> FE["src/features.py\nfeature engineering + preprocessing"]
    FE --> TR["src/train.py\n5-fold CV, MLflow tracking"]
    TR --> MODEL["XGBoost pipeline + SHAP explainer\nsrc/evaluate.py"]
    MODEL --> API["FastAPI\napi/main.py"]
    API --> UI["Streamlit dashboard\ndashboard/app.py"]
```

A deeper walkthrough of each stage — with per-module diagrams and the actual
test results from building this project — lives in
[docs/PIPELINE.md](docs/PIPELINE.md).

## Dataset

- Source: Kaggle — [Gym Customers Features and Churn](https://www.kaggle.com/datasets/adrianvinueza/gym-customers-features-and-churn) (adrianvinueza)
- 4,000 members, 13 features covering demographics, behavior, and contract data
- Churn rate: ~26.5% (class imbalance handled via `scale_pos_weight`)

## Key Findings

*Verified against the trained model's SHAP values and the raw dataset — see
[docs/PIPELINE.md](docs/PIPELINE.md) for the full analysis.*

- **A drop in class attendance is the single strongest churn signal.** It's
  the top-ranked SHAP feature by a wide margin (2.7x the next closest
  feature), and members in the top quartile of attendance drop churn at
  **77.8%**, versus 5–15% for everyone else.
- **Short contracts are a cliff, not a slope.** Churn is **42.3%** for
  1-month plans, **12.5%** for 6-month plans, and just **2.4%** for 12-month
  plans — contract length is one of the most actionable levers available.
- **New members are the highest-risk segment.** Churn is **61.4%** in the
  newest-tenure quartile versus **0.7%** for long-tenured "veteran" members —
  the first few months are where retention efforts matter most.
- **Social ties correlate with retention, but aren't a top independent
  driver.** Members with a gym partner or who joined via a friend referral
  churn ~40–50% less in raw terms — but SHAP ranks these features low, since
  most of that effect is already captured by attendance and tenure.

## Model Performance

*(5-fold cross-validated, mean across folds)*

| Metric | Score |
|--------|-------|
| AUC-ROC | 0.99 |
| F1 | 0.91 |
| Precision | 0.91 |
| Recall | 0.92 |

## Setup

```bash
# Download the dataset from Kaggle and place it at data/raw/gym_churn_us.csv
pip install -r requirements.txt
python src/train.py data/raw/gym_churn_us.csv
python src/evaluate.py
uvicorn api.main:app --reload   # or docker compose up --build
streamlit run dashboard/app.py
```

`docker compose up --build` runs the API on `localhost:8088` and the
dashboard on `localhost:8501`. Running `uvicorn` directly serves the API on
`localhost:8000` (the dashboard's default).

## Screenshots

Sample screenshots of the running dashboard are in the [sample](sample/) folder.

## Example API call

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "gender": 1,
        "near_location": 1,
        "partner": 0,
        "promo_friends": 1,
        "phone": 1,
        "contract_period": 1,
        "group_visits": 0,
        "age": 27,
        "avg_additional_charges": 130.0,
        "month_to_end_contract": 0.5,
        "lifetime": 2.0,
        "avg_class_frequency_total": 2.1,
        "avg_class_frequency_current_month": 0.8
      }'
```

## Stack

XGBoost · scikit-learn · SHAP · MLflow · FastAPI · Streamlit · Docker
