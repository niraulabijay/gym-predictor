"""Tests for the gym churn prediction API.

Requires a trained model in models/ (churn_pipeline.joblib,
shap_explainer.joblib, run_id.txt) — run `python src/train.py <data_path>`
and `python src/evaluate.py` first, since the app's lifespan loads these on
startup.
"""

import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

from main import app  # noqa: E402

VALID_MEMBER = {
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
    "avg_class_frequency_current_month": 0.8,
}


@pytest.fixture
async def client():
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


async def test_health_returns_200(client):
    response = await client.get("/health")
    assert response.status_code == 200


async def test_predict_valid_member_structure(client):
    response = await client.post("/predict", json=VALID_MEMBER)
    assert response.status_code == 200

    data = response.json()
    assert isinstance(data["member_id"], str)
    assert isinstance(data["churn_probability"], float)
    assert isinstance(data["churn_prediction"], bool)
    assert isinstance(data["risk_level"], str)
    assert isinstance(data["top_drivers"], list)
    assert isinstance(data["model_version"], str)
    assert isinstance(data["inference_ms"], float)

    for driver in data["top_drivers"]:
        assert isinstance(driver["feature"], str)
        assert isinstance(driver["shap_value"], float)
        assert driver["direction"] in ("increases_risk", "decreases_risk")


async def test_predict_risk_level_is_valid_enum(client):
    response = await client.post("/predict", json=VALID_MEMBER)
    assert response.json()["risk_level"] in ("low", "medium", "high")


async def test_predict_top_drivers_length(client):
    response = await client.post("/predict", json=VALID_MEMBER)
    assert len(response.json()["top_drivers"]) == 5


async def test_predict_invalid_age_rejected(client):
    invalid_member = {**VALID_MEMBER, "age": -1}
    response = await client.post("/predict", json=invalid_member)
    assert response.status_code == 422


async def test_predict_batch_returns_list(client):
    response = await client.post("/predict/batch", json=[VALID_MEMBER, VALID_MEMBER])
    assert response.status_code == 200

    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 2


async def test_predict_probability_bounds(client):
    response = await client.post("/predict", json=VALID_MEMBER)
    probability = response.json()["churn_probability"]
    assert 0 <= probability <= 1
