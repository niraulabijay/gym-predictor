"""FastAPI service for gym churn prediction.

Example request for curl testing (run against a member likely to churn:
short lifetime, low class attendance, month-to-month contract):

    example_request = MemberFeatures(
        gender=1,
        near_location=1,
        partner=0,
        promo_friends=0,
        phone=1,
        contract_period=1,
        group_visits=0,
        age=24,
        avg_additional_charges=45.50,
        month_to_end_contract=0.5,
        lifetime=2,
        avg_class_frequency_total=0.8,
        avg_class_frequency_current_month=0.3,
    )

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "gender": 1,
        "near_location": 1,
        "partner": 0,
        "promo_friends": 0,
        "phone": 1,
        "contract_period": 1,
        "group_visits": 0,
        "age": 24,
        "avg_additional_charges": 45.50,
        "month_to_end_contract": 0.5,
        "lifetime": 2,
        "avg_class_frequency_total": 0.8,
        "avg_class_frequency_current_month": 0.3
      }'
"""

import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

_THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS_DIR))
sys.path.insert(0, str(_THIS_DIR.parent / "src"))

import joblib
import mlflow
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from mlflow.tracking import MlflowClient

import evaluate
from schemas import HealthResponse, MemberFeatures, PredictionResponse, ShapDriver

CONFIG = {
    "model_path": "models/churn_pipeline.joblib",
    "explainer_path": "models/shap_explainer.joblib",
    "run_id_path": "models/run_id.txt",
    "tracking_uri": "mlflow/",
    "cors_origins": ["http://localhost:8501"],
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("gym_churn_api")


def _load_run_id() -> str:
    try:
        with open(CONFIG["run_id_path"]) as f:
            return f.read().strip()
    except FileNotFoundError:
        return "unknown"


def _load_run_metrics(run_id: str) -> dict:
    if run_id == "unknown":
        return {}
    mlflow.set_tracking_uri(CONFIG["tracking_uri"])
    run = MlflowClient().get_run(run_id)
    return {
        k: v for k, v in run.data.metrics.items() if k.endswith(("_mean", "_std"))
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = joblib.load(CONFIG["model_path"])
    app.state.explainer = joblib.load(CONFIG["explainer_path"])
    app.state.model_version = _load_run_id()
    app.state.model_loaded = True
    yield


app = FastAPI(title="Gym Churn Prediction API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CONFIG["cors_origins"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s %s %.2fms",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


def _predict_one(member: MemberFeatures) -> PredictionResponse:
    start = time.perf_counter()
    result = evaluate.explain_single(member.model_dump(exclude={"member_id"}))
    inference_ms = (time.perf_counter() - start) * 1000

    return PredictionResponse(
        member_id=member.member_id,
        churn_probability=result["churn_probability"],
        churn_prediction=result["churn_prediction"],
        risk_level=result["risk_level"],
        top_drivers=[ShapDriver(**d) for d in result["top_5_drivers"]],
        model_version=app.state.model_version,
        inference_ms=inference_ms,
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=app.state.model_loaded,
        model_version=app.state.model_version,
    )


@app.get("/model-info")
async def model_info():
    feature_names = list(
        app.state.pipeline.named_steps["preprocessor"].get_feature_names_out()
    )
    return {
        "features": feature_names,
        "metrics": _load_run_metrics(app.state.model_version),
        "model_version": app.state.model_version,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(member: MemberFeatures):
    return _predict_one(member)


@app.post("/predict/batch", response_model=list[PredictionResponse])
async def predict_batch(members: list[MemberFeatures]):
    return [_predict_one(member) for member in members]
