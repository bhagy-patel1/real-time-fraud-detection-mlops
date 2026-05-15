"""
Fraud Detection API
Phase 2 of the MLOps Fraud Detection Platform

Endpoints:
  POST /predict        — single transaction
  POST /predict/batch  — bulk transactions (up to 1000)
  GET  /health         — health check
  GET  /model/info     — model metadata
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator
from typing import List
import joblib
import pandas as pd
import os
import time
import logging
from datetime import datetime

# ── Logging ──────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ── Load artifacts ───────────────────────────────────────────────
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", os.path.join(BASE_DIR, "artifacts"))

logger.info(f"Loading model artifacts from {ARTIFACTS_DIR}...")
try:
    model      = joblib.load(os.path.join(ARTIFACTS_DIR, "fraud_model.pkl"))
    scaler     = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    features   = joblib.load(os.path.join(ARTIFACTS_DIR, "features.pkl"))
    config     = joblib.load(os.path.join(ARTIFACTS_DIR, "model_config.pkl"))
    THRESHOLD  = config["threshold"]
    MODEL_NAME = config["model_name"]
    logger.info(f"Loaded: {MODEL_NAME} | threshold={THRESHOLD}")
except Exception as e:
    logger.error(f"Failed to load artifacts: {e}")
    raise RuntimeError(f"Artifact loading failed: {e}")

# ── App ──────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Fraud Detection API",
    description = "Real-time credit card fraud detection using LightGBM",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Schemas ──────────────────────────────────────────────────────
class TransactionRequest(BaseModel):
    """
    V1-V28 are PCA-anonymized features from the Kaggle dataset.
    Amount_log = log1p(original amount)
    Hour       = hour extracted from Time column (0-23)
    """
    V1: float;  V2: float;  V3: float;  V4: float
    V5: float;  V6: float;  V7: float;  V8: float
    V9: float;  V10: float; V11: float; V12: float
    V13: float; V14: float; V15: float; V16: float
    V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float
    V25: float; V26: float; V27: float; V28: float
    Amount_log: float = Field(..., description="log1p(transaction amount in euros)")
    Hour: float       = Field(..., ge=0, le=23, description="Hour of day 0-23")

    class Config:
        schema_extra = {
            "example": {
                "V1": -1.36, "V2": -0.07, "V3": 2.54,  "V4": 1.38,
                "V5": -0.34, "V6":  0.46, "V7": 0.24,  "V8": 0.10,
                "V9":  0.36, "V10": 0.09, "V11": -0.55,"V12": -0.62,
                "V13": -0.99,"V14": -0.31,"V15": 1.47, "V16": -0.47,
                "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
                "V21": -0.02,"V22": 0.28, "V23": -0.11,"V24": 0.07,
                "V25": 0.13, "V26": -0.19,"V27": 0.13, "V28": -0.02,
                "Amount_log": 5.8,
                "Hour": 14
            }
        }


class FraudPrediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    confidence: str        # HIGH / MEDIUM / LOW
    threshold_used: float
    model: str
    latency_ms: float


class BatchRequest(BaseModel):
    transactions: List[TransactionRequest]

    @validator("transactions")
    def limit_batch_size(cls, v):
        if len(v) > 1000:
            raise ValueError("Batch size cannot exceed 1000")
        return v


class BatchPrediction(BaseModel):
    predictions: List[FraudPrediction]
    total: int
    fraud_count: int
    batch_latency_ms: float


# ── Core inference ───────────────────────────────────────────────
def get_confidence(prob: float) -> str:
    if prob > 0.75 or prob < 0.25:
        return "HIGH"
    elif prob > 0.55 or prob < 0.45:
        return "MEDIUM"
    return "LOW"   # model is uncertain near the decision boundary


def run_inference(transaction_dict: dict) -> dict:
    """
    Exact same logic as predict_fraud() in the training notebook.
    Always use the same scaler that was fit during training.
    """
    df     = pd.DataFrame([transaction_dict])[features]
    scaled = scaler.transform(df)
    prob   = float(model.predict_proba(scaled)[0][1])
    return {
        "fraud_probability": round(prob, 4),
        "is_fraud":          bool(prob >= THRESHOLD),
        "confidence":        get_confidence(prob),
        "threshold_used":    THRESHOLD,
        "model":             MODEL_NAME,
    }


# ── Endpoints ────────────────────────────────────────────────────
@app.get("/health", tags=["Monitoring"])
def health_check():
    """Liveness check — called by Docker healthcheck and load balancers."""
    return {
        "status":    "healthy",
        "model":     MODEL_NAME,
        "threshold": THRESHOLD,
        "timestamp": datetime.utcnow().isoformat()
    }


@app.get("/model/info", tags=["Monitoring"])
def model_info():
    """Model metadata — useful when debugging which model is deployed."""
    return {
        "model_name":  MODEL_NAME,
        "n_features":  len(features),
        "features":    features,
        "threshold":   THRESHOLD,
    }


@app.post("/predict", response_model=FraudPrediction, tags=["Prediction"])
def predict(transaction: TransactionRequest):
    """
    Predict fraud probability for a single transaction.
    - fraud_probability : 0.0 – 1.0
    - is_fraud          : True if prob >= threshold
    - confidence        : HIGH / MEDIUM / LOW
    """
    start = time.time()
    try:
        result = run_inference(transaction.dict())
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    result["latency_ms"] = round((time.time() - start) * 1000, 2)
    logger.info(
        f"predict | fraud={result['is_fraud']} "
        f"prob={result['fraud_probability']} "
        f"{result['latency_ms']}ms"
    )
    return result


@app.post("/predict/batch", response_model=BatchPrediction, tags=["Prediction"])
def predict_batch(batch: BatchRequest):
    """
    Predict fraud for up to 1000 transactions in one request.
    Vectorised — scales all inputs at once before inference.
    """
    start = time.time()
    try:
        df     = pd.DataFrame([t.dict() for t in batch.transactions])[features]
        scaled = scaler.transform(df)
        probs  = model.predict_proba(scaled)[:, 1]
    except Exception as e:
        logger.error(f"Batch inference error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    preds = [
        FraudPrediction(
            fraud_probability = round(float(p), 4),
            is_fraud          = bool(p >= THRESHOLD),
            confidence        = get_confidence(p),
            threshold_used    = THRESHOLD,
            model             = MODEL_NAME,
            latency_ms        = 0.0,
        )
        for p in probs
    ]

    total_ms = round((time.time() - start) * 1000, 2)
    fraud_n  = sum(1 for p in preds if p.is_fraud)
    logger.info(f"batch | n={len(preds)} fraud={fraud_n} {total_ms}ms")

    return BatchPrediction(
        predictions      = preds,
        total            = len(preds),
        fraud_count      = fraud_n,
        batch_latency_ms = total_ms,
    )
