"""
Tests for Fraud Detection API
Run: pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'api'))

from main import app

client = TestClient(app)

# ── Shared test fixture ──────────────────────────────────────────
SAMPLE_TRANSACTION = {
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

# ── Health check ─────────────────────────────────────────────────
def test_health_check():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "healthy"
    assert "model" in body
    assert "threshold" in body

def test_model_info():
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert "model_name" in body
    assert "features" in body
    assert body["n_features"] == 30   # 28 V-cols + Amount_log + Hour

# ── Single prediction ─────────────────────────────────────────────
def test_predict_returns_200():
    r = client.post("/predict", json=SAMPLE_TRANSACTION)
    assert r.status_code == 200

def test_predict_response_schema():
    r = client.post("/predict", json=SAMPLE_TRANSACTION)
    body = r.json()
    assert "fraud_probability" in body
    assert "is_fraud" in body
    assert "confidence" in body
    assert "latency_ms" in body
    assert "model" in body

def test_predict_probability_range():
    r = client.post("/predict", json=SAMPLE_TRANSACTION)
    prob = r.json()["fraud_probability"]
    assert 0.0 <= prob <= 1.0

def test_predict_confidence_valid():
    r = client.post("/predict", json=SAMPLE_TRANSACTION)
    assert r.json()["confidence"] in ("HIGH", "MEDIUM", "LOW")

def test_predict_is_fraud_bool():
    r = client.post("/predict", json=SAMPLE_TRANSACTION)
    assert isinstance(r.json()["is_fraud"], bool)

def test_predict_missing_field_returns_422():
    bad = {k: v for k, v in SAMPLE_TRANSACTION.items() if k != "V1"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422

def test_predict_invalid_hour_returns_422():
    bad = {**SAMPLE_TRANSACTION, "Hour": 25}   # hour must be 0-23
    r = client.post("/predict", json=bad)
    assert r.status_code == 422

# ── Batch prediction ──────────────────────────────────────────────
def test_batch_predict_single():
    r = client.post("/predict/batch", json={"transactions": [SAMPLE_TRANSACTION]})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 1
    assert len(body["predictions"]) == 1

def test_batch_predict_multiple():
    payload = {"transactions": [SAMPLE_TRANSACTION] * 10}
    r = client.post("/predict/batch", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 10
    assert "fraud_count" in body
    assert "batch_latency_ms" in body

def test_batch_predict_fraud_count_consistent():
    payload = {"transactions": [SAMPLE_TRANSACTION] * 5}
    r = client.post("/predict/batch", json=payload)
    body = r.json()
    actual_fraud = sum(1 for p in body["predictions"] if p["is_fraud"])
    assert actual_fraud == body["fraud_count"]

def test_batch_too_large_returns_422():
    payload = {"transactions": [SAMPLE_TRANSACTION] * 1001}
    r = client.post("/predict/batch", json=payload)
    assert r.status_code == 422
