<div align="center">

# 🛡️ Credit Card Fraud Detection — MLOps Platform

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-0.111-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/LightGBM-4.3-02569B?style=for-the-badge&logoColor=white"/>
  <img src="https://img.shields.io/badge/Apache_Kafka-7.6-231F20?style=for-the-badge&logo=apachekafka&logoColor=white"/>
  <img src="https://img.shields.io/badge/Airflow-2.7-017CEE?style=for-the-badge&logo=apacheairflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/MLflow-2.5-0194E2?style=for-the-badge&logo=mlflow&logoColor=white"/>
  <img src="https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white"/>
  <img src="https://img.shields.io/badge/EvidentlyAI-Monitoring-FF6B6B?style=for-the-badge"/>
</p>

<p align="center">
  <strong>A production-grade, end-to-end MLOps pipeline for real-time credit card fraud detection.</strong><br/>
  From raw Kaggle data → live inference → drift monitoring → automated nightly retraining.
</p>

</div>

---

## 📋 Table of Contents

- [Pipeline Overview](#-pipeline-overview)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Phase Breakdown](#-phase-breakdown)
- [Quick Start](#-quick-start)
- [API Reference](#-api-reference)
- [Monitoring & Drift Detection](#-monitoring--drift-detection)
- [Auto-Retraining with Airflow](#-auto-retraining-with-airflow)
- [Running Tests](#-running-tests)
- [Tech Stack](#-tech-stack)

---

## 🗺️ Pipeline Overview

A **7-phase MLOps loop** — every phase feeds the next, closing the auto-retrain cycle.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│  P1  Kaggle CSV  ──►  SMOTE Preprocessing  ──►  LightGBM / XGBoost Train   │
│  P2  Saved Model ──►  FastAPI /predict      ──►  { fraud_probability: 0.91 }│
│  P3  MLflow      ──►  Model Registry        ──►  Experiment Comparison UI   │
│  P4  Dockerfile  ──►  docker-compose        ──►  Deploy anywhere            │
│  P5  Producer    ──►  Kafka broker          ──►  Consumer → live inference  │
│  P6  EvidentlyAI ──►  Drift detection       ──►  Alerts + HTML reports      │
│  P7  Airflow DAG ──►  Auto retrain + eval   ──►  Deploy best model          │
│       └──────────────────── auto-retrain loop ──────────────────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🏗️ Architecture

```
                         PRODUCTION TRAFFIC
                                │
              ┌─────────────────▼──────────────────┐
              │           Kafka Producer            │
              │     simulates bank transactions     │
              └─────────────────┬──────────────────┘
                                │  topic: transactions
              ┌─────────────────▼──────────────────┐
              │           Kafka Consumer            │
              │   reads messages → POST /predict    │
              └─────────────────┬──────────────────┘
                                │
              ┌─────────────────▼──────────────────┐
              │         FastAPI  :8000              │
              │   LightGBM + StandardScaler         │
              │   fraud_probability  is_fraud       │
              └──────┬──────────────────┬──────────┘
                     │                  │
          ┌──────────▼──────┐  ┌────────▼────────┐
          │  MLflow  :5000  │  │  EvidentlyAI    │
          │  experiment     │  │  drift reports  │
          │  tracking       │  │  HTML + JSON    │
          └─────────────────┘  └────────┬────────┘
                                        │ drift detected
                              ┌─────────▼────────┐
                              │  Airflow  :8080  │
                              │  nightly DAG     │
                              │  retrain → eval  │
                              │  → deploy best   │
                              └──────────────────┘
```

---

## 📁 Project Structure

```
fraud-detection/
│
├── api/
│   └── main.py                  # FastAPI app — /predict, /predict/batch, /health
│
├── artifacts/
│   ├── fraud_model.pkl          # trained LightGBM model
│   ├── scaler.pkl               # StandardScaler fitted on training data
│   ├── features.pkl             # ordered feature list (30 features)
│   └── model_config.pkl         # threshold + model name
│
├── kafka/
│   ├── producer.py              # simulates bank transactions → Kafka topic
│   ├── consumer.py              # reads topic → calls /predict → logs alerts
│   └── docker-compose.yml       # Zookeeper + Kafka + MLflow + fraud-api
│
├── airflow/
│   ├── dags/
│   │   └── retrain_dag.py       # 6-task nightly retraining DAG
│   ├── Dockerfile               # Airflow image with all ML deps
│   └── requirements.txt         # airflow + lightgbm + evidently + mlflow
│
├── monitoring/
│   ├── save_reference.py        # run once — saves training baseline
│   ├── generate_report.py       # generates 4 EvidentlyAI HTML reports
│   ├── continuous_monitor.py    # background drift watcher (every 200 tx)
│   ├── reference_data.parquet   # baseline for drift comparison
│   └── reports/                 # generated HTML + JSON reports
│
├── notebooks/
│   └── credit-card-fraud.ipynb  # EDA, SMOTE, model training, evaluation
│
├── data/
│   └── creditcard.csv           # Kaggle dataset (284,807 transactions)
│
├── tests/
│   └── test_api.py              # 14 pytest tests covering all endpoints
│
├── Dockerfile                   # API image — python:3.11-slim
├── docker-compose-airflow.yml   # Airflow stack (webserver + scheduler + mlflow)
├── requirements.txt             # full dev dependencies
└── requirements-api.txt         # minimal API-only dependencies
```

---

## 🔬 Phase Breakdown

### P1 — Model Training
> `notebooks/credit-card-fraud.ipynb`

- Dataset: [Kaggle Credit Card Fraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) — 284,807 transactions, 0.17% fraud
- Preprocessing: `log1p(Amount)`, hour extraction from `Time`, SMOTE for class balance
- Models: LightGBM (primary) + XGBoost (comparison)
- Evaluation: ROC-AUC, Precision-Recall, confusion matrix
- Output: `artifacts/fraud_model.pkl`, `scaler.pkl`, `features.pkl`, `model_config.pkl`

---

### P2 — FastAPI Inference Service
> `api/main.py`

- `POST /predict` — single transaction, returns `fraud_probability`, `is_fraud`, `confidence`
- `POST /predict/batch` — vectorised inference for up to 1000 transactions
- `GET /health` — liveness check used by Docker healthcheck
- `GET /model/info` — model name, threshold, feature list
- Confidence levels: `HIGH` (prob > 0.75 or < 0.25), `MEDIUM`, `LOW`

---

### P3 — MLflow Experiment Tracking
> Runs inside `kafka/docker-compose.yml` and `docker-compose-airflow.yml`

- Tracks params, metrics, and artifacts per training run
- Model registry for version control
- UI at `http://localhost:5000`

---

### P4 — Containerisation
> `Dockerfile` + `kafka/docker-compose.yml`

- API image: `python:3.11-slim` with LightGBM, FastAPI, uvicorn
- Full stack: `fraud-api` + `kafka` + `zookeeper` + `mlflow` in one compose file
- Docker healthcheck on `/health` every 30s

---

### P5 — Real-Time Kafka Streaming
> `kafka/producer.py` + `kafka/consumer.py`

- Producer simulates transactions at configurable rate (default 2 tx/sec), ~1% fraud rate
- Fraud transactions use shifted PCA feature distributions to mimic real attack patterns
- Consumer reads from `transactions` topic → calls `/predict` → logs fraud alerts
- Rolling stats printed every 50 transactions (throughput, avg latency, fraud %)

---

### P6 — Drift Monitoring with EvidentlyAI
> `monitoring/`

- `save_reference.py` — run once to snapshot training distribution as baseline
- `generate_report.py` — produces 4 reports: data drift (normal), data drift (drifted), model performance, data quality
- `continuous_monitor.py` — background process, checks drift every 200 transactions
- Drift threshold: 30% of features shifted triggers an alert
- Reports saved as interactive HTML + `drift_summary.json`

---

### P7 — Automated Retraining with Airflow
> `airflow/dags/retrain_dag.py`

6-task DAG running nightly at `00:00`:

```
fetch_new_data → check_drift → retrain_model → evaluate_model → deploy_model → log_to_mlflow
```

| Task | What it does |
|------|-------------|
| `fetch_new_data` | Loads latest 1000 transactions, generates predictions |
| `check_drift` | Runs EvidentlyAI against reference baseline |
| `retrain_model` | Retrains LightGBM only if drift detected |
| `evaluate_model` | Compares candidate vs deployed model by ROC-AUC |
| `deploy_model` | Replaces artifacts only if candidate is better |
| `log_to_mlflow` | Logs all metrics + summary JSON to MLflow |

---

## 🚀 Quick Start

### Prerequisites

- Docker Desktop
- Python 3.11+
- [Kaggle creditcard.csv](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) in `data/`

---

### Option A — Full Docker Stack (Kafka + API + MLflow)

```bash
# From the project root
cd kafka
docker compose up --build
```

Services started:

| Service | URL |
|---------|-----|
| Fraud Detection API | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |
| MLflow UI | http://localhost:5000 |
| Kafka broker | localhost:9092 |

---

### Option B — API Only (local dev)

```bash
# Install dependencies
pip install -r requirements-api.txt

# Run the API
uvicorn api.main:app --reload --port 8000
```

---

### Option C — Kafka Streaming (local)

```bash
# Terminal 1 — start the full stack first
cd kafka && docker compose up

# Terminal 2 — produce transactions
pip install kafka-python numpy
python kafka/producer.py

# Terminal 3 — consume and score
pip install kafka-python requests
python kafka/consumer.py
```

---

### Option D — Airflow Retraining Stack

```bash
# Build and start Airflow + MLflow
docker compose -f docker-compose-airflow.yml up --build

# Airflow UI
open http://localhost:8080
# Login: admin / admin

# Enable DAG: retrain_fraud_model
# MLflow UI
open http://localhost:5000
```

---

## 📡 API Reference

### `POST /predict`

Single transaction fraud scoring.

**Request body:**
```json
{
  "V1": -1.36, "V2": -0.07, "V3": 2.54, "V4": 1.38,
  "V5": -0.34, "V6":  0.46, "V7": 0.24, "V8": 0.10,
  "V9":  0.36, "V10": 0.09, "V11": -0.55, "V12": -0.62,
  "V13": -0.99, "V14": -0.31, "V15": 1.47, "V16": -0.47,
  "V17": 0.21, "V18": 0.03, "V19": 0.40, "V20": 0.25,
  "V21": -0.02, "V22": 0.28, "V23": -0.11, "V24": 0.07,
  "V25": 0.13, "V26": -0.19, "V27": 0.13, "V28": -0.02,
  "Amount_log": 5.8,
  "Hour": 14
}
```

**Response:**
```json
{
  "fraud_probability": 0.0312,
  "is_fraud": false,
  "confidence": "HIGH",
  "threshold_used": 0.3,
  "model": "LightGBM",
  "latency_ms": 4.2
}
```

---

### `POST /predict/batch`

Vectorised inference — up to 1000 transactions per request.

```json
{
  "transactions": [ { ...transaction... }, { ...transaction... } ]
}
```

**Response:**
```json
{
  "predictions": [ ... ],
  "total": 10,
  "fraud_count": 1,
  "batch_latency_ms": 18.5
}
```

---

### All Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness check |
| `GET` | `/model/info` | Model name, threshold, features |
| `POST` | `/predict` | Single transaction |
| `POST` | `/predict/batch` | Batch (max 1000) |
| `GET` | `/docs` | Swagger UI |
| `GET` | `/redoc` | ReDoc UI |

---

## 📊 Monitoring & Drift Detection

### Setup (run once)

```bash
# Save training data as reference baseline
python monitoring/save_reference.py
```

### Generate reports

```bash
python monitoring/generate_report.py
```

Outputs in `monitoring/reports/`:

| File | Description |
|------|-------------|
| `data_drift_normal.html` | Baseline — no drift |
| `data_drift_DRIFTED.html` | Simulated drift (V14, V17, Amount shifted) |
| `model_performance.html` | Precision, Recall, F1, ROC-AUC |
| `data_quality.html` | Missing values, distributions |
| `drift_summary.json` | Machine-readable drift payload |

### Continuous monitoring

```bash
# Runs alongside the Kafka consumer, checks every 200 transactions
python monitoring/continuous_monitor.py
```

Drift alert fires when **>30% of features** have shifted distribution.

---

## ✈️ Auto-Retraining with Airflow

The DAG `retrain_fraud_model` runs nightly and is fully conditional:

- Retraining only happens if drift is detected
- Deployment only happens if the candidate model beats the current one by ROC-AUC
- All results logged to MLflow with full artifact tracking

```bash
# Start stack
docker compose -f docker-compose-airflow.yml up --build

# Access
# Airflow:  http://localhost:8080  (admin / admin)
# MLflow:   http://localhost:5000
```

DAG schedule: `0 0 * * *` (midnight UTC)

---

## 🧪 Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

14 tests covering:
- Health check and model info endpoints
- Single prediction schema, probability range, confidence values
- Batch prediction consistency and size limits
- Input validation (missing fields, invalid hour)

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Model | LightGBM 4.3, XGBoost 2.0, scikit-learn 1.6 |
| Imbalance handling | imbalanced-learn (SMOTE) |
| API | FastAPI 0.111, Uvicorn, Pydantic |
| Streaming | Apache Kafka 7.6, Zookeeper |
| Experiment tracking | MLflow 2.5 |
| Drift monitoring | EvidentlyAI 0.4 |
| Orchestration | Apache Airflow 2.7 |
| Containerisation | Docker, Docker Compose |
| Testing | pytest 8.2, httpx |
| Language | Python 3.11 |

---

## 📌 Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ARTIFACTS_DIR` | `./artifacts` | Path to model artifacts |
| `DATA_DIR` | `./data` | Path to CSV data |
| `MONITORING_DIR` | `./monitoring` | Path for reports and logs |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | MLflow server URL |
| `DRIFT_THRESHOLD` | `0.30` | Fraction of drifted features to trigger retrain |
| `CURRENT_BATCH_SIZE` | `1000` | Rows used per drift check |

---

<div align="center">
  <sub>Built with Python 3.11 · LightGBM · FastAPI · Kafka · Airflow · EvidentlyAI · MLflow · Docker</sub>
</div>
