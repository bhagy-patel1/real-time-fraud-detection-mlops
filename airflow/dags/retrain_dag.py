"""
Airflow DAG for nightly fraud model retraining.

Pipeline:
  1. fetch_new_data
  2. check_drift
  3. retrain_model
  4. evaluate_model
  5. deploy_model
  6. log_to_mlflow

The DAG is intentionally self-contained and uses the existing project artifacts,
monitoring baseline, and data assets under fraud_api/.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import datetime, timedelta

import joblib
import numpy as np
import pandas as pd
from airflow import DAG
from airflow.decorators import task
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from evidently import ColumnMapping
from evidently.report import Report
from evidently.metrics import DatasetDriftMetric

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", os.path.join(PROJECT_ROOT, "artifacts"))
DATA_DIR = os.getenv("DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
MONITORING_DIR = os.getenv("MONITORING_DIR", os.path.join(PROJECT_ROOT, "monitoring"))
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
DRIFT_THRESHOLD = float(os.getenv("DRIFT_THRESHOLD", "0.30"))
CURRENT_BATCH_SIZE = int(os.getenv("CURRENT_BATCH_SIZE", "1000"))

CURRENT_BATCH_PATH = os.path.join(MONITORING_DIR, "airflow_current_batch.parquet")
CANDIDATE_PREFIX = "candidate_"
CANDIDATE_MODEL_PATH = os.path.join(ARTIFACTS_DIR, f"{CANDIDATE_PREFIX}fraud_model.pkl")
CANDIDATE_SCALER_PATH = os.path.join(ARTIFACTS_DIR, f"{CANDIDATE_PREFIX}scaler.pkl")
CANDIDATE_FEATURES_PATH = os.path.join(ARTIFACTS_DIR, f"{CANDIDATE_PREFIX}features.pkl")
CANDIDATE_CONFIG_PATH = os.path.join(ARTIFACTS_DIR, f"{CANDIDATE_PREFIX}model_config.pkl")

LOG = logging.getLogger(__name__)
LOG.setLevel(logging.INFO)


def ensure_directories() -> None:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MONITORING_DIR, exist_ok=True)


def load_features() -> list[str]:
    features_path = os.path.join(ARTIFACTS_DIR, "features.pkl")
    if not os.path.exists(features_path):
        raise FileNotFoundError(f"Missing feature manifest: {features_path}")
    return joblib.load(features_path)


def build_column_mapping(features: list[str]) -> ColumnMapping:
    return ColumnMapping(
        target="target",
        prediction="prediction",
        numerical_features=features,
    )


def parse_drift_result(report_dict: dict) -> dict:
    metric = report_dict.get("metrics", [])[0]
    result = metric.get("result", {})
    return {
        "dataset_drift": bool(result.get("dataset_drift", False)),
        "n_drifted_features": int(result.get("n_drifted_features", 0)),
        "share_drifted_features": float(result.get("share_drifted_features", 0.0)),
    }


@task(retries=1, retry_delay=timedelta(minutes=2))
def fetch_new_data() -> str:
    """Read the latest transaction batch from the project data folder."""
    ensure_directories()

    raw_path = os.path.join(DATA_DIR, "creditcard.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Unable to load new data from {raw_path}")

    features = load_features()
    model = joblib.load(os.path.join(ARTIFACTS_DIR, "fraud_model.pkl"))

    df = pd.read_csv(raw_path)
    df["Amount_log"] = np.log1p(df["Amount"])
    df["Hour"] = (df["Time"] // 3600) % 24
    df = df.sort_values("Time").tail(CURRENT_BATCH_SIZE).reset_index(drop=True)

    current = df[features + ["Class"]].copy()
    current["prediction"] = model.predict(current[features])
    current["fraud_probability"] = model.predict_proba(current[features])[:, 1]
    current["target"] = current["Class"].astype(int)
    current = current.drop(columns=["Class"])

    current.to_parquet(CURRENT_BATCH_PATH, index=False)
    LOG.info("Fetched new batch: %s rows", len(current))
    return CURRENT_BATCH_PATH


@task(retries=1, retry_delay=timedelta(minutes=2))
def check_drift(current_batch_path: str) -> dict:
    """Run Evidently dataset drift analysis against the reference baseline."""
    reference_path = os.path.join(MONITORING_DIR, "reference_data.parquet")
    if not os.path.exists(reference_path):
        raise FileNotFoundError(f"Reference data missing: {reference_path}")

    features = load_features()
    reference = pd.read_parquet(reference_path)
    current = pd.read_parquet(current_batch_path)

    report = Report(metrics=[DatasetDriftMetric()])
    report.run(
        reference_data=reference,
        current_data=current,
        column_mapping=build_column_mapping(features),
    )

    drift_info = parse_drift_result(report.as_dict())
    drift_info["drift_threshold"] = DRIFT_THRESHOLD
    drift_info["drifted"] = drift_info["share_drifted_features"] >= DRIFT_THRESHOLD

    LOG.info(
        "Drift check: dataset_drift=%s share_drifted=%.3f n_drifted=%s",
        drift_info["dataset_drift"],
        drift_info["share_drifted_features"],
        drift_info["n_drifted_features"],
    )
    return drift_info


@task(retries=1, retry_delay=timedelta(minutes=2))
def retrain_model(drift_info: dict) -> dict:
    """Retrain a candidate model only when drift is detected."""
    if not drift_info.get("drifted", False):
        LOG.info("No drift detected, skipping retraining.")
        return {"skipped": True}

    raw_path = os.path.join(DATA_DIR, "creditcard.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Unable to load training data from {raw_path}")

    features = load_features()
    df = pd.read_csv(raw_path)
    df["Amount_log"] = np.log1p(df["Amount"])
    df["Hour"] = (df["Time"] // 3600) % 24

    X = df[features].copy()
    y = df["Class"].astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LGBMClassifier(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.05,
        num_leaves=50,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_scaled, y)

    joblib.dump(model, CANDIDATE_MODEL_PATH)
    joblib.dump(scaler, CANDIDATE_SCALER_PATH)
    joblib.dump(features, CANDIDATE_FEATURES_PATH)
    joblib.dump(
        {"threshold": 0.30, "model_name": "LightGBM-Airflow"},
        CANDIDATE_CONFIG_PATH,
    )

    LOG.info("Retrained candidate model and saved artifacts.")
    return {
        "skipped": False,
        "candidate_model_path": CANDIDATE_MODEL_PATH,
        "candidate_scaler_path": CANDIDATE_SCALER_PATH,
        "candidate_config_path": CANDIDATE_CONFIG_PATH,
    }


@task(retries=1, retry_delay=timedelta(minutes=2))
def evaluate_model(current_batch_path: str, retrain_result: dict) -> dict:
    """Compare the deployed model and candidate model using ROC-AUC."""
    features = load_features()
    current = pd.read_parquet(current_batch_path)

    current_model = joblib.load(os.path.join(ARTIFACTS_DIR, "fraud_model.pkl"))
    current_scaler = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    X = current[features]
    y = current["target"].astype(int)

    current_probs = current_model.predict_proba(current_scaler.transform(X))[:, 1]
    current_auc = roc_auc_score(y, current_probs)

    candidate_auc = None
    candidate_better = False

    if not retrain_result.get("skipped", True):
        candidate_model_path = retrain_result.get("candidate_model_path", CANDIDATE_MODEL_PATH)
        candidate_scaler_path = retrain_result.get("candidate_scaler_path", CANDIDATE_SCALER_PATH)
        candidate_model = joblib.load(candidate_model_path)
        candidate_scaler = joblib.load(candidate_scaler_path)
        candidate_probs = candidate_model.predict_proba(candidate_scaler.transform(X))[:, 1]
        candidate_auc = roc_auc_score(y, candidate_probs)
        candidate_better = candidate_auc > current_auc + 0.001

    LOG.info(
        "Evaluation: current_auc=%.4f candidate_auc=%s candidate_better=%s",
        current_auc,
        f"{candidate_auc:.4f}" if candidate_auc is not None else "N/A",
        candidate_better,
    )

    return {
        "current_auc": float(current_auc),
        "candidate_auc": float(candidate_auc) if candidate_auc is not None else None,
        "candidate_better": candidate_better,
        "skipped": retrain_result.get("skipped", True),
    }


@task(retries=1, retry_delay=timedelta(minutes=2))
def deploy_model(evaluation_result: dict) -> dict:
    """Replace deployed artifacts when the candidate model is better."""
    if evaluation_result.get("skipped", True):
        LOG.info("No candidate model to deploy.")
        return {"deployed": False}

    if not evaluation_result.get("candidate_better", False):
        LOG.info("Candidate model did not outperform deployed model.")
        return {"deployed": False}

    shutil.copy2(CANDIDATE_MODEL_PATH, os.path.join(ARTIFACTS_DIR, "fraud_model.pkl"))
    shutil.copy2(CANDIDATE_SCALER_PATH, os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
    shutil.copy2(CANDIDATE_FEATURES_PATH, os.path.join(ARTIFACTS_DIR, "features.pkl"))
    shutil.copy2(CANDIDATE_CONFIG_PATH, os.path.join(ARTIFACTS_DIR, "model_config.pkl"))

    LOG.info("Deployed candidate model as fraud_model.pkl.")
    return {"deployed": True}


@task(retries=0)
def log_to_mlflow(
    current_batch_path: str,
    drift_info: dict,
    evaluation_result: dict,
    deploy_result: dict,
) -> str:
    """Log pipeline metrics to MLflow and write a JSON summary."""
    summary = {
        "timestamp": datetime.utcnow().isoformat(),
        "drift_info": drift_info,
        "evaluation_result": evaluation_result,
        "deploy_result": deploy_result,
    }

    os.makedirs(MONITORING_DIR, exist_ok=True)
    summary_path = os.path.join(MONITORING_DIR, "airflow_retrain_summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("fraud_detection_airflow")
        with mlflow.start_run(run_name=f"airflow_retrain_{datetime.utcnow():%Y%m%d_%H%M%S}"):
            mlflow.log_params({
                "drift_threshold": DRIFT_THRESHOLD,
                "batch_size": CURRENT_BATCH_SIZE,
            })
            mlflow.log_metrics({
                "dataset_drift": float(drift_info.get("dataset_drift", 0)),
                "share_drifted_features": float(drift_info.get("share_drifted_features", 0.0)),
                "n_drifted_features": int(drift_info.get("n_drifted_features", 0)),
                "current_auc": float(evaluation_result.get("current_auc", 0.0)),
                "candidate_auc": float(evaluation_result.get("candidate_auc", 0.0))
                if evaluation_result.get("candidate_auc") is not None
                else 0.0,
            })
            mlflow.log_param("deployed", bool(deploy_result.get("deployed", False)))
            mlflow.log_artifact(summary_path)
    except Exception as exc:
        LOG.warning("MLflow logging skipped: %s", exc)

    return summary_path


default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    dag_id="retrain_fraud_model",
    description="Nightly model retraining pipeline for the fraud detection project.",
    schedule_interval="0 0 * * *",
    start_date=datetime(2026, 5, 15),
    catchup=False,
    default_args=default_args,
    tags=["fraud", "drift", "mlops"],
) as dag:
    current_batch = fetch_new_data()
    drift_result = check_drift(current_batch)
    retrain_result = retrain_model(drift_result)
    evaluation_result = evaluate_model(current_batch, retrain_result)
    deployment_result = deploy_model(evaluation_result)
    log_to_mlflow(current_batch, drift_result, evaluation_result, deployment_result)
