"""
Continuous Drift Monitor
Runs in the background alongside the Kafka consumer.
Every N transactions, checks for drift and saves a report.

Run alongside consumer:
    python monitoring/continuous_monitor.py

In production this would be an Airflow DAG running nightly.
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
import time
import logging
from datetime import datetime
from collections import deque

from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from evidently.metrics import DatasetDriftMetric
from evidently import ColumnMapping

logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────
ARTIFACTS_DIR    = os.getenv("ARTIFACTS_DIR", "artifacts")
REFERENCE_PATH   = "monitoring/reference_data.parquet"
REPORTS_DIR      = "monitoring/reports"
PRODUCTION_LOG   = "monitoring/production_log.jsonl"   # consumer writes here
CHECK_EVERY_N    = 200     # run drift check every 200 transactions
DRIFT_THRESHOLD  = 0.3     # alert if >30% features drifted
os.makedirs(REPORTS_DIR, exist_ok=True)

features = joblib.load(f"{ARTIFACTS_DIR}/features.pkl")
reference = pd.read_parquet(REFERENCE_PATH)

column_mapping = ColumnMapping(
    target             = 'target',
    prediction         = 'prediction',
    numerical_features = features,
)

def load_recent_production(n: int = 500) -> pd.DataFrame | None:
    """Load the last N transactions logged by the consumer."""
    if not os.path.exists(PRODUCTION_LOG):
        return None

    rows = []
    with open(PRODUCTION_LOG, "r") as f:
        for line in f:
            try:
                rows.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue

    if len(rows) < 50:
        logger.info(f"Not enough production data yet ({len(rows)} rows, need 50)")
        return None

    df = pd.DataFrame(rows[-n:])   # last N rows
    return df


def run_drift_check(production_df: pd.DataFrame) -> dict:
    """Run EvidentlyAI drift check and return summary."""
    report = Report(metrics=[
        DataDriftPreset(),
        DatasetDriftMetric(),
    ])

    report.run(
        reference_data = reference,
        current_data   = production_df,
        column_mapping = column_mapping,
    )

    # Save HTML report with timestamp
    ts        = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    html_path = f"{REPORTS_DIR}/drift_check_{ts}.html"
    report.save_html(html_path)

    # Extract summary
    result  = report.as_dict()
    dataset = result['metrics'][1]['result']

    summary = {
        "timestamp"          : datetime.utcnow().isoformat(),
        "n_production_rows"  : len(production_df),
        "dataset_drift"      : dataset.get('dataset_drift', False),
        "n_drifted_features" : dataset.get('number_of_drifted_columns', 0),
        "n_total_features"   : dataset.get('number_of_columns', 0),
        "share_drifted"      : dataset.get('share_of_drifted_columns', 0.0),
        "report_path"        : html_path,
    }

    return summary


def main():
    logger.info("🔍 Continuous drift monitor started")
    logger.info(f"   Checking every {CHECK_EVERY_N} transactions")
    logger.info(f"   Drift alert threshold: {DRIFT_THRESHOLD:.0%} features")

    last_count = 0

    while True:
        time.sleep(30)   # check every 30 seconds

        prod_df = load_recent_production(n=500)
        if prod_df is None:
            continue

        current_count = len(prod_df)
        if current_count - last_count < CHECK_EVERY_N:
            logger.info(f"  Waiting for more data... ({current_count} rows so far)")
            continue

        logger.info(f"🔎 Running drift check on {current_count} production rows...")

        try:
            summary = run_drift_check(prod_df)
            last_count = current_count

            if summary['dataset_drift'] or summary['share_drifted'] > DRIFT_THRESHOLD:
                logger.warning(
                    f"🚨 DRIFT ALERT | "
                    f"drifted={summary['n_drifted_features']}/{summary['n_total_features']} features | "
                    f"share={summary['share_drifted']:.1%} | "
                    f"report={summary['report_path']}"
                )
                logger.warning("   → Consider retraining the model!")
            else:
                logger.info(
                    f"✅ No significant drift | "
                    f"drifted={summary['n_drifted_features']}/{summary['n_total_features']} | "
                    f"share={summary['share_drifted']:.1%}"
                )
        except Exception as e:
            logger.error(f"Drift check failed: {e}")


if __name__ == "__main__":
    main()
