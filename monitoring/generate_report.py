"""
Step 2: Generate EvidentlyAI monitoring reports.

Compares reference (training) data vs current (production) data.
Detects: data drift, prediction drift, model quality degradation.

Run:
    python monitoring/generate_report.py

Output:
    monitoring/reports/data_drift_report.html
    monitoring/reports/model_performance_report.html
    monitoring/reports/full_dashboard.html
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
import random
from datetime import datetime

from evidently import ColumnMapping
from evidently.report import Report
from evidently.metric_preset import (
    DataDriftPreset,
    ClassificationPreset,
    DataQualityPreset,
)
from evidently.metrics import (
    DatasetDriftMetric,
    DatasetMissingValuesMetric,
    ColumnDriftMetric,
)

# ── Config ───────────────────────────────────────────────────────
ARTIFACTS_DIR  = os.getenv("ARTIFACTS_DIR", "artifacts")
REFERENCE_PATH = "monitoring/reference_data.parquet"
REPORTS_DIR    = "monitoring/reports"
os.makedirs(REPORTS_DIR, exist_ok=True)

# ── Load reference data ──────────────────────────────────────────
print("Loading reference data...")
reference = pd.read_parquet(REFERENCE_PATH)
features  = joblib.load(f"{ARTIFACTS_DIR}/features.pkl")

print(f"  Reference shape: {reference.shape}")

# ── Simulate production data (drift scenarios) ───────────────────
# In real deployment this comes from your Kafka consumer logs / DB.
# Here we simulate 3 scenarios to demonstrate monitoring:

def simulate_production_data(scenario: str = "normal") -> pd.DataFrame:
    """
    Simulate production data with different drift characteristics.
    
    Scenarios:
      'normal'    — production looks like training (no drift)
      'drift'     — feature distributions shifted (fraud pattern changed)
      'nighttime' — sudden spike in night transactions (concept drift)
    """
    n_samples = 1000
    sample    = reference[features].sample(n=n_samples, replace=True).copy()
    model     = joblib.load(f"{ARTIFACTS_DIR}/fraud_model.pkl")

    if scenario == "normal":
        # Minor natural variation — no significant drift
        noise = np.random.normal(0, 0.1, sample.shape)
        sample = sample + noise

    elif scenario == "drift":
        # Simulate feature drift — attacker behaviour changed
        # V14 and V17 are highly fraud-discriminative features
        print("  ⚠️  Simulating FEATURE DRIFT (fraud pattern shift)...")
        sample['V14'] = sample['V14'] + np.random.normal(3.0, 1.0, n_samples)
        sample['V17'] = sample['V17'] + np.random.normal(-2.5, 1.0, n_samples)
        sample['V12'] = sample['V12'] * 1.5
        sample['Amount_log'] = sample['Amount_log'] + np.random.normal(2.0, 0.5, n_samples)

    elif scenario == "nighttime":
        # Simulate concept drift — most transactions now at night
        print("  ⚠️  Simulating CONCEPT DRIFT (nighttime fraud spike)...")
        sample['Hour'] = np.random.choice([0, 1, 2, 3, 23], size=n_samples)
        sample['V1']   = sample['V1'] + np.random.normal(-2.0, 1.5, n_samples)

    # Get model predictions on production data
    probs = model.predict_proba(sample[features])[:, 1]
    sample['prediction']        = (probs >= 0.5).astype(int)
    sample['fraud_probability'] = probs

    # Simulate ground truth labels (for model quality report)
    # In production these come later when fraud is confirmed
    sample['target'] = (probs >= 0.5).astype(int)   # simplified

    return sample.reset_index(drop=True)


# ── Column mapping (tells Evidently which columns are what) ───────
column_mapping = ColumnMapping(
    target          = 'target',
    prediction      = 'prediction',
    numerical_features = features,
)

# ────────────────────────────────────────────────────────────────
#  REPORT 1 — Data Drift (normal production)
# ────────────────────────────────────────────────────────────────
print("\n📊 Generating Report 1: Data Drift (normal scenario)...")
production_normal = simulate_production_data("normal")

drift_report = Report(metrics=[
    DataDriftPreset(),
    DatasetDriftMetric(),
    DatasetMissingValuesMetric(),
    ColumnDriftMetric(column_name="V14"),   # most fraud-discriminative
    ColumnDriftMetric(column_name="V17"),
    ColumnDriftMetric(column_name="Amount_log"),
])

drift_report.run(
    reference_data = reference,
    current_data   = production_normal,
    column_mapping = column_mapping,
)

path1 = f"{REPORTS_DIR}/data_drift_normal.html"
drift_report.save_html(path1)
print(f"  ✅ Saved → {path1}")


# ────────────────────────────────────────────────────────────────
#  REPORT 2 — Data Drift (drift scenario — important!)
# ────────────────────────────────────────────────────────────────
print("\n📊 Generating Report 2: Data Drift (drift scenario)...")
production_drift = simulate_production_data("drift")

drift_report2 = Report(metrics=[
    DataDriftPreset(),
    DatasetDriftMetric(),
    ColumnDriftMetric(column_name="V14"),
    ColumnDriftMetric(column_name="V17"),
    ColumnDriftMetric(column_name="Amount_log"),
])

drift_report2.run(
    reference_data = reference,
    current_data   = production_drift,
    column_mapping = column_mapping,
)

path2 = f"{REPORTS_DIR}/data_drift_DRIFTED.html"
drift_report2.save_html(path2)
print(f"  ✅ Saved → {path2}")


# ────────────────────────────────────────────────────────────────
#  REPORT 3 — Model Performance (classification metrics)
# ────────────────────────────────────────────────────────────────
print("\n📊 Generating Report 3: Model Performance...")

perf_report = Report(metrics=[
    ClassificationPreset(),
])

perf_report.run(
    reference_data = reference,
    current_data   = production_normal,
    column_mapping = column_mapping,
)

path3 = f"{REPORTS_DIR}/model_performance.html"
perf_report.save_html(path3)
print(f"  ✅ Saved → {path3}")


# ────────────────────────────────────────────────────────────────
#  REPORT 4 — Data Quality
# ────────────────────────────────────────────────────────────────
print("\n📊 Generating Report 4: Data Quality...")

quality_report = Report(metrics=[
    DataQualityPreset(),
])

quality_report.run(
    reference_data = reference,
    current_data   = production_normal,
    column_mapping = column_mapping,
)

path4 = f"{REPORTS_DIR}/data_quality.html"
quality_report.save_html(path4)
print(f"  ✅ Saved → {path4}")


# ────────────────────────────────────────────────────────────────
#  Save drift summary as JSON (for programmatic alerting)
# ────────────────────────────────────────────────────────────────
drift_result = drift_report2.as_dict()
dataset_drift = drift_result['metrics'][1]['result']

summary = {
    "timestamp"          : datetime.utcnow().isoformat(),
    "scenario"           : "drift",
    "dataset_drift"      : dataset_drift.get('dataset_drift', False),
    "n_drifted_features" : dataset_drift.get('number_of_drifted_columns', 0),
    "n_total_features"   : dataset_drift.get('number_of_columns', 0),
    "share_drifted"      : dataset_drift.get('share_of_drifted_columns', 0.0),
}

json_path = f"{REPORTS_DIR}/drift_summary.json"
with open(json_path, "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n  ✅ Drift summary → {json_path}")
print(f"  Dataset drift detected : {summary['dataset_drift']}")
print(f"  Drifted features       : {summary['n_drifted_features']} / {summary['n_total_features']}")
print(f"  Share drifted          : {summary['share_drifted']:.1%}")

print(f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ All reports generated in {REPORTS_DIR}/

  data_drift_normal.html   → no drift (baseline)
  data_drift_DRIFTED.html  → drift detected (important!)
  model_performance.html   → precision/recall/F1
  data_quality.html        → missing values, distributions
  drift_summary.json       → programmatic alert payload

Open any .html file in your browser to explore.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")
