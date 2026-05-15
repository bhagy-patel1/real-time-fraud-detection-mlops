"""
Step 1: Run this ONCE to save reference (training) data.
This becomes the baseline EvidentlyAI compares production data against.

Run:
    python monitoring/save_reference.py

Output:
    monitoring/reference_data.parquet
"""

import pandas as pd
import numpy as np
import joblib
import os

# ── Load artifacts ────────────────────────────────────────────────
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")
features      = joblib.load(f"{ARTIFACTS_DIR}/features.pkl")
scaler        = joblib.load(f"{ARTIFACTS_DIR}/scaler.pkl")

# ── Load original dataset ─────────────────────────────────────────
# Point this to wherever you saved creditcard.csv locally
# (same file you used on Kaggle)
CSV_PATH = os.getenv("CSV_PATH", "data/creditcard.csv")

print(f"Loading dataset from {CSV_PATH}...")
df = pd.read_csv(CSV_PATH)

# ── Apply same preprocessing as training notebook ─────────────────
df['Amount_log'] = np.log1p(df['Amount'])
df['Hour']       = (df['Time'] // 3600) % 24

X = df[features]
y = df['Class']

# ── Scale features ────────────────────────────────────────────────
X_scaled = pd.DataFrame(scaler.transform(X), columns=features)

# ── Add prediction column for monitoring ──────────────────────────
model      = joblib.load(f"{ARTIFACTS_DIR}/fraud_model.pkl")
X_scaled['prediction']       = model.predict(X_scaled[features])
X_scaled['fraud_probability'] = model.predict_proba(X_scaled[features])[:, 1]
X_scaled['target']            = y.values

# ── Save as parquet (efficient columnar format) ───────────────────
os.makedirs("monitoring", exist_ok=True)
OUT_PATH = "monitoring/reference_data.parquet"
X_scaled.to_parquet(OUT_PATH, index=False)

print(f"✅ Reference data saved → {OUT_PATH}")
print(f"   Shape  : {X_scaled.shape}")
print(f"   Fraud  : {y.sum()} ({y.mean()*100:.3f}%)")
print(f"   Columns: {list(X_scaled.columns[:5])} ...")
