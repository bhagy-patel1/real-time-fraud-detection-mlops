"""
Transaction Producer
Simulates a bank generating real-time transactions and publishing to Kafka.

Run locally:
    pip install kafka-python numpy
    python kafka/producer.py

Flow:
    producer.py → Kafka broker (topic: transactions) → consumer.py → model
"""

import json
import time
import random
import numpy as np
from datetime import datetime
from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable

# ── Config ───────────────────────────────────────────────────────
KAFKA_BROKER   = "localhost:9092"     # change to "kafka:9092" inside Docker
TOPIC          = "transactions"
TRANSACTIONS_PER_SECOND = 2          # increase to stress test

# ── Real feature stats from the Kaggle dataset ───────────────────
# V1-V28 are PCA features: roughly N(0,1) but each has slight shift
V_MEANS = {
    'normal': [0.0] * 28,
    'fraud':  [-3.0, 3.5, -5.0, 4.0, -2.5, -1.5, -3.0, -8.0,
                2.0, -3.0, 5.0, -3.0, 1.0, -8.5, 2.0, -1.0,
               -2.0, 1.5, 0.5, -0.3, 0.8, 0.5, -0.2, 0.2,
                0.1, -0.2, 0.1, 0.0]
}


def generate_transaction(is_fraud: bool = False) -> dict:
    """
    Generate a realistic transaction matching the Kaggle dataset format.
    Fraud transactions have shifted V-feature distributions.
    """
    txn_type = 'fraud' if is_fraud else 'normal'
    means    = V_MEANS[txn_type]

    features = {}

    # V1-V28: PCA features (slightly different distribution for fraud)
    for i in range(1, 29):
        mean = means[i - 1]
        std  = 1.5 if is_fraud else 1.0
        features[f'V{i}'] = round(float(np.random.normal(mean, std)), 6)

    # Amount: fraud tends to be either very small or very large
    if is_fraud:
        amount = random.choice([
            random.uniform(1, 10),        # tiny amounts (test transactions)
            random.uniform(500, 5000),    # large amounts
        ])
    else:
        amount = random.expovariate(1 / 88)   # ~mean €88, matching dataset

    features['Amount_log'] = round(float(np.log1p(amount)), 6)
    features['Hour']       = float(datetime.now().hour)

    return {
        'transaction_id': f"txn_{int(time.time() * 1000)}_{random.randint(1000, 9999)}",
        'timestamp':      datetime.utcnow().isoformat(),
        'is_fraud_label': is_fraud,     # ground truth (for monitoring only)
        'features':       features
    }


def connect_producer(retries: int = 10, delay: int = 3) -> KafkaProducer:
    """Retry connection — Kafka takes a few seconds to start."""
    for attempt in range(retries):
        try:
            producer = KafkaProducer(
                bootstrap_servers = KAFKA_BROKER,
                value_serializer  = lambda v: json.dumps(v).encode('utf-8'),
                acks              = 'all',       # wait for broker confirmation
                retries           = 3,
            )
            print(f"✅ Connected to Kafka at {KAFKA_BROKER}")
            return producer
        except NoBrokersAvailable:
            print(f"⏳ Kafka not ready, retrying {attempt+1}/{retries}...")
            time.sleep(delay)
    raise RuntimeError("Could not connect to Kafka after retries")


def main():
    producer = connect_producer()
    sent     = 0
    fraud_sent = 0

    print(f"📤 Producing to topic '{TOPIC}' at {TRANSACTIONS_PER_SECOND} tx/sec")
    print("   Press Ctrl+C to stop\n")

    try:
        while True:
            # Inject ~1% fraud rate (realistic)
            is_fraud = random.random() < 0.01

            txn = generate_transaction(is_fraud=is_fraud)
            producer.send(TOPIC, value=txn)
            sent += 1

            if is_fraud:
                fraud_sent += 1
                print(f"🚨 FRAUD tx sent  | id={txn['transaction_id']} | amount_log={txn['features']['Amount_log']}")
            else:
                if sent % 20 == 0:   # print every 20th normal tx to avoid spam
                    print(f"✅ Normal tx #{sent} | id={txn['transaction_id']}")

            time.sleep(1 / TRANSACTIONS_PER_SECOND)

    except KeyboardInterrupt:
        print(f"\n⛔ Stopped. Sent {sent} transactions ({fraud_sent} fraud).")
        producer.flush()
        producer.close()


if __name__ == "__main__":
    main()
