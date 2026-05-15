"""
Transaction Consumer
Reads transactions from Kafka, calls the fraud detection API,
logs results and prints alerts for flagged fraud.

Run locally (after producer.py is running):
    pip install kafka-python requests
    python kafka/consumer.py

Flow:
    Kafka topic: transactions → consumer reads → POST /predict → log result
"""

import json
import time
import requests
import logging
from datetime import datetime
from collections import deque
from kafka import KafkaConsumer
from kafka.errors import NoBrokersAvailable

# ── Config ───────────────────────────────────────────────────────
KAFKA_BROKER  = "localhost:9092"      # "kafka:9092" inside Docker
TOPIC         = "transactions"
GROUP_ID      = "fraud-detection-group"
API_URL       = "http://localhost:8000/predict"   # FastAPI endpoint

# ── Logging ──────────────────────────────────────────────────────
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ── Stats tracker ─────────────────────────────────────────────────
class StreamStats:
    """Tracks rolling stats over the last 100 transactions."""
    def __init__(self, window: int = 100):
        self.window        = window
        self.total         = 0
        self.fraud_flagged = 0
        self.latencies     = deque(maxlen=window)
        self.errors        = 0
        self.start_time    = time.time()

    def record(self, is_fraud: bool, latency_ms: float):
        self.total += 1
        if is_fraud:
            self.fraud_flagged += 1
        self.latencies.append(latency_ms)

    def summary(self) -> str:
        elapsed   = time.time() - self.start_time
        tps       = self.total / elapsed if elapsed > 0 else 0
        avg_lat   = sum(self.latencies) / len(self.latencies) if self.latencies else 0
        fraud_pct = (self.fraud_flagged / self.total * 100) if self.total > 0 else 0
        return (
            f"processed={self.total} | "
            f"fraud={self.fraud_flagged} ({fraud_pct:.1f}%) | "
            f"avg_latency={avg_lat:.1f}ms | "
            f"throughput={tps:.1f} tx/s | "
            f"errors={self.errors}"
        )


def call_fraud_api(features: dict) -> dict | None:
    """POST transaction features to FastAPI and return prediction."""
    try:
        start    = time.time()
        response = requests.post(API_URL, json=features, timeout=5)
        latency  = (time.time() - start) * 1000

        if response.status_code == 200:
            result             = response.json()
            result['latency_ms'] = round(latency, 2)
            return result
        else:
            logger.error(f"API error {response.status_code}: {response.text[:200]}")
            return None
    except requests.exceptions.ConnectionError:
        logger.error(f"Cannot reach API at {API_URL} — is fraud-api running?")
        return None
    except requests.exceptions.Timeout:
        logger.error("API timeout (>5s)")
        return None


def connect_consumer(retries: int = 10, delay: int = 3) -> KafkaConsumer:
    """Retry until Kafka is ready."""
    for attempt in range(retries):
        try:
            consumer = KafkaConsumer(
                TOPIC,
                bootstrap_servers  = KAFKA_BROKER,
                group_id           = GROUP_ID,
                value_deserializer = lambda m: json.loads(m.decode('utf-8')),
                auto_offset_reset  = 'latest',    # only new messages
                enable_auto_commit = True,
                consumer_timeout_ms= -1,        # don't block forever
            )
            logger.info(f"✅ Connected to Kafka | topic={TOPIC} | group={GROUP_ID}")
            return consumer
        except NoBrokersAvailable:
            logger.warning(f"Kafka not ready, retrying {attempt+1}/{retries}...")
            time.sleep(delay)
    raise RuntimeError("Could not connect to Kafka")


def main():
    consumer = connect_consumer()
    stats    = StreamStats()

    logger.info(f"🎧 Listening for transactions on topic '{TOPIC}'...")
    logger.info(f"   Sending each to {API_URL}")
    logger.info("   Press Ctrl+C to stop\n")

    try:
        for message in consumer:
            txn = message.value

            txn_id       = txn.get('transaction_id', 'unknown')
            features     = txn.get('features', {})
            ground_truth = txn.get('is_fraud_label', None)  # from producer

            if not features:
                logger.warning(f"Empty features in message: {txn_id}")
                continue

            # ── Call the fraud detection API ──────────────────────
            result = call_fraud_api(features)

            if result is None:
                stats.errors += 1
                continue

            is_fraud   = result['is_fraud']
            prob       = result['fraud_probability']
            confidence = result['confidence']
            latency    = result['latency_ms']

            stats.record(is_fraud, latency)

            # ── Log result ────────────────────────────────────────
            if is_fraud:
                # 🚨 Alert for flagged fraud
                logger.warning(
                    f"🚨 FRAUD DETECTED | "
                    f"id={txn_id} | "
                    f"prob={prob:.4f} | "
                    f"confidence={confidence} | "
                    f"latency={latency}ms | "
                    f"ground_truth={ground_truth}"
                )
            else:
                # Only log every 10th normal transaction
                if stats.total % 10 == 0:
                    logger.info(
                        f"✅ Normal | "
                        f"prob={prob:.4f} | "
                        f"latency={latency}ms"
                    )

            # ── Print rolling stats every 50 transactions ─────────
            if stats.total % 50 == 0:
                logger.info(f"📊 Stats | {stats.summary()}")

    except KeyboardInterrupt:
        logger.info(f"\n⛔ Consumer stopped.")
        logger.info(f"📊 Final stats | {stats.summary()}")
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
