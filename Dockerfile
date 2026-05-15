FROM python:3.11-slim

LABEL maintainer="fraud-detection-platform"

RUN apt-get update && apt-get install -y \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-api.txt .

RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir numpy pandas joblib scikit-learn==1.6.1
RUN pip install --no-cache-dir lightgbm==4.3.0
RUN pip install --no-cache-dir fastapi==0.111.0 "uvicorn[standard]==0.29.0" pydantic==1.10.17

COPY api/ ./api/
COPY artifacts/ ./artifacts/

ENV ARTIFACTS_DIR=/app/artifacts
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]