FROM python:3.11-slim

ENV AIRFLOW_HOME=/opt/airflow
ENV PATH="${AIRFLOW_HOME}/.local/bin:${PATH}"

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential \
       gcc \
       libgomp1 \
       libpq-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/airflow
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

RUN mkdir -p /opt/airflow/dags /opt/airflow/logs /opt/airflow/plugins /opt/airflow/artifacts /opt/airflow/data /opt/airflow/monitoring

WORKDIR /opt/airflow
