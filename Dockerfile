# Prediction image: Python + Java runtime + PySpark (local mode) + trained model
FROM python:3.10-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/model

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pipeline_utils.py predict.py ./
COPY model/ ./model/

ENTRYPOINT ["python", "predict.py"]
