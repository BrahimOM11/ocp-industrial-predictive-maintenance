# ==============================================================================
# OCP Industrial Predictive Maintenance & Energy Anomaly Detection
# Image unique légère (Python 3.11) servant l'API FastAPI ou le Dashboard
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dépendances système minimales pour numpy / scipy / scikit-learn / curl healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src/ ./src/
COPY dashboard/ ./dashboard/
COPY data/ ./data/
COPY models/ ./models/

# Génération/entraînement de secours si les artefacts ne sont pas fournis
RUN if [ ! -f /app/models/failure_model.joblib ]; then \
        python src/generate_sensor_data.py && \
        python src/validate_data.py && \
        python src/etl_features.py && \
        python src/train_models.py && \
        python src/drift_monitor.py; \
    fi

EXPOSE 8000 8501

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
