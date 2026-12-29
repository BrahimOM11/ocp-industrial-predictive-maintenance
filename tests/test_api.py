"""Tests d'intégration des endpoints FastAPI (src/api.py)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import MODEL_STATE, app, load_artifacts


@pytest.fixture(scope="module")
def client() -> TestClient:
    """Client FastAPI avec chargement complet des artefacts via lifespan."""
    with TestClient(app) as test_client:
        yield test_client


def _sample_reading(degraded: bool = False) -> dict:
    """Construit un payload de test réaliste (normal ou dégradé)."""
    if degraded:
        return {
            "equipment_id": "PUMP-SLURRY-01",
            "site": "Khouribga",
            "operating_hours": 14850.0,
            "temperature_c": 91.5,
            "vibration_mms": 11.4,
            "pressure_bar": 8.4,
            "motor_current_a": 238.0,
            "water_flow_m3h": 345.0,
            "power_kw": 412.0,
            "ambient_temp_c": 30.0,
        }
    return {
        "equipment_id": "PUMP-SLURRY-01",
        "site": "Khouribga",
        "operating_hours": 14250.0,
        "temperature_c": 63.5,
        "vibration_mms": 3.3,
        "pressure_bar": 11.5,
        "motor_current_a": 184.0,
        "water_flow_m3h": 420.0,
        "power_kw": 309.0,
        "ambient_temp_c": 27.0,
    }


def test_health_endpoint(client: TestClient) -> None:
    """GET /health retourne HTTP 200 et les modèles chargés."""
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True


def test_metrics_endpoint(client: TestClient) -> None:
    """GET /metrics expose les métriques d'entraînement."""
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert "selected_model" in body
    assert "energy_anomaly_model" in body


def test_predict_maintenance_normal_and_degraded(client: TestClient) -> None:
    """POST /predict-maintenance distingue un état nominal d'un état dégradé."""
    res_norm = client.post("/predict-maintenance", json=_sample_reading(degraded=False))
    res_deg = client.post("/predict-maintenance", json=_sample_reading(degraded=True))

    assert res_norm.status_code == 200
    assert res_deg.status_code == 200

    body_norm = res_norm.json()
    body_deg = res_deg.json()

    assert body_norm["equipment_id"] == "PUMP-SLURRY-01"
    assert body_norm["site"] == "Khouribga"
    assert body_deg["failure_probability_pct"] > body_norm["failure_probability_pct"]
    assert len(body_deg["top_risk_factors"]) == 3
    assert body_deg["recommended_action"]
    assert body_deg["criticality_level"] in {"Normal", "Vigilance", "Critique"}


def test_predict_batch_endpoint(client: TestClient) -> None:
    """POST /predict-batch analyse plusieurs relevés simultanément."""
    payload = {
        "readings": [
            _sample_reading(degraded=False),
            _sample_reading(degraded=True),
        ]
    }
    response = client.post("/predict-batch", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["total_analyzed"] == 2
    assert len(body["predictions"]) == 2


def test_predict_invalid_payload_returns_422(client: TestClient) -> None:
    """Une donnée physique invalide (courant négatif) doit être rejetée en HTTP 422."""
    bad_payload = _sample_reading(degraded=False)
    bad_payload["motor_current_a"] = -15.0
    response = client.post("/predict-maintenance", json=bad_payload)
    assert response.status_code == 422


def test_predict_returns_503_when_models_unloaded(client: TestClient) -> None:
    """Si les modèles sont déchargés, le scoring doit retourner HTTP 503."""
    original_state = dict(MODEL_STATE)
    try:
        MODEL_STATE["loaded"] = False
        response = client.post("/predict-maintenance", json=_sample_reading(degraded=False))
        assert response.status_code == 503
    finally:
        MODEL_STATE.update(original_state)
        if not MODEL_STATE["loaded"]:
            load_artifacts()
