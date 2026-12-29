"""API REST FastAPI de production pour la maintenance prédictive OCP.

Endpoints :
- ``GET /health`` : état du service et des artefacts modèles chargés.
- ``GET /metrics`` : dernières métriques d'entraînement (``metrics.json``).
- ``POST /predict-maintenance`` : scoring unitaire + explicabilité + action GMAO.
- ``POST /predict-batch`` : scoring simultané d'une liste de relevés capteurs.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Literal, Optional

import joblib
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

try:
    from src.config import (
        ENERGY_MODEL_PATH,
        EQUIPMENT_CATALOG,
        FAILURE_MODEL_PATH,
        METRICS_REPORT_PATH,
        REFERENCE_STATS_PATH,
        get_logger,
    )
    from src.etl_features import build_single_inference_frame
    from src.explain import classify_criticality, explain_prediction
except ImportError:
    from config import (  # type: ignore[no-redef]
        ENERGY_MODEL_PATH,
        EQUIPMENT_CATALOG,
        FAILURE_MODEL_PATH,
        METRICS_REPORT_PATH,
        REFERENCE_STATS_PATH,
        get_logger,
    )
    from etl_features import build_single_inference_frame  # type: ignore[no-redef]
    from explain import classify_criticality, explain_prediction  # type: ignore[no-redef]

logger = get_logger(__name__)

MODEL_STATE: Dict[str, Any] = {
    "failure_artifact": None,
    "energy_artifact": None,
    "reference_stats": None,
    "loaded": False,
}


def load_artifacts() -> None:
    """Charge les modèles entraînés et les statistiques de référence en mémoire."""
    if not (FAILURE_MODEL_PATH.exists() and ENERGY_MODEL_PATH.exists() and REFERENCE_STATS_PATH.exists()):
        logger.warning(
            "Artefacts modèles incomplets dans %s. Exécuter src/train_models.py.",
            FAILURE_MODEL_PATH.parent,
        )
        MODEL_STATE["loaded"] = False
        MODEL_STATE["failure_artifact"] = None
        MODEL_STATE["energy_artifact"] = None
        MODEL_STATE["reference_stats"] = None
        return

    MODEL_STATE["failure_artifact"] = joblib.load(FAILURE_MODEL_PATH)
    MODEL_STATE["energy_artifact"] = joblib.load(ENERGY_MODEL_PATH)
    with REFERENCE_STATS_PATH.open("r", encoding="utf-8") as f:
        MODEL_STATE["reference_stats"] = json.load(f)
    MODEL_STATE["loaded"] = True
    logger.info(
        "Modèles chargés avec succès (%s + IsolationForest).",
        MODEL_STATE["failure_artifact"]["model_name"],
    )


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Cycle de vie FastAPI : préchargement des modèles au démarrage."""
    load_artifacts()
    yield
    logger.info("Arrêt propre de l'API OCP Predictive Maintenance.")


app = FastAPI(
    title="OCP Industrial Predictive Maintenance API",
    description=(
        "API de scoring temps réel pour la prévention des pannes à 24h et la détection "
        "d'anomalies énergétiques/hydriques sur les sites de Khouribga, Benguerir et Jorf Lasfar."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Schémas Pydantic stricts
# ---------------------------------------------------------------------------
class SensorReading(BaseModel):
    """Relevé capteur horaire SCADA validé."""

    equipment_id: str = Field(..., min_length=2, max_length=64, examples=["PUMP-SLURRY-01"])
    site: Optional[Literal["Khouribga", "Benguerir", "Jorf Lasfar"]] = Field(
        default=None,
        examples=["Khouribga"],
    )
    equipment_type: Optional[str] = Field(default=None, examples=["Pompe Slurry"])
    operating_hours: float = Field(..., ge=0.0, le=200_000.0, examples=[14520.0])
    temperature_c: float = Field(..., ge=0.0, le=200.0, examples=[84.5])
    vibration_mms: float = Field(..., ge=0.0, le=50.0, examples=[9.2])
    pressure_bar: float = Field(..., ge=0.0, le=40.0, examples=[9.1])
    motor_current_a: float = Field(..., ge=0.0, le=1_000.0, examples=[224.0])
    water_flow_m3h: float = Field(..., ge=0.0, le=1_500.0, examples=[380.0])
    power_kw: float = Field(..., ge=0.0, le=2_500.0, examples=[372.0])
    ambient_temp_c: float = Field(..., ge=-5.0, le=60.0, examples=[31.0])


class RiskFactor(BaseModel):
    """Facteur explicatif contribuant au score de risque."""

    feature: str
    label_fr: str
    value: float
    reference_median: float
    impact_score: float
    direction: Literal["hausse", "baisse"]


class PredictionResponse(BaseModel):
    """Réponse détaillée d'analyse de maintenance et d'efficience eau/énergie."""

    equipment_id: str
    site: str
    failure_probability_pct: float
    energy_anomaly_flag: bool
    criticality_level: Literal["Normal", "Vigilance", "Critique"]
    top_risk_factors: List[RiskFactor]
    explanation_text: str
    recommended_action: str


class BatchPredictionRequest(BaseModel):
    """Requête d'inférence groupée."""

    readings: List[SensorReading] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Réponse d'inférence groupée avec synthèse opérationnelle."""

    total_analyzed: int
    critical_count: int
    warning_count: int
    energy_anomaly_count: int
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    """État de santé de l'API."""

    status: Literal["ok", "degraded"]
    models_loaded: bool
    failure_model: Optional[str] = None
    energy_model: Optional[str] = None


def _ensure_models_loaded() -> None:
    """Lève une HTTP 503 si les modèles ne sont pas disponibles."""
    if not MODEL_STATE["loaded"]:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modèles ML non chargés. Veuillez exécuter l'entraînement avant le scoring.",
        )


def _score_single_reading(reading: SensorReading) -> PredictionResponse:
    """Effectue le scoring complet (panne + énergie + explicabilité) d'un relevé."""
    failure_artifact = MODEL_STATE["failure_artifact"]
    energy_artifact = MODEL_STATE["energy_artifact"]
    reference_stats = MODEL_STATE["reference_stats"]

    catalog_entry = EQUIPMENT_CATALOG.get(reading.equipment_id, {})
    resolved_site = reading.site or catalog_entry.get("site", "Khouribga")
    resolved_type = reading.equipment_type or catalog_entry.get("equipment_type", "Équipement Industriel")

    eq_ref_stats = reference_stats.get("per_equipment", {}).get(reading.equipment_id, {})
    global_ref_stats = reference_stats.get("global", {})
    ref_medians: Dict[str, float] = {}
    for col, stat in global_ref_stats.items():
        if col in eq_ref_stats:
            ref_medians[col] = float(eq_ref_stats[col]["median"])
        else:
            ref_medians[col] = float(stat["median"])

    payload = reading.model_dump()
    payload["site"] = resolved_site
    payload["equipment_type"] = resolved_type

    row_df = build_single_inference_frame(payload, reference_medians=ref_medians)

    model_cols = list(failure_artifact["numeric_columns"]) + list(failure_artifact["categorical_columns"])
    failure_proba = float(failure_artifact["model"].predict_proba(row_df[model_cols])[0, 1])

    energy_cols = list(energy_artifact["features"])
    energy_pred = int(energy_artifact["model"].predict(row_df[energy_cols])[0])
    energy_anomaly = energy_pred == -1

    criticality, _ = classify_criticality(failure_proba, energy_anomaly)
    explanation = explain_prediction(
        row_df=row_df,
        model_artifact=failure_artifact,
        reference_stats=reference_stats,
        failure_probability=failure_proba,
        energy_anomaly=energy_anomaly,
        top_k=3,
    )

    return PredictionResponse(
        equipment_id=reading.equipment_id,
        site=resolved_site,
        failure_probability_pct=round(failure_proba * 100.0, 2),
        energy_anomaly_flag=energy_anomaly,
        criticality_level=criticality,  # type: ignore[arg-type]
        top_risk_factors=[RiskFactor(**factor) for factor in explanation["top_risk_factors"]],
        explanation_text=explanation["explanation_text"],
        recommended_action=explanation["recommended_action"],
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["Système"])
def health_check() -> HealthResponse:
    """Vérifie la disponibilité de l'API et le chargement des modèles."""
    loaded = bool(MODEL_STATE["loaded"])
    failure_name = (
        MODEL_STATE["failure_artifact"]["model_name"]
        if loaded and MODEL_STATE["failure_artifact"]
        else None
    )
    return HealthResponse(
        status="ok" if loaded else "degraded",
        models_loaded=loaded,
        failure_model=failure_name,
        energy_model="IsolationForest" if loaded else None,
    )


@app.get("/metrics", tags=["Monitoring"])
def get_metrics() -> Dict[str, Any]:
    """Retourne les dernières métriques d'entraînement enregistrées."""
    if not METRICS_REPORT_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Rapport de métriques indisponible. Exécuter src/train_models.py.",
        )
    with METRICS_REPORT_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/predict-maintenance", response_model=PredictionResponse, tags=["Scoring"])
def predict_maintenance(reading: SensorReading) -> PredictionResponse:
    """Analyse un relevé capteur unique et retourne le risque de panne + action GMAO."""
    _ensure_models_loaded()
    return _score_single_reading(reading)


@app.post("/predict-batch", response_model=BatchPredictionResponse, tags=["Scoring"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    """Analyse simultanément une liste de relevés capteurs."""
    _ensure_models_loaded()
    results = [_score_single_reading(r) for r in payload.readings]
    return BatchPredictionResponse(
        total_analyzed=len(results),
        critical_count=sum(1 for r in results if r.criticality_level == "Critique"),
        warning_count=sum(1 for r in results if r.criticality_level == "Vigilance"),
        energy_anomaly_count=sum(1 for r in results if r.energy_anomaly_flag),
        predictions=results,
    )
