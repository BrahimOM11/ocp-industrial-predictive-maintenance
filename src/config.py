"""Configuration centralisée de la plateforme OCP Predictive Maintenance."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Chemins du projet (gestion stricte via pathlib.Path)
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
REPORTS_DIR: Path = DATA_DIR / "reports"
MODELS_DIR: Path = BASE_DIR / "models"
MLRUNS_DIR: Path = BASE_DIR / "mlruns"

DATA_RAW_PATH: Path = DATA_RAW_DIR / "ocp_sensor_data_raw.csv"
DATA_PROCESSED_PATH: Path = DATA_PROCESSED_DIR / "sensor_features.csv"

DATA_QUALITY_REPORT_PATH: Path = REPORTS_DIR / "data_quality_report.json"
METRICS_REPORT_PATH: Path = REPORTS_DIR / "metrics.json"
DRIFT_REPORT_PATH: Path = REPORTS_DIR / "drift_report.json"
EXPLAINABILITY_REPORT_PATH: Path = REPORTS_DIR / "explainability_summary.json"

FAILURE_MODEL_PATH: Path = MODELS_DIR / "failure_model.joblib"
ENERGY_MODEL_PATH: Path = MODELS_DIR / "energy_anomaly_model.joblib"
REFERENCE_STATS_PATH: Path = MODELS_DIR / "reference_stats.json"

# ---------------------------------------------------------------------------
# Paramètres de reproductibilité et seuils métier
# ---------------------------------------------------------------------------
RANDOM_STATE: int = 42
TRAIN_RATIO: float = 0.80
CRITICAL_THRESHOLD: float = 0.75
WARNING_THRESHOLD: float = 0.45
DRIFT_P_VALUE: float = 0.05
MAX_MISSING_RATE: float = 0.05
N_TOTAL_RECORDS: int = 10_000
TARGET_COLUMN: str = "failure_within_24h"
ENERGY_CONTAMINATION: float = 0.05

# ---------------------------------------------------------------------------
# Référentiel des sites et équipements industriels (Groupe OCP)
# ---------------------------------------------------------------------------
SITES: List[str] = ["Khouribga", "Benguerir", "Jorf Lasfar"]

EQUIPMENT_CATALOG: Dict[str, Dict[str, str]] = {
    "PUMP-SLURRY-01": {
        "equipment_type": "Pompe Slurry",
        "site": "Khouribga",
    },
    "CONV-LINE-02": {
        "equipment_type": "Convoyeur",
        "site": "Khouribga",
    },
    "CRUSHER-01": {
        "equipment_type": "Concasseur",
        "site": "Benguerir",
    },
    "WASH-UNIT-01": {
        "equipment_type": "Unité de Lavage",
        "site": "Benguerir",
    },
    "MILL-03": {
        "equipment_type": "Broyeur",
        "site": "Jorf Lasfar",
    },
}

EQUIPMENTS: List[str] = list(EQUIPMENT_CATALOG.keys())

REQUIRED_COLUMNS: List[str] = [
    "timestamp",
    "equipment_id",
    "equipment_type",
    "site",
    "operating_hours",
    "temperature_c",
    "vibration_mms",
    "pressure_bar",
    "motor_current_a",
    "water_flow_m3h",
    "power_kw",
    "ambient_temp_c",
    TARGET_COLUMN,
]

NUMERIC_SENSOR_COLUMNS: List[str] = [
    "operating_hours",
    "temperature_c",
    "vibration_mms",
    "pressure_bar",
    "motor_current_a",
    "water_flow_m3h",
    "power_kw",
    "ambient_temp_c",
]

KEY_SENSORS: List[str] = [
    "temperature_c",
    "vibration_mms",
    "pressure_bar",
    "motor_current_a",
    "water_flow_m3h",
    "power_kw",
]

ROLLING_SENSORS: List[str] = [
    "temperature_c",
    "vibration_mms",
    "motor_current_a",
]

LAG_SENSORS: List[str] = [
    "temperature_c",
    "vibration_mms",
    "motor_current_a",
    "pressure_bar",
    "power_kw",
    "water_flow_m3h",
]

ROLLING_WINDOWS: List[int] = [6, 24]
LAG_STEPS: List[int] = [1, 6, 12]

ENERGY_FEATURES: List[str] = [
    "power_kw",
    "water_flow_m3h",
    "energy_per_water_m3",
    "motor_current_a",
]

DRIFT_MONITOR_FEATURES: List[str] = [
    "temperature_c",
    "vibration_mms",
    "pressure_bar",
    "motor_current_a",
    "water_flow_m3h",
    "power_kw",
    "energy_per_water_m3",
    "thermal_delta",
    "power_per_current",
]

# Bornes physiques réalistes (min, max) pour le contrôle qualité SCADA
PHYSICAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "operating_hours": (0.0, 200_000.0),
    "temperature_c": (0.0, 200.0),
    "vibration_mms": (0.0, 50.0),
    "pressure_bar": (0.0, 40.0),
    "motor_current_a": (0.0, 1_000.0),
    "water_flow_m3h": (0.0, 1_500.0),
    "power_kw": (0.0, 2_500.0),
    "ambient_temp_c": (-5.0, 60.0),
}

# Libellés métiers français pour l'explicabilité technicien
FEATURE_LABELS_FR: Dict[str, str] = {
    "operating_hours": "Heures de fonctionnement cumulées",
    "temperature_c": "Température palier/moteur (°C)",
    "vibration_mms": "Niveau de vibration RMS (mm/s)",
    "pressure_bar": "Pression de ligne (bar)",
    "motor_current_a": "Courant moteur (A)",
    "water_flow_m3h": "Débit d'eau procédé (m³/h)",
    "power_kw": "Puissance électrique appelée (kW)",
    "ambient_temp_c": "Température ambiante (°C)",
    "energy_per_water_m3": "Ratio énergie / eau (kWh/m³)",
    "thermal_delta": "Écart thermique interne-ambiant (°C)",
    "power_per_current": "Puissance par ampère (kW/A)",
}


def ensure_directories() -> None:
    """Crée l'arborescence nécessaire aux données, modèles et rapports."""
    for directory in (DATA_RAW_DIR, DATA_PROCESSED_DIR, REPORTS_DIR, MODELS_DIR, MLRUNS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Retourne un logger structuré et idempotent.

    Args:
        name: Nom du module ou composant.
        level: Niveau de journalisation (INFO par défaut).

    Returns:
        Instance configurée de ``logging.Logger``.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    logger.setLevel(level)
    return logger
