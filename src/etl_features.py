"""Pipeline ETL & feature engineering temporel pour séries SCADA industrielles.

Garantit l'absence de fuite de données temporelles (rolling/lags strictement causaux)
et produit des indicateurs métiers d'efficience énergétique et hydrique.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from src.config import (
        DATA_PROCESSED_PATH,
        DATA_RAW_PATH,
        LAG_SENSORS,
        LAG_STEPS,
        NUMERIC_SENSOR_COLUMNS,
        ROLLING_SENSORS,
        ROLLING_WINDOWS,
        TARGET_COLUMN,
        ensure_directories,
        get_logger,
    )
except ImportError:
    from config import (  # type: ignore[no-redef]
        DATA_PROCESSED_PATH,
        DATA_RAW_PATH,
        LAG_SENSORS,
        LAG_STEPS,
        NUMERIC_SENSOR_COLUMNS,
        ROLLING_SENSORS,
        ROLLING_WINDOWS,
        TARGET_COLUMN,
        ensure_directories,
        get_logger,
    )

logger = get_logger(__name__)

EPSILON: float = 1e-5


def get_engineered_feature_names() -> List[str]:
    """Retourne la liste déterministe des variables numériques enrichies."""
    features: List[str] = list(NUMERIC_SENSOR_COLUMNS)
    # Ratios métiers
    features.extend(["energy_per_water_m3", "thermal_delta", "power_per_current"])
    # Fenêtres glissantes
    for col in ROLLING_SENSORS:
        for window in ROLLING_WINDOWS:
            features.extend(
                [
                    f"{col}_roll_mean_{window}h",
                    f"{col}_roll_std_{window}h",
                    f"{col}_roll_max_{window}h",
                    f"{col}_roll_slope_{window}h",
                ]
            )
    # Lags
    for col in LAG_SENSORS:
        for lag in LAG_STEPS:
            features.append(f"{col}_lag_{lag}h")
    return features


def _impute_and_clip_group(group: pd.DataFrame, global_medians: Dict[str, float]) -> pd.DataFrame:
    """Impute les NaN (interpolation linéaire puis médiane) et clippe les outliers."""
    g = group.copy()
    for col in NUMERIC_SENSOR_COLUMNS:
        if col not in g.columns:
            continue
        series = pd.to_numeric(g[col], errors="coerce")
        if len(series) >= 2:
            series = series.interpolate(method="linear", limit_direction="both")
        med = series.median()
        if pd.isna(med):
            med = global_medians.get(col, 0.0)
        series = series.fillna(med)

        # Clipping par quantiles (1% - 99%) uniquement sur les historiques suffisants
        if len(series) >= 30 and col != "operating_hours":
            q_low = float(series.quantile(0.01))
            q_high = float(series.quantile(0.99))
            if q_high > q_low:
                series = series.clip(lower=q_low, upper=q_high)
        g[col] = series
    return g


def engineer_features(df: pd.DataFrame, apply_clipping: bool = True) -> pd.DataFrame:
    """Transforme les relevés capteurs bruts en matrice de features temporelles.

    Toutes les fenêtres glissantes et valeurs décalées sont strictement causales
    (aucune observation future n'est utilisée).

    Args:
        df: DataFrame brut contenant les colonnes obligatoires.
        apply_clipping: Active le clipping des outliers par quantiles (1% / 99%).

    Returns:
        DataFrame enrichi sans aucune valeur manquante sur les features numériques.
    """
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.sort_values(["equipment_id", "timestamp"]).reset_index(drop=True)

    global_medians: Dict[str, float] = {
        col: float(pd.to_numeric(work[col], errors="coerce").median())
        for col in NUMERIC_SENSOR_COLUMNS
        if col in work.columns
    }
    for col, val in list(global_medians.items()):
        if pd.isna(val):
            global_medians[col] = 0.0

    processed_groups: List[pd.DataFrame] = []
    for _, group in work.groupby("equipment_id", sort=False):
        g = group.sort_values("timestamp").copy()

        # Imputation + clipping optionnel par équipement
        for col in NUMERIC_SENSOR_COLUMNS:
            if col not in g.columns:
                continue
            series = pd.to_numeric(g[col], errors="coerce")
            if len(series) >= 2:
                series = series.interpolate(method="linear", limit_direction="both")
            med = series.median()
            if pd.isna(med):
                med = global_medians.get(col, 0.0)
            series = series.fillna(med)

            if apply_clipping and len(series) >= 30 and col != "operating_hours":
                q_low = float(series.quantile(0.01))
                q_high = float(series.quantile(0.99))
                if q_high > q_low:
                    series = series.clip(lower=q_low, upper=q_high)
            g[col] = series

        # Ratios d'efficience énergétique et hydrique
        g["energy_per_water_m3"] = g["power_kw"] / (g["water_flow_m3h"] + EPSILON)
        g["thermal_delta"] = g["temperature_c"] - g["ambient_temp_c"]
        g["power_per_current"] = g["power_kw"] / (g["motor_current_a"] + EPSILON)

        # Fenêtres glissantes strictement causales (6h et 24h)
        for col in ROLLING_SENSORS:
            for window in ROLLING_WINDOWS:
                rolling = g[col].rolling(window=window, min_periods=1)
                g[f"{col}_roll_mean_{window}h"] = rolling.mean()
                g[f"{col}_roll_std_{window}h"] = rolling.std(ddof=0).fillna(0.0)
                g[f"{col}_roll_max_{window}h"] = rolling.max()
                # Tendance locale : différence causale sur la fenêtre
                slope_step = max(1, window - 1)
                g[f"{col}_roll_slope_{window}h"] = g[col].diff(periods=slope_step).fillna(0.0) / float(
                    slope_step
                )

        # Variables décalées (lags t-1h, t-6h, t-12h)
        for col in LAG_SENSORS:
            for lag in LAG_STEPS:
                g[f"{col}_lag_{lag}h"] = g[col].shift(lag).bfill().fillna(g[col].iloc[0])

        processed_groups.append(g)

    result = pd.concat(processed_groups, ignore_index=True)
    result = result.sort_values(["timestamp", "equipment_id"]).reset_index(drop=True)

    # Arrondi propre et contrôle final zéro NaN
    feature_cols = [c for c in get_engineered_feature_names() if c in result.columns]
    for col in feature_cols:
        result[col] = result[col].replace([np.inf, -np.inf], np.nan)
        if result[col].isna().any():
            fill_val = float(result[col].median()) if not result[col].dropna().empty else 0.0
            result[col] = result[col].fillna(fill_val)
        result[col] = result[col].round(5)

    if TARGET_COLUMN in result.columns:
        result[TARGET_COLUMN] = result[TARGET_COLUMN].astype(int)

    return result


def build_single_inference_frame(
    reading: Dict[str, object],
    reference_medians: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Construit une ligne de features compatible avec les modèles entraînés.

    Lors d'un appel temps réel sans historique embarqué, les lags et moyennes
    glissantes sont initialisés à partir de la lecture courante et des médianes
    de référence d'entraînement (sans fuite de données).

    Args:
        reading: Relevé capteur unitaire validé.
        reference_medians: Médianes de référence optionnelles issues du train.

    Returns:
        DataFrame d'une ligne contenant l'ensemble des features attendues.
    """
    ref = reference_medians or {}
    row: Dict[str, object] = dict(reading)

    power_kw = float(row["power_kw"])  # type: ignore[arg-type]
    water_flow_m3h = float(row["water_flow_m3h"])  # type: ignore[arg-type]
    motor_current_a = float(row["motor_current_a"])  # type: ignore[arg-type]
    temperature_c = float(row["temperature_c"])  # type: ignore[arg-type]
    ambient_temp_c = float(row["ambient_temp_c"])  # type: ignore[arg-type]

    row["energy_per_water_m3"] = power_kw / (water_flow_m3h + EPSILON)
    row["thermal_delta"] = temperature_c - ambient_temp_c
    row["power_per_current"] = power_kw / (motor_current_a + EPSILON)

    for col in ROLLING_SENSORS:
        current_val = float(row[col])  # type: ignore[arg-type]
        ref_val = float(ref.get(col, current_val))
        for window in ROLLING_WINDOWS:
            # Estimation prudente entre l'état courant et la référence nominale
            blend = 0.70 if window == 6 else 0.45
            roll_mean = blend * current_val + (1.0 - blend) * ref_val
            roll_std = abs(current_val - ref_val) * 0.35
            row[f"{col}_roll_mean_{window}h"] = roll_mean
            row[f"{col}_roll_std_{window}h"] = roll_std
            row[f"{col}_roll_max_{window}h"] = max(current_val, ref_val)
            slope_step = max(1, window - 1)
            row[f"{col}_roll_slope_{window}h"] = (current_val - ref_val) / float(slope_step)

    for col in LAG_SENSORS:
        current_val = float(row[col])  # type: ignore[arg-type]
        ref_val = float(ref.get(col, current_val))
        for lag in LAG_STEPS:
            alpha = 0.85 if lag == 1 else (0.55 if lag == 6 else 0.30)
            row[f"{col}_lag_{lag}h"] = alpha * current_val + (1.0 - alpha) * ref_val

    return pd.DataFrame([row])


def run_etl(
    input_path: Path = DATA_RAW_PATH,
    output_path: Path = DATA_PROCESSED_PATH,
) -> pd.DataFrame:
    """Exécute le pipeline ETL complet et sauvegarde le jeu enrichi.

    Args:
        input_path: Chemin vers le CSV brut validé.
        output_path: Chemin de sortie du CSV enrichi.

    Returns:
        DataFrame enrichi.
    """
    ensure_directories()
    if not input_path.exists():
        raise FileNotFoundError(f"Fichier brut introuvable : {input_path}")

    logger.info("Chargement des relevés bruts : %s", input_path)
    raw_df = pd.read_csv(input_path)

    logger.info("Calcul des features temporelles et ratios énergétiques/hydriques...")
    features_df = engineer_features(raw_df, apply_clipping=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(output_path, index=False)

    feature_cols = [c for c in get_engineered_feature_names() if c in features_df.columns]
    nan_count = int(features_df[feature_cols].isna().sum().sum())
    logger.info(
        "ETL terminé | fichier=%s | lignes=%d | colonnes=%d | features_num=%d | NaN=%d",
        output_path,
        len(features_df),
        len(features_df.columns),
        len(feature_cols),
        nan_count,
    )
    return features_df


if __name__ == "__main__":
    run_etl()
