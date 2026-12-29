"""Surveillance de dérive statistique des capteurs (test de Kolmogorov-Smirnov).

Compare la distribution historique d'entraînement (80% anciens) à la distribution
récente de production/test (20% récents) et émet une recommandation de réentraînement.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from scipy.stats import ks_2samp

try:
    from src.config import (
        DATA_PROCESSED_PATH,
        DRIFT_MONITOR_FEATURES,
        DRIFT_P_VALUE,
        DRIFT_REPORT_PATH,
        TRAIN_RATIO,
        ensure_directories,
        get_logger,
    )
    from src.train_models import temporal_train_test_split
except ImportError:
    from config import (  # type: ignore[no-redef]
        DATA_PROCESSED_PATH,
        DRIFT_MONITOR_FEATURES,
        DRIFT_P_VALUE,
        DRIFT_REPORT_PATH,
        TRAIN_RATIO,
        ensure_directories,
        get_logger,
    )
    from train_models import temporal_train_test_split  # type: ignore[no-redef]

logger = get_logger(__name__)


def compute_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: List[str] | None = None,
    p_value_threshold: float = DRIFT_P_VALUE,
) -> Dict[str, Any]:
    """Compare deux périodes via le test bilatéral de Kolmogorov-Smirnov (KS).

    Args:
        reference_df: Données de référence (période d'entraînement).
        current_df: Données récentes (période de test / production).
        features: Liste des colonnes numériques à surveiller.
        p_value_threshold: Seuil de significativité statistique (0.05 par défaut).

    Returns:
        Rapport structuré de dérive.
    """
    cols = [c for c in (features or DRIFT_MONITOR_FEATURES) if c in reference_df.columns and c in current_df.columns]
    feature_results: List[Dict[str, Any]] = []
    drifted_features: List[str] = []

    for col in cols:
        ref_vals = reference_df[col].dropna().astype(float).to_numpy()
        cur_vals = current_df[col].dropna().astype(float).to_numpy()

        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        is_drifted = bool(p_val < p_value_threshold)
        if is_drifted:
            drifted_features.append(col)

        ref_mean = float(ref_vals.mean())
        cur_mean = float(cur_vals.mean())
        shift_pct = ((cur_mean - ref_mean) / (abs(ref_mean) + 1e-6)) * 100.0

        feature_results.append(
            {
                "feature": col,
                "ks_statistic": round(float(ks_stat), 4),
                "p_value": round(float(p_val), 6),
                "drifted": is_drifted,
                "reference_mean": round(ref_mean, 3),
                "current_mean": round(cur_mean, 3),
                "mean_shift_pct": round(float(shift_pct), 2),
            }
        )

    drift_ratio = len(drifted_features) / max(len(cols), 1)
    if drift_ratio >= 0.40:
        status = "REENTRAINEMENT_RECOMMANDE"
        recommendation = (
            f"Dérive significative détectée sur {len(drifted_features)}/{len(cols)} variables "
            f"({drift_ratio * 100:.0f}%). Planifier un réentraînement incrémental et une revue "
            "de la calibration des capteurs."
        )
    elif drifted_features:
        status = "SURVEILLANCE"
        recommendation = (
            f"Dérive modérée sur {len(drifted_features)}/{len(cols)} variable(s) "
            f"({', '.join(drifted_features)}). Renforcer la surveillance hebdomadaire et vérifier "
            "l'effet saisonnier ou changement de charge."
        )
    else:
        status = "STABLE"
        recommendation = "Aucune dérive statistique significative détectée. Modèles stables."

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "test": "Kolmogorov-Smirnov (2-sample)",
        "p_value_threshold": p_value_threshold,
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "monitored_features_count": len(cols),
        "drifted_features_count": len(drifted_features),
        "drifted_features": drifted_features,
        "status": status,
        "recommendation": recommendation,
        "details": feature_results,
    }


def run_drift_monitoring(
    data_path: Path = DATA_PROCESSED_PATH,
    report_path: Path = DRIFT_REPORT_PATH,
) -> Dict[str, Any]:
    """Charge les features enrichies, calcule la dérive et exporte le rapport JSON."""
    ensure_directories()
    if not data_path.exists():
        raise FileNotFoundError(f"Fichier de features introuvable : {data_path}")

    df = pd.read_csv(data_path)
    train_df, test_df, cutoff_ts = temporal_train_test_split(df, TRAIN_RATIO)
    report = compute_drift_report(train_df, test_df)
    report["cutoff_timestamp"] = cutoff_ts.isoformat()

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(
        "Rapport de dérive sauvegardé dans %s | statut=%s | variables en dérive=%d/%d",
        report_path,
        report["status"],
        report["drifted_features_count"],
        report["monitored_features_count"],
    )
    return report


if __name__ == "__main__":
    run_drift_monitoring()
