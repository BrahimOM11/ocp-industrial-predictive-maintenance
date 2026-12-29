"""Contrôle qualité automatisé des données capteurs IoT/SCADA.

Vérifie :
- la présence des colonnes obligatoires ;
- la validité des horodatages ;
- l'absence de doublons sur le couple (timestamp, equipment_id) ;
- le respect des bornes physiques industrielles ;
- la validité binaire de la cible ``failure_within_24h`` ;
- le taux maximal de valeurs manquantes par colonne.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

try:
    from src.config import (
        DATA_QUALITY_REPORT_PATH,
        DATA_RAW_PATH,
        MAX_MISSING_RATE,
        PHYSICAL_BOUNDS,
        REQUIRED_COLUMNS,
        TARGET_COLUMN,
        ensure_directories,
        get_logger,
    )
except ImportError:
    from config import (  # type: ignore[no-redef]
        DATA_QUALITY_REPORT_PATH,
        DATA_RAW_PATH,
        MAX_MISSING_RATE,
        PHYSICAL_BOUNDS,
        REQUIRED_COLUMNS,
        TARGET_COLUMN,
        ensure_directories,
        get_logger,
    )

logger = get_logger(__name__)


class DataValidationError(ValueError):
    """Exception levée lorsqu'une violation critique de qualité est détectée."""


def validate_dataframe(
    df: pd.DataFrame,
    max_missing_rate: float = MAX_MISSING_RATE,
    raise_on_error: bool = True,
) -> Dict[str, Any]:
    """Exécute l'ensemble des règles de contrôle qualité sur un DataFrame capteur.

    Args:
        df: Jeu de données brut à auditer.
        max_missing_rate: Seuil maximal autorisé de valeurs manquantes par colonne.
        raise_on_error: Lève ``DataValidationError`` si au moins une erreur critique existe.

    Returns:
        Dictionnaire structuré décrivant les résultats d'audit.
    """
    errors: List[str] = []
    warnings: List[str] = []
    checks: Dict[str, Any] = {}

    # 1. Non-vide
    row_count = int(len(df))
    checks["row_count"] = row_count
    if row_count == 0:
        errors.append("Le jeu de données est vide (0 ligne).")

    # 2. Colonnes obligatoires
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    checks["missing_columns"] = missing_cols
    if missing_cols:
        errors.append(f"Colonnes obligatoires manquantes : {missing_cols}")

    # Si colonnes critiques absentes ou vide, on arrête les contrôles dépendants
    if errors:
        report = _build_report(
            passed=False,
            row_count=row_count,
            col_count=int(len(df.columns)),
            checks=checks,
            errors=errors,
            warnings=warnings,
        )
        if raise_on_error:
            raise DataValidationError("; ".join(errors))
        return report

    # 3. Validation des horodatages
    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    invalid_ts_count = int(parsed_ts.isna().sum())
    checks["invalid_timestamps"] = invalid_ts_count
    if invalid_ts_count > 0:
        errors.append(f"{invalid_ts_count} horodatage(s) invalide(s) détecté(s).")

    # 4. Doublons sur (timestamp, equipment_id)
    dup_mask = df.duplicated(subset=["timestamp", "equipment_id"], keep=False)
    duplicate_count = int(dup_mask.sum())
    checks["duplicate_key_rows"] = duplicate_count
    if duplicate_count > 0:
        errors.append(
            f"{duplicate_count} ligne(s) en doublon sur le couple (timestamp, equipment_id)."
        )

    # 5. Taux de valeurs manquantes par colonne
    missing_rates: Dict[str, float] = {}
    high_missing_cols: Dict[str, float] = {}
    for col in REQUIRED_COLUMNS:
        rate = float(df[col].isna().mean())
        missing_rates[col] = round(rate, 5)
        if rate > max_missing_rate:
            high_missing_cols[col] = round(rate, 5)
        elif rate > 0.0:
            warnings.append(
                f"Colonne '{col}' contient {rate * 100:.2f}% de valeurs manquantes (imputation ETL requise)."
            )
    checks["missing_rates"] = missing_rates
    checks["columns_above_missing_threshold"] = high_missing_cols
    if high_missing_cols:
        errors.append(
            f"Taux de valeurs manquantes supérieur à {max_missing_rate * 100:.1f}% : {high_missing_cols}"
        )

    # 6. Bornes physiques réalistes
    bound_violations: Dict[str, Dict[str, Any]] = {}
    for col, (low, high) in PHYSICAL_BOUNDS.items():
        if col not in df.columns:
            continue
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        non_null = numeric_series.dropna()
        out_low = int((non_null < low).sum())
        out_high = int((non_null > high).sum())
        if out_low > 0 or out_high > 0:
            bound_violations[col] = {
                "expected_range": [low, high],
                "below_min": out_low,
                "above_max": out_high,
                "observed_min": round(float(non_null.min()), 4) if len(non_null) else None,
                "observed_max": round(float(non_null.max()), 4) if len(non_null) else None,
            }
            errors.append(
                f"Bornes physiques violées pour '{col}' (attendu [{low}, {high}]) : "
                f"{out_low} sous le min, {out_high} au-dessus du max."
            )
    checks["physical_bound_violations"] = bound_violations

    # 7. Intégrité de la cible
    valid_target_values = {0, 1}
    target_non_null = df[TARGET_COLUMN].dropna()
    invalid_targets = sorted(set(target_non_null.unique().tolist()) - valid_target_values)
    checks["target_distribution"] = {
        str(k): int(v) for k, v in target_non_null.value_counts().sort_index().items()
    }
    if invalid_targets:
        errors.append(
            f"Valeurs invalides dans '{TARGET_COLUMN}' : {invalid_targets} (attendu 0 ou 1)."
        )

    # 8. Statistiques descriptives de couverture
    checks["equipments_count"] = int(df["equipment_id"].nunique())
    checks["sites"] = sorted(df["site"].dropna().unique().tolist())
    if invalid_ts_count == 0:
        checks["time_range"] = {
            "start": parsed_ts.min().isoformat(),
            "end": parsed_ts.max().isoformat(),
        }

    passed = len(errors) == 0
    report = _build_report(
        passed=passed,
        row_count=row_count,
        col_count=int(len(df.columns)),
        checks=checks,
        errors=errors,
        warnings=warnings,
    )

    if not passed and raise_on_error:
        raise DataValidationError("; ".join(errors))
    return report


def _build_report(
    passed: bool,
    row_count: int,
    col_count: int,
    checks: Dict[str, Any],
    errors: List[str],
    warnings: List[str],
) -> Dict[str, Any]:
    """Assemble le rapport JSON de qualité."""
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASSED" if passed else "FAILED",
        "row_count": row_count,
        "column_count": col_count,
        "checks": checks,
        "warnings": warnings,
        "errors": errors,
    }


def run_validation(
    input_path: Path = DATA_RAW_PATH,
    report_path: Path = DATA_QUALITY_REPORT_PATH,
    raise_on_error: bool = True,
) -> Dict[str, Any]:
    """Charge le CSV brut, lance la validation et écrit le rapport JSON.

    Args:
        input_path: Chemin vers le fichier CSV brut.
        report_path: Chemin de sortie du rapport qualité JSON.
        raise_on_error: Si True, lève une exception en cas de violation critique.

    Returns:
        Rapport qualité JSON sous forme de dictionnaire.
    """
    ensure_directories()
    if not input_path.exists():
        raise FileNotFoundError(f"Fichier source introuvable : {input_path}")

    logger.info("Lecture des données brutes : %s", input_path)
    df = pd.read_csv(input_path)

    report = validate_dataframe(df, raise_on_error=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(
        "Rapport qualité écrit dans %s | statut=%s | erreurs=%d | avertissements=%d",
        report_path,
        report["status"],
        len(report["errors"]),
        len(report["warnings"]),
    )

    if report["status"] != "PASSED" and raise_on_error:
        raise DataValidationError("; ".join(report["errors"]))
    return report


if __name__ == "__main__":
    run_validation()
