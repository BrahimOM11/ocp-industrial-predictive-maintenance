"""Tests unitaires du module de contrôle qualité (src/validate_data.py)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.validate_data import DataValidationError, validate_dataframe


def _make_valid_df() -> pd.DataFrame:
    """Construit un mini jeu de données valide respectant le schéma SCADA."""
    return pd.DataFrame(
        {
            "timestamp": [
                "2026-07-01T00:00:00+00:00",
                "2026-07-01T01:00:00+00:00",
                "2026-07-01T00:00:00+00:00",
            ],
            "equipment_id": ["PUMP-SLURRY-01", "PUMP-SLURRY-01", "CRUSHER-01"],
            "equipment_type": ["Pompe Slurry", "Pompe Slurry", "Concasseur"],
            "site": ["Khouribga", "Khouribga", "Benguerir"],
            "operating_hours": [1000.0, 1001.0, 2000.0],
            "temperature_c": [62.0, 63.5, 71.0],
            "vibration_mms": [3.2, 3.4, 5.0],
            "pressure_bar": [11.2, 11.1, 9.8],
            "motor_current_a": [180.0, 182.0, 260.0],
            "water_flow_m3h": [410.0, 412.0, 145.0],
            "power_kw": [305.0, 308.0, 515.0],
            "ambient_temp_c": [25.0, 25.5, 29.0],
            "failure_within_24h": [0, 0, 1],
        }
    )


def test_valid_dataframe_passes() -> None:
    """Un jeu conforme passe la validation sans erreur."""
    df = _make_valid_df()
    report = validate_dataframe(df, raise_on_error=True)
    assert report["status"] == "PASSED"
    assert report["errors"] == []
    assert report["row_count"] == 3


def test_missing_required_column_fails() -> None:
    """Une colonne obligatoire manquante doit lever DataValidationError."""
    df = _make_valid_df().drop(columns=["vibration_mms"])
    with pytest.raises(DataValidationError, match="Colonnes obligatoires manquantes"):
        validate_dataframe(df, raise_on_error=True)


def test_duplicate_timestamp_equipment_fails() -> None:
    """Un doublon sur (timestamp, equipment_id) doit être rejeté."""
    df = _make_valid_df()
    dup_row = df.iloc[[0]].copy()
    df_dup = pd.concat([df, dup_row], ignore_index=True)
    with pytest.raises(DataValidationError, match="doublon"):
        validate_dataframe(df_dup, raise_on_error=True)


def test_invalid_physical_bounds_fail() -> None:
    """Des valeurs physiques impossibles (courant négatif / température extrême) échouent."""
    df = _make_valid_df()
    df.loc[0, "motor_current_a"] = -25.0
    df.loc[1, "temperature_c"] = 350.0
    with pytest.raises(DataValidationError, match="Bornes physiques violées"):
        validate_dataframe(df, raise_on_error=True)


def test_excessive_missing_rate_fails() -> None:
    """Un taux de valeurs manquantes au-dessus du seuil maximal doit échouer."""
    df = _make_valid_df()
    df.loc[0, "power_kw"] = None
    with pytest.raises(DataValidationError, match="manquantes"):
        validate_dataframe(df, max_missing_rate=0.05, raise_on_error=True)
