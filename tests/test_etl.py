"""Tests unitaires du pipeline ETL & feature engineering (src/etl_features.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.etl_features import engineer_features, get_engineered_feature_names


def _make_sample_timeseries(n_hours: int = 36) -> pd.DataFrame:
    """Crée une série temporelle synthétique avec quelques valeurs manquantes."""
    ts = pd.date_range("2026-07-01 00:00:00", periods=n_hours, freq="h", tz="UTC")
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "equipment_id": "PUMP-SLURRY-01",
            "equipment_type": "Pompe Slurry",
            "site": "Khouribga",
            "operating_hours": np.arange(1000, 1000 + n_hours, dtype=float),
            "temperature_c": np.linspace(60.0, 82.0, n_hours),
            "vibration_mms": np.linspace(3.0, 7.5, n_hours),
            "pressure_bar": np.linspace(11.5, 9.5, n_hours),
            "motor_current_a": np.linspace(180.0, 220.0, n_hours),
            "water_flow_m3h": np.full(n_hours, 400.0),
            "power_kw": np.linspace(300.0, 380.0, n_hours),
            "ambient_temp_c": np.full(n_hours, 26.0),
            "failure_within_24h": [0] * (n_hours - 6) + [1] * 6,
        }
    )
    df.loc[5, "temperature_c"] = np.nan
    df.loc[10, "vibration_mms"] = np.nan
    # Inversion volontaire pour vérifier le tri chronologique
    return df.iloc[::-1].reset_index(drop=True)


def test_etl_creates_rolling_lags_and_ratios_without_nans() -> None:
    """Le pipeline génère toutes les features attendues sans aucun NaN."""
    raw = _make_sample_timeseries(36)
    out = engineer_features(raw, apply_clipping=True)

    expected_cols = get_engineered_feature_names()
    missing = [c for c in expected_cols if c not in out.columns]
    assert missing == [], f"Features manquantes : {missing}"
    assert int(out[expected_cols].isna().sum().sum()) == 0
    assert out["timestamp"].is_monotonic_increasing


def test_etl_efficiency_ratios_formulas() -> None:
    """Vérifie l'exactitude des formules métier eau/énergie et thermique."""
    raw = _make_sample_timeseries(15)
    out = engineer_features(raw, apply_clipping=False)

    row = out.iloc[-1]
    expected_energy_water = row["power_kw"] / (row["water_flow_m3h"] + 1e-5)
    expected_thermal = row["temperature_c"] - row["ambient_temp_c"]
    expected_power_current = row["power_kw"] / (row["motor_current_a"] + 1e-5)

    assert np.isclose(row["energy_per_water_m3"], expected_energy_water, atol=1e-4)
    assert np.isclose(row["thermal_delta"], expected_thermal, atol=1e-4)
    assert np.isclose(row["power_per_current"], expected_power_current, atol=1e-4)


def test_etl_causal_rolling_window() -> None:
    """La moyenne glissante 6h ne doit jamais utiliser de valeurs futures."""
    raw = _make_sample_timeseries(20)
    out = engineer_features(raw, apply_clipping=False)
    # Sur l'indice 0, la moyenne glissante 6h doit égaler exactement la valeur à t=0
    assert np.isclose(out.loc[0, "temperature_c_roll_mean_6h"], out.loc[0, "temperature_c"], atol=1e-4)
    # Sur l'indice 6, elle doit égaler la moyenne des indices 1..6 inclus
    expected_mean = out.loc[1:6, "temperature_c"].mean()
    assert np.isclose(out.loc[6, "temperature_c_roll_mean_6h"], expected_mean, atol=1e-4)
