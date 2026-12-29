"""Simulateur physique réaliste de séries temporelles SCADA / IoT (Groupe OCP).

Génère 10 000 relevés horaires (2 000 h ≈ 83 jours par équipement sur 5 équipements)
incluant cycles de charge, variations climatiques par site, dégradations progressives
pré-panne (12h à 36h), dérives hydriques/énergétiques, bruit capteur, valeurs
manquantes et pics aberrants maîtrisés pour tester le pipeline ETL.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

try:
    from src.config import (
        DATA_RAW_PATH,
        EQUIPMENT_CATALOG,
        N_TOTAL_RECORDS,
        RANDOM_STATE,
        TARGET_COLUMN,
        ensure_directories,
        get_logger,
    )
except ImportError:
    from config import (  # type: ignore[no-redef]
        DATA_RAW_PATH,
        EQUIPMENT_CATALOG,
        N_TOTAL_RECORDS,
        RANDOM_STATE,
        TARGET_COLUMN,
        ensure_directories,
        get_logger,
    )

logger = get_logger(__name__)


@dataclass(frozen=True)
class EquipmentPhysicsProfile:
    """Paramètres physiques nominaux d'un équipement industriel."""

    equipment_id: str
    base_hours: float
    base_temp_c: float
    base_vib_mms: float
    base_pressure_bar: float
    base_current_a: float
    base_water_m3h: float
    base_power_kw: float
    site_ambient_mean_c: float
    site_ambient_amp_c: float
    failure_indices: List[int]
    energy_anomaly_windows: List[tuple[int, int]]


EQUIPMENT_PROFILES: Dict[str, EquipmentPhysicsProfile] = {
    "PUMP-SLURRY-01": EquipmentPhysicsProfile(
        equipment_id="PUMP-SLURRY-01",
        base_hours=14_200.0,
        base_temp_c=64.0,
        base_vib_mms=3.4,
        base_pressure_bar=11.5,
        base_current_a=185.0,
        base_water_m3h=420.0,
        base_power_kw=310.0,
        site_ambient_mean_c=27.0,
        site_ambient_amp_c=7.5,
        failure_indices=[320, 690, 1080, 1460, 1790, 1955],
        energy_anomaly_windows=[(460, 488), (1240, 1265), (1710, 1732)],
    ),
    "CONV-LINE-02": EquipmentPhysicsProfile(
        equipment_id="CONV-LINE-02",
        base_hours=19_800.0,
        base_temp_c=52.0,
        base_vib_mms=2.8,
        base_pressure_bar=6.2,
        base_current_a=140.0,
        base_water_m3h=85.0,
        base_power_kw=215.0,
        site_ambient_mean_c=27.0,
        site_ambient_amp_c=7.5,
        failure_indices=[410, 880, 1340, 1745, 1925],
        energy_anomaly_windows=[(230, 255), (1030, 1055), (1835, 1858)],
    ),
    "CRUSHER-01": EquipmentPhysicsProfile(
        equipment_id="CRUSHER-01",
        base_hours=11_600.0,
        base_temp_c=72.0,
        base_vib_mms=5.1,
        base_pressure_bar=9.8,
        base_current_a=265.0,
        base_water_m3h=145.0,
        base_power_kw=520.0,
        site_ambient_mean_c=29.0,
        site_ambient_amp_c=8.5,
        failure_indices=[280, 640, 1010, 1390, 1715, 1910],
        energy_anomaly_windows=[(520, 545), (1180, 1208), (1660, 1682)],
    ),
    "WASH-UNIT-01": EquipmentPhysicsProfile(
        equipment_id="WASH-UNIT-01",
        base_hours=9_400.0,
        base_temp_c=46.0,
        base_vib_mms=2.4,
        base_pressure_bar=8.0,
        base_current_a=128.0,
        base_water_m3h=610.0,
        base_power_kw=270.0,
        site_ambient_mean_c=29.0,
        site_ambient_amp_c=8.5,
        failure_indices=[370, 790, 1230, 1520, 1765, 1940],
        energy_anomaly_windows=[(190, 218), (940, 970), (1810, 1840)],
    ),
    "MILL-03": EquipmentPhysicsProfile(
        equipment_id="MILL-03",
        base_hours=16_500.0,
        base_temp_c=76.0,
        base_vib_mms=4.5,
        base_pressure_bar=10.4,
        base_current_a=310.0,
        base_water_m3h=260.0,
        base_power_kw=640.0,
        site_ambient_mean_c=22.0,
        site_ambient_amp_c=5.0,
        failure_indices=[350, 750, 1150, 1495, 1780, 1965],
        energy_anomaly_windows=[(580, 608), (1310, 1338), (1865, 1890)],
    ),
}


def simulate_equipment_series(
    profile: EquipmentPhysicsProfile,
    n_hours: int,
    start_time: pd.Timestamp,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Simule les séries horaires SCADA pour un équipement donné.

    Args:
        profile: Profil physique nominal et événements programmés.
        n_hours: Nombre d'heures à simuler.
        start_time: Horodatage de départ UTC.
        rng: Générateur aléatoire NumPy déterministe.

    Returns:
        DataFrame contenant les mesures capteurs et la cible ``failure_within_24h``.
    """
    t = np.arange(n_hours, dtype=float)
    timestamps = pd.date_range(start=start_time, periods=n_hours, freq="h")
    hour_of_day = timestamps.hour.to_numpy(dtype=float)

    # Climat ambiant (cycle diurne + légère évolution saisonnière -> drift réaliste)
    seasonal_shift = 2.8 * (t / n_hours) + 1.5 * np.sin(2.0 * np.pi * t / (24.0 * 30.0))
    ambient_temp_c = (
        profile.site_ambient_mean_c
        + profile.site_ambient_amp_c * np.sin(2.0 * np.pi * (hour_of_day - 9.0) / 24.0)
        + seasonal_shift
        + rng.normal(0.0, 1.1, size=n_hours)
    )

    # Cycle de charge industriel (postes jour/nuit + modulation opérationnelle)
    load_factor = (
        1.0
        + 0.08 * np.sin(2.0 * np.pi * (hour_of_day - 7.0) / 24.0)
        + 0.05 * np.sin(2.0 * np.pi * t / (24.0 * 7.0))
        + rng.normal(0.0, 0.025, size=n_hours)
    )

    # Usure mécanique progressive (légère dérive réaliste entre deux révisions)
    wear_factor = np.zeros(n_hours, dtype=float)
    last_reset = 0
    for f_idx in profile.failure_indices:
        if f_idx >= n_hours:
            continue
        span = max(f_idx - last_reset, 1)
        wear_factor[last_reset:f_idx] = np.linspace(0.0, 0.06, span)
        last_reset = f_idx
    if last_reset < n_hours:
        wear_factor[last_reset:] = np.linspace(0.0, 0.04, n_hours - last_reset)

    operating_hours = profile.base_hours + t

    # Variables nominales + bruit capteur
    temperature_c = (
        profile.base_temp_c
        + 0.32 * (ambient_temp_c - profile.site_ambient_mean_c)
        + 12.0 * (load_factor - 1.0)
        + 55.0 * wear_factor
        + rng.normal(0.0, 1.5, size=n_hours)
    )
    vibration_mms = (
        profile.base_vib_mms
        + 1.1 * (load_factor - 1.0)
        + 16.0 * wear_factor
        + rng.normal(0.0, 0.25, size=n_hours)
    )
    pressure_bar = (
        profile.base_pressure_bar
        + 1.8 * (load_factor - 1.0)
        - 4.5 * wear_factor
        + rng.normal(0.0, 0.28, size=n_hours)
    )
    motor_current_a = (
        profile.base_current_a * load_factor
        + 140.0 * wear_factor
        + rng.normal(0.0, 4.2, size=n_hours)
    )
    water_flow_m3h = (
        profile.base_water_m3h * (0.94 + 0.06 * load_factor)
        + rng.normal(0.0, 0.025 * profile.base_water_m3h, size=n_hours)
    )
    power_kw = (
        profile.base_power_kw * load_factor
        + 210.0 * wear_factor
        + rng.normal(0.0, 0.022 * profile.base_power_kw, size=n_hours)
    )

    # Cible binaire : panne survenant dans les 24h suivantes
    failure_within_24h = np.zeros(n_hours, dtype=int)

    # Dynamique physique de dégradation pré-panne (12h à 36h avant défaillance)
    for f_idx in profile.failure_indices:
        if f_idx >= n_hours:
            continue
        degradation_len = int(rng.integers(14, 36))
        start_deg = max(0, f_idx - degradation_len)
        actual_len = f_idx - start_deg
        ramp = np.linspace(0.05, 1.0, actual_len) ** 1.75

        temperature_c[start_deg:f_idx] += ramp * rng.uniform(14.0, 26.0)
        vibration_mms[start_deg:f_idx] += ramp * rng.uniform(4.2, 8.8)
        motor_current_a[start_deg:f_idx] += ramp * rng.uniform(24.0, 52.0)
        pressure_bar[start_deg:f_idx] -= ramp * rng.uniform(1.4, 3.1)
        power_kw[start_deg:f_idx] += ramp * (profile.base_power_kw * rng.uniform(0.11, 0.23))
        water_flow_m3h[start_deg:f_idx] *= 1.0 - ramp * rng.uniform(0.06, 0.16)

        # Étiquetage strict : 24h précédant la panne
        label_start = max(0, f_idx - 24)
        failure_within_24h[label_start:f_idx] = 1

    # Dérives énergétiques & hydriques indépendantes (encrassement, fuites, surconsommation)
    for start_a, end_a in profile.energy_anomaly_windows:
        if start_a >= n_hours:
            continue
        end_idx = min(end_a, n_hours)
        anomaly_mode = int(rng.integers(0, 2))
        if anomaly_mode == 0:
            # Surconsommation électrique avec débit d'eau normal/réduit (encrassement/friction)
            power_kw[start_a:end_idx] *= rng.uniform(1.26, 1.48)
            motor_current_a[start_a:end_idx] *= rng.uniform(1.18, 1.35)
        else:
            # Fuite ou sur-débit d'eau avec faible efficience hydrique
            water_flow_m3h[start_a:end_idx] *= rng.uniform(1.32, 1.60)
            power_kw[start_a:end_idx] *= rng.uniform(1.10, 1.24)

    # Garantie physique minimale avant injection de bruit extrême
    temperature_c = np.clip(temperature_c, 10.0, 185.0)
    vibration_mms = np.clip(vibration_mms, 0.3, 42.0)
    pressure_bar = np.clip(pressure_bar, 0.6, 36.0)
    motor_current_a = np.clip(motor_current_a, 10.0, 920.0)
    water_flow_m3h = np.clip(water_flow_m3h, 5.0, 1_400.0)
    power_kw = np.clip(power_kw, 15.0, 2_300.0)
    ambient_temp_c = np.clip(ambient_temp_c, 2.0, 52.0)

    # Injection contrôlée d'outliers ponctuels (pics transitoires dans les bornes physiques)
    n_outliers = max(3, int(0.003 * n_hours))
    for arr, factor, cap in (
        (temperature_c, 1.42, 192.0),
        (vibration_mms, 1.75, 45.0),
        (power_kw, 1.38, 2_400.0),
    ):
        outlier_idx = rng.choice(n_hours, size=n_outliers, replace=False)
        arr[outlier_idx] = np.minimum(arr[outlier_idx] * factor, cap)

    meta = EQUIPMENT_CATALOG[profile.equipment_id]
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "equipment_id": profile.equipment_id,
            "equipment_type": meta["equipment_type"],
            "site": meta["site"],
            "operating_hours": np.round(operating_hours, 1),
            "temperature_c": np.round(temperature_c, 2),
            "vibration_mms": np.round(vibration_mms, 3),
            "pressure_bar": np.round(pressure_bar, 2),
            "motor_current_a": np.round(motor_current_a, 2),
            "water_flow_m3h": np.round(water_flow_m3h, 2),
            "power_kw": np.round(power_kw, 2),
            "ambient_temp_c": np.round(ambient_temp_c, 2),
            TARGET_COLUMN: failure_within_24h,
        }
    )

    # Injection volontaire de ~0.8% de valeurs manquantes (test de l'imputation ETL)
    missing_cols = [
        "temperature_c",
        "vibration_mms",
        "pressure_bar",
        "motor_current_a",
        "water_flow_m3h",
        "power_kw",
    ]
    n_missing_per_col = max(2, int(0.008 * n_hours))
    for col in missing_cols:
        miss_idx = rng.choice(np.arange(1, n_hours - 1), size=n_missing_per_col, replace=False)
        df.loc[miss_idx, col] = np.nan

    return df


def generate_dataset(
    output_path: Path = DATA_RAW_PATH,
    total_records: int = N_TOTAL_RECORDS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Génère et sauvegarde le jeu de données multi-équipements complet.

    Args:
        output_path: Chemin de sortie CSV.
        total_records: Nombre total de relevés souhaités (10 000 par défaut).
        random_state: Graine aléatoire pour reproductibilité stricte.

    Returns:
        DataFrame généré trié par horodatage et équipement.
    """
    ensure_directories()
    rng = np.random.default_rng(random_state)
    n_equipments = len(EQUIPMENT_PROFILES)
    n_hours = total_records // n_equipments

    start_time = pd.Timestamp("2026-07-01 00:00:00", tz="UTC")
    frames: List[pd.DataFrame] = []
    for eq_id, profile in EQUIPMENT_PROFILES.items():
        logger.info("Simulation de %s (%d relevés horaires)...", eq_id, n_hours)
        frames.append(simulate_equipment_series(profile, n_hours, start_time, rng))

    full_df = pd.concat(frames, ignore_index=True)
    full_df = full_df.sort_values(["timestamp", "equipment_id"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(output_path, index=False)

    failure_rate = float(full_df[TARGET_COLUMN].mean() * 100.0)
    missing_total = int(full_df.isna().sum().sum())
    logger.info(
        "Jeu brut sauvegardé dans %s | lignes=%d | équipements=%d | taux_panne_24h=%.2f%% | NaN=%d",
        output_path,
        len(full_df),
        n_equipments,
        failure_rate,
        missing_total,
    )
    return full_df


if __name__ == "__main__":
    generate_dataset()
