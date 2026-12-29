"""Tableau de bord opérationnel Streamlit — Maintenance Prédictive & Énergie OCP."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import (  # noqa: E402
    CRITICAL_THRESHOLD,
    DATA_PROCESSED_PATH,
    DRIFT_REPORT_PATH,
    ENERGY_MODEL_PATH,
    EQUIPMENT_CATALOG,
    EXPLAINABILITY_REPORT_PATH,
    FAILURE_MODEL_PATH,
    METRICS_REPORT_PATH,
    REFERENCE_STATS_PATH,
    SITES,
    WARNING_THRESHOLD,
)
from src.etl_features import build_single_inference_frame  # noqa: E402
from src.explain import classify_criticality, explain_prediction  # noqa: E402

st.set_page_config(
    page_title="OCP — Maintenance Prédictive & Efficience",
    page_icon="🏭",
    layout="wide",
)


@st.cache_data(ttl=300)
def load_dataset() -> pd.DataFrame:
    """Charge le jeu de données enrichi."""
    df = pd.read_csv(DATA_PROCESSED_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp")


@st.cache_resource
def load_models() -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Charge les modèles sérialisés et les statistiques de référence."""
    failure_art = joblib.load(FAILURE_MODEL_PATH)
    energy_art = joblib.load(ENERGY_MODEL_PATH)
    with REFERENCE_STATS_PATH.open("r", encoding="utf-8") as f:
        ref_stats = json.load(f)
    return failure_art, energy_art, ref_stats


def load_json(path: Path) -> Dict[str, Any]:
    """Charge un rapport JSON si présent."""
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    """Point d'entrée de l'interface superviseur."""
    st.title("OCP — Maintenance Prédictive & Efficience Eau / Énergie")
    st.caption(
        "Supervision industrielle multi-sites (Khouribga, Benguerir, Jorf Lasfar) — "
        "Anticipation des pannes à 24h et détection de dérives de consommation."
    )

    if not (DATA_PROCESSED_PATH.exists() and FAILURE_MODEL_PATH.exists() and ENERGY_MODEL_PATH.exists()):
        st.error(
            "Les données enrichies ou les modèles ne sont pas disponibles. "
            "Exécutez le pipeline (`generate_sensor_data.py`, `validate_data.py`, "
            "`etl_features.py`, `train_models.py`)."
        )
        return

    df = load_dataset()
    failure_art, energy_art, ref_stats = load_models()
    metrics = load_json(METRICS_REPORT_PATH)
    drift = load_json(DRIFT_REPORT_PATH)
    explain_summary = load_json(EXPLAINABILITY_REPORT_PATH)

    # Filtres barre latérale
    st.sidebar.header("Filtres opérationnels")
    selected_site = st.sidebar.selectbox("Site industriel", ["Tous"] + SITES)
    filtered_df = df if selected_site == "Tous" else df[df["site"] == selected_site]

    available_eq = sorted(filtered_df["equipment_id"].unique().tolist())
    selected_eq = st.sidebar.selectbox("Équipement", ["Tous"] + available_eq)
    if selected_eq != "Tous":
        filtered_df = filtered_df[filtered_df["equipment_id"] == selected_eq]

    # Scoring rapide sur la fenêtre affichée (dernières 48h par défaut pour la réactivité)
    latest_per_eq = filtered_df.sort_values("timestamp").groupby("equipment_id", as_index=False).tail(1)
    model_cols = list(failure_art["numeric_columns"]) + list(failure_art["categorical_columns"])
    energy_cols = list(energy_art["features"])

    eq_probas = failure_art["model"].predict_proba(latest_per_eq[model_cols])[:, 1]
    eq_energy_preds = energy_art["model"].predict(latest_per_eq[energy_cols])

    predicted_failure_rate = float((eq_probas >= WARNING_THRESHOLD).mean() * 100.0) if len(eq_probas) else 0.0
    critical_count = int((eq_probas >= CRITICAL_THRESHOLD).sum())
    energy_anomalies_recent = int(
        (energy_art["model"].predict(filtered_df.tail(500)[energy_cols]) == -1).sum()
    )

    # Bandeau KPI
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Actifs suivis", int(filtered_df["equipment_id"].nunique()))
    col2.metric("Taux d'actifs en alerte (24h)", f"{predicted_failure_rate:.1f}%")
    col3.metric("Équipements critiques (P1)", critical_count)
    col4.metric("Anomalies eau/énergie (500 derniers relevés)", energy_anomalies_recent)

    st.divider()

    tab_ops, tab_ml, tab_sim = st.tabs(
        ["📈 Tendances capteurs", "📊 Performance & Dérive", "🧪 Simulateur de prédiction"]
    )

    # Onglet 1 : Tendances capteurs
    with tab_ops:
        st.subheader("Évolution temporelle des signaux critiques")
        display_df = filtered_df.tail(1000).copy()
        display_df["timestamp_local"] = display_df["timestamp"].dt.tz_convert(None)

        if selected_eq == "Tous":
            chart_data = (
                display_df.groupby("timestamp_local")[["temperature_c", "vibration_mms", "energy_per_water_m3"]]
                .mean()
            )
        else:
            chart_data = display_df.set_index("timestamp_local")[
                ["temperature_c", "vibration_mms", "energy_per_water_m3"]
            ]

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("**Température palier/moteur (°C)**")
            st.line_chart(chart_data["temperature_c"])
        with c_right:
            st.markdown("**Vibration RMS (mm/s)**")
            st.line_chart(chart_data["vibration_mms"])

        st.markdown("**Efficience énergétique / hydrique (kWh par m³ d'eau)**")
        st.line_chart(chart_data["energy_per_water_m3"])

    # Onglet 2 : Performance modèles & Drift KS
    with tab_ml:
        st.subheader("Synthèse des modèles (validation temporelle stricte 80/20)")
        if metrics:
            sel = metrics.get("selected_model", {})
            tm = sel.get("test_metrics_at_0_50", {})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Modèle sélectionné", sel.get("name", "N/A"))
            m2.metric("ROC-AUC (test)", f"{tm.get('roc_auc', 0.0):.4f}")
            m3.metric("F1-score (test)", f"{tm.get('f1', 0.0):.4f}")
            m4.metric("PR-AUC (test)", f"{tm.get('pr_auc', 0.0):.4f}")

            st.json(metrics.get("energy_anomaly_model", {}))

        if drift:
            st.subheader("Surveillance de dérive statistique (test KS)")
            st.info(f"Statut : **{drift.get('status', 'N/A')}** — {drift.get('recommendation', '')}")
            drift_details = drift.get("details", [])
            if drift_details:
                st.dataframe(pd.DataFrame(drift_details), use_container_width=True)

        if explain_summary:
            st.subheader("Top facteurs globaux du modèle")
            top_feats = explain_summary.get("top_global_features", [])
            if top_feats:
                feat_df = pd.DataFrame(top_feats).set_index("feature")
                st.bar_chart(feat_df["importance"])

    # Onglet 3 : Simulateur interactif
    with tab_sim:
        st.subheader("Simulation de prédiction en direct & recommandation GMAO")
        sim_eq = st.selectbox("Équipement simulé", list(EQUIPMENT_CATALOG.keys()), key="sim_eq")
        sim_site = EQUIPMENT_CATALOG[sim_eq]["site"]
        sim_type = EQUIPMENT_CATALOG[sim_eq]["equipment_type"]
        eq_ref = ref_stats.get("per_equipment", {}).get(sim_eq, {})
        glob_ref = ref_stats.get("global", {})

        def _ref_val(col: str, fallback: float) -> float:
            if col in eq_ref:
                return float(eq_ref[col]["median"])
            if col in glob_ref:
                return float(glob_ref[col]["median"])
            return fallback

        s1, s2, s3 = st.columns(3)
        with s1:
            temp = st.slider("Température (°C)", 20.0, 140.0, _ref_val("temperature_c", 65.0))
            vib = st.slider("Vibration (mm/s)", 0.5, 25.0, _ref_val("vibration_mms", 3.5))
            ambient = st.slider("Température ambiante (°C)", 5.0, 50.0, _ref_val("ambient_temp_c", 27.0))
        with s2:
            press = st.slider("Pression (bar)", 1.0, 25.0, _ref_val("pressure_bar", 9.0))
            current = st.slider("Courant moteur (A)", 30.0, 500.0, _ref_val("motor_current_a", 190.0))
            hours = st.number_input("Heures cumulées", min_value=0.0, max_value=200000.0, value=14500.0)
        with s3:
            water = st.slider("Débit d'eau (m³/h)", 20.0, 900.0, _ref_val("water_flow_m3h", 300.0))
            power = st.slider("Puissance (kW)", 50.0, 1200.0, _ref_val("power_kw", 350.0))

        if st.button("Évaluer le risque", type="primary"):
            medians = {k: _ref_val(k, 0.0) for k in glob_ref}
            reading = {
                "equipment_id": sim_eq,
                "site": sim_site,
                "equipment_type": sim_type,
                "operating_hours": hours,
                "temperature_c": temp,
                "vibration_mms": vib,
                "pressure_bar": press,
                "motor_current_a": current,
                "water_flow_m3h": water,
                "power_kw": power,
                "ambient_temp_c": ambient,
            }
            row_df = build_single_inference_frame(reading, reference_medians=medians)
            proba = float(failure_art["model"].predict_proba(row_df[model_cols])[0, 1])
            energy_flag = int(energy_art["model"].predict(row_df[energy_cols])[0]) == -1
            crit, _ = classify_criticality(proba, energy_flag)
            explanation = explain_prediction(
                row_df=row_df,
                model_artifact=failure_art,
                reference_stats=ref_stats,
                failure_probability=proba,
                energy_anomaly=energy_flag,
            )

            r1, r2, r3 = st.columns(3)
            r1.metric("Probabilité de panne 24h", f"{proba * 100:.1f}%")
            r2.metric("Niveau de criticité", crit)
            r3.metric("Anomalie eau/énergie", "Oui" if energy_flag else "Non")

            st.write(explanation["explanation_text"])
            st.success(f"**Action GMAO recommandée :** {explanation['recommended_action']}")
            st.dataframe(pd.DataFrame(explanation["top_risk_factors"]), use_container_width=True)


if __name__ == "__main__":
    main()
