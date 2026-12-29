"""Module d'explicabilité métier pour les alertes de maintenance prédictive.

Identifie les 3 principaux facteurs contributeurs à une prédiction individuelle
via SHAP (si installé) ou via une attribution locale pondérée par les importances
du modèle et l'écart normalisé à la médiane de référence de l'équipement.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import shap  # type: ignore[import-untyped]

    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    SHAP_AVAILABLE = False

try:
    from src.config import (
        CRITICAL_THRESHOLD,
        FEATURE_LABELS_FR,
        WARNING_THRESHOLD,
        get_logger,
    )
except ImportError:
    from config import (  # type: ignore[no-redef]
        CRITICAL_THRESHOLD,
        FEATURE_LABELS_FR,
        WARNING_THRESHOLD,
        get_logger,
    )

logger = get_logger(__name__)


def _human_label(feature_name: str) -> str:
    """Convertit un nom de variable technique en libellé lisible pour un technicien."""
    if feature_name in FEATURE_LABELS_FR:
        return FEATURE_LABELS_FR[feature_name]

    for suffix, desc in (
        ("_roll_mean_6h", "moyenne glissante 6h"),
        ("_roll_std_6h", "instabilité (écart-type) 6h"),
        ("_roll_max_6h", "pic maximal 6h"),
        ("_roll_slope_6h", "tendance d'évolution 6h"),
        ("_roll_mean_24h", "moyenne glissante 24h"),
        ("_roll_std_24h", "instabilité (écart-type) 24h"),
        ("_roll_max_24h", "pic maximal 24h"),
        ("_roll_slope_24h", "tendance d'évolution 24h"),
        ("_lag_1h", "valeur à t-1h"),
        ("_lag_6h", "valeur à t-6h"),
        ("_lag_12h", "valeur à t-12h"),
    ):
        if feature_name.endswith(suffix):
            base = feature_name[: -len(suffix)]
            base_label = FEATURE_LABELS_FR.get(base, base)
            return f"{base_label} ({desc})"
    return feature_name


def extract_global_feature_importances(
    model_artifact: Dict[str, Any],
) -> Dict[str, float]:
    """Extrait l'importance globale des variables numériques depuis le pipeline entraîné.

    Args:
        model_artifact: Bundle sauvegardé contenant le modèle et les colonnes.

    Returns:
        Dictionnaire {feature_name: importance_normalisée}.
    """
    pipeline = model_artifact["model"]
    numeric_cols: List[str] = list(model_artifact["numeric_columns"])

    # Remonter à l'estimateur sous-jacent si encapsulé dans CalibratedClassifierCV
    base_pipeline = pipeline
    if hasattr(pipeline, "calibrated_classifiers_") and pipeline.calibrated_classifiers_:
        base_pipeline = pipeline.calibrated_classifiers_[0].estimator

    importances: Optional[np.ndarray] = None
    feature_names: List[str] = []

    if hasattr(base_pipeline, "named_steps"):
        pre = base_pipeline.named_steps.get("preprocessor")
        clf = base_pipeline.named_steps.get("classifier")
        if pre is not None and hasattr(pre, "get_feature_names_out"):
            feature_names = [str(n) for n in pre.get_feature_names_out()]
        if clf is not None:
            if hasattr(clf, "feature_importances_"):
                importances = np.abs(np.asarray(clf.feature_importances_, dtype=float))
            elif hasattr(clf, "coef_"):
                importances = np.abs(np.asarray(clf.coef_[0], dtype=float))

    if importances is None or len(importances) != len(feature_names):
        equal_weight = 1.0 / max(len(numeric_cols), 1)
        return {col: equal_weight for col in numeric_cols}

    # Agrégation des importances uniquement sur les variables numériques connues
    agg: Dict[str, float] = {}
    for raw_name, score in zip(feature_names, importances):
        clean_name = raw_name.replace("num__", "").replace("cat__", "")
        if clean_name in numeric_cols:
            agg[clean_name] = agg.get(clean_name, 0.0) + float(score)

    total = sum(agg.values()) or 1.0
    return {col: round(agg.get(col, 0.0) / total, 6) for col in numeric_cols}


def _try_shap_contributions(
    model_artifact: Dict[str, Any],
    row_df: pd.DataFrame,
    numeric_cols: List[str],
) -> Optional[Dict[str, float]]:
    """Calcule les valeurs SHAP locales si la bibliothèque est disponible."""
    if not SHAP_AVAILABLE or shap is None:
        return None
    try:
        pipeline = model_artifact["model"]
        base_pipeline = pipeline
        if hasattr(pipeline, "calibrated_classifiers_") and pipeline.calibrated_classifiers_:
            base_pipeline = pipeline.calibrated_classifiers_[0].estimator

        pre = base_pipeline.named_steps["preprocessor"]
        clf = base_pipeline.named_steps["classifier"]
        transformed = pre.transform(row_df)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        feature_names = [str(n) for n in pre.get_feature_names_out()]
        if hasattr(clf, "feature_importances_"):
            explainer = shap.TreeExplainer(clf)
            shap_vals = explainer.shap_values(transformed)
            if isinstance(shap_vals, list):
                vals = np.asarray(shap_vals[-1])[0]
            elif np.ndim(shap_vals) == 3:
                vals = np.asarray(shap_vals)[0, :, -1]
            else:
                vals = np.asarray(shap_vals)[0]
        elif hasattr(clf, "coef_"):
            # Approximation linéaire exacte pour éviter un background lourd
            vals = np.asarray(clf.coef_[0], dtype=float) * np.asarray(transformed[0], dtype=float)
        else:
            return None

        contrib: Dict[str, float] = {}
        for raw_name, val in zip(feature_names, vals):
            clean = raw_name.replace("num__", "").replace("cat__", "")
            if clean in numeric_cols:
                contrib[clean] = float(val)
        return contrib if contrib else None
    except Exception as exc:  # pragma: no cover - fallback volontaire
        logger.debug("Fallback local activé (SHAP indisponible/inapplicable) : %s", exc)
        return None


def classify_criticality(probability: float, energy_anomaly: bool = False) -> Tuple[str, str]:
    """Détermine le niveau de criticité métier et le code d'action GMAO.

    Args:
        probability: Probabilité de panne sous 24h entre 0 et 1.
        energy_anomaly: Indique si une anomalie eau/énergie est active.

    Returns:
        Tuple ``(criticality_level, gmao_priority)``.
    """
    if probability >= CRITICAL_THRESHOLD:
        return "Critique", "P1 — Intervention immédiate (< 4h)"
    if probability >= WARNING_THRESHOLD or energy_anomaly:
        return "Vigilance", "P2 — Inspection planifiée (< 24h)"
    return "Normal", "P3 — Surveillance standard"


def build_gmao_recommendation(
    equipment_id: str,
    criticality: str,
    top_factors: List[Dict[str, Any]],
    energy_anomaly: bool,
) -> str:
    """Rédige une recommandation GMAO concrète et priorisée pour l'équipe terrain."""
    primary_label = top_factors[0]["label_fr"] if top_factors else "paramètres capteurs"
    energy_note = (
        " Contrôler également le circuit hydrique/électrique (dérive de consommation détectée : "
        "vérifier vannes, fuites, encrassement ou facteur de charge)."
        if energy_anomaly
        else ""
    )

    if criticality == "Critique":
        return (
            f"[OT-P1 URGENT] Planifier un arrêt contrôlé de {equipment_id} sous 4h. "
            f"Inspecter en priorité : {primary_label} (vérification paliers, alignement, "
            f"lubrification et serrage électrique).{energy_note}"
        )
    if criticality == "Vigilance":
        return (
            f"[OT-P2 PREVENTIF] Programmer une ronde technique ciblée sur {equipment_id} sous 24h. "
            f"Analyser la tendance de : {primary_label} et confirmer par mesure vibratoire/thermographique."
            f"{energy_note}"
        )
    return (
        f"[SURVEILLANCE-P3] Maintenir {equipment_id} en exploitation nominale. "
        f"Poursuivre le suivi automatique SCADA (facteur principal observé : {primary_label})."
    )


def explain_prediction(
    row_df: pd.DataFrame,
    model_artifact: Dict[str, Any],
    reference_stats: Dict[str, Any],
    failure_probability: float,
    energy_anomaly: bool = False,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Explique une prédiction unitaire et génère un texte clair pour un technicien.

    Args:
        row_df: DataFrame d'une seule ligne contenant les features du relevé.
        model_artifact: Artefact modèle chargé depuis ``failure_model.joblib``.
        reference_stats: Statistiques de référence (globales et par équipement).
        failure_probability: Probabilité calibrée de panne à 24h (0 à 1).
        energy_anomaly: Drapeau d'anomalie eau/énergie.
        top_k: Nombre de facteurs principaux retournés (3 par défaut).

    Returns:
        Dictionnaire contenant ``method``, ``top_risk_factors``, ``explanation_text``
        et ``recommended_action``.
    """
    numeric_cols: List[str] = list(model_artifact["numeric_columns"])
    equipment_id = str(row_df["equipment_id"].iloc[0]) if "equipment_id" in row_df.columns else "EQUIPEMENT"

    # Choix de la référence par équipement si disponible, sinon globale
    per_eq = reference_stats.get("per_equipment", {}).get(equipment_id, {})
    global_stats = reference_stats.get("global", {})

    shap_scores = _try_shap_contributions(model_artifact, row_df, numeric_cols)
    if shap_scores is not None:
        method = "shap"
        raw_impacts = shap_scores
    else:
        method = "local_feature_impact"
        global_weights = model_artifact.get("global_importances") or extract_global_feature_importances(
            model_artifact
        )
        raw_impacts = {}
        for col in numeric_cols:
            if col not in row_df.columns or col == "operating_hours":
                continue
            val = float(row_df[col].iloc[0])
            stat = per_eq.get(col) or global_stats.get(col) or {"median": val, "scale": 1.0}
            median = float(stat["median"])
            scale = max(float(stat.get("scale", 1.0)), 1e-3)
            z_dev = np.clip((val - median) / scale, -5.0, 5.0)
            weight = float(global_weights.get(col, 0.01))
            raw_impacts[col] = float(z_dev * weight)

    # Prioriser les variables à fort impact absolu tout en privilégiant les capteurs distincts
    ranked_cols = sorted(raw_impacts.items(), key=lambda item: abs(item[1]), reverse=True)

    selected_factors: List[Dict[str, Any]] = []
    seen_bases: set[str] = set()
    for col, score in ranked_cols:
        if len(selected_factors) >= top_k:
            break
        # Éviter de retourner 3 variantes du même capteur (ex: temp, temp_lag_1h, temp_roll_mean_6h)
        base_name = col.split("_roll_")[0].split("_lag_")[0]
        if base_name in seen_bases and len(ranked_cols) > top_k:
            continue
        seen_bases.add(base_name)

        val = float(row_df[col].iloc[0])
        stat = per_eq.get(col) or global_stats.get(col) or {"median": val}
        median = float(stat["median"])
        delta = val - median
        direction = "hausse" if delta >= 0 else "baisse"
        selected_factors.append(
            {
                "feature": col,
                "label_fr": _human_label(col),
                "value": round(val, 3),
                "reference_median": round(median, 3),
                "impact_score": round(abs(float(score)), 5),
                "direction": direction,
            }
        )

    criticality, _ = classify_criticality(failure_probability, energy_anomaly)
    factors_text = ", ".join(
        f"{f['label_fr']} ({f['direction']} : {f['value']} vs réf. {f['reference_median']})"
        for f in selected_factors
    )
    explanation_text = (
        f"Équipement {equipment_id} évalué à {failure_probability * 100:.1f}% de risque de panne "
        f"sous 24h (niveau {criticality}). Principaux facteurs identifiés : {factors_text}."
    )
    if energy_anomaly:
        explanation_text += (
            " Une dérive atypique de consommation eau/énergie a également été détectée."
        )

    recommended_action = build_gmao_recommendation(
        equipment_id=equipment_id,
        criticality=criticality,
        top_factors=selected_factors,
        energy_anomaly=energy_anomaly,
    )

    return {
        "method": method,
        "top_risk_factors": selected_factors,
        "explanation_text": explanation_text,
        "recommended_action": recommended_action,
    }
