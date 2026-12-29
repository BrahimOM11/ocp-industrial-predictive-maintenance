"""Entraînement, calibration, tracking MLflow et sauvegarde du double moteur ML.

1. Moteur supervisé (Maintenance prédictive 24h) :
   - Séparation temporelle stricte 80/20 (zéro fuite de données).
   - Comparaison LogisticRegression (baseline) vs RandomForestClassifier (balanced).
   - Sélection sur ROC-AUC (tie-break F1-score) + calibration sigmoïde temporelle.
2. Moteur non supervisé (Efficience Eau & Énergie) :
   - IsolationForest sur power_kw, water_flow_m3h, energy_per_water_m3, motor_current_a.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from src.config import (
        CRITICAL_THRESHOLD,
        DATA_PROCESSED_PATH,
        ENERGY_CONTAMINATION,
        ENERGY_FEATURES,
        ENERGY_MODEL_PATH,
        EXPLAINABILITY_REPORT_PATH,
        FAILURE_MODEL_PATH,
        METRICS_REPORT_PATH,
        MLRUNS_DIR,
        RANDOM_STATE,
        REFERENCE_STATS_PATH,
        TARGET_COLUMN,
        TRAIN_RATIO,
        WARNING_THRESHOLD,
        ensure_directories,
        get_logger,
    )
    from src.etl_features import get_engineered_feature_names
    from src.explain import explain_prediction, extract_global_feature_importances
except ImportError:
    from config import (  # type: ignore[no-redef]
        CRITICAL_THRESHOLD,
        DATA_PROCESSED_PATH,
        ENERGY_CONTAMINATION,
        ENERGY_FEATURES,
        ENERGY_MODEL_PATH,
        EXPLAINABILITY_REPORT_PATH,
        FAILURE_MODEL_PATH,
        METRICS_REPORT_PATH,
        MLRUNS_DIR,
        RANDOM_STATE,
        REFERENCE_STATS_PATH,
        TARGET_COLUMN,
        TRAIN_RATIO,
        WARNING_THRESHOLD,
        ensure_directories,
        get_logger,
    )
    from etl_features import get_engineered_feature_names  # type: ignore[no-redef]
    from explain import (  # type: ignore[no-redef]
        explain_prediction,
        extract_global_feature_importances,
    )

logger = get_logger(__name__)

CATEGORICAL_COLUMNS: List[str] = ["equipment_id", "site"]
MLFLOW_EXPERIMENT_NAME: str = "ocp-industrial-predictive-maintenance"


def temporal_train_test_split(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Découpe le jeu de données de manière strictement chronologique.

    Tous les relevés antérieurs ou égaux au timestamp de coupure vont dans
    ``train`` ; tous les relevés strictement postérieurs vont dans ``test``.

    Args:
        df: DataFrame enrichi contenant la colonne ``timestamp``.
        train_ratio: Proportion temporelle d'entraînement (0.80 par défaut).

    Returns:
        Tuple ``(train_df, test_df, cutoff_timestamp)``.
    """
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work = work.sort_values(["timestamp", "equipment_id"]).reset_index(drop=True)

    unique_ts = work["timestamp"].sort_values().unique()
    cutoff_idx = max(1, min(len(unique_ts) - 2, int(len(unique_ts) * train_ratio)))
    cutoff_ts = pd.Timestamp(unique_ts[cutoff_idx])

    train_df = work[work["timestamp"] <= cutoff_ts].reset_index(drop=True)
    test_df = work[work["timestamp"] > cutoff_ts].reset_index(drop=True)
    return train_df, test_df, cutoff_ts


def _compute_reference_stats(
    train_df: pd.DataFrame,
    numeric_cols: List[str],
) -> Dict[str, Any]:
    """Calcule les médianes et échelles robustes (IQR/std) sur le jeu d'entraînement."""
    global_stats: Dict[str, Dict[str, float]] = {}
    for col in numeric_cols:
        series = train_df[col].astype(float)
        median = float(series.median())
        iqr = float(series.quantile(0.75) - series.quantile(0.25))
        std = float(series.std())
        scale = iqr if iqr > 1e-6 else (std if std > 1e-6 else 1.0)
        global_stats[col] = {
            "median": round(median, 5),
            "std": round(std, 5),
            "iqr": round(iqr, 5),
            "scale": round(scale, 5),
            "p05": round(float(series.quantile(0.05)), 5),
            "p95": round(float(series.quantile(0.95)), 5),
        }

    per_equipment: Dict[str, Dict[str, Dict[str, float]]] = {}
    for eq_id, eq_group in train_df.groupby("equipment_id"):
        eq_stats: Dict[str, Dict[str, float]] = {}
        for col in numeric_cols:
            series = eq_group[col].astype(float)
            median = float(series.median())
            iqr = float(series.quantile(0.75) - series.quantile(0.25))
            std = float(series.std())
            scale = iqr if iqr > 1e-6 else (std if std > 1e-6 else 1.0)
            eq_stats[col] = {
                "median": round(median, 5),
                "std": round(std, 5),
                "iqr": round(iqr, 5),
                "scale": round(scale, 5),
            }
        per_equipment[str(eq_id)] = eq_stats

    return {"global": global_stats, "per_equipment": per_equipment}


def _evaluate_binary_classifier(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Calcule l'ensemble des métriques de classification binaire."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "threshold": threshold,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def _build_preprocessor(numeric_cols: List[str]) -> ColumnTransformer:
    """Construit le préprocesseur mixte numérique + catégoriel."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLUMNS),
        ],
        remainder="drop",
    )


def _log_model_safely(model: Any, model_name: str) -> None:
    """Journalise un modèle sklearn dans MLflow de façon compatible MLflow 2.x/3.x."""
    trusted_types = [
        "sklearn.calibration._CalibratedClassifier",
        "sklearn.calibration._SigmoidCalibration",
        "sklearn.model_selection._split.TimeSeriesSplit",
        "sklearn.tree._tree.Tree",
    ]
    try:
        mlflow.sklearn.log_model(
            sk_model=model,
            name=model_name,
            skops_trusted_types=trusted_types,
        )
    except TypeError:
        try:
            mlflow.sklearn.log_model(sk_model=model, name=model_name)
        except TypeError:
            mlflow.sklearn.log_model(sk_model=model, artifact_path=model_name)


def train_pipeline(data_path: Path = DATA_PROCESSED_PATH) -> Dict[str, Any]:
    """Exécute le pipeline complet d'entraînement, évaluation, tracking et export.

    Args:
        data_path: Chemin vers ``sensor_features.csv``.

    Returns:
        Dictionnaire des métriques finales sauvegardé dans ``metrics.json``.
    """
    ensure_directories()
    if not data_path.exists():
        raise FileNotFoundError(f"Fichier de features introuvable : {data_path}")

    logger.info("Chargement du dataset enrichi : %s", data_path)
    df = pd.read_csv(data_path)

    numeric_cols = [c for c in get_engineered_feature_names() if c in df.columns]
    train_df, test_df, cutoff_ts = temporal_train_test_split(df, TRAIN_RATIO)

    logger.info(
        "Split temporel strict (80/20) | cutoff=%s | train=%d (positifs=%.2f%%) | test=%d (positifs=%.2f%%)",
        cutoff_ts.isoformat(),
        len(train_df),
        train_df[TARGET_COLUMN].mean() * 100.0,
        len(test_df),
        test_df[TARGET_COLUMN].mean() * 100.0,
    )

    X_train = train_df[numeric_cols + CATEGORICAL_COLUMNS]
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=int)
    X_test = test_df[numeric_cols + CATEGORICAL_COLUMNS]
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=int)

    # Statistiques de référence apprises uniquement sur TRAIN (zéro leakage)
    reference_stats = _compute_reference_stats(train_df, numeric_cols)

    # Configuration MLflow locale (URI file:/// compatible Windows)
    mlflow.set_tracking_uri(MLRUNS_DIR.resolve().as_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    # Candidats supervisés
    candidates: Dict[str, Pipeline] = {
        "logistic_regression_baseline": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(numeric_cols)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest_balanced": Pipeline(
            steps=[
                ("preprocessor", _build_preprocessor(numeric_cols)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=12,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    candidate_results: Dict[str, Dict[str, Any]] = {}
    fitted_candidates: Dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        with mlflow.start_run(run_name=name):
            logger.info("Entraînement du modèle candidat : %s", name)
            pipe.fit(X_train, y_train)
            proba_test = pipe.predict_proba(X_test)[:, 1]
            eval_metrics = _evaluate_binary_classifier(y_test, proba_test, threshold=0.50)

            mlflow.log_params(
                {
                    "model_name": name,
                    "train_rows": len(train_df),
                    "test_rows": len(test_df),
                    "n_numeric_features": len(numeric_cols),
                    "split_strategy": "chronological_80_20",
                    "random_state": RANDOM_STATE,
                }
            )
            mlflow.log_metrics(
                {
                    k: float(v)
                    for k, v in eval_metrics.items()
                    if isinstance(v, (int, float)) and k != "threshold"
                }
            )
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp_cm:
                json.dump(eval_metrics["confusion_matrix"], tmp_cm, indent=2)
                tmp_cm_path = Path(tmp_cm.name)
            try:
                mlflow.log_artifact(str(tmp_cm_path), artifact_path="confusion_matrix")
            finally:
                tmp_cm_path.unlink(missing_ok=True)
            candidate_results[name] = eval_metrics
            fitted_candidates[name] = pipe
            logger.info(
                "%s | ROC-AUC=%.4f | PR-AUC=%.4f | F1=%.4f | Recall=%.4f | Precision=%.4f",
                name,
                eval_metrics["roc_auc"],
                eval_metrics["pr_auc"],
                eval_metrics["f1"],
                eval_metrics["recall"],
                eval_metrics["precision"],
            )

    # Sélection du meilleur modèle selon ROC-AUC (puis F1-score)
    best_name = max(
        candidate_results.keys(),
        key=lambda k: (candidate_results[k]["roc_auc"], candidate_results[k]["f1"]),
    )
    best_uncalibrated = fitted_candidates[best_name]
    logger.info("Modèle sélectionné : %s", best_name)

    # Calibration temporelle stricte (TimeSeriesSplit) pour fiabiliser les probabilités
    tscv = TimeSeriesSplit(n_splits=3)
    calibrated_model = CalibratedClassifierCV(
        estimator=candidates[best_name],
        method="sigmoid",
        cv=tscv,
    )
    calibrated_model.fit(X_train, y_train)
    cal_proba_test = calibrated_model.predict_proba(X_test)[:, 1]
    cal_metrics = _evaluate_binary_classifier(y_test, cal_proba_test, threshold=0.50)

    # Évaluation également au seuil opérationnel WARNING_THRESHOLD (0.45)
    cal_metrics_warning = _evaluate_binary_classifier(
        y_test, cal_proba_test, threshold=WARNING_THRESHOLD
    )

    # Modèle 2 : IsolationForest (détection d'anomalies eau & énergie)
    energy_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "isolation_forest",
                IsolationForest(
                    n_estimators=200,
                    contamination=ENERGY_CONTAMINATION,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    energy_pipeline.fit(train_df[ENERGY_FEATURES])
    energy_preds_test = energy_pipeline.predict(test_df[ENERGY_FEATURES])
    energy_scores_test = energy_pipeline.decision_function(test_df[ENERGY_FEATURES])
    anomaly_mask = energy_preds_test == -1
    energy_metrics: Dict[str, Any] = {
        "features": ENERGY_FEATURES,
        "contamination_config": ENERGY_CONTAMINATION,
        "test_samples": int(len(test_df)),
        "anomalies_detected": int(anomaly_mask.sum()),
        "anomaly_rate_pct": round(float(anomaly_mask.mean() * 100.0), 2),
        "mean_decision_score": round(float(energy_scores_test.mean()), 4),
        "min_decision_score": round(float(energy_scores_test.min()), 4),
    }

    # Sauvegarde du modèle sélectionné + métadonnées
    temp_artifact = {
        "model": calibrated_model,
        "uncalibrated_model": best_uncalibrated,
        "model_name": best_name,
        "calibrated": True,
        "numeric_columns": numeric_cols,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "warning_threshold": WARNING_THRESHOLD,
        "critical_threshold": CRITICAL_THRESHOLD,
    }
    global_importances = extract_global_feature_importances(
        {"model": best_uncalibrated, "numeric_columns": numeric_cols}
    )
    temp_artifact["global_importances"] = global_importances

    energy_artifact = {
        "model": energy_pipeline,
        "features": ENERGY_FEATURES,
        "contamination": ENERGY_CONTAMINATION,
    }

    # Run MLflow final de production
    with mlflow.start_run(run_name=f"production_{best_name}_calibrated"):
        mlflow.log_params(
            {
                "selected_model": best_name,
                "calibration_method": "sigmoid_timeseries_split_3",
                "warning_threshold": WARNING_THRESHOLD,
                "critical_threshold": CRITICAL_THRESHOLD,
                "energy_model": "IsolationForest",
                "energy_contamination": ENERGY_CONTAMINATION,
                "cutoff_timestamp": cutoff_ts.isoformat(),
                "random_state": RANDOM_STATE,
            }
        )
        mlflow.log_metrics(
            {
                f"prod_{k}": float(v)
                for k, v in cal_metrics.items()
                if isinstance(v, (int, float)) and k != "threshold"
            }
        )
        mlflow.log_metrics(
            {
                "energy_anomaly_rate_pct": energy_metrics["anomaly_rate_pct"],
                "energy_anomalies_detected": float(energy_metrics["anomalies_detected"]),
            }
        )
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp_cm:
            json.dump(cal_metrics["confusion_matrix"], tmp_cm, indent=2)
            tmp_cm_path = Path(tmp_cm.name)
        try:
            mlflow.log_artifact(str(tmp_cm_path), artifact_path="confusion_matrix")
        finally:
            tmp_cm_path.unlink(missing_ok=True)
        _log_model_safely(calibrated_model, "failure_model_calibrated")
        _log_model_safely(energy_pipeline, "energy_anomaly_model")

    # Export des artefacts sur disque
    joblib.dump(temp_artifact, FAILURE_MODEL_PATH)
    joblib.dump(energy_artifact, ENERGY_MODEL_PATH)
    with REFERENCE_STATS_PATH.open("w", encoding="utf-8") as f:
        json.dump(reference_stats, f, indent=2, ensure_ascii=False)

    # Synthèse d'explicabilité (top 15 variables + exemple d'alerte critique)
    top_global = sorted(global_importances.items(), key=lambda x: x[1], reverse=True)[:15]
    highest_risk_idx = int(np.argmax(cal_proba_test))
    sample_row = test_df.iloc[[highest_risk_idx]]
    sample_energy_flag = bool(anomaly_mask[highest_risk_idx])
    sample_explanation = explain_prediction(
        row_df=sample_row,
        model_artifact=temp_artifact,
        reference_stats=reference_stats,
        failure_probability=float(cal_proba_test[highest_risk_idx]),
        energy_anomaly=sample_energy_flag,
    )
    explain_summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "method": sample_explanation["method"],
        "selected_model": best_name,
        "top_global_features": [
            {"feature": name, "importance": round(float(score), 5)} for name, score in top_global
        ],
        "sample_high_risk_alert": {
            "timestamp": str(sample_row["timestamp"].iloc[0]),
            "equipment_id": str(sample_row["equipment_id"].iloc[0]),
            "site": str(sample_row["site"].iloc[0]),
            "failure_probability_pct": round(float(cal_proba_test[highest_risk_idx] * 100.0), 2),
            "energy_anomaly_flag": sample_energy_flag,
            **sample_explanation,
        },
    }
    with EXPLAINABILITY_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(explain_summary, f, indent=2, ensure_ascii=False)

    # Rapport JSON complet des métriques
    metrics_report: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "split": {
            "strategy": "chronological_80_20",
            "cutoff_timestamp": cutoff_ts.isoformat(),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_positive_rate_pct": round(float(y_train.mean() * 100.0), 2),
            "test_positive_rate_pct": round(float(y_test.mean() * 100.0), 2),
        },
        "candidates": candidate_results,
        "selected_model": {
            "name": best_name,
            "calibrated": True,
            "calibration_method": "sigmoid (TimeSeriesSplit=3)",
            "n_numeric_features": len(numeric_cols),
            "test_metrics_at_0_50": cal_metrics,
            "test_metrics_at_warning_threshold": cal_metrics_warning,
        },
        "energy_anomaly_model": {
            "name": "IsolationForest",
            **energy_metrics,
        },
        "thresholds": {
            "warning": WARNING_THRESHOLD,
            "critical": CRITICAL_THRESHOLD,
        },
        "mlflow": {
            "experiment_name": MLFLOW_EXPERIMENT_NAME,
            "tracking_uri": str(MLRUNS_DIR.relative_to(MLRUNS_DIR.parent)),
        },
    }
    with METRICS_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(metrics_report, f, indent=2, ensure_ascii=False)

    logger.info(
        "Modèle final calibré (%s) | ROC-AUC=%.4f | PR-AUC=%.4f | F1=%.4f | Brier=%.4f",
        best_name,
        cal_metrics["roc_auc"],
        cal_metrics["pr_auc"],
        cal_metrics["f1"],
        cal_metrics["brier_score"],
    )
    logger.info(
        "IsolationForest énergie/eau | anomalies test=%d (%.2f%%)",
        energy_metrics["anomalies_detected"],
        energy_metrics["anomaly_rate_pct"],
    )
    logger.info(
        "Artefacts exportés : %s, %s, %s",
        FAILURE_MODEL_PATH,
        ENERGY_MODEL_PATH,
        METRICS_REPORT_PATH,
    )
    return metrics_report


if __name__ == "__main__":
    train_pipeline()
