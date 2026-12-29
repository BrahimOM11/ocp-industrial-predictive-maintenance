# Plateforme Industrielle de Maintenance Prédictive & Détection d'Anomalies Eau / Énergie

Plateforme MLOps de bout en bout conçue selon les enjeux opérationnels du **Groupe OCP** (sites de **Khouribga**, **Benguerir** et **Jorf Lasfar**) pour :

1. **Anticiper les défaillances critiques 24h avant la panne** sur les actifs clés (pompes slurry, convoyeurs, concasseurs, unités de lavage, broyeurs) afin de réduire les arrêts non planifiés.
2. **Détecter les dérives de consommation d'eau et d'énergie** sur les lignes de traitement des phosphates (sobriété hydrique et efficience électrique).
3. **Expliquer chaque alerte aux techniciens terrain** (3 facteurs principaux via SHAP / attribution locale robuste) et générer une **action GMAO priorisée** (`P1`, `P2`, `P3`).

---

## 1. Contexte industriel

Dans l'industrie extractive et chimique du phosphate, un arrêt non planifié d'une pompe slurry, d'un concasseur ou d'un broyeur engendre des pertes de production significatives, des risques sécurité et des surconsommations lors des redémarrages. Parallèlement, le pilotage fin de l'énergie électrique (`kW`) et de l'eau de procédé (`m³/h`) est un levier stratégique majeur pour la performance opérationnelle et environnementale des sites.

| Équipement | Type | Site OCP | Enjeu principal |
| :--- | :--- | :--- | :--- |
| `PUMP-SLURRY-01` | Pompe Slurry | Khouribga | Usure garnitures, cavitation, dérive pression/vibration |
| `CONV-LINE-02` | Convoyeur | Khouribga | Surcharge moteur, échauffement paliers, blocage bande |
| `CRUSHER-01` | Concasseur | Benguerir | Fatigue mécanique, pics de vibration et puissance |
| `WASH-UNIT-01` | Unité de Lavage | Benguerir | Efficience hydrique (`kWh/m³`), encrassement, fuites |
| `MILL-03` | Broyeur | Jorf Lasfar | Échauffement thermique, surconsommation électrique |

---

## 2. Architecture technique

```text
+----------------------------------------------------------------------------------+
|                    COUCHE DONNÉES & INGÉNIERIE DES CAPTEURS                      |
|                                                                                  |
|  [generate_sensor_data.py] ---> data/raw/ocp_sensor_data_raw.csv (10 000 lignes) |
|             |                                                                    |
|             v                                                                    |
|     [validate_data.py]     ---> data/reports/data_quality_report.json (PASSED)   |
|             |                                                                    |
|             v                                                                    |
|      [etl_features.py]     ---> data/processed/sensor_features.csv (53 features) |
|   (Imputation, Clipping Q1-Q99, Lags 1/6/12h, Rolling 6/24h, Ratios Eau/Énergie) |
+----------------------------------------------------------------------------------+
                                      |
                                      v
+----------------------------------------------------------------------------------+
|                     DOUBLE MOTEUR ML & TRACKING MLOPS                            |
|                                                                                  |
|  Split chronologique strict 80% / 20% (Zéro fuite de données)                    |
|    ├── Modèle 1 (Supervisé)    : LogisticRegression vs RandomForest (balanced)   |
|    │                             + Calibration sigmoïde (TimeSeriesSplit=3)      |
|    │                             ---> models/failure_model.joblib                |
|    ├── Modèle 2 (Non supervisé): IsolationForest (eau & énergie)                 |
|    │                             ---> models/energy_anomaly_model.joblib         |
|    ├── Explicabilité           : [explain.py] (SHAP ou fallback local)           |
|    │                             ---> data/reports/explainability_summary.json   |
|    ├── Monitoring de dérive    : [drift_monitor.py] (Test KS bilatéral, α=0.05)  |
|    │                             ---> data/reports/drift_report.json             |
|    └── Tracking MLflow         : Expérience "ocp-industrial-predictive-..."      |
|                                  ---> mlruns/ + data/reports/metrics.json        |
+----------------------------------------------------------------------------------+
                                      |
                                      v
+----------------------------------------------------------------------------------+
|                      SERVING TEMPS RÉEL & SUPERVISION                            |
|                                                                                  |
|  [API REST FastAPI - :8000]                [Dashboard Streamlit - :8501]         |
|   • GET  /health                            • KPIs alertes & anomalies           |
|   • GET  /metrics                           • Filtres site & équipement          |
|   • POST /predict-maintenance               • Tendances capteurs & drift KS      |
|   • POST /predict-batch                     • Simulateur GMAO interactif         |
+----------------------------------------------------------------------------------+
```

---

## 3. Modèles & prévention du Data Leakage

- **Séparation temporelle stricte (80/20)** : coupure au `2026-09-05T16:00:00+00:00`. Les **8 005** relevés les plus anciens constituent le jeu d'entraînement (`5,70%` de positifs) ; les **1 995** relevés les plus récents constituent le jeu de test (`12,03%` de positifs).
- **Features strictement causales** : les fenêtres glissantes (`6h` et `24h` : moyenne, écart-type, max, pente locale) et les lags (`t-1h`, `t-6h`, `t-12h`) n'exploitent jamais de données futures.
- **Ratios métiers** :
  - `energy_per_water_m3 = power_kw / (water_flow_m3h + 1e-5)`
  - `thermal_delta = temperature_c - ambient_temp_c`
  - `power_per_current = power_kw / (motor_current_a + 1e-5)`
- **Préprocessing encapsulé** : `StandardScaler` et `OneHotEncoder(handle_unknown="ignore")` sont intégrés au pipeline `scikit-learn` et ajustés exclusivement sur `train`.
- **Calibration temporelle** : la calibration des probabilités (`CalibratedClassifierCV`, méthode `sigmoid`) repose sur `TimeSeriesSplit(n_splits=3)` afin de respecter l'ordre chronologique.
- **Reproductibilité** : `random_state = 42` sur la simulation, les modèles et la séparation.

---

## 4. Résultats réels obtenus (Validation temporelle stricte)

### 4.1 Moteur supervisé — Prédiction de panne sous 24h

| Modèle | Seuil | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression` (baseline balanced) | `0.50` | 0.9308 | 0.6903 | 0.7708 | 0.7283 | 0.9280 | 0.8350 | 0.0541 |
| `RandomForestClassifier` (balanced) | `0.50` | 0.9644 | 0.9829 | 0.7167 | 0.8289 | 0.9531 | 0.8910 | 0.0309 |
| **`RandomForestClassifier` calibré (sélectionné)** | **`0.50`** | **0.9579** | **0.9875** | **0.6583** | **0.7900** | **0.9571** | **0.8838** | **0.0343** |
| `RandomForestClassifier` calibré (seuil vigilance) | `0.45` | 0.9609 | 0.9880 | 0.6833 | 0.8079 | 0.9571 | 0.8838 | 0.0343 |

**Matrice de confusion sur le jeu de test (1 995 relevés, modèle calibré au seuil `0.50`) :**
- Vrais négatifs (`TN`) : **1 753**
- Faux positifs (`FP`) : **2** (très faible taux de fausses alarmes en exploitation)
- Faux négatifs (`FN`) : **82**
- Vrais positifs (`TP`) : **158**

### 4.2 Moteur non supervisé — Efficience Eau & Énergie (`IsolationForest`)

- Variables surveillées : `power_kw`, `water_flow_m3h`, `energy_per_water_m3`, `motor_current_a`
- Contamination configurée : `5%`
- Anomalies détectées sur la période de test (`1 995` relevés) : **145 anomalies (7,27%)**
- Score moyen de décision : `0.0882` (minimum : `-0.1298`)

### 4.3 Qualité des données & dérive statistique (test KS)

- **Audit qualité** (`data/reports/data_quality_report.json`) : **PASSED** — `10 000` relevés, `0` doublon, `0` violation de bornes physiques, `0.80%` de valeurs manquantes sur les 6 capteurs simulés (intégralement imputées par l'ETL : `0` NaN en sortie).
- **Dérive capteurs** (`data/reports/drift_report.json`) : statut **`SURVEILLANCE`** — **2/9 variables en dérive** (`p < 0.05`) :
  - `temperature_c` : `KS = 0.0394`, `p = 0.013501` (`+1.39%`, effet saisonnier/usure)
  - `vibration_mms` : `KS = 0.0557`, `p = 0.000094` (`+4.69%`, vieillissement progressif)

### 4.4 Top facteurs explicatifs globaux

1. `vibration_mms_roll_slope_24h` (`14.87%`)
2. `vibration_mms` (`8.62%`)
3. `temperature_c_roll_slope_24h` (`7.76%`)
4. `vibration_mms_roll_std_24h` (`6.49%`)
5. `vibration_mms_roll_mean_6h` (`6.07%`)

---

## 5. Guide d'exécution

### 5.1 Exécution locale

```bash
git clone https://github.com/BrahimOM11/ocp-industrial-predictive-maintenance.git
cd ocp-industrial-predictive-maintenance

python -m venv .venv
# Windows PowerShell : .venv\Scripts\Activate.ps1
# Linux / macOS      : source .venv/bin/activate

pip install -r requirements.txt

# 1. Pipeline complet (données -> validation -> ETL -> ML/MLflow -> drift)
python src/generate_sensor_data.py
python src/validate_data.py
python src/etl_features.py
python src/train_models.py
python src/drift_monitor.py

# 2. Tests automatisés
pytest -v
```

### 5.2 Lancement des services en local

```bash
# API FastAPI (documentation interactive sur http://localhost:8000/docs)
uvicorn src.api:app --host 0.0.0.0 --port 8000

# Dashboard Streamlit (accessible sur http://localhost:8501)
streamlit run dashboard/app.py

# Interface MLflow (optionnel)
mlflow ui --backend-store-uri ./mlruns --port 5000
```

### 5.3 Déploiement reproductible via Docker Compose

```bash
docker compose up --build -d
```

- API FastAPI : `http://localhost:8000` (healthcheck sur `/health`)
- Documentation Swagger : `http://localhost:8000/docs`
- Dashboard Streamlit : `http://localhost:8501`

---

## 6. Exemples d'appels API (`curl`)

### État de santé & métriques

```bash
curl -s http://localhost:8000/health | python -m json.tool
curl -s http://localhost:8000/metrics | python -m json.tool
```

### Prédiction unitaire (`/predict-maintenance`)

```bash
curl -X POST "http://localhost:8000/predict-maintenance" \
  -H "Content-Type: application/json" \
  -d '{
    "equipment_id": "PUMP-SLURRY-01",
    "site": "Khouribga",
    "operating_hours": 14850.0,
    "temperature_c": 91.5,
    "vibration_mms": 11.4,
    "pressure_bar": 8.4,
    "motor_current_a": 238.0,
    "water_flow_m3h": 345.0,
    "power_kw": 412.0,
    "ambient_temp_c": 30.0
  }'
```

### Prédiction par lot (`/predict-batch`)

```bash
curl -X POST "http://localhost:8000/predict-batch" \
  -H "Content-Type: application/json" \
  -d '{
    "readings": [
      {
        "equipment_id": "PUMP-SLURRY-01",
        "site": "Khouribga",
        "operating_hours": 14250.0,
        "temperature_c": 63.5,
        "vibration_mms": 3.3,
        "pressure_bar": 11.5,
        "motor_current_a": 184.0,
        "water_flow_m3h": 420.0,
        "power_kw": 309.0,
        "ambient_temp_c": 27.0
      },
      {
        "equipment_id": "CRUSHER-01",
        "site": "Benguerir",
        "operating_hours": 12400.0,
        "temperature_c": 94.0,
        "vibration_mms": 12.1,
        "pressure_bar": 7.6,
        "motor_current_a": 318.0,
        "water_flow_m3h": 130.0,
        "power_kw": 650.0,
        "ambient_temp_c": 31.0
      }
    ]
  }'
```

---

## 7. Qualité logicielle & CI/CD

Le pipeline GitHub Actions (`.github/workflows/ci.yml`) s'exécute automatiquement à chaque `push` ou `pull_request` sur `main` :
1. Installation des dépendances Python 3.11.
2. Compilation statique (`python -m compileall`).
3. Exécution complète du pipeline : génération, validation qualité, ETL, entraînement ML/MLflow et monitoring de dérive KS.
4. Validation par la suite de tests automatisés `pytest -v` (**14 tests** : validation qualité, ETL causal et ratios, intégration FastAPI, rejets HTTP `422` et gestion HTTP `503`).

---

## 8. Auteur

**Brahim Omrani**  
Élève ingénieur en Management des Systèmes d'Information — **ESITH Casablanca**  

- LinkedIn : [https://www.linkedin.com/in/omrani-brahim](https://www.linkedin.com/in/omrani-brahim)
- Dépôt GitHub : [https://github.com/BrahimOM11/ocp-industrial-predictive-maintenance](https://github.com/BrahimOM11/ocp-industrial-predictive-maintenance)

> *Note : Les séries temporelles SCADA utilisées dans ce dépôt sont générées par un simulateur physique réaliste à des fins de démonstration technique et d'architecture MLOps industrielle.*
