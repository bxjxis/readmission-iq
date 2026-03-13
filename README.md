# ReadmissionIQ

Predicts 30-day hospital readmission risk using the [UCI Diabetes 130-US Hospitals dataset](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008). Combines automated feature engineering (featuretools DFS) with a full suite of explainability methods (SHAP, LIME, PDP, Permutation Importance, Global Surrogate), exposed through a FastAPI backend and Streamlit demo.

---

## Architecture

```
data/raw/diabetic_data.csv
        │
        ▼
src/data/decompose.py          flat CSV → 4 normalized tables
        │
        ▼
src/features/                  featuretools EntitySet + DFS → top-25 features
  entityset.py                   build relationships between 4 tables
  dfs.py                         run ft.dfs(), save feature definitions
  selection.py                   RF importance-based feature selection
        │
        ▼
src/models/train.py            train LR + GBT + RF, evaluate AUC, save artifacts
        │
        ▼
src/explainability/            XAI modules (model-agnostic, no matplotlib)
  lr_coefficients.py             coefficient + per-prediction effect vectors
  permutation.py                 log-loss delta per feature
  pdp.py                         partial dependence grid values
  surrogate.py                   logistic regression trained on black-box predictions
  shap_explainer.py              TreeSHAP values (handles old/new SHAP API)
  lime_explainer.py              LIME local linear approximation
        │
        ▼
src/api/                       FastAPI — serves predictions + explanations as JSON
  main.py
  routers/
    health.py                    GET  /health
    predict.py                   POST /api/v1/predict
    explain.py                   POST /api/v1/explain/shap
                                 POST /api/v1/explain/lime
    features.py                  GET  /api/v1/features/importance
                                 GET  /api/v1/features/pdp/{feature}
                                 GET  /api/v1/features/surrogate
        │
        ▼
streamlit_app/                 Streamlit UI (calls FastAPI over HTTP only)
  pages/01_prediction.py         patient form → risk score + mini SHAP chart
  pages/02_global_explanation.py permutation importance / PDP / surrogate tabs
  pages/03_local_explanation.py  SHAP waterfall + LIME side-by-side
  pages/04_feature_engineering.py EntitySet diagram + DFS feature matrix
```

---

## Data Model

The UCI flat file (101,766 rows × 50 columns) is decomposed into 4 tables in `src/data/decompose.py`:

| Table | Primary Key | Foreign Key | Rows | Contents |
|---|---|---|---|---|
| `patients.csv` | `patient_nbr` | — | ~71,518 | Demographics (race, gender, age, weight) |
| `admissions.csv` | `admission_id` | `patient_nbr` | 101,766 | Admission details + binary target `readmitted_30d` |
| `diagnoses.csv` | `diagnosis_id` | `admission_id` | ~287,000 | ICD-9 codes (diag_1/2/3 melted to long format) |
| `medications.csv` | `medication_id` | `admission_id` | ~215,000 | Active medications (23 columns melted, "No" rows dropped) |

**Target**: `readmitted_30d = 1` if `readmitted == "<30"`, else `0`.

The target column is attached only to `admissions.csv` and is explicitly excluded before the table is added to the featuretools EntitySet to prevent leakage.

Entity relationships:

```
patients ──1:many──▶ admissions ──1:many──▶ diagnoses
                                ──1:many──▶ medications
```

---

## Feature Engineering

`src/features/entityset.py` constructs a `ft.EntitySet` with the 4 tables and their relationships. `src/features/dfs.py` runs DFS with:

- **Target table**: `admissions`
- **Aggregation primitives**: `sum`, `count`, `min`, `max`, `mean`, `std`, `num_unique`, `mode`, `median`
- **max_depth**: 2

This generates 200–400 raw features (e.g., `COUNT(diagnoses)`, `MODE(diagnoses.diagnosis_category)`, `NUM_UNIQUE(medications.drug_name)`). After one-hot encoding categorical outputs, `src/features/selection.py` fits a 400-tree Random Forest and retains the **top 25 features** by importance.

Feature definitions are saved with `ft.save_features()` to `artifacts/feature_defs.joblib`, enabling inference-time reconstruction via `ft.calculate_feature_matrix(feature_defs, new_entityset)`.

---

## Models

Three models are trained in `src/models/train.py`, all evaluated with 5-fold AUC cross-validation:

| Artifact | Class | Role |
|---|---|---|
| `artifacts/lr_model.joblib` | `LogisticRegression` | Transparent baseline; coefficients are directly interpretable |
| `artifacts/gb_model.joblib` | `GradientBoostingClassifier` | Black-box; used as the surrogate explanation target |
| `artifacts/rf_model.joblib` | `RandomForestClassifier` | Primary prediction model; TreeSHAP gives exact values |

---

## Explainability Modules

All modules in `src/explainability/` return plain Python dicts/lists — no matplotlib. Visualization is handled in the Streamlit layer using Plotly.

| Module | Method | API endpoint |
|---|---|---|
| `lr_coefficients.py` | LR coefficient vector; `coef × x` per-prediction effect | `GET /features/surrogate` |
| `permutation.py` | Shuffle feature *i*, measure `log_loss(E') − log_loss(E)` | `GET /features/importance?method=permutation` |
| `pdp.py` | `sklearn.inspection.partial_dependence()` grid values | `GET /features/pdp/{feature_name}` |
| `surrogate.py` | Fit LR on `black_box.predict(X_train)`, return coefficients + R² fidelity | `GET /features/surrogate` |
| `shap_explainer.py` | `shap.TreeExplainer` — handles list-vs-ndarray return across SHAP versions | `POST /explain/shap` |
| `lime_explainer.py` | `LimeTabularExplainer` — wraps `predict_proba` with DataFrame to suppress feature-name warnings | `POST /explain/lime` |

---

## API Reference

Base URL: `http://localhost:8000`

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Model load status and feature count |
| `POST` | `/api/v1/predict` | Readmission probability, risk tier, top-5 SHAP risk factors |
| `POST` | `/api/v1/explain/shap` | Full SHAP value vector for one patient |
| `POST` | `/api/v1/explain/lime` | LIME feature conditions and weights |
| `GET` | `/api/v1/features/importance` | Global feature importance (`rf_builtin` or `permutation`) |
| `GET` | `/api/v1/features/pdp/{feature_name}` | PDP grid values as JSON |
| `GET` | `/api/v1/features/surrogate` | Surrogate LR coefficients for GBT or RF |
| `GET` | `/api/v1/features/names` | Ordered list of selected feature names |

Interactive docs: `http://localhost:8000/docs`

### Minimal predict request

```json
POST /api/v1/predict
{
  "race": "Caucasian",
  "gender": "Male",
  "age": "[60-70)",
  "admission_type_id": 1,
  "discharge_disposition_id": 1,
  "admission_source_id": 7,
  "time_in_hospital": 5,
  "num_lab_procedures": 41,
  "num_procedures": 1,
  "num_medications": 15,
  "number_outpatient": 0,
  "number_emergency": 0,
  "number_inpatient": 2,
  "number_diagnoses": 9,
  "max_glu_serum": "None",
  "A1Cresult": ">8",
  "change": "Ch",
  "diabetesMed": "Yes",
  "diagnoses": [
    {"icd9_code": "250.01", "rank": 1},
    {"icd9_code": "401.9",  "rank": 2}
  ],
  "medications": [
    {"drug_name": "insulin",   "dosage_change": "Up"},
    {"drug_name": "metformin", "dosage_change": "Steady"}
  ]
}
```

---

## Setup

### Prerequisites

- Python 3.11+
- Docker + Docker Compose (for containerized run)

### 1. Download dataset

```bash
bash scripts/download_data.sh
# Saves data/raw/diabetic_data.csv
```

Or download manually from https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008 and place `diabetic_data.csv` in `data/raw/`.

### 2. Install dependencies

```bash
pip install -r requirements/api.txt -r requirements/streamlit.txt
```

### 3. Train

```bash
bash scripts/run_training.sh
```

This runs `src/data/decompose.py` then `src/models/train.py`. DFS on 100k rows takes roughly 10–20 minutes depending on hardware. Artifacts are written to `artifacts/`.

### 4. Run locally

```bash
# Terminal 1 — API
PYTHONPATH=. uvicorn src.api.main:app --port 8000 --reload

# Terminal 2 — UI
streamlit run streamlit_app/app.py
```

- API: http://localhost:8000/docs
- UI:  http://localhost:8501

### 5. Run with Docker

```bash
docker-compose up --build
```

The `streamlit` container waits for the `api` container to pass its health check before starting.

---

## Project Structure

```
readmission-xai/
├── data/
│   ├── raw/                        # diabetic_data.csv (not committed)
│   └── processed/                  # 4 normalized CSVs (not committed)
├── notebooks/                      # exploratory notebooks
├── src/
│   ├── data/decompose.py
│   ├── features/
│   │   ├── entityset.py
│   │   ├── dfs.py
│   │   └── selection.py
│   ├── models/
│   │   ├── train.py
│   │   └── registry.py
│   ├── explainability/
│   │   ├── lr_coefficients.py
│   │   ├── permutation.py
│   │   ├── pdp.py
│   │   ├── surrogate.py
│   │   ├── shap_explainer.py
│   │   └── lime_explainer.py
│   └── api/
│       ├── main.py
│       ├── dependencies.py
│       ├── schemas.py
│       └── routers/
│           ├── health.py
│           ├── predict.py
│           ├── explain.py
│           └── features.py
├── streamlit_app/
│   ├── app.py
│   └── pages/
│       ├── 01_prediction.py
│       ├── 02_global_explanation.py
│       ├── 03_local_explanation.py
│       └── 04_feature_engineering.py
├── artifacts/                      # trained models + feature defs (not committed)
├── requirements/
│   ├── base.txt
│   ├── api.txt
│   └── streamlit.txt
├── scripts/
│   ├── download_data.sh
│   └── run_training.sh
├── Dockerfile.api
├── Dockerfile.streamlit
└── docker-compose.yml
```

---

## Key Implementation Notes

**Inference pipeline** (`src/api/dependencies.py::build_feature_vector`): every prediction request constructs a single-patient `EntitySet` from the request body, calls `ft.calculate_feature_matrix(feature_defs, es)` with the saved feature definitions, aligns to `feature_names`, then applies the stored `MinMaxScaler`. This exactly replicates the training-time transform.

**SHAP version compatibility** (`src/explainability/shap_explainer.py`): newer SHAP (≥ 0.40) returns a single `ndarray` for binary classifiers instead of `[class_0_array, class_1_array]`. The explainer checks `isinstance(shap_values, list)` and branches accordingly.

**LIME feature-name warning** (`src/explainability/lime_explainer.py`): `LimeTabularExplainer` passes numpy arrays to `predict_fn`. Models fitted on named DataFrames (e.g. `MLPClassifier`) emit `UserWarning: X does not have valid feature names`. The wrapper converts each numpy batch to a DataFrame before calling `predict_proba`.

**Target leakage prevention**: `readmitted_30d` is stored only in `admissions.csv`. `build_entityset()` and `build_entityset_from_dataframes()` both call `drop(columns=["readmitted_30d"], errors="ignore")` before adding the admissions table to the `EntitySet`.
