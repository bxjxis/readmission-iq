"""
Dependency injection: load model bundle once at startup and
provide the shared inference pipeline (build_feature_vector).
"""

from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from functools import lru_cache

import featuretools as ft

from src.models.registry import load
from src.features.dfs import load_feature_defs, compute_single
from src.features.selection import load_feature_names
from src.features.entityset import build_entityset_from_dataframes
from src.explainability import shap_explainer as shap_mod
from src.explainability import lime_explainer as lime_mod
from src.api.schemas import PatientAdmissionRequest

ARTIFACTS_DIR = pathlib.Path(__file__).parents[2] / "artifacts"
DATA_DIR      = pathlib.Path(__file__).parents[2] / "data" / "processed"


@dataclass
class ModelBundle:
    rf_model:       object
    gb_model:       object
    lr_model:       object
    scaler:         object
    feature_defs:   list
    feature_names:  list[str]
    shap_explainer: object
    lime_explainer: object
    X_train:        pd.DataFrame  # for surrogate / PDP / permutation


@lru_cache(maxsize=1)
def get_bundle() -> ModelBundle:
    rf  = load("rf_model")
    gb  = load("gb_model")
    lr  = load("lr_model")
    scaler = load("scaler")
    feature_defs  = load_feature_defs()
    feature_names = load_feature_names()

    # Rebuild training feature matrix for global explanation methods
    # (load from the processed admissions and recompute a small sample if needed)
    # For performance we cache X_train once here.
    from src.features.entityset import build_entityset
    from src.features.dfs import encode_features
    import pandas as pd

    admissions = pd.read_csv(DATA_DIR / "admissions.csv")
    y = admissions.set_index("admission_id")["readmitted_30d"]
    es_full = build_entityset()
    fm, _ = ft.dfs(
        entityset=es_full,
        target_dataframe_name="admissions",
        features=feature_defs,
        verbose=False,
    )
    X_train = pd.DataFrame(
        scaler.transform(fm[feature_names].fillna(fm[feature_names].median())),
        columns=feature_names,
        index=fm.index,
    )

    shap_exp = shap_mod.build_explainer(rf)
    lime_exp = lime_mod.build_explainer(X_train.to_numpy(), feature_names)

    return ModelBundle(
        rf_model=rf,
        gb_model=gb,
        lr_model=lr,
        scaler=scaler,
        feature_defs=feature_defs,
        feature_names=feature_names,
        shap_explainer=shap_exp,
        lime_explainer=lime_exp,
        X_train=X_train,
    )


# ── Inference pipeline ────────────────────────────────────────────────────────

def build_feature_vector(
    req: PatientAdmissionRequest,
    bundle: ModelBundle,
) -> pd.DataFrame:
    """
    Convert a PatientAdmissionRequest into a 1-row feature vector
    by building a mini EntitySet and computing the saved feature definitions.
    """
    admission_id = req.patient_nbr if req.patient_nbr else 0
    patient_nbr  = req.patient_nbr if req.patient_nbr else 0

    patients_df = pd.DataFrame([{
        "patient_nbr": patient_nbr,
        "race": req.race,
        "gender": req.gender,
        "age": req.age,
        "weight": np.nan,
    }])

    admissions_df = pd.DataFrame([{
        "admission_id": admission_id,
        "patient_nbr": patient_nbr,
        "admission_type_id": req.admission_type_id,
        "discharge_disposition_id": req.discharge_disposition_id,
        "admission_source_id": req.admission_source_id,
        "time_in_hospital": req.time_in_hospital,
        "payer_code": np.nan,
        "medical_specialty": req.medical_specialty,
        "num_lab_procedures": req.num_lab_procedures,
        "num_procedures": req.num_procedures,
        "num_medications": req.num_medications,
        "number_outpatient": req.number_outpatient,
        "number_emergency": req.number_emergency,
        "number_inpatient": req.number_inpatient,
        "number_diagnoses": req.number_diagnoses,
        "max_glu_serum": req.max_glu_serum,
        "A1Cresult": req.A1Cresult,
        "change": req.change,
        "diabetesMed": req.diabetesMed,
    }])

    diagnoses_rows = []
    for i, d in enumerate(req.diagnoses):
        diagnoses_rows.append({
            "diagnosis_id": i,
            "admission_id": admission_id,
            "diagnosis_rank": d.rank,
            "icd9_code": d.icd9_code,
            "diagnosis_category": "Unknown",
        })
    diagnoses_df = pd.DataFrame(diagnoses_rows) if diagnoses_rows else pd.DataFrame(
        columns=["diagnosis_id", "admission_id", "diagnosis_rank", "icd9_code", "diagnosis_category"]
    )

    med_rows = []
    for i, m in enumerate(req.medications):
        med_rows.append({
            "medication_id": i,
            "admission_id": admission_id,
            "drug_name": m.drug_name,
            "dosage_change": m.dosage_change,
        })
    medications_df = pd.DataFrame(med_rows) if med_rows else pd.DataFrame(
        columns=["medication_id", "admission_id", "drug_name", "dosage_change"]
    )

    es = build_entityset_from_dataframes(patients_df, admissions_df, diagnoses_df, medications_df)
    fm = compute_single(es, bundle.feature_defs, admission_id)

    # Align to selected features and scale
    x = fm.reindex(columns=bundle.feature_names).fillna(0)
    x_scaled = pd.DataFrame(
        bundle.scaler.transform(x),
        columns=bundle.feature_names,
    )
    return x_scaled
