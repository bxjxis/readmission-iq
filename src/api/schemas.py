"""Pydantic request/response schemas for the ReadmissionIQ API."""

from __future__ import annotations
from typing import Literal, Optional, Union
from pydantic import BaseModel, Field


# ── Input schemas ─────────────────────────────────────────────────────────────

class DiagnosisInput(BaseModel):
    icd9_code: str
    rank: int = Field(ge=1, le=3)


class MedicationInput(BaseModel):
    drug_name: str
    dosage_change: Literal["Steady", "Up", "Down"]


class PatientAdmissionRequest(BaseModel):
    patient_nbr: Optional[int] = None
    race: str = "Unknown"
    gender: str = "Unknown"
    age: str = "[50-60)"
    admission_type_id: int = Field(default=1, ge=1, le=8)
    discharge_disposition_id: int = Field(default=1, ge=1, le=28)
    admission_source_id: int = Field(default=7, ge=1, le=25)
    time_in_hospital: int = Field(default=3, ge=1, le=14)
    medical_specialty: Optional[str] = None
    num_lab_procedures: int = Field(default=40, ge=0)
    num_procedures: int = Field(default=1, ge=0, le=6)
    num_medications: int = Field(default=15, ge=0)
    number_outpatient: int = Field(default=0, ge=0)
    number_emergency: int = Field(default=0, ge=0)
    number_inpatient: int = Field(default=0, ge=0)
    number_diagnoses: int = Field(default=9, ge=1, le=16)
    max_glu_serum: str = "None"
    A1Cresult: str = "None"
    change: Literal["Ch", "No"] = "No"
    diabetesMed: Literal["Yes", "No"] = "Yes"
    diagnoses: list[DiagnosisInput] = Field(default_factory=list)
    medications: list[MedicationInput] = Field(default_factory=list)


# ── Prediction response ───────────────────────────────────────────────────────

class RiskFactor(BaseModel):
    feature: str
    shap_value: float


class PredictionResponse(BaseModel):
    patient_nbr: Optional[int]
    readmission_probability: float
    readmission_predicted: bool
    risk_tier: Literal["Low", "Medium", "High"]
    model_version: str = "1.0.0"
    top_risk_factors: list[RiskFactor]


# ── SHAP explanation ──────────────────────────────────────────────────────────

class ShapFeatureContribution(BaseModel):
    feature: str
    value: Union[float, int, str]
    shap: float


class ShapExplanationResponse(BaseModel):
    patient_nbr: Optional[int]
    expected_value: float
    base_probability: float
    final_probability: float
    shap_values: list[ShapFeatureContribution]
    method: str = "TreeSHAP"


# ── LIME explanation ──────────────────────────────────────────────────────────

class LimeFeatureWeight(BaseModel):
    feature_condition: str
    weight: float


class LimeExplanationResponse(BaseModel):
    patient_nbr: Optional[int]
    predicted_class: int
    predicted_probability: float
    explanation: list[LimeFeatureWeight]
    intercept: float
    local_model_score: float
    method: str = "LIME"


# ── Feature importance ────────────────────────────────────────────────────────

class FeatureImportanceEntry(BaseModel):
    rank: int
    feature: str
    score: float


class FeatureImportanceResponse(BaseModel):
    method: str
    top_k: int
    importances: list[FeatureImportanceEntry]


# ── PDP ───────────────────────────────────────────────────────────────────────

class PdpResponse(BaseModel):
    feature: str
    grid_values: list[float]
    pdp_values: list[float]
    feature_min: float
    feature_max: float


# ── Surrogate ─────────────────────────────────────────────────────────────────

class SurrogateCoefficientEntry(BaseModel):
    feature: str
    coefficient: float


class SurrogateResponse(BaseModel):
    base_model: str
    surrogate_model: str
    r2_fidelity: float
    coefficients: list[SurrogateCoefficientEntry]


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    feature_count: int
