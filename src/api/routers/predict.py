from fastapi import APIRouter, Depends
from src.api.schemas import PatientAdmissionRequest, PredictionResponse, RiskFactor
from src.api.dependencies import get_bundle, build_feature_vector, ModelBundle
from src.explainability import shap_explainer as shap_mod

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
def predict(req: PatientAdmissionRequest, bundle: ModelBundle = Depends(get_bundle)):
    x = build_feature_vector(req, bundle)
    prob = float(bundle.rf_model.predict_proba(x)[0, 1])

    # Top-5 risk factors via inline SHAP
    shap_result = shap_mod.explain_instance(
        bundle.shap_explainer, x, bundle.feature_names, top_k=5
    )
    top_factors = [
        RiskFactor(feature=d["feature"], shap_value=d["shap"])
        for d in shap_result["shap_values"]
    ]

    if prob < 0.3:
        tier = "Low"
    elif prob < 0.6:
        tier = "Medium"
    else:
        tier = "High"

    return PredictionResponse(
        patient_nbr=req.patient_nbr,
        readmission_probability=round(prob, 4),
        readmission_predicted=prob >= 0.5,
        risk_tier=tier,
        top_risk_factors=top_factors,
    )
