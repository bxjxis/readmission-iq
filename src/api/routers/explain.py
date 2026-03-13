from fastapi import APIRouter, Depends
from src.api.schemas import (
    PatientAdmissionRequest,
    ShapExplanationResponse, ShapFeatureContribution,
    LimeExplanationResponse, LimeFeatureWeight,
)
from src.api.dependencies import get_bundle, build_feature_vector, ModelBundle
from src.explainability import shap_explainer as shap_mod
from src.explainability import lime_explainer as lime_mod

router = APIRouter(prefix="/explain")


@router.post("/shap", response_model=ShapExplanationResponse)
def explain_shap(req: PatientAdmissionRequest, bundle: ModelBundle = Depends(get_bundle)):
    x = build_feature_vector(req, bundle)
    prob = float(bundle.rf_model.predict_proba(x)[0, 1])
    result = shap_mod.explain_instance(bundle.shap_explainer, x, bundle.feature_names)

    return ShapExplanationResponse(
        patient_nbr=req.patient_nbr,
        expected_value=result["expected_value"],
        base_probability=result["base_probability"],
        final_probability=round(prob, 4),
        shap_values=[ShapFeatureContribution(**d) for d in result["shap_values"]],
    )


@router.post("/lime", response_model=LimeExplanationResponse)
def explain_lime(req: PatientAdmissionRequest, bundle: ModelBundle = Depends(get_bundle)):
    x = build_feature_vector(req, bundle)
    result = lime_mod.explain_instance(
        bundle.lime_explainer,
        bundle.rf_model,
        x.to_numpy()[0],
        bundle.feature_names,
    )

    return LimeExplanationResponse(
        patient_nbr=req.patient_nbr,
        predicted_class=result["predicted_class"],
        predicted_probability=result["predicted_probability"],
        explanation=[LimeFeatureWeight(**d) for d in result["explanation"]],
        intercept=result["intercept"],
        local_model_score=result["local_model_score"],
    )
