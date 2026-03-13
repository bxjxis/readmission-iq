from typing import Literal
from fastapi import APIRouter, Depends, Query
from src.api.schemas import (
    FeatureImportanceResponse, FeatureImportanceEntry,
    PdpResponse,
    SurrogateResponse, SurrogateCoefficientEntry,
)
from src.api.dependencies import get_bundle, ModelBundle
from src.explainability.permutation import compute_permutation_importance
from src.explainability.pdp import compute_pdp
from src.explainability.surrogate import get_surrogate_explanation

router = APIRouter(prefix="/features")


@router.get("/importance", response_model=FeatureImportanceResponse)
def feature_importance(
    method: Literal["permutation", "rf_builtin"] = Query(default="rf_builtin"),
    top_k: int = Query(default=10, ge=1, le=25),
    bundle: ModelBundle = Depends(get_bundle),
):
    if method == "rf_builtin":
        import pandas as pd
        imps = bundle.rf_model.feature_importances_
        ranked = sorted(
            zip(bundle.feature_names, imps),
            key=lambda t: t[1], reverse=True,
        )[:top_k]
        entries = [
            FeatureImportanceEntry(rank=i + 1, feature=f, score=round(s, 6))
            for i, (f, s) in enumerate(ranked)
        ]
    else:
        X = bundle.X_train.to_numpy()
        # Load y_train labels
        import pathlib, pandas as pd
        data_dir = pathlib.Path(__file__).parents[3] / "data" / "processed"
        y = pd.read_csv(data_dir / "admissions.csv").set_index("admission_id")["readmitted_30d"]
        y = y.reindex(bundle.X_train.index).fillna(0).to_numpy()
        raw = compute_permutation_importance(bundle.rf_model, bundle.feature_names, X, y)[:top_k]
        entries = [
            FeatureImportanceEntry(rank=i + 1, feature=d["feature"], score=round(d["importance"], 6))
            for i, d in enumerate(raw)
        ]

    return FeatureImportanceResponse(method=method, top_k=top_k, importances=entries)


@router.get("/pdp/{feature_name}", response_model=PdpResponse)
def pdp(
    feature_name: str,
    num_points: int = Query(default=50, ge=10, le=200),
    bundle: ModelBundle = Depends(get_bundle),
):
    result = compute_pdp(bundle.rf_model, bundle.X_train, feature_name, num_points)
    return PdpResponse(**result)


@router.get("/surrogate", response_model=SurrogateResponse)
def surrogate(
    base_model: Literal["gradient_boosting", "random_forest"] = Query(default="gradient_boosting"),
    bundle: ModelBundle = Depends(get_bundle),
):
    model = bundle.gb_model if base_model == "gradient_boosting" else bundle.rf_model
    result = get_surrogate_explanation(model, bundle.X_train, bundle.feature_names)
    return SurrogateResponse(
        base_model=result["base_model"],
        surrogate_model=result["surrogate_model"],
        r2_fidelity=round(result["r2_fidelity"], 4),
        coefficients=[SurrogateCoefficientEntry(**d) for d in result["coefficients"]],
    )


@router.get("/names")
def feature_names(bundle: ModelBundle = Depends(get_bundle)):
    return {"feature_names": bundle.feature_names, "total_count": len(bundle.feature_names)}
