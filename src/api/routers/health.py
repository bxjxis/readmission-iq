from fastapi import APIRouter
from src.api.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check():
    from src.api.dependencies import get_bundle
    try:
        bundle = get_bundle()
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_version="1.0.0",
            feature_count=len(bundle.feature_names),
        )
    except Exception:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            model_version="1.0.0",
            feature_count=0,
        )
