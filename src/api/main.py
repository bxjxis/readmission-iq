"""FastAPI application factory."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import health, predict, explain, features

app = FastAPI(
    title="ReadmissionIQ API",
    description="30-day hospital readmission prediction with full XAI explanations.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router,    tags=["health"])
app.include_router(predict.router,   prefix="/api/v1", tags=["prediction"])
app.include_router(explain.router,   prefix="/api/v1", tags=["explanation"])
app.include_router(features.router,  prefix="/api/v1", tags=["features"])


@app.on_event("startup")
def warmup():
    """Pre-load model bundle so first request is not slow."""
    from src.api.dependencies import get_bundle
    get_bundle()
