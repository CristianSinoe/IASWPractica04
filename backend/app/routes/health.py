from __future__ import annotations

from fastapi import APIRouter

from backend.app.core.config import LABELS_PATH, MODEL_PATH
from backend.app.schemas.prediction import HealthResponse


router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_ready=MODEL_PATH.exists(),
        labels_ready=LABELS_PATH.exists(),
    )
