from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile

from backend.app.schemas.prediction import PredictionResponse
from backend.app.services.predictor import PredictorService, get_predictor_service


router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
async def predict_image(
    file: UploadFile = File(...),
    predictor: PredictorService = Depends(get_predictor_service),
) -> PredictionResponse:
    return await predictor.predict(file)
