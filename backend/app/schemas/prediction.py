from __future__ import annotations

from pydantic import BaseModel


class TopPrediction(BaseModel):
    categoria: str
    categoria_es: str
    confianza: float


class PredictionResponse(BaseModel):
    categoria: str
    categoria_es: str
    confianza: float
    recomendacion: str
    top_predictions: list[TopPrediction]


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    labels_ready: bool

