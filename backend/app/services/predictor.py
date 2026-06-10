from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
from fastapi import HTTPException, UploadFile
from tensorflow import keras

from backend.app.core.config import (
    ALLOWED_IMAGE_TYPES,
    LABELS_PATH,
    MODEL_PATH,
    TOP_K_PREDICTIONS,
)
from backend.app.core.constants import CLASS_RECOMMENDATIONS, CLASS_TRANSLATIONS
from backend.app.schemas.prediction import PredictionResponse, TopPrediction
from backend.app.utils.image_utils import image_to_array, load_image_from_bytes


class PredictorService:
    def __init__(self) -> None:
        self._model = None
        self._labels: list[str] | None = None

    def model_ready(self) -> bool:
        return MODEL_PATH.exists() and LABELS_PATH.exists()

    def _ensure_artifacts(self) -> None:
        if not MODEL_PATH.exists() or not LABELS_PATH.exists():
            raise HTTPException(
                status_code=500,
                detail="No existe un modelo entrenado disponible en entrenamiento/outputs.",
            )

    def _load_model(self):
        self._ensure_artifacts()
        if self._model is None:
            self._model = keras.models.load_model(MODEL_PATH)
        return self._model

    def _load_labels(self) -> list[str]:
        self._ensure_artifacts()
        if self._labels is None:
            self._labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        return self._labels

    async def predict(self, file: UploadFile) -> PredictionResponse:
        if file.content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(status_code=400, detail="El archivo enviado no es una imagen válida.")

        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail="No se recibió contenido en la imagen.")

        try:
            image = load_image_from_bytes(payload)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        model = self._load_model()
        labels = self._load_labels()
        input_height, input_width = model.input_shape[1], model.input_shape[2]
        batch = image_to_array(image, (input_width, input_height))

        predictions = model.predict(batch, verbose=0)[0]
        top_indices = np.argsort(predictions)[::-1][:TOP_K_PREDICTIONS]

        top_predictions = [
            TopPrediction(
                categoria=labels[index],
                categoria_es=CLASS_TRANSLATIONS.get(labels[index], labels[index]),
                confianza=float(predictions[index]),
            )
            for index in top_indices
        ]

        best = top_predictions[0]
        return PredictionResponse(
            categoria=best.categoria,
            categoria_es=best.categoria_es,
            confianza=best.confianza,
            recomendacion=CLASS_RECOMMENDATIONS.get(
                best.categoria, "Depositar en el contenedor correspondiente."
            ),
            top_predictions=top_predictions,
        )


@lru_cache(maxsize=1)
def get_predictor_service() -> PredictorService:
    return PredictorService()
