from __future__ import annotations

from pathlib import Path

from tensorflow import keras

from config import OUTPUTS_DIR


def export_model() -> Path:
    model_path = OUTPUTS_DIR / "model.keras"
    if not model_path.exists():
        raise FileNotFoundError("No se encontro el modelo entrenado para exportar.")
    keras.models.load_model(model_path)
    return model_path


if __name__ == "__main__":
    print(export_model())

