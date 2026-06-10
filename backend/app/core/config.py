from __future__ import annotations

from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parents[0]
OUTPUTS_DIR = PROJECT_ROOT / "entrenamiento" / "outputs"
MODEL_PATH = OUTPUTS_DIR / "model.keras"
LABELS_PATH = OUTPUTS_DIR / "labels.json"
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
TOP_K_PREDICTIONS = 3

