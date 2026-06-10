from __future__ import annotations

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_ROOT = BASE_DIR / "dataset" / "waste-classifier"
ZIP_PATH = DATASET_ROOT / "dataset-splits-custom.zip"
EXTRACTED_ROOT = DATASET_ROOT / "extracted"
DEFAULT_SPLITS_ROOT = EXTRACTED_ROOT / "dataset_splits"
PREPARED_ROOT = BASE_DIR / "dataset" / "prepared"
OUTPUTS_DIR = BASE_DIR / "outputs"

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10
SEED = 42
VALIDATION_SPLIT = 0.2
LEARNING_RATE = 1e-3
TOP_K_PREDICTIONS = 3

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TF_SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
