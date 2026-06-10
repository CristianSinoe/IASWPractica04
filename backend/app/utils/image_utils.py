from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError


def load_image_from_bytes(payload: bytes) -> Image.Image:
    try:
        image = Image.open(BytesIO(payload)).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("No fue posible procesar la imagen enviada.") from error
    return image


def image_to_array(image: Image.Image, target_size: tuple[int, int]) -> np.ndarray:
    resized = image.resize(target_size)
    array = np.asarray(resized, dtype="float32") / 255.0
    return np.expand_dims(array, axis=0)

