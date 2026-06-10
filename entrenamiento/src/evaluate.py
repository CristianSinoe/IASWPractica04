from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

from config import BATCH_SIZE, IMAGE_SIZE, OUTPUTS_DIR, PREPARED_ROOT, SEED
from prepare_dataset import prepare_dataset


AUTOTUNE = tf.data.AUTOTUNE


def load_test_dataset() -> tuple[tf.data.Dataset, list[str]]:
    if not PREPARED_ROOT.exists():
        prepare_dataset()
    dataset = keras.utils.image_dataset_from_directory(
        PREPARED_ROOT / "test",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        seed=SEED,
    )
    class_names = list(dataset.class_names)
    return dataset.prefetch(AUTOTUNE), class_names


def save_confusion_matrix(matrix: np.ndarray, class_names: list[str], output_path: Path) -> None:
    plt.figure(figsize=(8, 6))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title("Matriz de confusión")
    plt.colorbar()
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right")
    plt.yticks(ticks, class_names)
    plt.xlabel("Predicción")
    plt.ylabel("Real")

    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > threshold else "black"
            plt.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def evaluate() -> dict[str, float]:
    if not (OUTPUTS_DIR / "model.keras").exists():
        raise FileNotFoundError("No se encontro entrenamiento/outputs/model.keras.")

    test_dataset, class_names = load_test_dataset()
    model = keras.models.load_model(OUTPUTS_DIR / "model.keras")

    test_loss, test_accuracy = model.evaluate(test_dataset, verbose=0)

    predictions = model.predict(test_dataset, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)
    true_labels = np.concatenate([labels.numpy() for _, labels in test_dataset], axis=0)
    confusion = tf.math.confusion_matrix(
        true_labels, predicted_labels, num_classes=len(class_names)
    ).numpy()
    save_confusion_matrix(confusion, class_names, OUTPUTS_DIR / "confusion_matrix.png")

    metrics_path = OUTPUTS_DIR / "metrics.json"
    metrics = {}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics.update(
        {
            "test_accuracy": float(test_accuracy),
            "test_loss": float(test_loss),
        }
    )
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"test_accuracy": float(test_accuracy), "test_loss": float(test_loss)}


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, ensure_ascii=False))

