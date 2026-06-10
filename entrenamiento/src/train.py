from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras

from config import BATCH_SIZE, EPOCHS, IMAGE_SIZE, OUTPUTS_DIR, PREPARED_ROOT, SEED
from model import build_model
from prepare_dataset import prepare_dataset


AUTOTUNE = tf.data.AUTOTUNE


def load_datasets() -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    if not PREPARED_ROOT.exists():
        prepare_dataset()

    train_dataset = keras.utils.image_dataset_from_directory(
        PREPARED_ROOT / "train",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )
    validation_dataset = keras.utils.image_dataset_from_directory(
        PREPARED_ROOT / "validation",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    class_names = list(train_dataset.class_names)
    train_dataset = train_dataset.prefetch(AUTOTUNE)
    validation_dataset = validation_dataset.prefetch(AUTOTUNE)
    return train_dataset, validation_dataset, class_names


def plot_history(history: keras.callbacks.History, output_path: Path) -> None:
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.title("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="validation")
    plt.title("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def train() -> dict[str, object]:
    train_dataset, validation_dataset, class_names = load_datasets()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    model = build_model(len(class_names))
    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    model.save(OUTPUTS_DIR / "model.keras")
    (OUTPUTS_DIR / "labels.json").write_text(
        json.dumps(class_names, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_history(history, OUTPUTS_DIR / "training_history.png")

    metrics = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "image_size": IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
        },
        "train_accuracy": float(history.history["accuracy"][-1]),
        "train_loss": float(history.history["loss"][-1]),
        "val_accuracy": float(history.history["val_accuracy"][-1]),
        "val_loss": float(history.history["val_loss"][-1]),
    }
    (OUTPUTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2, ensure_ascii=False))

