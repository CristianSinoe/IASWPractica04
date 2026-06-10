from __future__ import annotations

import json
import random
import shutil
import zipfile
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from config import (
    DATASET_ROOT,
    DEFAULT_SPLITS_ROOT,
    EXTRACTED_ROOT,
    IMAGE_EXTENSIONS,
    PREPARED_ROOT,
    SEED,
    VALIDATION_SPLIT,
    ZIP_PATH,
)


def ensure_extracted_dataset() -> Path:
    if DEFAULT_SPLITS_ROOT.exists():
        return DEFAULT_SPLITS_ROOT

    if not ZIP_PATH.exists():
        raise FileNotFoundError(
            f"No se encontro el dataset extraido ni el ZIP esperado en {ZIP_PATH}."
        )

    EXTRACTED_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:
        archive.extractall(EXTRACTED_ROOT)

    if not DEFAULT_SPLITS_ROOT.exists():
        raise FileNotFoundError(
            "Se descomprimio el dataset, pero no se encontro la carpeta dataset_splits."
        )
    return DEFAULT_SPLITS_ROOT


def find_candidate_image_dirs(root: Path) -> list[Path]:
    candidates: list[Path] = []
    for path in root.iterdir():
        if not path.is_dir():
            continue
        class_dirs = [child for child in path.iterdir() if child.is_dir()]
        if class_dirs:
            candidates.append(path)
    return candidates


def detect_dataset_structure(root: Path) -> dict[str, Path]:
    normalized = {child.name.lower(): child for child in root.iterdir() if child.is_dir()}

    if "train" in normalized and "test" in normalized:
        splits = {"train": normalized["train"], "test": normalized["test"]}
        if "validation" in normalized:
            splits["validation"] = normalized["validation"]
        elif "val" in normalized:
            splits["validation"] = normalized["val"]
        return splits

    candidate_dirs = find_candidate_image_dirs(root)
    if len(candidate_dirs) == 1:
        return {"train": candidate_dirs[0]}

    if candidate_dirs:
        for candidate in candidate_dirs:
            if candidate.name.lower() == "train":
                return {"train": candidate}

    raise RuntimeError(
        f"No se pudo detectar una estructura valida de dataset dentro de {root}."
    )


def iter_valid_images(class_dir: Path) -> list[Path]:
    valid_files: list[Path] = []
    for image_path in sorted(class_dir.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            with Image.open(image_path) as image:
                image.verify()
            valid_files.append(image_path)
        except (UnidentifiedImageError, OSError):
            continue
    return valid_files


def validate_classes(split_dir: Path) -> dict[str, list[Path]]:
    classes = {}
    for class_dir in sorted(split_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        valid_images = iter_valid_images(class_dir)
        if not valid_images:
            raise RuntimeError(f"La clase {class_dir.name} no contiene imagenes validas.")
        classes[class_dir.name] = valid_images

    if not classes:
        raise RuntimeError(f"No se encontraron clases validas en {split_dir}.")
    return classes


def recreate_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_images(grouped_images: dict[str, list[Path]], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for class_name, image_paths in grouped_images.items():
        class_destination = destination / class_name
        class_destination.mkdir(parents=True, exist_ok=True)
        for image_path in image_paths:
            normalized_path = class_destination / f"{image_path.stem}.jpg"
            with Image.open(image_path) as image:
                image.convert("RGB").save(normalized_path, format="JPEG", quality=92)


def split_training_data(
    train_classes: dict[str, list[Path]], validation_split: float
) -> tuple[dict[str, list[Path]], dict[str, list[Path]]]:
    rng = random.Random(SEED)
    train_output: dict[str, list[Path]] = {}
    validation_output: dict[str, list[Path]] = {}

    for class_name, image_paths in train_classes.items():
        shuffled = image_paths[:]
        rng.shuffle(shuffled)
        validation_count = max(1, int(len(shuffled) * validation_split))
        if validation_count >= len(shuffled):
            validation_count = max(1, len(shuffled) - 1)
        validation_output[class_name] = shuffled[:validation_count]
        train_output[class_name] = shuffled[validation_count:]
        if not train_output[class_name]:
            raise RuntimeError(
                f"La clase {class_name} no tiene suficientes imagenes para separar validation."
            )
    return train_output, validation_output


def prepare_dataset() -> dict[str, str]:
    extracted_root = ensure_extracted_dataset()
    detected = detect_dataset_structure(extracted_root)

    recreate_dir(PREPARED_ROOT)

    train_classes = validate_classes(detected["train"])
    if "validation" in detected:
        validation_classes = validate_classes(detected["validation"])
        prepared_train = train_classes
    else:
        prepared_train, validation_classes = split_training_data(
            train_classes, VALIDATION_SPLIT
        )

    copy_images(prepared_train, PREPARED_ROOT / "train")
    copy_images(validation_classes, PREPARED_ROOT / "validation")

    if "test" in detected:
        test_classes = validate_classes(detected["test"])
        copy_images(test_classes, PREPARED_ROOT / "test")
    else:
        copy_images(validation_classes, PREPARED_ROOT / "test")

    manifest = {
        "dataset_root": str(DATASET_ROOT),
        "prepared_root": str(PREPARED_ROOT),
        "splits": {name: str(PREPARED_ROOT / name) for name in ("train", "validation", "test")},
        "classes": sorted(prepared_train.keys()),
    }
    (PREPARED_ROOT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    dataset_manifest = prepare_dataset()
    print(json.dumps(dataset_manifest, indent=2, ensure_ascii=False))
