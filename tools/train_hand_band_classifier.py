from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.hand_vision import detect_hand_row  # noqa: E402


BAND_CLASSES = (
    "count_13_14",
    "count_10_11",
    "count_7_8",
    "count_4_5",
    "count_1_2",
    "not_a_hand",
    "exclude",
)
TRAINING_BANDS = tuple(value for value in BAND_CLASSES if value != "count_1_2")
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
ROW_SIZE = (240, 80)
COLOUR_SIZE = (24, 8)
HOG_CONFIG = {
    "winSize": [240, 80],
    "blockSize": [32, 32],
    "blockStride": [16, 16],
    "cellSize": [16, 16],
    "nbins": 9,
}
MODEL_CONFIG = {
    "pipeline": ["StandardScaler", "SVC"],
    "C": 6.0,
    "kernel": "rbf",
    "gamma": "scale",
    "classWeight": "balanced",
    "probability": True,
    "randomState": 0,
}


def _hog_descriptor() -> cv2.HOGDescriptor:
    return cv2.HOGDescriptor(
        _winSize=tuple(HOG_CONFIG["winSize"]),
        _blockSize=tuple(HOG_CONFIG["blockSize"]),
        _blockStride=tuple(HOG_CONFIG["blockStride"]),
        _cellSize=tuple(HOG_CONFIG["cellSize"]),
        _nbins=int(HOG_CONFIG["nbins"]),
    )


def row_feature(row_rgb: np.ndarray) -> np.ndarray:
    """Describe a complete detected hand row, not an individual tile face."""
    if row_rgb.ndim != 3 or row_rgb.shape[2] != 3 or row_rgb.size == 0:
        raise ValueError("row_rgb must be a non-empty RGB image")
    resized = cv2.resize(row_rgb, ROW_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    hog = _hog_descriptor().compute(gray).reshape(-1).astype(np.float32)
    colour = cv2.resize(
        resized, COLOUR_SIZE, interpolation=cv2.INTER_AREA
    ).astype(np.float32) / 255.0
    return np.concatenate((hog, colour.reshape(-1)))


def detected_row_rgb(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as source:
        rgb = np.asarray(source.convert("RGB"))
    candidate = detect_hand_row(rgb)
    if candidate is None:
        raise ValueError(f"no hand-row geometry found in labelled image: {image_path}")
    left, top, right, bottom = candidate.box
    return rgb[top:bottom, left:right]


def _new_model() -> Any:
    return make_pipeline(
        StandardScaler(),
        SVC(
            C=6.0,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=0,
        ),
    )


def _image_paths(folder: Path) -> tuple[Path, ...]:
    if not folder.is_dir():
        raise FileNotFoundError(f"training band folder does not exist: {folder}")
    return tuple(
        path
        for path in sorted(folder.iterdir(), key=lambda item: item.name)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train_hand_band_classifier(
    *,
    training_root: Path,
    output_path: Path,
) -> dict[str, object]:
    features: list[np.ndarray] = []
    labels: list[str] = []
    samples: list[dict[str, str]] = []
    sample_counts = {band: 0 for band in BAND_CLASSES}
    for band in TRAINING_BANDS:
        paths = _image_paths(training_root / band)
        if not paths:
            raise ValueError(f"training class has no images: {band}")
        for path in paths:
            features.append(row_feature(detected_row_rgb(path)))
            labels.append(band)
            sample_counts[band] += 1
            samples.append(
                {
                    "path": path.resolve().as_posix(),
                    "band": band,
                    "sha256": _sha256(path),
                }
            )
    if sample_counts["count_1_2"] != 0:
        raise AssertionError("count_1_2 must remain an untrained structural class")

    model = _new_model()
    model.fit(np.stack(features), np.asarray(labels))
    artifact: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "hand_band_classifier_prototype",
        "manualLabelsUsed": True,
        "productionInputEligible": False,
        "classes": list(BAND_CLASSES),
        "trainedClasses": list(TRAINING_BANDS),
        "sampleCounts": sample_counts,
        "sampleCount": len(samples),
        "featureConfig": {
            "featureId": "detected_row_rgb+opencv_hog_240x80+colour_24x8:v1",
            "rowSize": list(ROW_SIZE),
            "hog": HOG_CONFIG,
            "colourSize": list(COLOUR_SIZE),
        },
        "modelConfig": MODEL_CONFIG,
        "trainingSamples": samples,
        "model": model,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)
    return artifact


def predict_probabilities(artifact: dict[str, object], feature: np.ndarray) -> dict[str, float]:
    model = artifact["model"]
    learned = {
        str(label): float(probability)
        for label, probability in zip(
            model.classes_, model.predict_proba(feature.reshape(1, -1))[0]
        )
    }
    return {band: learned.get(band, 0.0) for band in BAND_CLASSES}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--training-root",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_label_material/sort_by_count",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/hand_band_classifier/hand_band_classifier.joblib",
    )
    args = parser.parse_args()
    artifact = train_hand_band_classifier(
        training_root=args.training_root.resolve(), output_path=args.output.resolve()
    )
    print(
        json.dumps(
            {
                "output": args.output.resolve().as_posix(),
                "sampleCount": artifact["sampleCount"],
                "sampleCounts": artifact["sampleCounts"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
