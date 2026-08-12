from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable, Mapping

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .tile_classifier import TilePrediction, _normalized_face_rgb


TILE_FOLDER_CODES = {
    **{f"{rank}m": 10 + rank for rank in range(1, 10)},
    **{f"{rank}p": 20 + rank for rank in range(1, 10)},
    **{f"{rank}s": 30 + rank for rank in range(1, 10)},
    "東": 41,
    "南": 42,
    "西": 43,
    "北": 44,
    "白": 45,
    "發": 46,
    "中": 47,
    "0m": 51,
    "0p": 52,
    "0s": 53,
}

HOG_COLOUR_FEATURE_ID = "normalized_face_rgb+hog_48x80+colour_12x20:v1"
HOG_COLOUR_MODEL_CONFIG = {
    "pipeline": ["StandardScaler", "SVC"],
    "C": 6.0,
    "kernel": "rbf",
    "gamma": "scale",
    "classWeight": "balanced",
    "probability": True,
    "randomState": 42,
}


def validate_hog_colour_model_payload(
    payload: Mapping[str, Any],
    *,
    require_provenance: bool = True,
) -> dict[str, Any]:
    """Fail closed when an artifact is not the production classifier."""
    if payload.get("artifactType") != "hog_colour_tile_classifier":
        raise ValueError("not a HOG+colour tile classifier artifact")
    if payload.get("labelToCode") != TILE_FOLDER_CODES:
        raise ValueError("tile label mapping differs from production")
    feature_id = payload.get("featureId")
    if feature_id is not None and feature_id != HOG_COLOUR_FEATURE_ID:
        raise ValueError("tile feature identifier differs from production")
    model_config = payload.get("modelConfig")
    if model_config is not None and model_config != HOG_COLOUR_MODEL_CONFIG:
        raise ValueError("tile model configuration differs from production")

    model = payload.get("model")
    if model is None or not hasattr(model, "named_steps"):
        raise ValueError("tile artifact does not contain a sklearn pipeline")
    steps = model.named_steps
    if list(steps) != ["standardscaler", "svc"]:
        raise ValueError("tile model pipeline differs from production")
    if not isinstance(steps["standardscaler"], StandardScaler):
        raise ValueError("tile model scaler differs from production")
    svc = steps["svc"]
    if not isinstance(svc, SVC):
        raise ValueError("tile model classifier differs from production")
    actual_config = {
        "pipeline": ["StandardScaler", "SVC"],
        "C": float(svc.C),
        "kernel": svc.kernel,
        "gamma": svc.gamma,
        "classWeight": svc.class_weight,
        "probability": bool(svc.probability),
        "randomState": svc.random_state,
    }
    if actual_config != HOG_COLOUR_MODEL_CONFIG:
        raise ValueError(
            f"tile model parameters differ from production: {actual_config}"
        )

    provenance = payload.get("provenance")
    if require_provenance:
        if not isinstance(provenance, Mapping):
            raise ValueError("provenance is required for a frozen model")
        required = {
            "trainingFingerprint",
            "snapshotSha256",
            "sourceManifestSha256",
            "trainingSamples",
            "featureId",
            "modelConfig",
        }
        missing = sorted(required - set(provenance))
        if missing:
            raise ValueError(f"frozen model provenance is incomplete: {missing}")
        if provenance["featureId"] != HOG_COLOUR_FEATURE_ID:
            raise ValueError("provenance feature identifier differs from production")
        if provenance["modelConfig"] != HOG_COLOUR_MODEL_CONFIG:
            raise ValueError("provenance model configuration differs from production")
        training_samples = provenance["trainingSamples"]
        if not isinstance(training_samples, list) or not training_samples:
            raise ValueError("provenance trainingSamples must be a non-empty list")
        sample_required = {"relativePath", "label", "sha256", "sourceVideo"}
        for index, sample in enumerate(training_samples):
            if not isinstance(sample, Mapping):
                raise ValueError(f"provenance trainingSamples[{index}] is invalid")
            sample_missing = sorted(sample_required - set(sample))
            if sample_missing:
                raise ValueError(
                    f"provenance trainingSamples[{index}] is incomplete: "
                    f"{sample_missing}"
                )
        if len(training_samples) != int(payload.get("sampleCount", -1)):
            raise ValueError("provenance trainingSamples count differs from artifact")
    return {
        "featureId": feature_id or HOG_COLOUR_FEATURE_ID,
        "modelConfig": actual_config,
        "provenancePresent": isinstance(provenance, Mapping),
    }


def _hog_feature(gray: np.ndarray) -> np.ndarray:
    gray = gray.astype(np.float32) / 255.0
    horizontal = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    vertical = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(
        horizontal, vertical, angleInDegrees=True
    )
    angle = np.mod(angle, 180.0)
    cells = np.zeros((10, 6, 9), dtype=np.float32)
    for row in range(10):
        for column in range(6):
            cell_magnitude = magnitude[
                row * 8 : (row + 1) * 8,
                column * 8 : (column + 1) * 8,
            ].reshape(-1)
            cell_angle = angle[
                row * 8 : (row + 1) * 8,
                column * 8 : (column + 1) * 8,
            ].reshape(-1)
            bins = np.floor(cell_angle / 20.0).astype(int) % 9
            cells[row, column] = np.bincount(
                bins, weights=cell_magnitude, minlength=9
            )[:9]
    blocks = []
    for row in range(9):
        for column in range(5):
            value = cells[row : row + 2, column : column + 2].reshape(-1)
            blocks.append(value / np.sqrt(np.dot(value, value) + 1e-6))
    return np.concatenate(blocks)


def hog_colour_feature(rgb: np.ndarray) -> np.ndarray:
    normalized = _normalized_face_rgb(rgb)
    resized = cv2.resize(normalized, (48, 80), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    hog = _hog_feature(gray)
    colour = cv2.resize(
        resized, (12, 20), interpolation=cv2.INTER_AREA
    ).astype(np.float32) / 255.0
    return np.concatenate([hog, colour.reshape(-1)])


def _new_model() -> Any:
    return make_pipeline(
        StandardScaler(),
        SVC(
            C=6.0,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        ),
    )


def _train_samples(
    samples: Iterable[tuple[Path, str]],
    output_path: str | Path,
    *,
    training_root: str | Path,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    materialized = list(samples)
    if not materialized:
        raise ValueError("no classified/full tile images were found")
    present = {label for _, label in materialized}
    missing = sorted(set(TILE_FOLDER_CODES) - present)
    if missing:
        raise ValueError(f"training classes are missing: {missing}")
    features = []
    labels = []
    for path, label in materialized:
        with Image.open(path) as image:
            features.append(
                hog_colour_feature(np.asarray(image.convert("RGB")))
            )
        labels.append(label)
    model = _new_model()
    model.fit(np.asarray(features), np.asarray(labels))
    payload = {
        "schemaVersion": 2,
        "artifactType": "hog_colour_tile_classifier",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "trainingRoot": str(Path(training_root)),
        "sampleCount": len(materialized),
        "classCount": len(present),
        "labelToCode": TILE_FOLDER_CODES,
        "featureId": HOG_COLOUR_FEATURE_ID,
        "modelConfig": HOG_COLOUR_MODEL_CONFIG,
        "provenance": dict(provenance),
        "model": model,
    }
    validate_hog_colour_model_payload(payload, require_provenance=True)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    joblib.dump(payload, temporary)
    temporary.replace(output)
    return {
        key: value for key, value in payload.items() if key != "model"
    }


def train_hog_colour_svm(
    training_root: str | Path,
    output_path: str | Path,
    *,
    source_manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train through the same frozen-snapshot path used by evaluation.

    The production entry point deliberately has no provenance-free branch.
    ``manifest.jsonl`` below the training root is the default source-video
    manifest; callers may provide another manifest explicitly.
    """
    root = Path(training_root)
    source_manifest = Path(source_manifest_path or root / "manifest.jsonl")
    if not source_manifest.is_file():
        raise ValueError(f"source manifest does not exist: {source_manifest}")

    # Local import avoids a module-import cycle: frozen_evaluation imports the
    # feature/model definitions from this module.
    from .frozen_evaluation import (
        build_training_snapshot,
        train_provenance_model,
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(
        prefix="mleague_hog_colour_snapshot_",
        dir=output.parent,
    ) as directory:
        snapshot = Path(directory) / "training_snapshot.jsonl"
        build_training_snapshot(root, source_manifest, snapshot)
        return train_provenance_model(
            root,
            snapshot,
            source_manifest,
            output,
        )


def train_hog_colour_svm_from_snapshot(
    training_root: str | Path,
    snapshot_rows: Iterable[Mapping[str, Any]],
    output_path: str | Path,
    *,
    provenance: Mapping[str, Any],
) -> dict[str, Any]:
    """Train only from an already frozen and hash-verified snapshot."""
    root = Path(training_root).resolve()
    samples: list[tuple[Path, str]] = []
    for row in snapshot_rows:
        relative_path = Path(str(row["relativePath"]))
        path = (root / relative_path).resolve()
        if root not in path.parents:
            raise ValueError(f"snapshot path escapes training root: {relative_path}")
        label = str(row["label"])
        if label not in TILE_FOLDER_CODES:
            raise ValueError(f"unknown tile label in snapshot: {label}")
        samples.append((path, label))
    return _train_samples(
        samples,
        output_path,
        training_root=root,
        provenance=provenance,
    )


class TileHogColourSvmClassifier:
    def __init__(
        self,
        model_path: str | Path,
        *,
        require_provenance: bool = True,
    ) -> None:
        payload = joblib.load(model_path)
        validate_hog_colour_model_payload(
            payload,
            require_provenance=require_provenance,
        )
        self._model = payload["model"]
        self.label_to_code = {
            str(label): int(code)
            for label, code in payload["labelToCode"].items()
        }

    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        if limit < 1:
            raise ValueError("limit must be positive")
        probabilities = self._model.predict_proba(
            np.asarray([hog_colour_feature(rgb)])
        )[0]
        classes = self._model[-1].classes_
        order = np.argsort(probabilities)[::-1][:limit]
        return [
            TilePrediction(
                code=self.label_to_code[str(classes[index])],
                score=float(probabilities[index]),
            )
            for index in order
        ]
