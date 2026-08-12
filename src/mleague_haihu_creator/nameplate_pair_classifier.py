from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .nameplate_classifier import descriptor_distance, nameplate_descriptor


NAMEPLATE_PAIR_FEATURE_ID = "nameplate_descriptor_absdiff+distance:v1"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def _descriptor(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    return nameplate_descriptor(rgb)


def pair_feature(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.shape != right.shape:
        raise ValueError("nameplate descriptor shapes differ")
    return np.concatenate(
        (
            np.abs(left - right).astype(np.float32),
            np.asarray([descriptor_distance(left, right)], dtype=np.float32),
        )
    )


def _accepted_groups(root: Path) -> dict[str, dict[str, list[Path]]]:
    matches: dict[str, dict[str, list[Path]]] = {}
    for accepted in sorted(root.glob("*/accepted")):
        groups: dict[str, list[Path]] = {}
        for folder in sorted(accepted.glob("plate_*")):
            paths = sorted(
                path
                for path in folder.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            )
            if paths:
                groups[folder.name] = paths
        if groups:
            matches[accepted.parent.name] = groups
    return matches


def _limited_pairs(
    pairs: Iterable[tuple[Path, Path]],
    limit: int,
) -> list[tuple[Path, Path]]:
    values = list(pairs)
    values.sort(
        key=lambda value: sha256(
            f"{value[0].as_posix()}|{value[1].as_posix()}".encode("utf-8")
        ).hexdigest()
    )
    return values[:limit]


def build_nameplate_pair_training_set(
    root: str | Path,
    *,
    maximum_pairs_per_label_per_match: int = 2000,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if maximum_pairs_per_label_per_match < 1:
        raise ValueError("maximum pair count must be positive")
    source_root = Path(root)
    matches = _accepted_groups(source_root)
    features: list[np.ndarray] = []
    labels: list[int] = []
    source_rows: list[dict[str, Any]] = []
    descriptor_cache: dict[Path, np.ndarray] = {}

    def descriptor(path: Path) -> np.ndarray:
        if path not in descriptor_cache:
            descriptor_cache[path] = _descriptor(path)
        return descriptor_cache[path]

    for match_id, groups in matches.items():
        positives = _limited_pairs(
            (
                pair
                for paths in groups.values()
                for pair in combinations(paths, 2)
            ),
            maximum_pairs_per_label_per_match,
        )
        group_items = sorted(groups.items())
        negatives = _limited_pairs(
            (
                pair
                for (_, left_paths), (_, right_paths) in combinations(
                    group_items, 2
                )
                for pair in product(left_paths, right_paths)
            ),
            maximum_pairs_per_label_per_match,
        )
        for label, pairs in ((1, positives), (0, negatives)):
            for left, right in pairs:
                features.append(pair_feature(descriptor(left), descriptor(right)))
                labels.append(label)
                source_rows.append(
                    {
                        "matchId": match_id,
                        "left": str(left),
                        "right": str(right),
                        "samePlate": bool(label),
                    }
                )
    if not features or set(labels) != {0, 1}:
        raise ValueError(
            "accepted data must provide both same-plate and different-plate pairs"
        )
    return (
        np.stack(features).astype(np.float32),
        np.asarray(labels, dtype=np.int32),
        {
            "matchCount": len(matches),
            "acceptedImageCount": len(descriptor_cache),
            "samePairCount": labels.count(1),
            "differentPairCount": labels.count(0),
            "sources": source_rows,
        },
    )


def train_nameplate_pair_model(
    root: str | Path,
    output_path: str | Path,
    *,
    maximum_pairs_per_label_per_match: int = 2000,
) -> dict[str, Any]:
    features, labels, summary = build_nameplate_pair_training_set(
        root,
        maximum_pairs_per_label_per_match=maximum_pairs_per_label_per_match,
    )
    model = make_pipeline(
        StandardScaler(),
        SVC(
            C=4.0,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42,
        ),
    )
    model.fit(features, labels)
    fingerprint = sha256(
        "\n".join(
            sorted(
                f"{row['left']}|{row['right']}|{int(row['samePlate'])}"
                for row in summary["sources"]
            )
        ).encode("utf-8")
    ).hexdigest()
    payload = {
        "artifactType": "nameplate_same_different_classifier",
        "schemaVersion": 1,
        "featureId": NAMEPLATE_PAIR_FEATURE_ID,
        "model": model,
        "trainingSummary": summary,
        "trainingFingerprint": fingerprint,
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "manualLabelsUsedForTraining": True,
        "mayBeUsedAsAutomaticEvaluationGroundTruth": False,
    }
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    try:
        joblib.dump(payload, temporary)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "output": str(target),
        "trainingFingerprint": fingerprint,
        **{key: value for key, value in summary.items() if key != "sources"},
    }


def same_plate_probability(
    model_payload: dict[str, Any],
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
) -> float:
    if model_payload.get("artifactType") != "nameplate_same_different_classifier":
        raise ValueError("not a nameplate same/different classifier")
    if model_payload.get("featureId") != NAMEPLATE_PAIR_FEATURE_ID:
        raise ValueError("nameplate pair feature version differs")
    feature = pair_feature(
        nameplate_descriptor(left_rgb), nameplate_descriptor(right_rgb)
    )
    model = model_payload["model"]
    class_index = list(model.classes_).index(1)
    return float(model.predict_proba(feature.reshape(1, -1))[0, class_index])
