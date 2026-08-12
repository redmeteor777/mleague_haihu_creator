from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Any

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from mleague_haihu_creator.tile_classifier import _normalized_face_rgb
from mleague_haihu_creator.training_candidate_extraction import (
    TILE_CLASS_FOLDERS,
)


@dataclass(frozen=True)
class LabelledTile:
    path: Path
    label: str
    source_video: str


def _hog(gray: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle %= 180.0
    bins = np.floor(angle / 20.0).astype(np.int32) % 9
    cells = np.zeros((12, 8, 9), dtype=np.float32)
    for cell_y in range(12):
        for cell_x in range(8):
            rows = slice(cell_y * 8, (cell_y + 1) * 8)
            columns = slice(cell_x * 8, (cell_x + 1) * 8)
            cells[cell_y, cell_x] = np.bincount(
                bins[rows, columns].ravel(),
                weights=magnitude[rows, columns].ravel(),
                minlength=9,
            )
    blocks = []
    for cell_y in range(11):
        for cell_x in range(7):
            value = cells[cell_y : cell_y + 2, cell_x : cell_x + 2].ravel()
            blocks.append(value / np.sqrt(np.dot(value, value) + 1e-6))
    return np.concatenate(blocks)


def extract_feature(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    rgb = cv2.resize(
        _normalized_face_rgb(rgb),
        (64, 96),
        interpolation=cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(rgb, (12, 18), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32) / 255.0
    colour = np.concatenate(
        [
            (small[:, :, 0] - small[:, :, 1]).ravel(),
            (small[:, :, 1] - small[:, :, 2]).ravel(),
        ]
    )
    return np.concatenate([_hog(gray), colour]).astype(np.float32)


def _load_manifest(root: Path) -> dict[str, dict[str, Any]]:
    return {
        Path(record["path"]).name: record
        for record in map(
            json.loads,
            (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }


def load_labelled_tiles(
    root: Path,
    records: dict[str, dict[str, Any]],
) -> list[LabelledTile]:
    valid_labels = set(TILE_CLASS_FOLDERS)
    values = []
    for label_dir in (root / "classified" / "full").iterdir():
        if not label_dir.is_dir() or label_dir.name not in valid_labels:
            continue
        for path in label_dir.iterdir():
            if not path.is_file():
                continue
            record = records.get(path.name)
            if record is None:
                raise ValueError(f"labelled image is missing from manifest: {path}")
            values.append(
                LabelledTile(
                    path=path,
                    label=label_dir.name,
                    source_video=str(record["sourceVideo"]),
                )
            )
    if not values:
        raise ValueError("no labelled full hand tiles found")
    return values


def _fit_models(
    features: np.ndarray,
    labels: np.ndarray,
) -> tuple[StandardScaler, SVC, KNeighborsClassifier]:
    scaler = StandardScaler().fit(features)
    scaled = scaler.transform(features)
    svm = SVC(
        C=6.0,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=17,
    ).fit(scaled, labels)
    neighbours = KNeighborsClassifier(
        n_neighbors=7,
        weights="distance",
        metric="euclidean",
    ).fit(scaled, labels)
    return scaler, svm, neighbours


def _predict(
    scaler: StandardScaler,
    svm: SVC,
    neighbours: KNeighborsClassifier,
    features: np.ndarray,
) -> list[dict[str, Any]]:
    scaled = scaler.transform(features)
    probabilities = svm.predict_proba(scaled)
    order = np.argsort(probabilities, axis=1)[:, ::-1]
    top = svm.classes_[order[:, 0]]
    neighbour_probabilities = neighbours.predict_proba(scaled)
    neighbour_top = neighbours.classes_[
        np.argmax(neighbour_probabilities, axis=1)
    ]
    values = []
    for index in range(len(features)):
        confidence = float(probabilities[index, order[index, 0]])
        second = float(probabilities[index, order[index, 1]])
        values.append(
            {
                "prediction": str(top[index]),
                "confidence": confidence,
                "margin": confidence - second,
                "classifierAgreement": bool(top[index] == neighbour_top[index]),
            }
        )
    return values


def cross_validate(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    threshold: float,
    minimum_margin: float,
) -> dict[str, Any]:
    predictions = []
    folds = []
    for source_video in sorted(set(groups)):
        test = groups == source_video
        train = ~test
        scaler, svm, neighbours = _fit_models(features[train], labels[train])
        values = _predict(scaler, svm, neighbours, features[test])
        truths = labels[test]
        correct = [
            value["prediction"] == truth
            for value, truth in zip(values, truths, strict=True)
        ]
        top1 = sum(correct) / len(correct)
        folds.append(
            {
                "sourceVideo": source_video,
                "samples": len(correct),
                "top1Accuracy": top1,
            }
        )
        for value, truth, is_correct in zip(
            values, truths, correct, strict=True
        ):
            selected = (
                value["classifierAgreement"]
                and value["confidence"] >= threshold
                and value["margin"] >= minimum_margin
            )
            predictions.append(
                {
                    **value,
                    "truth": str(truth),
                    "correct": is_correct,
                    "selected": selected,
                }
            )
    selected = [value for value in predictions if value["selected"]]
    return {
        "scheme": "leave_one_source_video_out",
        "samples": len(predictions),
        "sourceVideos": len(set(groups)),
        "overallTop1Accuracy": (
            sum(value["correct"] for value in predictions) / len(predictions)
        ),
        "threshold": threshold,
        "minimumMargin": minimum_margin,
        "selectedSamples": len(selected),
        "selectedCoverage": len(selected) / len(predictions),
        "selectedPrecision": (
            sum(value["correct"] for value in selected) / len(selected)
            if selected
            else None
        ),
        "folds": folds,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--minimum-margin", type=float, default=0.70)
    parser.add_argument(
        "--minimum-validation-precision",
        type=float,
        default=0.995,
    )
    parser.add_argument("--minimum-validation-samples", type=int, default=100)
    args = parser.parse_args()

    root = args.dataset_root
    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    records = _load_manifest(root)
    labelled = load_labelled_tiles(root, records)
    print(f"extracting {len(labelled)} labelled features", flush=True)
    labelled_features = np.stack(
        [extract_feature(value.path) for value in labelled]
    )
    labels = np.asarray([value.label for value in labelled])
    groups = np.asarray([value.source_video for value in labelled])
    validation = cross_validate(
        labelled_features,
        labels,
        groups,
        threshold=args.threshold,
        minimum_margin=args.minimum_margin,
    )
    print(json.dumps(validation, ensure_ascii=False), flush=True)
    precision = validation["selectedPrecision"]
    if (
        precision is None
        or precision < args.minimum_validation_precision
        or validation["selectedSamples"] < args.minimum_validation_samples
    ):
        raise RuntimeError(
            "high-confidence validation gate failed: "
            f"precision={precision}, samples={validation['selectedSamples']}"
        )

    unclassified = sorted(
        path
        for path in (root / "unclassified").iterdir()
        if path.is_file() and path.name in records
    )
    print(f"extracting {len(unclassified)} unclassified features", flush=True)
    unclassified_features = []
    for index, path in enumerate(unclassified, start=1):
        unclassified_features.append(extract_feature(path))
        if index % 500 == 0:
            print(f"unclassified_features={index}/{len(unclassified)}", flush=True)
    scaler, svm, neighbours = _fit_models(labelled_features, labels)
    predicted = _predict(
        scaler,
        svm,
        neighbours,
        np.stack(unclassified_features),
    )
    plan = []
    for path, value in zip(unclassified, predicted, strict=True):
        selected = (
            value["classifierAgreement"]
            and value["confidence"] >= args.threshold
            and value["margin"] >= args.minimum_margin
        )
        if selected:
            relative = (
                Path("high_confidence") / value["prediction"] / path.name
            )
            plan.append(
                {
                    "candidateId": records[path.name]["candidateId"],
                    "originalPath": path.relative_to(root).as_posix(),
                    "currentPath": relative.as_posix(),
                    "predictedLabel": value["prediction"],
                    "confidence": round(value["confidence"], 8),
                    "margin": round(value["margin"], 8),
                    "classifierAgreement": True,
                    "status": "auto_predicted_needs_human_confirmation",
                }
            )

    output.mkdir(parents=True, exist_ok=True)
    for label in TILE_CLASS_FOLDERS:
        (output / "high_confidence" / label).mkdir(
            parents=True, exist_ok=True
        )
    joblib.dump(
        {
            "scaler": scaler,
            "svm": svm,
            "neighbours": neighbours,
            "featureVersion": "hog-colour-v1",
            "labels": sorted(set(labels)),
        },
        output / "model.joblib",
    )
    with (output / "manifest.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        for value in plan:
            handle.write(
                json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
    summary = {
        "schemaVersion": 1,
        "artifactType": "high_confidence_hand_tile_auto_predictions",
        "datasetRoot": str(root),
        "labelledSamples": len(labelled),
        "unclassifiedBefore": len(unclassified),
        "highConfidencePredictions": len(plan),
        "unclassifiedRemaining": len(unclassified) - len(plan),
        "predictionPolicy": {
            "featureVersion": "hog-colour-v1",
            "svmAndNeighbourAgreementRequired": True,
            "minimumSvmProbability": args.threshold,
            "minimumProbabilityMargin": args.minimum_margin,
            "humanConfirmationRequired": True,
            "includedAsTrainingLabels": False,
        },
        "validation": validation,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    for value in plan:
        source = root / value["originalPath"]
        target = output / value["currentPath"]
        if target.exists():
            raise FileExistsError(target)
        shutil.move(str(source), str(target))
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
