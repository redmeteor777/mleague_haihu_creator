from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))

from train_hand_band_classifier import BAND_CLASSES as BANDS  # noqa: E402


HIGH_CONFIDENCE_MINIMUM = 0.95


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_high_confidence(record: dict[str, object]) -> bool:
    probabilities = record.get("probabilities")
    if not isinstance(probabilities, dict):
        raise ValueError("prediction record has no probabilities dictionary")
    predicted_band = record.get("predictedBand")
    if predicted_band not in BANDS:
        raise ValueError(f"unknown predictedBand {predicted_band!r}")
    probability = probabilities.get(predicted_band)
    if not isinstance(probability, (int, float)):
        raise ValueError("prediction record has no probability for its predicted band")
    return float(probability) >= HIGH_CONFIDENCE_MINIMUM


def split_predictions(*, batch_root: Path) -> dict[str, object]:
    raw_root = batch_root / "_raw"
    prediction_paths = tuple(sorted(raw_root.glob("*/predictions.json")))
    if not prediction_paths:
        raise FileNotFoundError(f"no predictions.json files found below: {raw_root}")

    destinations = {
        "high_confidence": batch_root / "high_confidence",
        "needs_review": batch_root / "needs_review",
    }
    for root in destinations.values():
        if root.exists():
            shutil.rmtree(root)
        for band in BANDS:
            (root / band).mkdir(parents=True, exist_ok=True)

    destination_counts = {
        destination: {band: 0 for band in BANDS}
        for destination in destinations
    }
    videos: list[dict[str, object]] = []
    total_records = 0
    for prediction_path in prediction_paths:
        payload = json.loads(prediction_path.read_text(encoding="utf-8"))
        records = payload.get("records")
        if not isinstance(records, list):
            raise ValueError(f"records must be a list: {prediction_path}")
        video_counts = {"high_confidence": 0, "needs_review": 0}
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"prediction record must be an object: {prediction_path}")
            band = record.get("predictedBand")
            if band not in BANDS:
                raise ValueError(f"unknown predictedBand {band!r}: {prediction_path}")
            source_value = record.get("outputImage")
            if not isinstance(source_value, str):
                raise ValueError(f"record has no outputImage: {prediction_path}")
            source = Path(source_value)
            if not source.is_file():
                raise FileNotFoundError(f"outputImage does not exist: {source}")
            destination_name = (
                "high_confidence" if is_high_confidence(record) else "needs_review"
            )
            destination = destinations[destination_name] / str(band) / source.name
            if destination.exists():
                raise FileExistsError(f"split destination collision: {destination}")
            shutil.copy2(source, destination)
            destination_counts[destination_name][str(band)] += 1
            video_counts[destination_name] += 1
            total_records += 1
        videos.append(
            {
                "videoKey": prediction_path.parent.name,
                "predictionsPath": prediction_path.resolve().as_posix(),
                "predictionsSha256": _sha256(prediction_path),
                "recordCount": len(records),
                "highConfidenceCount": video_counts["high_confidence"],
                "needsReviewCount": video_counts["needs_review"],
            }
        )

    summary: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "post_meld_prediction_confidence_split",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "sourceRoot": raw_root.resolve().as_posix(),
        "rule": {
            "highConfidenceCondition": "maximum_predicted_probability",
            "minimumProbabilityInclusive": HIGH_CONFIDENCE_MINIMUM,
            "otherwise": "needs_review",
        },
        "sourcePredictionFileCount": len(prediction_paths),
        "totalRecordCount": total_records,
        "highConfidenceCount": sum(destination_counts["high_confidence"].values()),
        "needsReviewCount": sum(destination_counts["needs_review"].values()),
        "countsByDestinationAndBand": destination_counts,
        "videos": videos,
    }
    (batch_root / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-root",
        type=Path,
        default=REPOSITORY_ROOT / "tmp/post_meld_hand_candidates/20260811",
    )
    args = parser.parse_args()
    summary = split_predictions(batch_root=args.batch_root.resolve())
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
