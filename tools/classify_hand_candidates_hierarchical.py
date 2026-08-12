from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from mleague_haihu_creator.hand_band import (  # noqa: E402
    ALL_OUTPUT_CLASSES,
    build_hand_band_model_input_from_path,
    load_hierarchical_artifact,
    predict_hierarchy,
)


HIGH_CONFIDENCE_MINIMUM = 0.95
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
DESTINATION_BANDS = (*ALL_OUTPUT_CLASSES, "unresolved")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_artifact(path: Path) -> dict[str, object]:
    return load_hierarchical_artifact(path)


def classify_candidates(
    *, input_dir: Path, output_root: Path, model_path: Path
) -> dict[str, object]:
    paths = tuple(
        path
        for path in sorted(input_dir.iterdir(), key=lambda item: item.name)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise ValueError(f"input directory has no images: {input_dir}")
    artifact = _load_artifact(model_path)
    records: list[dict[str, object]] = []
    for index, path in enumerate(paths, start=1):
        prediction = predict_hierarchy(
            artifact, build_hand_band_model_input_from_path(path)
        )
        if prediction["predictedBand"] is None:
            destination_group = "needs_review"
            destination_band = "unresolved"
        else:
            destination_band = str(prediction["predictedBand"])
            destination_group = (
                "high_confidence"
                if float(prediction["pathConfidence"]) >= HIGH_CONFIDENCE_MINIMUM
                else "needs_review"
            )
        destination = output_root / destination_group / destination_band / path.name
        records.append(
            {
                "sourceImage": path.resolve().as_posix(),
                "sourceSha256": _sha256(path),
                **prediction,
                "destinationBand": destination_band,
                "destinationGroup": destination_group,
                "outputImage": destination.resolve().as_posix(),
            }
        )
        if index % 500 == 0:
            print(f"predicted {index}/{len(paths)}", flush=True)

    destinations = [Path(str(record["outputImage"])) for record in records]
    duplicate_destinations = len(destinations) - len(set(destinations))
    if duplicate_destinations:
        raise ValueError(f"duplicate destination paths: {duplicate_destinations}")

    for group in ("high_confidence", "needs_review"):
        group_root = output_root / group
        if group_root.exists():
            shutil.rmtree(group_root)
        for band in DESTINATION_BANDS:
            (group_root / band).mkdir(parents=True)
    for record in records:
        source = Path(str(record["sourceImage"]))
        destination = Path(str(record["outputImage"]))
        shutil.move(str(source), destination)

    group_counts = {
        group: {
            band: sum(
                record["destinationGroup"] == group
                and record["destinationBand"] == band
                for record in records
            )
            for band in DESTINATION_BANDS
        }
        for group in ("high_confidence", "needs_review")
    }
    payload: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "hierarchical_hand_band_candidate_classification",
        "manualLabelsUsed": True,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "modelPath": model_path.resolve().as_posix(),
        "modelSha256": _sha256(model_path),
        "inputCount": len(paths),
        "sourceRemainingCount": sum(
            path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
            for path in input_dir.iterdir()
        ),
        "outputCount": len(records),
        "confidencePolicy": "minimum_selected_probability_along_path",
        "minimumPathConfidenceInclusive": HIGH_CONFIDENCE_MINIMUM,
        "countsByDestinationAndBand": group_counts,
        "records": records,
        "limitations": [
            "the models were trained from manually labelled images",
            "count_1_2 has no training samples and cannot be predicted",
            "prediction accuracy has not been evaluated",
        ],
    }
    (output_root / "hierarchical_predictions.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    payload = classify_candidates(
        input_dir=args.input_dir.resolve(),
        output_root=args.output_root.resolve(),
        model_path=args.model.resolve(),
    )
    print(
        json.dumps(
            {
                "inputCount": payload["inputCount"],
                "sourceRemainingCount": payload["sourceRemainingCount"],
                "outputCount": payload["outputCount"],
                "countsByDestinationAndBand": payload[
                    "countsByDestinationAndBand"
                ],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
