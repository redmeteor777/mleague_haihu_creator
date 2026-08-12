from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mleague_haihu_creator.hand_band import (  # noqa: E402
    ALL_OUTPUT_CLASSES,
    build_hand_band_model_input_from_path,
    load_hierarchical_artifact,
    predict_hierarchy,
)


IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
HIGH_CONFIDENCE_MINIMUM = 0.95
LEGACY_ARTIFACT_TYPE = "hierarchical_hand_band_classifier_prototype"
OUTPUT_BANDS = (*ALL_OUTPUT_CLASSES, "unresolved")
_WORKER_EXISTING: dict[str, object] | None = None
_WORKER_GUARDED: dict[str, object] | None = None
_WORKER_OUTPUT_ROOT: Path | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _probabilities(model: Any, feature: np.ndarray) -> dict[str, float]:
    return {
        str(label): float(probability)
        for label, probability in zip(
            model.classes_, model.predict_proba(feature.reshape(1, -1))[0]
        )
    }


def _validate_legacy_artifact(artifact: object) -> dict[str, object]:
    if not isinstance(artifact, dict):
        raise ValueError("legacy model artifact must be a dictionary")
    if artifact.get("artifactType") != LEGACY_ARTIFACT_TYPE:
        raise ValueError("unexpected legacy hierarchical artifact type")
    if artifact.get("schemaVersion") != 1:
        raise ValueError("unexpected legacy hierarchical schema version")
    required = {"qualityModel", "lengthModel", "reducedModel"}
    missing = sorted(required - set(artifact))
    if missing:
        raise ValueError(f"legacy model is missing stages: {missing}")
    return artifact


def predict_legacy_hierarchy(
    artifact: Mapping[str, Any], broad_feature: np.ndarray
) -> dict[str, Any]:
    quality = _probabilities(artifact["qualityModel"], broad_feature)
    quality_choice = max(quality, key=quality.__getitem__)
    selected = [quality[quality_choice]]
    stages: dict[str, object] = {
        "quality": {"predictedClass": quality_choice, "probabilities": quality}
    }
    if quality_choice in ("not_a_hand", "exclude"):
        predicted_band = quality_choice
    else:
        length = _probabilities(artifact["lengthModel"], broad_feature)
        length_choice = max(length, key=length.__getitem__)
        selected.append(length[length_choice])
        stages["length"] = {
            "predictedClass": length_choice,
            "probabilities": length,
        }
        if length_choice == "count_13_14":
            predicted_band = "count_13_14"
        else:
            reduced = _probabilities(artifact["reducedModel"], broad_feature)
            reduced_choice = max(reduced, key=reduced.__getitem__)
            selected.append(reduced[reduced_choice])
            stages["reduced"] = {
                "predictedClass": reduced_choice,
                "probabilities": reduced,
            }
            predicted_band = reduced_choice
    return {
        "status": "predicted",
        "predictedBand": predicted_band,
        "pathConfidence": min(selected),
        "selectedStageProbabilities": selected,
        "stages": stages,
        "reason": None,
    }


def _route(prediction: Mapping[str, object]) -> tuple[str, str]:
    band = prediction.get("predictedBand")
    if band is None:
        return "needs_review", "unresolved"
    confidence = float(prediction.get("pathConfidence") or 0.0)
    return (
        "high_confidence" if confidence >= HIGH_CONFIDENCE_MINIMUM else "needs_review",
        str(band),
    )


def _failure_prediction(reason: str) -> dict[str, object]:
    return {
        "status": "needs_review",
        "predictedBand": None,
        "pathConfidence": None,
        "selectedStageProbabilities": [],
        "stages": {},
        "reason": reason,
    }


def _initialize_prediction_worker(
    existing_model_path: str, guarded_model_path: str, output_root: str
) -> None:
    global _WORKER_EXISTING, _WORKER_GUARDED, _WORKER_OUTPUT_ROOT
    _WORKER_EXISTING = _validate_legacy_artifact(joblib.load(existing_model_path))
    _WORKER_GUARDED = load_hierarchical_artifact(guarded_model_path)
    _WORKER_OUTPUT_ROOT = Path(output_root)


def _predict_path(path: Path) -> dict[str, object]:
    if (
        _WORKER_EXISTING is None
        or _WORKER_GUARDED is None
        or _WORKER_OUTPUT_ROOT is None
    ):
        raise RuntimeError("prediction worker is not initialized")
    try:
        model_input = build_hand_band_model_input_from_path(path)
        existing_prediction = predict_legacy_hierarchy(
            _WORKER_EXISTING, model_input.quality_feature
        )
        guarded_prediction = predict_hierarchy(_WORKER_GUARDED, model_input)
    except (OSError, ValueError) as exc:
        failure = _failure_prediction(f"{type(exc).__name__}: {exc}")
        existing_prediction = failure
        guarded_prediction = dict(failure)
    predictions: dict[str, object] = {}
    for model_key, prediction in (
        ("existing", existing_prediction),
        ("guarded", guarded_prediction),
    ):
        route, band = _route(prediction)
        destination = _WORKER_OUTPUT_ROOT / model_key / route / band / path.name
        predictions[model_key] = {
            **prediction,
            "destinationGroup": route,
            "destinationBand": band,
            "outputImage": destination.resolve().as_posix(),
        }
    return {
        "sourceImage": path.resolve().as_posix(),
        "sourceSha256": _sha256(path),
        "predictions": predictions,
    }


def compare_models(
    *,
    input_dir: Path,
    output_root: Path,
    existing_model_path: Path,
    guarded_model_path: Path,
    workers: int = 1,
) -> dict[str, object]:
    if workers < 1:
        raise ValueError("workers must be positive")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"output root is not empty: {output_root}")
    paths = tuple(
        path
        for path in sorted(input_dir.iterdir(), key=lambda item: item.name)
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not paths:
        raise ValueError(f"input directory has no images: {input_dir}")
    _validate_legacy_artifact(joblib.load(existing_model_path))
    load_hierarchical_artifact(guarded_model_path)
    model_specs = {
        "existing": existing_model_path,
        "guarded": guarded_model_path,
    }
    records: list[dict[str, object]] = []
    if workers == 1:
        _initialize_prediction_worker(
            str(existing_model_path), str(guarded_model_path), str(output_root)
        )
        predicted = map(_predict_path, paths)
        executor = None
    else:
        executor = ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_prediction_worker,
            initargs=(
                str(existing_model_path),
                str(guarded_model_path),
                str(output_root),
            ),
        )
        predicted = executor.map(_predict_path, paths, chunksize=8)
    try:
        for index, record in enumerate(predicted, start=1):
            records.append(record)
            if index % 250 == 0 or index == len(paths):
                print(f"predicted {index}/{len(paths)}", flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    destinations = [
        Path(str(record["predictions"][model_key]["outputImage"]))
        for record in records
        for model_key in model_specs
    ]
    if len(destinations) != len(set(destinations)):
        raise ValueError("duplicate output destinations")
    if any(path.exists() for path in destinations):
        raise FileExistsError("at least one output destination already exists")
    for index, record in enumerate(records, start=1):
        source = Path(str(record["sourceImage"]))
        for model_key in model_specs:
            destination = Path(
                str(record["predictions"][model_key]["outputImage"])
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
        if index % 500 == 0 or index == len(records):
            print(f"copied {index}/{len(records)} x 2", flush=True)

    def counts_for(model_key: str) -> dict[str, object]:
        by_route = {"high_confidence": 0, "needs_review": 0}
        by_band = {band: 0 for band in OUTPUT_BANDS}
        errors = 0
        for record in records:
            prediction = record["predictions"][model_key]
            by_route[str(prediction["destinationGroup"])] += 1
            by_band[str(prediction["destinationBand"])] += 1
            errors += str(prediction.get("reason") or "").startswith(
                ("OSError:", "ValueError:")
            )
        return {"byRoute": by_route, "byBand": by_band, "errorCount": errors}

    agreement_count = sum(
        record["predictions"]["existing"]["destinationBand"]
        == record["predictions"]["guarded"]["destinationBand"]
        for record in records
    )
    transition_counts: dict[str, int] = {}
    for record in records:
        old = str(record["predictions"]["existing"]["destinationBand"])
        new = str(record["predictions"]["guarded"]["destinationBand"])
        key = f"{old}->{new}"
        transition_counts[key] = transition_counts.get(key, 0) + 1
    payload: dict[str, object] = {
        "schemaVersion": 1,
        "artifactType": "hierarchical_hand_band_model_comparison",
        "manualLabelsUsed": False,
        "modelsTrainedFromManualLabels": True,
        "automaticOutputManuallyModified": False,
        "automaticEvaluationEligible": False,
        "goalDecisionEligible": False,
        "inputDirectory": input_dir.resolve().as_posix(),
        "inputCount": len(records),
        "sourceRemainingCount": len(paths),
        "models": {
            key: {"path": path.resolve().as_posix(), "sha256": _sha256(path)}
            for key, path in model_specs.items()
        },
        "minimumPathConfidenceInclusive": HIGH_CONFIDENCE_MINIMUM,
        "workerCount": workers,
        "counts": {key: counts_for(key) for key in model_specs},
        "samePredictedBandCount": agreement_count,
        "differentPredictedBandCount": len(records) - agreement_count,
        "transitionCounts": dict(sorted(transition_counts.items())),
        "records": records,
        "limitations": [
            "the input folder has no frozen per-image ground truth",
            "both models were trained from manually labelled images",
            "the output is a prediction comparison and not an accuracy evaluation",
            "count_1_2 has no training images",
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--existing-model", type=Path, required=True)
    parser.add_argument("--guarded-model", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    payload = compare_models(
        input_dir=args.input_dir.resolve(),
        output_root=args.output_root.resolve(),
        existing_model_path=args.existing_model.resolve(),
        guarded_model_path=args.guarded_model.resolve(),
        workers=args.workers,
    )
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "inputCount",
                    "sourceRemainingCount",
                    "counts",
                    "samePredictedBandCount",
                    "differentPredictedBandCount",
                )
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
